use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use objc::object::Id;

#[derive(Clone, Copy, Debug)]
pub enum OverlayEvent {
    Toggle,
    Close,
    MouseMove {
        x: f32,
        y: f32,
        width: u32,
        height: u32,
    },
    MouseButton {
        button: u8,
        down: bool,
        x: f32,
        y: f32,
        width: u32,
        height: u32,
    },
    MouseWheel {
        dx: f32,
        dy: f32,
    },
}

pub type OverlayHandler = fn(OverlayEvent) -> bool;

static SUPERSAMPLE_SCALE: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
static BACKING_CHANGE_PENDING: AtomicBool = AtomicBool::new(false);
static OVERLAY_OPEN: AtomicBool = AtomicBool::new(false);
static OVERLAY_HANDLER: RwLock<Option<OverlayHandler>> = RwLock::new(None);

pub fn supersample_scale() -> f64 {
    let scale = f32::from_bits(SUPERSAMPLE_SCALE.load(Ordering::Relaxed));
    if scale.is_finite() {
        f64::from(scale.clamp(0.5, 2.0))
    } else {
        1.0
    }
}

pub fn set_supersample_scale(scale: f32) {
    let clamped = if scale.is_finite() {
        scale.clamp(0.5, 2.0)
    } else {
        1.0
    };
    let prev = SUPERSAMPLE_SCALE.swap(clamped.to_bits(), Ordering::AcqRel);
    if prev != clamped.to_bits() {
        BACKING_CHANGE_PENDING.store(true, Ordering::Release);
    }
}

pub fn request_backing_change() {
    BACKING_CHANGE_PENDING.store(true, Ordering::Release);
}

pub fn register_overlay_handler(handler: OverlayHandler) {
    *OVERLAY_HANDLER.write().unwrap_or_else(|e| e.into_inner()) = Some(handler);
}

pub fn overlay_open() -> bool {
    OVERLAY_OPEN.load(Ordering::Acquire)
}

pub fn set_overlay_open(open: bool) {
    let was = OVERLAY_OPEN.swap(open, Ordering::AcqRel);
    if was != open {
        apply_cursor_capture_state(open, None);
    }
}

fn dispatch_overlay(event: OverlayEvent) -> bool {
    let handler = *OVERLAY_HANDLER.read().unwrap_or_else(|e| e.into_inner());
    handler.is_some_and(|handle| handle(event))
}

fn apply_cursor_capture_state(open: bool, window_id: Option<u32>) {
    if open {
        crate::screen::cancel_focus_mouse_resync();
        crate::cursor::force_visible(true);
        if let Some(id) = window_id {
            crate::screen::release_relative_pointer(id);
        }
        for sdl in crate::window::sdl_windows() {
            if sdl3::video::relative_mouse_mode(sdl) {
                sdl3::video::set_relative_mouse_mode(sdl, false);
            }
        }
    } else {
        crate::cursor::force_visible(false);
        crate::cursor::invalidate_host_cursor();
        if !crate::screen::mouse_is_associated() {
            crate::cursor::set_over_chrome(false);
        }
        if let Some(id) = window_id {
            crate::screen::restore_mouse_lock_on_focus(id, false);
        } else {
            crate::screen::restore_mouse_lock_for_focused();
        }
        crate::cursor::apply();
    }
}

fn window_pixel_coords(window_id: u32, x: f32, y: f32) -> (f32, f32, u32, u32) {
    let sdl = sdl3::video::window_from_id(window_id);
    if sdl.is_null() {
        return (x, y, 0, 0);
    }
    let Some((lw, lh)) = sdl3::video::window_size(sdl) else {
        return (x, y, 0, 0);
    };
    let Some((pw, ph)) = sdl3::video::window_size_in_pixels(sdl) else {
        return (x, y, lw.max(0) as u32, lh.max(0) as u32);
    };
    let sx = if lw > 0 { pw as f32 / lw as f32 } else { 1.0 };
    let sy = if lh > 0 { ph as f32 / lh as f32 } else { 1.0 };
    (x * sx, y * sy, pw.max(0) as u32, ph.max(0) as u32)
}

pub(crate) fn intercept_event(event: &sdl3::video::Event) -> bool {
    use sdl3::keycodes::scancode;
    use sdl3::video::Event;

    match *event {
        Event::Key {
            window,
            scancode: scancode::INSERT,
            down: true,
            repeat: false,
            ..
        } => {
            let open = !OVERLAY_OPEN.fetch_xor(true, Ordering::AcqRel);
            apply_cursor_capture_state(open, Some(window));
            dispatch_overlay(OverlayEvent::Toggle);
            true
        }
        Event::Key {
            scancode: scancode::INSERT,
            ..
        } => true,
        _ if !OVERLAY_OPEN.load(Ordering::Acquire) => false,
        Event::Key {
            scancode: scancode::ESCAPE,
            down: true,
            repeat: false,
            ..
        } => {
            OVERLAY_OPEN.store(false, Ordering::Release);
            apply_cursor_capture_state(false, None);
            dispatch_overlay(OverlayEvent::Close);
            true
        }
        Event::MouseMotion { window, x, y, .. } => {
            let (px, py, width, height) = window_pixel_coords(window, x, y);
            dispatch_overlay(OverlayEvent::MouseMove {
                x: px,
                y: py,
                width,
                height,
            });
            true
        }
        Event::MouseButton {
            window,
            button,
            down,
            x,
            y,
            ..
        } => {
            let (px, py, width, height) = window_pixel_coords(window, x, y);
            dispatch_overlay(OverlayEvent::MouseButton {
                button,
                down,
                x: px,
                y: py,
                width,
                height,
            });
            true
        }
        Event::MouseWheel { x, y, .. } => {
            dispatch_overlay(OverlayEvent::MouseWheel { dx: x, dy: y });
            true
        }
        Event::Key { .. } | Event::Text { .. } | Event::TextEditing { .. } => true,
        _ => false,
    }
}

fn notify_view_backing_changed(view: Id) {
    if view.is_null() {
        return;
    }
    let sel = objc::sel::get("viewDidChangeBackingProperties");
    // SAFETY: `view` is an NSView instance in this window's hierarchy.
    let responds =
        unsafe { objc::object::class_of(view).is_some_and(|class| class.method(sel).is_some()) };
    if responds {
        // SAFETY: `-viewDidChangeBackingProperties` is `void (id, SEL)`.
        unsafe { objc::msg_send!(view, sel; ()) };
    }
    for subview in crate::view::subviews_of(view) {
        notify_view_backing_changed(subview);
    }
}

pub(crate) fn pump_backing_changes() {
    if !BACKING_CHANGE_PENDING.swap(false, Ordering::AcqRel) {
        return;
    }
    let windows = crate::window::sdl_windows();
    for sdl in &windows {
        let id = sdl3::video::window_id(*sdl);
        if id == 0 {
            continue;
        }
        sdl3::video::invalidate_presentation_window(id, &windows);
        crate::event::deliver(sdl3::video::Event::WindowBackingChanged { window: id });
        let object = crate::event::object_for(id);
        if !object.is_null() {
            let content = crate::window::content_view_of(object);
            notify_view_backing_changed(content);
            if let Some((w, h)) = sdl3::video::window_size(*sdl) {
                crate::event::deliver(sdl3::video::Event::WindowResized {
                    window: id,
                    width: w,
                    height: h,
                });
            }
        }
    }
}
