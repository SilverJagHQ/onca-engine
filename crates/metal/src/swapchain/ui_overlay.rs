use std::collections::HashMap;
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

static OVERLAY_VISIBLE: AtomicBool = AtomicBool::new(false);

use appkit::rtx_bridge::OverlayEvent;
use owned_ttf_parser::{AsFaceRef, GlyphId, OutlineBuilder, OwnedFace};
use tiny_skia::{
    Color, FillRule, GradientStop, LinearGradient, Paint, PathBuilder, Pixmap, Point, Rect,
    SpreadMode, Stroke, Transform,
};

use crate::rtx::{
    DownsampleMode, MAX_RENDER_SCALE, MIN_RENDER_SCALE, OncaPreset, PresentModeOverride,
    ReflexMode, TELEMETRY_HISTORY, TelemetrySnapshot, ToneMapMode, UpscalerMode,
};

pub(super) const PANEL_W: u32 = 432;
pub(super) const PANEL_H: u32 = 780;
pub(super) const PANEL_CORNER_RADIUS: f32 = 16.0;
const PANEL_MARGIN_X: f32 = 24.0;
const PANEL_MARGIN_Y: f32 = 24.0;
const ANIM_DURATION_SECS: f32 = 0.18;
const GRAPH_REFRESH_INTERVAL: Duration = Duration::from_millis(80);
const SPLIT_HIT_HALF_WIDTH: f32 = 16.0;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum FontKind {
    Sans,
    Mono,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OverlayTab {
    ScalePresets,
    SceneColor,
    TexturesSync,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DragTarget {
    RenderScale,
    Rcas,
    GtaoIntensity,
    GtaoRadius,
    Exposure,
    Contrast,
    Vibrance,
    DebandGrain,
    LodBias,
    FpsLimit,
    SplitSlider,
    ViewportSplit,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HoverTarget {
    Tab(OverlayTab),
    Slider(DragTarget),
    Preset(usize),
    ScaleTick(usize),
    UpscalerOption(usize),
    DownsampleOption(usize),
    DrsToggle,
    DrsFpsOption(usize),
    PostAaToggle,
    GtaoToggle,
    ToneMapOption(usize),
    AfOption(usize),
    ReflexOption(usize),
    PresentOption(usize),
    FpsPreset(usize),
    SplitToggle,
    ResetButton,
}

#[derive(Clone, Copy)]
struct BoxRect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl BoxRect {
    const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }

    fn t_x(self, px: f32) -> f32 {
        if self.w <= 0.0 {
            0.0
        } else {
            ((px - self.x) / self.w).clamp(0.0, 1.0)
        }
    }
}

struct Layout {
    tabs: [BoxRect; 3],
    // Tab 0: Scale & Presets
    presets: [BoxRect; 8],
    scale_slider: BoxRect,
    scale_ticks: [BoxRect; 8],
    upscaler_opts: [BoxRect; 3],
    downsample_opts: [BoxRect; 2],
    drs_toggle: BoxRect,
    drs_fps_opts: [BoxRect; 4],
    rcas_slider: BoxRect,
    aa_toggle: BoxRect,
    // Tab 1: 3D & Color
    gtao_toggle: BoxRect,
    gtao_intensity_slider: BoxRect,
    gtao_radius_slider: BoxRect,
    tonemap_opts: [BoxRect; 3],
    exposure_slider: BoxRect,
    contrast_slider: BoxRect,
    vibrance_slider: BoxRect,
    deband_grain_slider: BoxRect,
    // Tab 2: Textures & Sync
    af_opts: [BoxRect; 4],
    lod_slider: BoxRect,
    reflex_opts: [BoxRect; 3],
    present_opts: [BoxRect; 4],
    fps_presets: [BoxRect; 4],
    fps_slider: BoxRect,
    // Persistent footer
    split_toggle: BoxRect,
    split_slider: BoxRect,
    reset_btn: BoxRect,
}

fn layout() -> Layout {
    let lx = 20.0;
    let rw = PANEL_W as f32 - 40.0;
    let seg = |y: f32, h: f32, count: usize| -> Vec<BoxRect> {
        let gap = 5.0;
        let w = (rw - gap * (count as f32 - 1.0)) / count as f32;
        (0..count)
            .map(|i| BoxRect::new(lx + i as f32 * (w + gap), y, w, h))
            .collect()
    };
    let tabs_v = seg(184.0, 28.0, 3);
    let p_row1 = seg(244.0, 22.0, 4);
    let p_row2 = seg(271.0, 22.0, 4);
    let t_row1 = seg(360.0, 20.0, 4);
    let t_row2 = seg(385.0, 20.0, 4);
    let up_v = seg(429.0, 24.0, 3);
    let dn_v = seg(477.0, 24.0, 2);
    let drs_v = seg(540.0, 22.0, 4);
    let tm_v = seg(372.0, 26.0, 3);
    let af_v = seg(260.0, 26.0, 4);
    let reflex_v = seg(390.0, 26.0, 3);
    let present_v = seg(446.0, 26.0, 4);
    let fps_v = seg(504.0, 24.0, 4);
    Layout {
        tabs: [tabs_v[0], tabs_v[1], tabs_v[2]],
        presets: [
            p_row1[0], p_row1[1], p_row1[2], p_row1[3], p_row2[0], p_row2[1], p_row2[2], p_row2[3],
        ],
        scale_slider: BoxRect::new(lx, 338.0, rw, 16.0),
        scale_ticks: [
            t_row1[0], t_row1[1], t_row1[2], t_row1[3], t_row2[0], t_row2[1], t_row2[2], t_row2[3],
        ],
        upscaler_opts: [up_v[0], up_v[1], up_v[2]],
        downsample_opts: [dn_v[0], dn_v[1]],
        drs_toggle: BoxRect::new(lx + rw - 44.0, 512.0, 44.0, 22.0),
        drs_fps_opts: [drs_v[0], drs_v[1], drs_v[2], drs_v[3]],
        rcas_slider: BoxRect::new(lx, 587.0, rw, 16.0),
        aa_toggle: BoxRect::new(lx + rw - 44.0, 612.0, 44.0, 22.0),
        gtao_toggle: BoxRect::new(lx + rw - 44.0, 246.0, 44.0, 22.0),
        gtao_intensity_slider: BoxRect::new(lx, 288.0, rw, 16.0),
        gtao_radius_slider: BoxRect::new(lx, 328.0, rw, 16.0),
        tonemap_opts: [tm_v[0], tm_v[1], tm_v[2]],
        exposure_slider: BoxRect::new(lx, 426.0, rw, 16.0),
        contrast_slider: BoxRect::new(lx, 466.0, rw, 16.0),
        vibrance_slider: BoxRect::new(lx, 534.0, rw, 16.0),
        deband_grain_slider: BoxRect::new(lx, 574.0, rw, 16.0),
        af_opts: [af_v[0], af_v[1], af_v[2], af_v[3]],
        lod_slider: BoxRect::new(lx, 314.0, rw, 16.0),
        reflex_opts: [reflex_v[0], reflex_v[1], reflex_v[2]],
        present_opts: [present_v[0], present_v[1], present_v[2], present_v[3]],
        fps_presets: [fps_v[0], fps_v[1], fps_v[2], fps_v[3]],
        fps_slider: BoxRect::new(lx, 538.0, rw, 16.0),
        split_toggle: BoxRect::new(lx + rw - 44.0, 660.0, 44.0, 22.0),
        split_slider: BoxRect::new(lx, 692.0, rw, 16.0),
        reset_btn: BoxRect::new(lx, 728.0, 118.0, 26.0),
    }
}

const SCALE_TICK_VALUES: [f32; 8] = [0.50, 0.59, 0.67, 0.77, 1.00, 1.25, 1.50, 2.00];
const UPSCALER_VALUES: [UpscalerMode; 3] = [
    UpscalerMode::Fsr1,
    UpscalerMode::Sgsr1,
    UpscalerMode::CatmullRom,
];
const DOWNSAMPLE_VALUES: [DownsampleMode; 2] = [DownsampleMode::Lanczos2, DownsampleMode::Mitchell];
const DRS_FPS_PRESETS: [u32; 4] = [60, 90, 120, 165];
const TONEMAP_VALUES: [ToneMapMode; 3] =
    [ToneMapMode::Off, ToneMapMode::AgX, ToneMapMode::AgxPunchy];
const AF_VALUES: [u32; 4] = [0, 4, 8, 16];
const REFLEX_VALUES: [ReflexMode; 3] = [ReflexMode::Off, ReflexMode::On, ReflexMode::Boost];
const PRESENT_VALUES: [PresentModeOverride; 4] = [
    PresentModeOverride::Auto,
    PresentModeOverride::Mailbox,
    PresentModeOverride::Immediate,
    PresentModeOverride::Fifo,
];
const FPS_PRESETS: [u32; 4] = [0, 60, 120, 165];

pub(super) struct OverlayRenderState {
    pub alpha: f32,
    pub panel_origin: (f32, f32),
    pub revision: u64,
    pub pixels: Option<Vec<u8>>,
}

struct CachedGlyph {
    left: i32,
    top: i32,
    width: usize,
    height: usize,
    advance: f32,
    alpha: Vec<u8>,
}

struct GlyphCollector {
    scale: f32,
    points: Vec<(f32, f32)>,
    segments: Vec<Seg>,
    cur: (f32, f32),
    start: (f32, f32),
}

enum Seg {
    Line((f32, f32), (f32, f32)),
    Quad((f32, f32), (f32, f32), (f32, f32)),
    Cubic((f32, f32), (f32, f32), (f32, f32), (f32, f32)),
}

impl OutlineBuilder for GlyphCollector {
    fn move_to(&mut self, x: f32, y: f32) {
        let p = (x * self.scale, y * self.scale);
        self.cur = p;
        self.start = p;
        self.points.push(p);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let p = (x * self.scale, y * self.scale);
        self.segments.push(Seg::Line(self.cur, p));
        self.cur = p;
        self.points.push(p);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let c = (x1 * self.scale, y1 * self.scale);
        let p = (x * self.scale, y * self.scale);
        self.segments.push(Seg::Quad(self.cur, c, p));
        self.cur = p;
        self.points.push(c);
        self.points.push(p);
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let c1 = (x1 * self.scale, y1 * self.scale);
        let c2 = (x2 * self.scale, y2 * self.scale);
        let p = (x * self.scale, y * self.scale);
        self.segments.push(Seg::Cubic(self.cur, c1, c2, p));
        self.cur = p;
        self.points.push(c1);
        self.points.push(c2);
        self.points.push(p);
    }

    fn close(&mut self) {
        if self.cur != self.start {
            self.segments.push(Seg::Line(self.cur, self.start));
            self.cur = self.start;
        }
    }
}

struct FontBank {
    sans: Option<OwnedFace>,
    mono: Option<OwnedFace>,
    cache: HashMap<(FontKind, char, u16), CachedGlyph>,
}

impl FontBank {
    fn load() -> Self {
        let sans_candidates = [
            "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        ];
        let mono_candidates = [
            "/usr/share/fonts/Adwaita/AdwaitaMono-Regular.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
        ];
        let load_first = |paths: &[&str]| {
            paths.iter().find_map(|p| {
                let bytes = fs::read(p).ok()?;
                OwnedFace::from_vec(bytes, 0).ok()
            })
        };
        let sans = load_first(&sans_candidates);
        let mono = load_first(&mono_candidates);
        Self {
            sans,
            mono,
            cache: HashMap::new(),
        }
    }

    fn glyph(&mut self, kind: FontKind, ch: char, size_px: f32) -> Option<&CachedGlyph> {
        let size_key = (size_px * 2.0).round() as u16;
        let key = (kind, ch, size_key);
        if self.cache.contains_key(&key) {
            return self.cache.get(&key);
        }
        let face_opt = match kind {
            FontKind::Sans => self.sans.as_ref().or(self.mono.as_ref()),
            FontKind::Mono => self.mono.as_ref().or(self.sans.as_ref()),
        };
        let face = face_opt?.as_face_ref();
        let upem = f32::from(face.units_per_em()).max(1.0);
        let scale = size_px / upem;
        let gid: GlyphId = face.glyph_index(ch).unwrap_or(GlyphId(0));
        let advance = f32::from(face.glyph_hor_advance(gid).unwrap_or(0)) * scale;

        let mut collector = GlyphCollector {
            scale,
            points: Vec::new(),
            segments: Vec::new(),
            cur: (0.0, 0.0),
            start: (0.0, 0.0),
        };
        let _ = face.outline_glyph(gid, &mut collector);
        if collector.points.is_empty() {
            self.cache.insert(
                key,
                CachedGlyph {
                    left: 0,
                    top: 0,
                    width: 0,
                    height: 0,
                    advance,
                    alpha: Vec::new(),
                },
            );
            return self.cache.get(&key);
        }
        let (min_x, max_x, min_y, max_y) = collector.points.iter().fold(
            (f32::MAX, f32::MIN, f32::MAX, f32::MIN),
            |(a, b, c, d), &(x, y)| (a.min(x), b.max(x), c.min(y), d.max(y)),
        );
        let left = min_x.floor();
        let top = max_y.ceil();
        let width = ((max_x.ceil() - left).max(1.0) as usize).min(128);
        let height = ((top - min_y.floor()).max(1.0) as usize).min(128);
        let mut rast = ab_glyph_rasterizer::Rasterizer::new(width, height);
        let local = |(x, y): (f32, f32)| ab_glyph_rasterizer::point(x - left, top - y);
        for seg in collector.segments {
            match seg {
                Seg::Line(a, b) => rast.draw_line(local(a), local(b)),
                Seg::Quad(a, b, c) => rast.draw_quad(local(a), local(b), local(c)),
                Seg::Cubic(a, b, c, d) => rast.draw_cubic(local(a), local(b), local(c), local(d)),
            }
        }
        let mut alpha = vec![0u8; width * height];
        rast.for_each_pixel(|i, v| {
            if i < alpha.len() {
                alpha[i] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        });
        self.cache.insert(
            key,
            CachedGlyph {
                left: left as i32,
                top: top as i32,
                width,
                height,
                advance,
                alpha,
            },
        );
        self.cache.get(&key)
    }

    fn measure_text(&mut self, kind: FontKind, text: &str, size_px: f32) -> f32 {
        let mut w = 0.0;
        for ch in text.chars() {
            if let Some(g) = self.glyph(kind, ch, size_px) {
                w += g.advance;
            } else {
                w += size_px * 0.58;
            }
        }
        w
    }

    fn draw_text(
        &mut self,
        pixmap: &mut Pixmap,
        kind: FontKind,
        text: &str,
        x: f32,
        baseline_y: f32,
        size_px: f32,
        color: [u8; 4],
    ) {
        let pw = pixmap.width() as i32;
        let ph = pixmap.height() as i32;
        let mut cursor_x = x;
        for ch in text.chars() {
            if let Some(g) = self.glyph(kind, ch, size_px) {
                let gx0 = cursor_x.round() as i32 + g.left;
                let gy0 = baseline_y.round() as i32 - g.top;
                let gw = g.width;
                let gh = g.height;
                let data = pixmap.data_mut();
                for row in 0..gh {
                    let py = gy0 + row as i32;
                    if py < 0 || py >= ph {
                        continue;
                    }
                    for col in 0..gw {
                        let px = gx0 + col as i32;
                        if px < 0 || px >= pw {
                            continue;
                        }
                        let cov = g.alpha[row * gw + col];
                        if cov == 0 {
                            continue;
                        }
                        let a = (u32::from(cov) * u32::from(color[3]) + 127) / 255;
                        blend_pixel(
                            data,
                            (py * pw + px) as usize * 4,
                            color[0],
                            color[1],
                            color[2],
                            a as u8,
                        );
                    }
                }
                cursor_x += g.advance;
            } else {
                draw_fallback_char(
                    pixmap,
                    ch,
                    cursor_x,
                    baseline_y - size_px * 0.72,
                    size_px,
                    color,
                );
                cursor_x += size_px * 0.6;
            }
        }
    }

    fn draw_text_right(
        &mut self,
        pixmap: &mut Pixmap,
        kind: FontKind,
        text: &str,
        right_x: f32,
        baseline_y: f32,
        size_px: f32,
        color: [u8; 4],
    ) {
        let w = self.measure_text(kind, text, size_px);
        self.draw_text(pixmap, kind, text, right_x - w, baseline_y, size_px, color);
    }

    fn draw_text_centered(
        &mut self,
        pixmap: &mut Pixmap,
        kind: FontKind,
        text: &str,
        rect: BoxRect,
        size_px: f32,
        color: [u8; 4],
    ) {
        let w = self.measure_text(kind, text, size_px);
        let cx = rect.x + (rect.w - w) * 0.5;
        let cy = rect.y + rect.h * 0.5 + size_px * 0.34;
        self.draw_text(pixmap, kind, text, cx, cy, size_px, color);
    }
}

fn blend_pixel(data: &mut [u8], idx: usize, r: u8, g: u8, b: u8, a: u8) {
    if a == 0 {
        return;
    }
    let sa = u32::from(a);
    let inv = 255 - sa;
    let sr = (u32::from(r) * sa + 127) / 255;
    let sg = (u32::from(g) * sa + 127) / 255;
    let sb = (u32::from(b) * sa + 127) / 255;
    let dr = u32::from(data[idx]);
    let dg = u32::from(data[idx + 1]);
    let db = u32::from(data[idx + 2]);
    let da = u32::from(data[idx + 3]);
    data[idx] = (sr + (dr * inv + 127) / 255).min(255) as u8;
    data[idx + 1] = (sg + (dg * inv + 127) / 255).min(255) as u8;
    data[idx + 2] = (sb + (db * inv + 127) / 255).min(255) as u8;
    data[idx + 3] = (sa + (da * inv + 127) / 255).min(255) as u8;
}

fn draw_fallback_char(pixmap: &mut Pixmap, ch: char, x: f32, y: f32, size_px: f32, color: [u8; 4]) {
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let scale = (size_px / 9.0).max(1.0);
    let bits = fallback_5x7(ch);
    let data = pixmap.data_mut();
    for (row, &mask) in bits.iter().enumerate() {
        for col in 0..5 {
            if (mask >> (4 - col)) & 1 == 0 {
                continue;
            }
            let x0 = (x + col as f32 * scale).round() as i32;
            let y0 = (y + row as f32 * scale).round() as i32;
            let s = scale.ceil() as i32;
            for dy in 0..s {
                for dx in 0..s {
                    let px = x0 + dx;
                    let py = y0 + dy;
                    if px >= 0 && px < pw && py >= 0 && py < ph {
                        blend_pixel(
                            data,
                            (py * pw + px) as usize * 4,
                            color[0],
                            color[1],
                            color[2],
                            color[3],
                        );
                    }
                }
            }
        }
    }
}

fn fallback_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        ' ' => [0x00; 7],
        _ => [0x0E, 0x11, 0x02, 0x04, 0x04, 0x00, 0x04],
    }
}

struct OverlayController {
    open: bool,
    tab: OverlayTab,
    anim_progress: f32,
    last_tick: Instant,
    hover: Option<HoverTarget>,
    dragging: Option<DragTarget>,
    ss_preview: Option<f32>,
    dirty: bool,
    last_paint: Instant,
    revision: u64,
    pixmap: Pixmap,
    fonts: FontBank,
}

impl OverlayController {
    fn new() -> Self {
        Self {
            open: false,
            tab: OverlayTab::ScalePresets,
            anim_progress: 0.0,
            last_tick: Instant::now(),
            hover: None,
            dragging: None,
            ss_preview: None,
            dirty: true,
            last_paint: Instant::now() - GRAPH_REFRESH_INTERVAL,
            revision: 0,
            pixmap: Pixmap::new(PANEL_W, PANEL_H).expect("overlay pixmap"),
            fonts: FontBank::load(),
        }
    }

    fn panel_origin(&self, frame_h: u32) -> (f32, f32) {
        let ease = cubic_ease_out(self.anim_progress);
        let x = PANEL_MARGIN_X - (1.0 - ease) * 56.0;
        let max_y = (frame_h as f32 - PANEL_H as f32 - PANEL_MARGIN_Y).max(8.0);
        let y = PANEL_MARGIN_Y.min(max_y);
        (x, y)
    }

    fn handle_event(&mut self, event: OverlayEvent) -> bool {
        let cfg = crate::rtx::config();
        match event {
            OverlayEvent::Toggle => {
                self.open = appkit::rtx_bridge::overlay_open();
                if self.open {
                    OVERLAY_VISIBLE.store(true, Ordering::Release);
                }
                self.dragging = None;
                self.ss_preview = None;
                self.dirty = true;
                if !self.open {
                    cfg.save();
                }
                true
            }
            OverlayEvent::Close => {
                self.open = false;
                self.dragging = None;
                self.ss_preview = None;
                self.dirty = true;
                cfg.save();
                true
            }
            OverlayEvent::MouseMove {
                x,
                y,
                width,
                height,
            } => {
                let (ox, oy) = self.panel_origin(height.max(PANEL_H));
                let lx = x - ox;
                let ly = y - oy;
                if let Some(drag) = self.dragging {
                    self.apply_drag(drag, x, lx, width);
                    self.dirty = true;
                    return true;
                }
                let next_hover = hit_test(self.tab, lx, ly);
                if next_hover != self.hover {
                    self.hover = next_hover;
                    self.dirty = true;
                }
                true
            }
            OverlayEvent::MouseButton {
                button,
                down,
                x,
                y,
                width,
                height,
            } => {
                if button != sdl3::mouse::LEFT {
                    return true;
                }
                let (ox, oy) = self.panel_origin(height.max(PANEL_H));
                let lx = x - ox;
                let ly = y - oy;
                if !down {
                    if let Some(drag) = self.dragging.take() {
                        if drag == DragTarget::RenderScale
                            && let Some(preview) = self.ss_preview.take()
                        {
                            cfg.set_render_scale(preview);
                        }
                        cfg.save();
                        self.dirty = true;
                    }
                    return true;
                }

                // Check direct viewport split-screen divider drag outside panel.
                let inside_panel =
                    lx >= 0.0 && lx <= PANEL_W as f32 && ly >= 0.0 && ly <= PANEL_H as f32;
                if !inside_panel && cfg.split_compare() && width > 0 {
                    let split_x = cfg.split_position() * width as f32;
                    if (x - split_x).abs() <= SPLIT_HIT_HALF_WIDTH {
                        self.dragging = Some(DragTarget::ViewportSplit);
                        self.apply_drag(DragTarget::ViewportSplit, x, lx, width);
                        self.dirty = true;
                        return true;
                    }
                }

                if let Some(target) = hit_test(self.tab, lx, ly) {
                    self.hover = Some(target);
                    match target {
                        HoverTarget::Tab(tab) => {
                            self.tab = tab;
                            self.dragging = None;
                        }
                        HoverTarget::Slider(drag) => {
                            self.dragging = Some(drag);
                            self.apply_drag(drag, x, lx, width);
                        }
                        HoverTarget::Preset(i) => {
                            self.ss_preview = None;
                            cfg.apply_preset(OncaPreset::ALL[i]);
                        }
                        HoverTarget::ScaleTick(i) => {
                            self.ss_preview = None;
                            cfg.set_render_scale(SCALE_TICK_VALUES[i]);
                            cfg.save();
                        }
                        HoverTarget::UpscalerOption(i) => {
                            cfg.set_upscaler_mode(UPSCALER_VALUES[i]);
                            cfg.save();
                        }
                        HoverTarget::DownsampleOption(i) => {
                            cfg.set_downsample_mode(DOWNSAMPLE_VALUES[i]);
                            cfg.save();
                        }
                        HoverTarget::DrsToggle => {
                            cfg.set_auto_scale(!cfg.auto_scale());
                            cfg.save();
                        }
                        HoverTarget::DrsFpsOption(i) => {
                            cfg.set_drs_target_fps(DRS_FPS_PRESETS[i]);
                            cfg.save();
                        }
                        HoverTarget::PostAaToggle => {
                            cfg.set_post_aa(!cfg.post_aa());
                            cfg.save();
                        }
                        HoverTarget::GtaoToggle => {
                            cfg.set_gtao_enabled(!cfg.gtao_enabled());
                            cfg.save();
                        }
                        HoverTarget::ToneMapOption(i) => {
                            cfg.set_tonemap_mode(TONEMAP_VALUES[i]);
                            cfg.save();
                        }
                        HoverTarget::AfOption(i) => {
                            cfg.set_anisotropy(AF_VALUES[i]);
                            cfg.save();
                        }
                        HoverTarget::ReflexOption(i) => {
                            cfg.set_reflex_mode(REFLEX_VALUES[i]);
                            cfg.save();
                        }
                        HoverTarget::PresentOption(i) => {
                            cfg.set_present_mode(PRESENT_VALUES[i]);
                            cfg.save();
                        }
                        HoverTarget::FpsPreset(i) => {
                            cfg.set_fps_limit(FPS_PRESETS[i]);
                            cfg.save();
                        }
                        HoverTarget::SplitToggle => {
                            cfg.set_split_compare(!cfg.split_compare());
                            cfg.save();
                        }
                        HoverTarget::ResetButton => {
                            self.ss_preview = None;
                            cfg.reset_defaults();
                        }
                    }
                    self.dirty = true;
                }
                true
            }
            OverlayEvent::MouseWheel { .. } => true,
        }
    }

    fn apply_drag(&mut self, drag: DragTarget, screen_x: f32, local_x: f32, screen_w: u32) {
        let cfg = crate::rtx::config();
        let l = layout();
        match drag {
            DragTarget::RenderScale => {
                let t = l.scale_slider.t_x(local_x);
                let val = MIN_RENDER_SCALE + t * (MAX_RENDER_SCALE - MIN_RENDER_SCALE);
                let snapped = (val * 100.0).round() / 100.0;
                self.ss_preview = Some(snapped.clamp(MIN_RENDER_SCALE, MAX_RENDER_SCALE));
            }
            DragTarget::Rcas => {
                let t = l.rcas_slider.t_x(local_x);
                cfg.set_rcas_strength((t * 100.0).round() / 100.0);
            }
            DragTarget::GtaoIntensity => {
                let t = l.gtao_intensity_slider.t_x(local_x);
                let val = (t * 2.0 * 20.0).round() / 20.0;
                cfg.set_gtao_intensity(val);
            }
            DragTarget::GtaoRadius => {
                let t = l.gtao_radius_slider.t_x(local_x);
                let val = 0.5 + (t * 3.5 * 20.0).round() / 20.0;
                cfg.set_gtao_radius(val);
            }
            DragTarget::Exposure => {
                let t = l.exposure_slider.t_x(local_x);
                let val = -1.0 + (t * 2.0 * 20.0).round() / 20.0;
                cfg.set_exposure(val);
            }
            DragTarget::Contrast => {
                let t = l.contrast_slider.t_x(local_x);
                let val = 0.8 + (t * 0.6 * 20.0).round() / 20.0;
                cfg.set_contrast(val);
            }
            DragTarget::Vibrance => {
                let t = l.vibrance_slider.t_x(local_x);
                let val = -0.5 + (t * 1.5 * 20.0).round() / 20.0;
                cfg.set_vibrance(val);
            }
            DragTarget::DebandGrain => {
                let t = l.deband_grain_slider.t_x(local_x);
                cfg.set_deband_grain((t * 100.0).round() / 100.0);
            }
            DragTarget::LodBias => {
                let t = l.lod_slider.t_x(local_x);
                let val = -2.0 + t * 2.0;
                cfg.set_lod_bias((val * 20.0).round() / 20.0);
            }
            DragTarget::FpsLimit => {
                let t = l.fps_slider.t_x(local_x);
                let raw = (t * 360.0).round() as u32;
                let fps = if raw < 30 { 0 } else { raw };
                cfg.set_fps_limit(fps);
            }
            DragTarget::SplitSlider => {
                let t = l.split_slider.t_x(local_x);
                cfg.set_split_position(0.02 + t * 0.96);
            }
            DragTarget::ViewportSplit => {
                if screen_w > 0 {
                    cfg.set_split_position(screen_x / screen_w as f32);
                }
            }
        }
    }

    fn tick_and_render(&mut self, frame_h: u32, uploaded_revision: u64) -> OverlayRenderState {
        let now = Instant::now();
        let dt = now
            .saturating_duration_since(self.last_tick)
            .as_secs_f32()
            .min(0.05);
        self.last_tick = now;

        let target = if self.open { 1.0 } else { 0.0 };
        if (self.anim_progress - target).abs() > 0.001 {
            let step = dt / ANIM_DURATION_SECS;
            if self.anim_progress < target {
                self.anim_progress = (self.anim_progress + step).min(1.0);
            } else {
                self.anim_progress = (self.anim_progress - step).max(0.0);
            }
        } else {
            self.anim_progress = target;
        }

        let alpha = cubic_ease_out(self.anim_progress);
        let origin = self.panel_origin(frame_h);
        if alpha <= 0.001 {
            if !self.open {
                OVERLAY_VISIBLE.store(false, Ordering::Release);
            }
            return OverlayRenderState {
                alpha: 0.0,
                panel_origin: origin,
                revision: self.revision,
                pixels: None,
            };
        }
        OVERLAY_VISIBLE.store(true, Ordering::Release);

        let graph_due = now.saturating_duration_since(self.last_paint) >= GRAPH_REFRESH_INTERVAL;
        if self.dirty || graph_due || self.revision == 0 {
            let snap = crate::rtx::telemetry().snapshot();
            self.paint(&snap);
            self.dirty = false;
            self.last_paint = now;
            self.revision = self.revision.wrapping_add(1).max(1);
        }

        let pixels = (self.revision != uploaded_revision).then(|| self.pixmap.data().to_vec());
        OverlayRenderState {
            alpha,
            panel_origin: origin,
            revision: self.revision,
            pixels,
        }
    }

    fn paint(&mut self, snap: &TelemetrySnapshot) {
        self.pixmap.fill(Color::TRANSPARENT);
        let cfg = crate::rtx::config();
        let l = layout();
        let w = PANEL_W as f32;

        // Header accent gradient bar.
        fill_gradient_rounded_rect(
            &mut self.pixmap,
            BoxRect::new(20.0, 18.0, 4.0, 34.0),
            2.0,
            Color::from_rgba8(0, 232, 165, 255),
            Color::from_rgba8(0, 180, 216, 255),
        );
        self.fonts.draw_text(
            &mut self.pixmap,
            FontKind::Sans,
            "ONCA",
            32.0,
            34.0,
            16.5,
            [242, 248, 252, 255],
        );

        let res_label = if snap.src_extent.0 > 0 && snap.dst_extent.0 > 0 {
            format!(
                "{}x{} -> {}x{}",
                snap.src_extent.0, snap.src_extent.1, snap.dst_extent.0, snap.dst_extent.1
            )
        } else {
            "VULKAN PIPELINE".to_owned()
        };
        self.fonts.draw_text(
            &mut self.pixmap,
            FontKind::Mono,
            &res_label,
            32.0,
            50.0,
            10.5,
            [140, 165, 188, 255],
        );

        // Live scaling mode badge + 3D hook badge + Reflex status badge.
        let mode_badge_txt = cfg.mode_badge();
        let mode_rect = BoxRect::new(w - 234.0, 20.0, 96.0, 22.0);
        fill_rounded_rect(
            &mut self.pixmap,
            mode_rect,
            11.0,
            Color::from_rgba8(203, 213, 225, 34),
        );
        stroke_rounded_rect(
            &mut self.pixmap,
            mode_rect,
            11.0,
            1.0,
            Color::from_rgba8(203, 213, 225, 155),
        );
        self.fonts.draw_text_centered(
            &mut self.pixmap,
            FontKind::Mono,
            &mode_badge_txt,
            mode_rect,
            9.0,
            [236, 244, 252, 255],
        );

        let badge_3d = BoxRect::new(w - 132.0, 20.0, 50.0, 22.0);
        let scene_3d_on = snap.scene_3d_active && cfg.scene_3d_active();
        fill_rounded_rect(
            &mut self.pixmap,
            badge_3d,
            11.0,
            if scene_3d_on {
                Color::from_rgba8(0, 200, 235, 42)
            } else {
                Color::from_rgba8(148, 163, 184, 24)
            },
        );
        stroke_rounded_rect(
            &mut self.pixmap,
            badge_3d,
            11.0,
            1.0,
            if scene_3d_on {
                Color::from_rgba8(0, 212, 245, 185)
            } else {
                Color::from_rgba8(148, 163, 184, 72)
            },
        );
        self.fonts.draw_text_centered(
            &mut self.pixmap,
            FontKind::Mono,
            if scene_3d_on { "3D ON" } else { "3D --" },
            badge_3d,
            9.0,
            if scene_3d_on {
                [120, 242, 255, 255]
            } else {
                [148, 163, 184, 200]
            },
        );

        let reflex_on = snap.reflex_supported && cfg.reflex_mode() != ReflexMode::Off;
        let badge_rect = BoxRect::new(w - 76.0, 20.0, 56.0, 22.0);
        fill_rounded_rect(
            &mut self.pixmap,
            badge_rect,
            11.0,
            if reflex_on {
                Color::from_rgba8(0, 229, 160, 40)
            } else {
                Color::from_rgba8(148, 163, 184, 28)
            },
        );
        stroke_rounded_rect(
            &mut self.pixmap,
            badge_rect,
            11.0,
            1.0,
            if reflex_on {
                Color::from_rgba8(0, 229, 160, 180)
            } else {
                Color::from_rgba8(148, 163, 184, 80)
            },
        );
        self.fonts.draw_text_centered(
            &mut self.pixmap,
            FontKind::Mono,
            if reflex_on { "REFLEX" } else { "NO-RFX" },
            badge_rect,
            9.0,
            if reflex_on {
                [0, 235, 170, 255]
            } else {
                [148, 163, 184, 220]
            },
        );

        // Divider under header.
        fill_rect(
            &mut self.pixmap,
            BoxRect::new(20.0, 62.0, w - 40.0, 1.0),
            Color::from_rgba8(255, 255, 255, 20),
        );

        // Live Telemetry & Frametime Graph Card.
        let graph_card = BoxRect::new(20.0, 70.0, w - 40.0, 106.0);
        fill_rounded_rect(
            &mut self.pixmap,
            graph_card,
            10.0,
            Color::from_rgba8(8, 12, 18, 150),
        );
        stroke_rounded_rect(
            &mut self.pixmap,
            graph_card,
            10.0,
            1.0,
            Color::from_rgba8(255, 255, 255, 20),
        );

        let fps_txt = format!("{:5.1} FPS", snap.avg_fps);
        let ms_txt = format!("{:4.2} ms", snap.avg_ms);
        let low_txt = format!("1% {:4.0}", snap.low_1pct_fps);
        self.fonts.draw_text(
            &mut self.pixmap,
            FontKind::Mono,
            &fps_txt,
            30.0,
            92.0,
            14.5,
            [0, 235, 170, 255],
        );
        self.fonts.draw_text(
            &mut self.pixmap,
            FontKind::Mono,
            &ms_txt,
            156.0,
            92.0,
            12.5,
            [222, 234, 246, 255],
        );
        self.fonts.draw_text_right(
            &mut self.pixmap,
            FontKind::Mono,
            &low_txt,
            w - 30.0,
            92.0,
            11.8,
            [148, 174, 198, 255],
        );

        let plot = BoxRect::new(30.0, 102.0, w - 60.0, 64.0);
        draw_frametime_graph(&mut self.pixmap, plot, snap);

        // 3-Tab switcher pills.
        let tab_defs = [
            (OverlayTab::ScalePresets, "SCALE & PRESETS"),
            (OverlayTab::SceneColor, "3D & COLOR"),
            (OverlayTab::TexturesSync, "TEXTURES & SYNC"),
        ];
        for (i, (tab, label)) in tab_defs.iter().enumerate() {
            self.draw_pill_option(
                l.tabs[i],
                label,
                self.tab == *tab,
                self.hover == Some(HoverTarget::Tab(*tab)),
                9.6,
            );
        }

        match self.tab {
            OverlayTab::ScalePresets => {
                self.draw_section_header("ONE-CLICK PRESETS", 232.0);
                for (i, &preset) in OncaPreset::ALL.iter().enumerate() {
                    self.draw_pill_option(
                        l.presets[i],
                        preset.short_label(),
                        false,
                        self.hover == Some(HoverTarget::Preset(i)),
                        9.2,
                    );
                }

                self.draw_section_header("RENDER SCALE & FILTERS", 314.0);
                let active_scale = self.ss_preview.unwrap_or_else(|| cfg.active_render_scale());
                let scale_label = if cfg.auto_scale() {
                    format!("Render Scale (DRS max {:.2}x)", cfg.render_scale())
                } else {
                    "Render Scale".to_owned()
                };
                let scale_val = if snap.dst_extent.0 > 0 && snap.dst_extent.1 > 0 {
                    let target_w = (snap.dst_extent.0 as f32 * active_scale).round() as u32;
                    let target_h = (snap.dst_extent.1 as f32 * active_scale).round() as u32;
                    format!("{active_scale:.2}x ({target_w}x{target_h})")
                } else {
                    format!("{active_scale:.2}x")
                };
                let slider_val = self.ss_preview.unwrap_or_else(|| cfg.render_scale());
                self.draw_slider_row(
                    &scale_label,
                    &scale_val,
                    332.0,
                    l.scale_slider,
                    ((slider_val - MIN_RENDER_SCALE) / (MAX_RENDER_SCALE - MIN_RENDER_SCALE))
                        .clamp(0.0, 1.0),
                    self.hover == Some(HoverTarget::Slider(DragTarget::RenderScale))
                        || self.dragging == Some(DragTarget::RenderScale),
                );
                for (i, &tick) in SCALE_TICK_VALUES.iter().enumerate() {
                    let selected = (slider_val - tick).abs() < 0.015;
                    let hovered = self.hover == Some(HoverTarget::ScaleTick(i));
                    let label = format!("{tick:.2}x");
                    self.draw_pill_option(l.scale_ticks[i], &label, selected, hovered, 9.6);
                }

                self.fonts.draw_text(
                    &mut self.pixmap,
                    FontKind::Sans,
                    "Upscaler (< 1.00x)",
                    20.0,
                    423.0,
                    11.5,
                    [185, 200, 215, 255],
                );
                let cur_up = cfg.upscaler_mode();
                let up_labels = ["FSR 1 (EASU)", "SGSR 1", "Catmull-Rom"];
                for (i, &val) in UPSCALER_VALUES.iter().enumerate() {
                    self.draw_pill_option(
                        l.upscaler_opts[i],
                        up_labels[i],
                        cur_up == val,
                        self.hover == Some(HoverTarget::UpscalerOption(i)),
                        9.8,
                    );
                }

                self.fonts.draw_text(
                    &mut self.pixmap,
                    FontKind::Sans,
                    "Supersampling Downsampler (> 1.00x)",
                    20.0,
                    471.0,
                    11.5,
                    [185, 200, 215, 255],
                );
                let cur_dn = cfg.downsample_mode();
                let dn_labels = ["Lanczos-2 (Crisp)", "Mitchell (Filmic)"];
                for (i, &val) in DOWNSAMPLE_VALUES.iter().enumerate() {
                    self.draw_pill_option(
                        l.downsample_opts[i],
                        dn_labels[i],
                        cur_dn == val,
                        self.hover == Some(HoverTarget::DownsampleOption(i)),
                        10.2,
                    );
                }

                let drs_target = cfg.drs_target_fps();
                self.fonts.draw_text(
                    &mut self.pixmap,
                    FontKind::Sans,
                    &format!("Dynamic Resolution (DRS Target {drs_target} FPS)"),
                    20.0,
                    527.0,
                    11.5,
                    [218, 228, 238, 255],
                );
                draw_toggle(
                    &mut self.pixmap,
                    l.drs_toggle,
                    cfg.auto_scale(),
                    self.hover == Some(HoverTarget::DrsToggle),
                );
                let drs_labels = ["60 FPS", "90 FPS", "120 FPS", "165 FPS"];
                for (i, &val) in DRS_FPS_PRESETS.iter().enumerate() {
                    self.draw_pill_option(
                        l.drs_fps_opts[i],
                        drs_labels[i],
                        drs_target == val,
                        self.hover == Some(HoverTarget::DrsFpsOption(i)),
                        9.6,
                    );
                }

                let rcas = cfg.rcas_strength();
                self.draw_slider_row(
                    "RCAS Sharpening",
                    &format!("{}%", (rcas * 100.0).round() as u32),
                    581.0,
                    l.rcas_slider,
                    rcas,
                    self.hover == Some(HoverTarget::Slider(DragTarget::Rcas))
                        || self.dragging == Some(DragTarget::Rcas),
                );

                self.fonts.draw_text(
                    &mut self.pixmap,
                    FontKind::Sans,
                    "Spatial AA (FXAA 3.11 Text-Safe @ 1.00x)",
                    20.0,
                    627.0,
                    11.5,
                    [218, 228, 238, 255],
                );
                draw_toggle(
                    &mut self.pixmap,
                    l.aa_toggle,
                    cfg.post_aa(),
                    self.hover == Some(HoverTarget::PostAaToggle),
                );
            }
            OverlayTab::SceneColor => {
                self.draw_section_header("3D SCENE (PRE-HUD)", 232.0);

                self.fonts.draw_text(
                    &mut self.pixmap,
                    FontKind::Sans,
                    "Ambient Occlusion (VBAO / GTAO)",
                    20.0,
                    261.0,
                    12.2,
                    [222, 232, 242, 255],
                );
                draw_toggle(
                    &mut self.pixmap,
                    l.gtao_toggle,
                    cfg.gtao_enabled(),
                    self.hover == Some(HoverTarget::GtaoToggle),
                );

                let ao_int = cfg.gtao_intensity();
                self.draw_slider_row(
                    "AO Intensity",
                    &format!("{ao_int:.2}x"),
                    282.0,
                    l.gtao_intensity_slider,
                    (ao_int / 2.0).clamp(0.0, 1.0),
                    self.hover == Some(HoverTarget::Slider(DragTarget::GtaoIntensity))
                        || self.dragging == Some(DragTarget::GtaoIntensity),
                );

                let ao_rad = cfg.gtao_radius();
                self.draw_slider_row(
                    "AO Radius",
                    &format!("{ao_rad:.2}"),
                    322.0,
                    l.gtao_radius_slider,
                    ((ao_rad - 0.5) / 3.5).clamp(0.0, 1.0),
                    self.hover == Some(HoverTarget::Slider(DragTarget::GtaoRadius))
                        || self.dragging == Some(DragTarget::GtaoRadius),
                );

                self.fonts.draw_text(
                    &mut self.pixmap,
                    FontKind::Sans,
                    "Filmic Tone Mapping (AgX)",
                    20.0,
                    366.0,
                    11.8,
                    [185, 200, 215, 255],
                );
                let cur_tm = cfg.tonemap_mode();
                let tm_labels = ["Off", "AgX", "AgX Punchy"];
                for (i, &val) in TONEMAP_VALUES.iter().enumerate() {
                    self.draw_pill_option(
                        l.tonemap_opts[i],
                        tm_labels[i],
                        cur_tm == val,
                        self.hover == Some(HoverTarget::ToneMapOption(i)),
                        10.8,
                    );
                }

                let exp = cfg.exposure();
                self.draw_slider_row(
                    "Exposure Trim",
                    &format!("{exp:+.2} EV"),
                    420.0,
                    l.exposure_slider,
                    ((exp + 1.0) / 2.0).clamp(0.0, 1.0),
                    self.hover == Some(HoverTarget::Slider(DragTarget::Exposure))
                        || self.dragging == Some(DragTarget::Exposure),
                );

                let con = cfg.contrast();
                self.draw_slider_row(
                    "Contrast Punch",
                    &format!("{con:.2}x"),
                    460.0,
                    l.contrast_slider,
                    ((con - 0.8) / 0.6).clamp(0.0, 1.0),
                    self.hover == Some(HoverTarget::Slider(DragTarget::Contrast))
                        || self.dragging == Some(DragTarget::Contrast),
                );

                self.draw_section_header("COLOR & FINISHING", 508.0);

                let vib = cfg.vibrance();
                self.draw_slider_row(
                    "Vibrance (3D Skin-Safe)",
                    &format!("{vib:+.2}"),
                    528.0,
                    l.vibrance_slider,
                    ((vib + 0.5) / 1.5).clamp(0.0, 1.0),
                    self.hover == Some(HoverTarget::Slider(DragTarget::Vibrance))
                        || self.dragging == Some(DragTarget::Vibrance),
                );

                let grain = cfg.deband_grain();
                self.draw_slider_row(
                    "Film Grain & Deband",
                    &format!("{}%", (grain * 100.0).round() as u32),
                    568.0,
                    l.deband_grain_slider,
                    grain,
                    self.hover == Some(HoverTarget::Slider(DragTarget::DebandGrain))
                        || self.dragging == Some(DragTarget::DebandGrain),
                );
            }
            OverlayTab::TexturesSync => {
                self.draw_section_header("TEXTURE CRISPNESS", 232.0);

                self.fonts.draw_text(
                    &mut self.pixmap,
                    FontKind::Sans,
                    "Anisotropic Filtering",
                    20.0,
                    254.0,
                    12.0,
                    [185, 200, 215, 255],
                );
                let cur_af = cfg.anisotropy();
                let af_labels = ["Off", "4x", "8x", "16x"];
                for (i, &val) in AF_VALUES.iter().enumerate() {
                    let selected = (val == 0 && cur_af < 2) || cur_af == val;
                    let hovered = self.hover == Some(HoverTarget::AfOption(i));
                    self.draw_pill_option(l.af_opts[i], af_labels[i], selected, hovered, 11.0);
                }

                let lod = cfg.lod_bias();
                let eff_lod = cfg.effective_lod_bias(15.0);
                let lod_text = if (eff_lod - lod).abs() > 0.02 {
                    format!("{lod:+.2} (eff {eff_lod:+.2})")
                } else {
                    format!("{lod:+.2}")
                };
                self.draw_slider_row(
                    "Mipmap LOD Bias",
                    &lod_text,
                    308.0,
                    l.lod_slider,
                    ((lod + 2.0) / 2.0).clamp(0.0, 1.0),
                    self.hover == Some(HoverTarget::Slider(DragTarget::LodBias))
                        || self.dragging == Some(DragTarget::LodBias),
                );

                self.draw_section_header("LATENCY & SYNC", 362.0);

                self.fonts.draw_text(
                    &mut self.pixmap,
                    FontKind::Sans,
                    "NVIDIA Reflex (VK_NV_low_latency2)",
                    20.0,
                    384.0,
                    11.8,
                    [185, 200, 215, 255],
                );
                let cur_reflex = cfg.reflex_mode();
                let reflex_labels = ["Off", "On", "On + Boost"];
                for (i, &val) in REFLEX_VALUES.iter().enumerate() {
                    self.draw_pill_option(
                        l.reflex_opts[i],
                        reflex_labels[i],
                        cur_reflex == val,
                        self.hover == Some(HoverTarget::ReflexOption(i)),
                        11.0,
                    );
                }

                let active_pm_label = match snap.active_present_mode {
                    ash::vk::PresentModeKHR::MAILBOX => "Present Mode / V-Sync (MAILBOX)",
                    ash::vk::PresentModeKHR::IMMEDIATE => "Present Mode / V-Sync (IMMEDIATE)",
                    ash::vk::PresentModeKHR::FIFO_RELAXED => "Present Mode / V-Sync (FIFO-RELAXED)",
                    _ => "Present Mode / V-Sync (FIFO)",
                };
                self.fonts.draw_text(
                    &mut self.pixmap,
                    FontKind::Sans,
                    active_pm_label,
                    20.0,
                    440.0,
                    11.8,
                    [185, 200, 215, 255],
                );
                let cur_pm = cfg.present_mode();
                let pm_labels = ["Auto", "Mailbox", "Immed", "FIFO"];
                for (i, &val) in PRESENT_VALUES.iter().enumerate() {
                    self.draw_pill_option(
                        l.present_opts[i],
                        pm_labels[i],
                        cur_pm == val,
                        self.hover == Some(HoverTarget::PresentOption(i)),
                        10.5,
                    );
                }

                let fps_cap = cfg.fps_limit();
                let fps_val_txt = if fps_cap == 0 {
                    "Uncapped".to_owned()
                } else {
                    format!("{fps_cap} FPS")
                };
                self.fonts.draw_text(
                    &mut self.pixmap,
                    FontKind::Sans,
                    "FPS Limit",
                    20.0,
                    498.0,
                    11.8,
                    [185, 200, 215, 255],
                );
                self.fonts.draw_text_right(
                    &mut self.pixmap,
                    FontKind::Mono,
                    &fps_val_txt,
                    w - 20.0,
                    498.0,
                    11.5,
                    [0, 232, 165, 255],
                );
                let fps_labels = ["Uncap", "60", "120", "165"];
                for (i, &val) in FPS_PRESETS.iter().enumerate() {
                    self.draw_pill_option(
                        l.fps_presets[i],
                        fps_labels[i],
                        fps_cap == val,
                        self.hover == Some(HoverTarget::FpsPreset(i)),
                        10.5,
                    );
                }
                draw_slider_track(
                    &mut self.pixmap,
                    l.fps_slider,
                    (fps_cap as f32 / 360.0).clamp(0.0, 1.0),
                    self.hover == Some(HoverTarget::Slider(DragTarget::FpsLimit))
                        || self.dragging == Some(DragTarget::FpsLimit),
                );
            }
        }

        // Persistent Footer: Split-Screen Before / After + Reset Defaults
        fill_rect(
            &mut self.pixmap,
            BoxRect::new(20.0, 648.0, w - 40.0, 1.0),
            Color::from_rgba8(255, 255, 255, 18),
        );
        self.fonts.draw_text(
            &mut self.pixmap,
            FontKind::Sans,
            "Split-Screen Before / After",
            20.0,
            675.0,
            12.5,
            [228, 238, 248, 255],
        );
        draw_toggle(
            &mut self.pixmap,
            l.split_toggle,
            cfg.split_compare(),
            self.hover == Some(HoverTarget::SplitToggle),
        );
        let split_pos = cfg.split_position();
        draw_slider_track(
            &mut self.pixmap,
            l.split_slider,
            ((split_pos - 0.02) / 0.96).clamp(0.0, 1.0),
            self.hover == Some(HoverTarget::Slider(DragTarget::SplitSlider))
                || self.dragging == Some(DragTarget::SplitSlider),
        );

        let reset_hovered = self.hover == Some(HoverTarget::ResetButton);
        fill_rounded_rect(
            &mut self.pixmap,
            l.reset_btn,
            6.0,
            if reset_hovered {
                Color::from_rgba8(239, 68, 68, 56)
            } else {
                Color::from_rgba8(255, 255, 255, 14)
            },
        );
        stroke_rounded_rect(
            &mut self.pixmap,
            l.reset_btn,
            6.0,
            1.0,
            if reset_hovered {
                Color::from_rgba8(248, 113, 113, 170)
            } else {
                Color::from_rgba8(255, 255, 255, 28)
            },
        );
        self.fonts.draw_text_centered(
            &mut self.pixmap,
            FontKind::Sans,
            "Reset Defaults",
            l.reset_btn,
            11.0,
            [226, 232, 240, 240],
        );

        let footer_msg = if cfg.recently_saved() {
            "Saved to rtx_ultra.toml"
        } else {
            "INSERT hide | drag split line"
        };
        let footer_col = if cfg.recently_saved() {
            [0, 232, 165, 240]
        } else {
            [130, 152, 174, 220]
        };
        self.fonts.draw_text_right(
            &mut self.pixmap,
            FontKind::Mono,
            footer_msg,
            w - 20.0,
            745.0,
            10.0,
            footer_col,
        );
    }

    fn draw_section_header(&mut self, title: &str, baseline_y: f32) {
        self.fonts.draw_text(
            &mut self.pixmap,
            FontKind::Mono,
            title,
            20.0,
            baseline_y,
            10.0,
            [0, 210, 178, 220],
        );
        fill_rect(
            &mut self.pixmap,
            BoxRect::new(20.0, baseline_y + 4.0, PANEL_W as f32 - 40.0, 1.0),
            Color::from_rgba8(255, 255, 255, 16),
        );
    }

    fn draw_slider_row(
        &mut self,
        label: &str,
        value: &str,
        label_y: f32,
        slider_rect: BoxRect,
        t: f32,
        active: bool,
    ) {
        self.fonts.draw_text(
            &mut self.pixmap,
            FontKind::Sans,
            label,
            20.0,
            label_y,
            12.0,
            [205, 218, 232, 255],
        );
        self.fonts.draw_text_right(
            &mut self.pixmap,
            FontKind::Mono,
            value,
            PANEL_W as f32 - 20.0,
            label_y,
            11.5,
            [0, 232, 165, 255],
        );
        draw_slider_track(&mut self.pixmap, slider_rect, t, active);
    }

    fn draw_pill_option(
        &mut self,
        rect: BoxRect,
        label: &str,
        selected: bool,
        hovered: bool,
        font_size: f32,
    ) {
        if selected {
            fill_gradient_rounded_rect(
                &mut self.pixmap,
                rect,
                6.0,
                Color::from_rgba8(0, 215, 155, 76),
                Color::from_rgba8(0, 165, 210, 68),
            );
            stroke_rounded_rect(
                &mut self.pixmap,
                rect,
                6.0,
                1.2,
                Color::from_rgba8(0, 235, 175, 210),
            );
        } else {
            fill_rounded_rect(
                &mut self.pixmap,
                rect,
                6.0,
                if hovered {
                    Color::from_rgba8(255, 255, 255, 28)
                } else {
                    Color::from_rgba8(255, 255, 255, 12)
                },
            );
            stroke_rounded_rect(
                &mut self.pixmap,
                rect,
                6.0,
                1.0,
                Color::from_rgba8(255, 255, 255, if hovered { 55 } else { 22 }),
            );
        }
        let text_col = if selected {
            [244, 255, 252, 255]
        } else if hovered {
            [226, 236, 246, 255]
        } else {
            [168, 184, 200, 240]
        };
        self.fonts.draw_text_centered(
            &mut self.pixmap,
            FontKind::Mono,
            label,
            rect,
            font_size,
            text_col,
        );
    }
}

fn hit_test(tab: OverlayTab, lx: f32, ly: f32) -> Option<HoverTarget> {
    if lx < 0.0 || lx > PANEL_W as f32 || ly < 0.0 || ly > PANEL_H as f32 {
        return None;
    }
    let l = layout();
    let pad = |r: BoxRect| BoxRect::new(r.x - 4.0, r.y - 4.0, r.w + 8.0, r.h + 8.0);
    if l.tabs[0].contains(lx, ly) {
        return Some(HoverTarget::Tab(OverlayTab::ScalePresets));
    }
    if l.tabs[1].contains(lx, ly) {
        return Some(HoverTarget::Tab(OverlayTab::SceneColor));
    }
    if l.tabs[2].contains(lx, ly) {
        return Some(HoverTarget::Tab(OverlayTab::TexturesSync));
    }
    match tab {
        OverlayTab::ScalePresets => {
            for (i, r) in l.presets.iter().enumerate() {
                if r.contains(lx, ly) {
                    return Some(HoverTarget::Preset(i));
                }
            }
            if pad(l.scale_slider).contains(lx, ly) {
                return Some(HoverTarget::Slider(DragTarget::RenderScale));
            }
            for (i, r) in l.scale_ticks.iter().enumerate() {
                if r.contains(lx, ly) {
                    return Some(HoverTarget::ScaleTick(i));
                }
            }
            for (i, r) in l.upscaler_opts.iter().enumerate() {
                if r.contains(lx, ly) {
                    return Some(HoverTarget::UpscalerOption(i));
                }
            }
            for (i, r) in l.downsample_opts.iter().enumerate() {
                if r.contains(lx, ly) {
                    return Some(HoverTarget::DownsampleOption(i));
                }
            }
            if pad(l.drs_toggle).contains(lx, ly) {
                return Some(HoverTarget::DrsToggle);
            }
            for (i, r) in l.drs_fps_opts.iter().enumerate() {
                if r.contains(lx, ly) {
                    return Some(HoverTarget::DrsFpsOption(i));
                }
            }
            if pad(l.rcas_slider).contains(lx, ly) {
                return Some(HoverTarget::Slider(DragTarget::Rcas));
            }
            if pad(l.aa_toggle).contains(lx, ly) {
                return Some(HoverTarget::PostAaToggle);
            }
        }
        OverlayTab::SceneColor => {
            if pad(l.gtao_toggle).contains(lx, ly) {
                return Some(HoverTarget::GtaoToggle);
            }
            if pad(l.gtao_intensity_slider).contains(lx, ly) {
                return Some(HoverTarget::Slider(DragTarget::GtaoIntensity));
            }
            if pad(l.gtao_radius_slider).contains(lx, ly) {
                return Some(HoverTarget::Slider(DragTarget::GtaoRadius));
            }
            for (i, r) in l.tonemap_opts.iter().enumerate() {
                if r.contains(lx, ly) {
                    return Some(HoverTarget::ToneMapOption(i));
                }
            }
            if pad(l.exposure_slider).contains(lx, ly) {
                return Some(HoverTarget::Slider(DragTarget::Exposure));
            }
            if pad(l.contrast_slider).contains(lx, ly) {
                return Some(HoverTarget::Slider(DragTarget::Contrast));
            }
            if pad(l.vibrance_slider).contains(lx, ly) {
                return Some(HoverTarget::Slider(DragTarget::Vibrance));
            }
            if pad(l.deband_grain_slider).contains(lx, ly) {
                return Some(HoverTarget::Slider(DragTarget::DebandGrain));
            }
        }
        OverlayTab::TexturesSync => {
            for (i, r) in l.af_opts.iter().enumerate() {
                if r.contains(lx, ly) {
                    return Some(HoverTarget::AfOption(i));
                }
            }
            if pad(l.lod_slider).contains(lx, ly) {
                return Some(HoverTarget::Slider(DragTarget::LodBias));
            }
            for (i, r) in l.reflex_opts.iter().enumerate() {
                if r.contains(lx, ly) {
                    return Some(HoverTarget::ReflexOption(i));
                }
            }
            for (i, r) in l.present_opts.iter().enumerate() {
                if r.contains(lx, ly) {
                    return Some(HoverTarget::PresentOption(i));
                }
            }
            for (i, r) in l.fps_presets.iter().enumerate() {
                if r.contains(lx, ly) {
                    return Some(HoverTarget::FpsPreset(i));
                }
            }
            if pad(l.fps_slider).contains(lx, ly) {
                return Some(HoverTarget::Slider(DragTarget::FpsLimit));
            }
        }
    }
    if pad(l.split_toggle).contains(lx, ly) {
        return Some(HoverTarget::SplitToggle);
    }
    if pad(l.split_slider).contains(lx, ly) {
        return Some(HoverTarget::Slider(DragTarget::SplitSlider));
    }
    if l.reset_btn.contains(lx, ly) {
        return Some(HoverTarget::ResetButton);
    }
    None
}

fn cubic_ease_out(t: f32) -> f32 {
    let inv = 1.0 - t.clamp(0.0, 1.0);
    1.0 - inv * inv * inv
}

fn rounded_rect_path(r: BoxRect, radius: f32) -> Option<tiny_skia::Path> {
    let rad = radius.min(r.w * 0.5).min(r.h * 0.5).max(0.0);
    let mut pb = PathBuilder::new();
    let x0 = r.x;
    let y0 = r.y;
    let x1 = r.x + r.w;
    let y1 = r.y + r.h;
    pb.move_to(x0 + rad, y0);
    pb.line_to(x1 - rad, y0);
    pb.quad_to(x1, y0, x1, y0 + rad);
    pb.line_to(x1, y1 - rad);
    pb.quad_to(x1, y1, x1 - rad, y1);
    pb.line_to(x0 + rad, y1);
    pb.quad_to(x0, y1, x0, y1 - rad);
    pb.line_to(x0, y0 + rad);
    pb.quad_to(x0, y0, x0 + rad, y0);
    pb.close();
    pb.finish()
}

fn fill_rect(pixmap: &mut Pixmap, r: BoxRect, color: Color) {
    let Some(rect) = Rect::from_xywh(r.x, r.y, r.w, r.h) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    pixmap.fill_rect(rect, &paint, Transform::identity(), None);
}

fn fill_rounded_rect(pixmap: &mut Pixmap, r: BoxRect, radius: f32, color: Color) {
    let Some(path) = rounded_rect_path(r, radius) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    pixmap.fill_path(
        &path,
        &paint,
        FillRule::Winding,
        Transform::identity(),
        None,
    );
}

fn fill_gradient_rounded_rect(
    pixmap: &mut Pixmap,
    r: BoxRect,
    radius: f32,
    start: Color,
    end: Color,
) {
    let Some(path) = rounded_rect_path(r, radius) else {
        return;
    };
    let Some(shader) = LinearGradient::new(
        Point::from_xy(r.x, r.y),
        Point::from_xy(r.x + r.w, r.y + r.h),
        vec![GradientStop::new(0.0, start), GradientStop::new(1.0, end)],
        SpreadMode::Pad,
        Transform::identity(),
    ) else {
        return;
    };
    let paint = Paint {
        shader,
        anti_alias: true,
        ..Paint::default()
    };
    pixmap.fill_path(
        &path,
        &paint,
        FillRule::Winding,
        Transform::identity(),
        None,
    );
}

fn stroke_rounded_rect(pixmap: &mut Pixmap, r: BoxRect, radius: f32, width: f32, color: Color) {
    let Some(path) = rounded_rect_path(r, radius) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        ..Stroke::default()
    };
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

fn draw_slider_track(pixmap: &mut Pixmap, rect: BoxRect, t: f32, active: bool) {
    let t = t.clamp(0.0, 1.0);
    let cy = rect.y + rect.h * 0.5;
    let track = BoxRect::new(rect.x, cy - 2.5, rect.w, 5.0);
    fill_rounded_rect(pixmap, track, 2.5, Color::from_rgba8(255, 255, 255, 28));
    let fill_w = (rect.w * t).max(4.0);
    fill_gradient_rounded_rect(
        pixmap,
        BoxRect::new(rect.x, cy - 2.5, fill_w, 5.0),
        2.5,
        Color::from_rgba8(0, 229, 160, 255),
        Color::from_rgba8(0, 180, 216, 255),
    );
    let thumb_x = rect.x + rect.w * t;
    let r = if active { 7.5 } else { 6.2 };
    if active {
        fill_rounded_rect(
            pixmap,
            BoxRect::new(thumb_x - 11.0, cy - 11.0, 22.0, 22.0),
            11.0,
            Color::from_rgba8(0, 229, 160, 56),
        );
    }
    fill_rounded_rect(
        pixmap,
        BoxRect::new(thumb_x - r, cy - r, r * 2.0, r * 2.0),
        r,
        Color::from_rgba8(245, 252, 255, 255),
    );
    stroke_rounded_rect(
        pixmap,
        BoxRect::new(thumb_x - r, cy - r, r * 2.0, r * 2.0),
        r,
        1.5,
        Color::from_rgba8(0, 210, 160, 255),
    );
}

fn draw_toggle(pixmap: &mut Pixmap, rect: BoxRect, on: bool, hovered: bool) {
    let rad = rect.h * 0.5;
    if on {
        fill_gradient_rounded_rect(
            pixmap,
            rect,
            rad,
            Color::from_rgba8(0, 220, 155, 235),
            Color::from_rgba8(0, 175, 210, 235),
        );
    } else {
        fill_rounded_rect(
            pixmap,
            rect,
            rad,
            if hovered {
                Color::from_rgba8(255, 255, 255, 42)
            } else {
                Color::from_rgba8(255, 255, 255, 22)
            },
        );
    }
    let knob = rect.h - 6.0;
    let kx = if on {
        rect.x + rect.w - knob - 3.0
    } else {
        rect.x + 3.0
    };
    fill_rounded_rect(
        pixmap,
        BoxRect::new(kx, rect.y + 3.0, knob, knob),
        knob * 0.5,
        Color::from_rgba8(248, 252, 255, 255),
    );
}

fn draw_frametime_graph(pixmap: &mut Pixmap, plot: BoxRect, snap: &TelemetrySnapshot) {
    // Reference horizontal gridlines: active FPS cap (or 120Hz) and 60Hz on 0..25ms scale.
    let max_ms = 25.0_f32;
    let y_of = |ms: f32| plot.y + plot.h - (ms.clamp(0.0, max_ms) / max_ms) * plot.h;
    let fps_cap = crate::rtx::config().fps_limit();
    let high_target_ms = if fps_cap >= 40 {
        1000.0 / fps_cap as f32
    } else {
        8.33_f32
    };

    for target_ms in [high_target_ms, 16.67_f32] {
        let gy = y_of(target_ms);
        fill_rect(
            pixmap,
            BoxRect::new(plot.x, gy, plot.w, 1.0),
            Color::from_rgba8(255, 255, 255, 20),
        );
    }

    if snap.count < 2 {
        return;
    }
    let n = snap.count.min(TELEMETRY_HISTORY);
    let step_x = plot.w / (TELEMETRY_HISTORY as f32 - 1.0);
    let start_x = plot.x + (TELEMETRY_HISTORY - n) as f32 * step_x;

    let mut line_pb = PathBuilder::new();
    let mut area_pb = PathBuilder::new();
    for (i, &sample_ms) in snap.samples_ms.iter().enumerate().take(n) {
        let px = start_x + i as f32 * step_x;
        let py = y_of(sample_ms);
        if i == 0 {
            line_pb.move_to(px, py);
            area_pb.move_to(px, plot.y + plot.h);
            area_pb.line_to(px, py);
        } else {
            line_pb.line_to(px, py);
            area_pb.line_to(px, py);
        }
    }
    area_pb.line_to(start_x + (n - 1) as f32 * step_x, plot.y + plot.h);
    area_pb.close();

    if let Some(area) = area_pb.finish()
        && let Some(shader) = LinearGradient::new(
            Point::from_xy(plot.x, plot.y),
            Point::from_xy(plot.x, plot.y + plot.h),
            vec![
                GradientStop::new(0.0, Color::from_rgba8(0, 229, 160, 82)),
                GradientStop::new(1.0, Color::from_rgba8(0, 180, 216, 8)),
            ],
            SpreadMode::Pad,
            Transform::identity(),
        )
    {
        let paint = Paint {
            shader,
            anti_alias: true,
            ..Paint::default()
        };
        pixmap.fill_path(
            &area,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }

    if let Some(line) = line_pb.finish() {
        let mut paint = Paint::default();
        paint.set_color(Color::from_rgba8(0, 238, 172, 240));
        paint.anti_alias = true;
        let stroke = Stroke {
            width: 1.8,
            ..Stroke::default()
        };
        pixmap.stroke_path(&line, &paint, &stroke, Transform::identity(), None);
    }
}

fn controller() -> &'static Mutex<OverlayController> {
    static CONTROLLER: OnceLock<Mutex<OverlayController>> = OnceLock::new();
    CONTROLLER.get_or_init(|| Mutex::new(OverlayController::new()))
}

fn on_overlay_event(event: OverlayEvent) -> bool {
    let consumed = controller()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .handle_event(event);
    if consumed {
        super::request_overlay_redraw();
    }
    consumed
}

pub(super) fn register_input_hook() {
    static REGISTERED: OnceLock<()> = OnceLock::new();
    REGISTERED.get_or_init(|| {
        // Ensure config is loaded and initial supersample scale pushed to AppKit.
        let _ = crate::rtx::config();
        appkit::rtx_bridge::register_overlay_handler(on_overlay_event);
    });
}

pub(super) fn is_visible_or_open() -> bool {
    OVERLAY_VISIBLE.load(Ordering::Acquire) || appkit::rtx_bridge::overlay_open()
}

pub(super) fn render_state(frame_h: u32, uploaded_revision: u64) -> OverlayRenderState {
    controller()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .tick_and_render(frame_h, uploaded_revision)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_layout_hit_tests_and_renders_nonempty_pixmap() {
        let mut ctrl = OverlayController::new();
        assert!(!ctrl.open);
        ctrl.open = true;
        ctrl.anim_progress = 1.0;

        let state = ctrl.tick_and_render(1200, 0);
        assert!(state.alpha > 0.99);
        let pixels = state.pixels.expect("initial overlay frame renders pixels");
        assert_eq!(pixels.len(), (PANEL_W * PANEL_H * 4) as usize);
        assert!(pixels.iter().any(|&b| b != 0));

        // Tab 0 (Scale & Presets): render scale slider + preset buttons hit cleanly.
        let l = layout();
        let origin = ctrl.panel_origin(1200);
        let sx = origin.0 + l.scale_slider.x + l.scale_slider.w * 0.5;
        let sy = origin.1 + l.scale_slider.y + l.scale_slider.h * 0.5;
        assert!(matches!(
            hit_test(OverlayTab::ScalePresets, sx - origin.0, sy - origin.1),
            Some(HoverTarget::Slider(DragTarget::RenderScale))
        ));
        let px = origin.0 + l.presets[4].x + l.presets[4].w * 0.5;
        let py = origin.1 + l.presets[4].y + l.presets[4].h * 0.5;
        assert_eq!(
            hit_test(OverlayTab::ScalePresets, px - origin.0, py - origin.1),
            Some(HoverTarget::Preset(4))
        );
        // Tab 1 (3D & Color): GTAO and Vibrance sliders hit cleanly.
        ctrl.tab = OverlayTab::SceneColor;
        ctrl.dirty = true;
        let state1 = ctrl.tick_and_render(1200, state.revision);
        assert!(state1.pixels.is_some());
        let gx = origin.0 + l.gtao_intensity_slider.x + l.gtao_intensity_slider.w * 0.5;
        let gy = origin.1 + l.gtao_intensity_slider.y + l.gtao_intensity_slider.h * 0.5;
        assert!(matches!(
            hit_test(OverlayTab::SceneColor, gx - origin.0, gy - origin.1),
            Some(HoverTarget::Slider(DragTarget::GtaoIntensity))
        ));
        let vx = origin.0 + l.vibrance_slider.x + l.vibrance_slider.w * 0.5;
        let vy = origin.1 + l.vibrance_slider.y + l.vibrance_slider.h * 0.5;
        assert!(matches!(
            hit_test(OverlayTab::SceneColor, vx - origin.0, vy - origin.1),
            Some(HoverTarget::Slider(DragTarget::Vibrance))
        ));
        // Tab 2 (Textures & Sync): LOD / AF / Sync controls hit cleanly.
        ctrl.tab = OverlayTab::TexturesSync;
        ctrl.dirty = true;
        let state2 = ctrl.tick_and_render(1200, state1.revision);
        assert!(state2.pixels.is_some());
        let lx = origin.0 + l.lod_slider.x + l.lod_slider.w * 0.5;
        let ly = origin.1 + l.lod_slider.y + l.lod_slider.h * 0.5;
        assert!(matches!(
            hit_test(OverlayTab::TexturesSync, lx - origin.0, ly - origin.1),
            Some(HoverTarget::Slider(DragTarget::LodBias))
        ));
        assert!(ctrl.handle_event(OverlayEvent::Close));
        assert!(!ctrl.open);
    }
}
