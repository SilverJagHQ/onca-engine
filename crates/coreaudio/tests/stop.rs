//! Stopping and disposing an output unit while SDL is inside its callback.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use coreaudio::property::AudioUnitSetProperty;
use coreaudio::{
    AudioComponentFindNext, AudioComponentInstanceDispose, AudioComponentInstanceNew,
    AudioOutputUnitStart, AudioOutputUnitStop, AudioUnitInitialize, AudioUnitUninitialize,
    ComponentDescription,
};

const SUCCESS: i32 = 0;
/// `kAudioUnitProperty_SetRenderCallback`, on `kAudioUnitScope_Input`.
const SET_RENDER_CALLBACK: u32 = 23;
const INPUT_SCOPE: u32 = 1;

/// How long a test may take before it counts as deadlocked.
const LIMIT: Duration = Duration::from_secs(20);
/// Several periods of SDL's silent device.
const PERIODS: Duration = Duration::from_millis(200);

/// `AURenderCallback`, with the structures this file never reads left opaque.
type Render =
    unsafe extern "C" fn(*mut c_void, *mut u32, *const c_void, u32, u32, *mut c_void) -> i32;

/// Run `body` in a process of its own on SDL's silent device, failing rather
/// than hanging when it deadlocks.
fn on_silent_device(body: fn()) {
    if !sdl3::isolated::run_here_with_env(&[("SDL_AUDIO_DRIVER", "dummy")]) {
        return;
    }
    let (done, finished) = channel();
    let worker = std::thread::spawn(move || {
        body();
        let _ = done.send(());
    });
    if finished.recv_timeout(LIMIT) == Err(RecvTimeoutError::Timeout) {
        panic!("deadlocked");
    }
    worker.join().expect("the test's body");
}

fn wait_until(ready: impl Fn() -> bool) {
    while !ready() {
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// An initialized output unit whose callback is handed the unit itself.
fn output_unit(render: Render) -> *mut c_void {
    let description = ComponentDescription {
        kind: u32::from_be_bytes(*b"auou"),
        subtype: u32::from_be_bytes(*b"def "),
        manufacturer: u32::from_be_bytes(*b"appl"),
        ..ComponentDescription::default()
    };
    let mut unit = std::ptr::null_mut();
    // SAFETY: live structures of the sizes declared, and a callback with
    // `AURenderCallback`'s prototype.
    unsafe {
        let component = AudioComponentFindNext(std::ptr::null_mut(), &description);
        assert_eq!(AudioComponentInstanceNew(component, &mut unit), SUCCESS);
        let callback = [render as *mut c_void, unit];
        assert_eq!(
            AudioUnitSetProperty(
                unit,
                SET_RENDER_CALLBACK,
                INPUT_SCOPE,
                0,
                callback.as_ptr().cast(),
                size_of_val(&callback) as u32,
            ),
            SUCCESS
        );
        assert_eq!(AudioUnitInitialize(unit), SUCCESS);
    }
    unit
}

static CALLS: AtomicUsize = AtomicUsize::new(0);
static INSIDE: AtomicBool = AtomicBool::new(false);
static STOPPING: AtomicBool = AtomicBool::new(false);
static RETURNED: AtomicBool = AtomicBool::new(false);

fn calls() -> usize {
    CALLS.load(Ordering::SeqCst)
}

unsafe extern "C" fn silence(
    _unit: *mut c_void,
    _flags: *mut u32,
    _time: *const c_void,
    _bus: u32,
    _frames: u32,
    _list: *mut c_void,
) -> i32 {
    CALLS.fetch_add(1, Ordering::SeqCst);
    SUCCESS
}

/// Holds SDL's device, once, until another thread has had time to be waiting
/// for it inside a stop.
unsafe extern "C" fn hold_the_device(
    _unit: *mut c_void,
    _flags: *mut u32,
    _time: *const c_void,
    _bus: u32,
    _frames: u32,
    _list: *mut c_void,
) -> i32 {
    wait_for_stop();
    SUCCESS
}

fn wait_for_stop() {
    if !INSIDE.swap(true, Ordering::SeqCst) {
        wait_until(|| STOPPING.load(Ordering::SeqCst));
        std::thread::sleep(PERIODS);
        RETURNED.store(true, Ordering::SeqCst);
    }
}

/// SDL reaches a unit's callback with the device locked while another thread is
/// stopping that unit.
///
/// Units share SDL's device, which runs the last one opened first, so holding
/// that one's callback puts the stop of the other in the way of its own.
#[test]
fn stopping_a_unit_sdl_is_about_to_call_does_not_deadlock() {
    on_silent_device(|| {
        let stopped = output_unit(silence);
        let holder = output_unit(hold_the_device);
        // SAFETY: two live units.
        unsafe {
            assert_eq!(AudioOutputUnitStart(stopped), SUCCESS);
            assert_eq!(AudioOutputUnitStart(holder), SUCCESS);
            wait_until(|| INSIDE.load(Ordering::SeqCst));
            STOPPING.store(true, Ordering::SeqCst);
            assert_eq!(AudioOutputUnitStop(stopped), SUCCESS);
            let before = calls();
            std::thread::sleep(PERIODS);
            assert_eq!(calls(), before, "called after it was stopped");
            assert_eq!(AudioComponentInstanceDispose(holder), SUCCESS);
            assert_eq!(AudioComponentInstanceDispose(stopped), SUCCESS);
        }
    });
}

unsafe extern "C" fn slow(
    _unit: *mut c_void,
    _flags: *mut u32,
    _time: *const c_void,
    _bus: u32,
    _frames: u32,
    _list: *mut c_void,
) -> i32 {
    CALLS.fetch_add(1, Ordering::SeqCst);
    INSIDE.store(true, Ordering::SeqCst);
    std::thread::sleep(PERIODS);
    INSIDE.store(false, Ordering::SeqCst);
    SUCCESS
}

/// A guest frees what its callback reads as soon as either call returns.
#[test]
fn stopping_and_disposing_wait_for_a_callback_in_flight() {
    on_silent_device(|| {
        for end in [AudioOutputUnitStop, AudioComponentInstanceDispose] {
            let unit = output_unit(slow);
            // SAFETY: a live unit.
            unsafe {
                assert_eq!(AudioOutputUnitStart(unit), SUCCESS);
                wait_until(|| INSIDE.load(Ordering::SeqCst));
                assert_eq!(end(unit), SUCCESS);
            }
            assert!(!INSIDE.load(Ordering::SeqCst), "still in the callback");
            let before = calls();
            std::thread::sleep(2 * PERIODS);
            assert_eq!(calls(), before, "called after it was ended");
        }
    });
}

#[test]
fn dispose_waits_for_a_callback_during_uninitialize() {
    on_silent_device(|| {
        const ENABLE_IO: u32 = 2003;
        const OUTPUT_SCOPE: u32 = 2;
        let unit = output_unit(hold_the_device);
        // SAFETY: the unit stays live until both threads have entered teardown.
        unsafe {
            assert_eq!(AudioOutputUnitStart(unit), SUCCESS);
            wait_until(|| INSIDE.load(Ordering::SeqCst));
            let raw = unit as usize;
            let closing = std::thread::spawn(move || AudioUnitUninitialize(raw as *mut c_void));
            // EnableIO becomes writable once uninitialize detaches the stream.
            let enabled = 1u32;
            wait_until(|| {
                AudioUnitSetProperty(
                    unit,
                    ENABLE_IO,
                    OUTPUT_SCOPE,
                    0,
                    (&raw const enabled).cast(),
                    size_of_val(&enabled) as u32,
                ) == SUCCESS
            });
            STOPPING.store(true, Ordering::SeqCst);
            assert_eq!(AudioComponentInstanceDispose(unit), SUCCESS);
            let finished = RETURNED.load(Ordering::SeqCst);
            assert_eq!(closing.join().unwrap(), SUCCESS);
            assert!(finished, "dispose returned during the callback");
        }
    });
}

unsafe extern "C" fn uninitialize_itself(
    unit: *mut c_void,
    _flags: *mut u32,
    _time: *const c_void,
    _bus: u32,
    _frames: u32,
    _list: *mut c_void,
) -> i32 {
    // SAFETY: the unit the callback was installed on.
    let status = unsafe { AudioUnitUninitialize(unit) };
    wait_for_stop();
    status
}

#[test]
fn stop_waits_for_a_callback_that_uninitialized_itself() {
    on_silent_device(|| {
        let unit = output_unit(uninitialize_itself);
        // SAFETY: a live unit, disposed after the callback returns.
        unsafe {
            assert_eq!(AudioOutputUnitStart(unit), SUCCESS);
            wait_until(|| INSIDE.load(Ordering::SeqCst));
            STOPPING.store(true, Ordering::SeqCst);
            assert_eq!(AudioOutputUnitStop(unit), SUCCESS);
            assert!(RETURNED.load(Ordering::SeqCst), "still in the callback");
            assert_eq!(AudioComponentInstanceDispose(unit), SUCCESS);
        }
    });
}

unsafe extern "C" fn stop_itself(
    unit: *mut c_void,
    _flags: *mut u32,
    _time: *const c_void,
    _bus: u32,
    _frames: u32,
    _list: *mut c_void,
) -> i32 {
    CALLS.fetch_add(1, Ordering::SeqCst);
    // SAFETY: the unit this callback was installed on.
    let status = unsafe { AudioOutputUnitStop(unit) };
    RETURNED.store(true, Ordering::SeqCst);
    status
}

#[test]
fn a_callback_can_stop_its_own_unit() {
    on_silent_device(|| {
        let unit = output_unit(stop_itself);
        for played in 1..=2 {
            RETURNED.store(false, Ordering::SeqCst);
            // SAFETY: a live unit.
            assert_eq!(unsafe { AudioOutputUnitStart(unit) }, SUCCESS);
            wait_until(|| RETURNED.load(Ordering::SeqCst));
            std::thread::sleep(PERIODS);
            assert_eq!(calls(), played, "called after it stopped itself");
        }
        // SAFETY: as above.
        assert_eq!(unsafe { AudioComponentInstanceDispose(unit) }, SUCCESS);
    });
}

unsafe extern "C" fn dispose_itself(
    unit: *mut c_void,
    _flags: *mut u32,
    _time: *const c_void,
    _bus: u32,
    _frames: u32,
    _list: *mut c_void,
) -> i32 {
    CALLS.fetch_add(1, Ordering::SeqCst);
    // SAFETY: the unit this callback was installed on.
    let status = unsafe { AudioComponentInstanceDispose(unit) };
    RETURNED.store(true, Ordering::SeqCst);
    status
}

#[test]
fn a_callback_can_dispose_its_own_unit() {
    on_silent_device(|| {
        let unit = output_unit(dispose_itself);
        // SAFETY: a live unit.
        assert_eq!(unsafe { AudioOutputUnitStart(unit) }, SUCCESS);
        wait_until(|| RETURNED.load(Ordering::SeqCst));
        std::thread::sleep(PERIODS);
        assert_eq!(calls(), 1, "called after it disposed itself");

        // The device is closed behind the callback's back, and opens again.
        let next = output_unit(silence);
        // SAFETY: a live unit.
        unsafe {
            assert_eq!(AudioOutputUnitStart(next), SUCCESS);
            wait_until(|| calls() > 1);
            assert_eq!(AudioComponentInstanceDispose(next), SUCCESS);
        }
    });
}

/// Simulates leaving voice chat while the guest audio callback contends on a
/// lock held by the stopping thread, followed immediately by Settings audio
/// device property queries.
#[test]
fn vc_teardown_and_concurrent_settings_queries_do_not_deadlock() {
    use coreaudio::hal::{
        Address, AudioDeviceCreateIOProcID, AudioDeviceDestroyIOProcID, AudioDeviceStart,
        AudioDeviceStop, AudioObjectGetPropertyData,
    };
    use std::sync::Mutex;

    static GUEST_VC_LOCK: Mutex<()> = Mutex::new(());
    static CALLBACK_ENTERED: AtomicBool = AtomicBool::new(false);

    unsafe extern "C" fn vc_io_proc(
        device: u32,
        _: *const c_void,
        _: *const c_void,
        _: *const c_void,
        _: *mut c_void,
        _: *const c_void,
        _: *mut c_void,
    ) -> i32 {
        // Querying HAL properties from inside the IOProc must never invert
        // locks with concurrent Settings queries or teardown.
        let addr = Address {
            selector: u32::from_be_bytes(*b"goin"),
            scope: u32::from_be_bytes(*b"glob"),
            element: 0,
        };
        let mut running = 0u32;
        let mut size = size_of::<u32>() as u32;
        let _ = unsafe {
            AudioObjectGetPropertyData(
                device,
                &addr,
                0,
                std::ptr::null(),
                &mut size,
                (&raw mut running).cast(),
            )
        };
        CALLBACK_ENTERED.store(true, Ordering::SeqCst);
        // Contend on the guest's VC mutex, simulating a callback waiting on
        // the same guest lock the main thread holds during VC disconnect.
        let _guard = GUEST_VC_LOCK.lock().unwrap();
        SUCCESS
    }

    on_silent_device(|| {
        const OUTPUT_DEVICE: u32 = 2;
        const SYSTEM_OBJECT: u32 = 1;
        let mut id = std::ptr::null_mut();
        // SAFETY: live out-parameter and host-callable IOProc.
        unsafe {
            assert_eq!(
                AudioDeviceCreateIOProcID(
                    OUTPUT_DEVICE,
                    Some(std::mem::transmute::<*const (), _>(vc_io_proc as *const ())),
                    std::ptr::null_mut(),
                    &mut id,
                ),
                SUCCESS
            );
            assert_eq!(AudioDeviceStart(OUTPUT_DEVICE, id), SUCCESS);
        }
        wait_until(|| CALLBACK_ENTERED.load(Ordering::SeqCst));

        // Hold the guest VC mutex across AudioDeviceStop (classic AB-BA
        // deadlock if teardown waits indefinitely for SDL's device mutex).
        let guest_guard = GUEST_VC_LOCK.lock().unwrap();

        // Concurrently hammer Settings property queries while tearing down.
        let settings = std::thread::spawn(|| {
            let selectors = [
                (SYSTEM_OBJECT, *b"dev#"),
                (SYSTEM_OBJECT, *b"dOut"),
                (OUTPUT_DEVICE, *b"goin"),
                (OUTPUT_DEVICE, *b"nsrt"),
                (OUTPUT_DEVICE, *b"fsiz"),
            ];
            for _ in 0..50 {
                for (object, fourcc) in selectors {
                    let addr = Address {
                        selector: u32::from_be_bytes(fourcc),
                        scope: u32::from_be_bytes(*b"glob"),
                        element: 0,
                    };
                    let mut buf = [0u8; 32];
                    let mut size = buf.len() as u32;
                    let status = unsafe {
                        AudioObjectGetPropertyData(
                            object,
                            &addr,
                            0,
                            std::ptr::null(),
                            &mut size,
                            buf.as_mut_ptr().cast(),
                        )
                    };
                    assert_eq!(status, SUCCESS);
                }
            }
        });

        // SAFETY: live registered IOProc on OUTPUT_DEVICE.
        assert_eq!(unsafe { AudioDeviceStop(OUTPUT_DEVICE, id) }, SUCCESS);
        drop(guest_guard);
        settings.join().expect("Settings queries completed");
        assert_eq!(
            unsafe { AudioDeviceDestroyIOProcID(OUTPUT_DEVICE, id) },
            SUCCESS
        );
    });
}
