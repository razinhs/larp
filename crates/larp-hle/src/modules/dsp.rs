//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun.
//!
//! Mono 1024-sample convolution streams are computed asynchronously on a small
//! DSP worker pool using partitioned frequency-domain convolution
//! ([`convolution`]) with a 1024-point real-to-complex and complex-to-real FFT
//! ([`fft`]), so the title's audio mixer thread is not blocked on FFT
//! convolution. Unsupported stream kinds, channel counts, or block sizes
//! output silence.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering, fence};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

mod convolution;
mod fft;

use convolution::ConvolutionState;

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

const BLOCK_SIZE: usize = 1024;

/// Whether the CPU convolution reverb is enabled. Read once so the audio
/// command path does not query the process environment for every block.
fn reverb_enabled_value(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

fn reverb_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = reverb_enabled_value(std::env::var("LARP_DSP_REVERB").ok().as_deref());
        if !enabled {
            tracing::info!("audio DSP: CPU convolution reverb disabled; passing dry input through");
        }
        enabled
    })
}

/// Dry bypass for a convolution stream, preserving the DSP command's gain ramp.
fn dry_passthrough(input: &[f32], output: &mut [f32], gains: [f32; 2]) {
    let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);
    for i in 0..BLOCK_SIZE {
        output[i] = input[i] * (gains[0] + gain_step * i as f32);
    }
}

/// Maximum time `XDspDeactivate` waits for an in-flight DSP job before
/// abandoning a wedged worker so teardown never hangs the title's audio thread.
const DEACTIVATE_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

struct DspPool {
    sched: Mutex<DspSched>,
    cv: Condvar,
    /// Number of live DSP worker threads currently running in this pool.
    live_workers: AtomicUsize,
}

struct DspSched {
    ready: VecDeque<Arc<StreamInner>>,
    idle_workers: usize,
    shutdown: bool,
}

fn dsp_worker_count_for(cpus: usize, max_streams: usize, async_enabled: bool) -> usize {
    if !async_enabled || max_streams == 0 {
        return 0;
    }
    let cap = if cpus <= 8 { 1 } else { 2 };
    max_streams.clamp(1, cap)
}

fn dsp_worker_count(max_streams: usize) -> usize {
    let cpus = std::thread::available_parallelism().map_or(2, |n| n.get());
    dsp_worker_count_for(cpus, max_streams, super::apu::async_audio_enabled())
}

impl DspPool {
    fn new(worker_count: usize) -> (Arc<Self>, Vec<JoinHandle<()>>) {
        let pool = Arc::new(Self {
            sched: Mutex::new(DspSched {
                ready: VecDeque::new(),
                idle_workers: 0,
                shutdown: false,
            }),
            cv: Condvar::new(),
            live_workers: AtomicUsize::new(0),
        });
        let mut workers = Vec::with_capacity(worker_count);
        for i in 0..worker_count {
            let p = Arc::clone(&pool);
            pool.live_workers.fetch_add(1, Ordering::Release);
            match std::thread::Builder::new()
                .name(format!("larp DSP {i}"))
                .spawn(move || dsp_worker(p))
            {
                Ok(h) => workers.push(h),
                Err(e) => {
                    pool.live_workers.fetch_sub(1, Ordering::AcqRel);
                    tracing::warn!(%e, worker = i, "failed to spawn DSP worker thread");
                }
            }
        }
        (pool, workers)
    }

    fn enqueue(&self, stream: Arc<StreamInner>) {
        let mut sched = self.sched.lock().unwrap_or_else(|e| e.into_inner());
        sched.ready.push_back(stream);
        if sched.idle_workers > 0 {
            self.cv.notify_one();
        }
    }
}

struct WorkerExitGuard(Arc<DspPool>);

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        self.0.live_workers.fetch_sub(1, Ordering::AcqRel);
    }
}

fn dsp_worker(pool: Arc<DspPool>) {
    let _exit_guard = WorkerExitGuard(Arc::clone(&pool));
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        // SAFETY: raising this worker's own priority above normal (below the
        // title's time-critical mixer) so reverb blocks complete well within
        // the 21.3 ms 1-block pipeline budget.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    }
    // Worker-owned convolution output buffer: Phase 1 computes exclusively into
    // `out_scratch` without touching caller memory, and Phase 2 copies into
    // `job.output` and publishes `stream.status` only while holding `stream.state`
    // and confirming `!st.deactivated`.
    let mut out_scratch = [0.0f32; BLOCK_SIZE];
    loop {
        let stream = {
            let mut sched = pool.sched.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(s) = sched.ready.pop_front() {
                    break s;
                }
                if sched.shutdown {
                    return;
                }
                sched.idle_workers += 1;
                sched = pool.cv.wait(sched).unwrap_or_else(|e| e.into_inner());
                sched.idle_workers -= 1;
            }
        };

        let job = {
            let mut st = stream.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.deactivated {
                st.pending.clear();
                st.running = false;
                stream.idle_cv.notify_all();
                continue;
            }
            match st.pending.pop_front() {
                Some(job) => job,
                None => {
                    st.running = false;
                    stream.idle_cv.notify_all();
                    continue;
                }
            }
        };

        let mut has_conv_output = false;
        let hr = match catch_unwind(AssertUnwindSafe(|| {
            #[cfg(test)]
            {
                let hook = stream.before_job_hook.lock().unwrap_or_else(|e| e.into_inner()).clone();
                if let Some(hook) = hook {
                    hook(job.ticket);
                }
            }
            if job.output != 0
                && let Some(input) = job.input.as_deref()
            {
                let mut conv_guard = stream.convolution.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(conv) = conv_guard.as_mut() {
                    if reverb_enabled() {
                        conv.process(input, &mut out_scratch, job.gains);
                    } else {
                        dry_passthrough(input, &mut out_scratch, job.gains);
                    }
                    has_conv_output = true;
                }
            }
        })) {
            Ok(()) => S_OK,
            Err(_) => {
                tracing::error!(
                    ticket = job.ticket,
                    "audio DSP worker panicked; zeroing output and publishing E_FAIL"
                );
                if job.output != 0 && job.input.is_some() {
                    out_scratch.fill(0.0);
                    has_conv_output = true;
                }
                E_FAIL
            }
        };

        // Synchronize the final write to caller-owned `job.output` and `stream.status`
        // with `XDspDeactivate` under `stream.state`: if deactivation cancelled/timed
        // out the stream while we were computing, skip all writes to caller memory.
        let requeue = {
            let mut st = stream.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.deactivated {
                st.pending.clear();
                st.running = false;
                stream.idle_cv.notify_all();
                false
            } else {
                if job.output != 0 {
                    if has_conv_output {
                        // SAFETY: `!st.deactivated` is held under `stream.state`, so
                        // `XDspDeactivate` cannot return until this copy finishes and
                        // caller-owned `job.output` (`BLOCK_SIZE` f32s) remains valid.
                        let output = unsafe {
                            std::slice::from_raw_parts_mut(job.output as *mut f32, BLOCK_SIZE)
                        };
                        output.copy_from_slice(&out_scratch);
                    } else if job.silence_samples > 0 {
                        // SAFETY: `!st.deactivated` is held under `stream.state`, so
                        // caller-owned `job.output` (`silence_samples` f32s) remains valid.
                        unsafe {
                            std::ptr::write_bytes(job.output as *mut f32, 0, job.silence_samples);
                        }
                    }
                }
                // SAFETY: `!st.deactivated` is held under `stream.state` and `StreamInner`
                // owns `status` until `Drop`. Release fence orders output before `completed`.
                unsafe {
                    std::ptr::write_volatile(&mut (*stream.status).result, hr);
                    fence(Ordering::Release);
                    std::ptr::write_volatile(&mut (*stream.status).completed, job.ticket);
                }
                if st.pending.is_empty() {
                    st.running = false;
                    stream.idle_cv.notify_all();
                    false
                } else {
                    true
                }
            }
        };
        if requeue {
            pool.enqueue(stream);
        }
    }
}

pub struct Dsp {
    max_streams: u32,
    pool: Arc<DspPool>,
    workers: Vec<JoinHandle<()>>,
}

/// One registered stream: the connection that owns it, whether it is still live,
/// and the allocation kept so its address can never be reused (#3123).
struct Slot {
    owner: usize,
    live: bool,
    /// The allocation is kept rather than freed so the allocator can never hand
    /// this address to a later stream. The heavy contents (`StreamInner`,
    /// convolution IR/FFT state, `Status`, and `DspPool` ref) are dropped on
    /// deactivation, so what is retained is the fixed-size shell only.
    ///
    /// A raw pointer, not a `Box`: the registry only ever holds the address, and
    /// the connection releases these on disconnect after joining all workers.
    retained: *mut Stream,
}

// SAFETY: the registry never dereferences these except when retiring or
// disconnecting under `LIVE`; they are addresses held so the allocator cannot
// recycle them while the connection lives.
unsafe impl Send for Slot {}
unsafe impl Sync for Slot {}

/// Live and retired streams by pointer, mapped to their owning connection (#3123).
/// This is the ownership record: `XDspDeactivate` receives only the stream
/// pointer, which an earlier call may already have retired, so it cannot be
/// dereferenced to find the connection or to tell whether the stream is live.
///
/// An address is not an identity on its own: freeing a deactivated stream lets
/// the allocator hand the same address to a later stream, so a replayed pointer
/// would otherwise match that new stream and deactivate it (ABA). Retiring a
/// stream keeps its shell address pinned out of circulation for the lifetime of
/// the connection, so a replayed pointer always lands on the dead tombstone and
/// is rejected with `E_INVALIDARG`.
static LIVE: LazyLock<Mutex<HashMap<usize, Slot>>> = LazyLock::new(Default::default);

/// Registers the stream at `raw` on `dsp`. Takes ownership of the allocation and
/// keeps it, so the address stays reserved. Returns `false`, having freed the
/// stream, when the connection has no free slot.
fn register(dsp: &Dsp, raw: *mut Stream) -> bool {
    let (address, dsp_key) = (raw as usize, dsp as *const Dsp as usize);
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let used = live
        .values()
        .filter(|slot| slot.owner == dsp_key && slot.live)
        .count() as u32;
    if used >= dsp.max_streams {
        drop(live);
        // SAFETY: the stream was just made and is registered nowhere.
        drop(unsafe { Box::from_raw(raw) });
        return false;
    }
    live.insert(
        address,
        Slot {
            owner: dsp_key,
            live: true,
            retained: raw,
        },
    );
    true
}

/// Atomically marks the stream at `raw` dead in `LIVE` and extracts its heavy
/// worker/convolution/status state (`DspPool` + `StreamInner`), leaving only the
/// fixed-size `Stream` shell pinned at `raw` until `XDspDisconnect` so the
/// allocator can never recycle `raw`'s address while the connection is open.
/// Returns `None` without dereferencing `raw` if `raw` is unknown or already dead.
fn retire(raw: *mut Stream) -> Option<(Option<Arc<DspPool>>, Option<Arc<StreamInner>>)> {
    let address = raw as usize;
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let slot = live.get_mut(&address)?;
    if !slot.live {
        return None;
    }
    slot.live = false;
    // SAFETY: `slot.live` was true, so `slot.retained` was created by
    // `XDspActivate`, has not been retired before, and is exclusively owned here.
    let stream = unsafe { &mut *slot.retained };
    Some((stream.pool.take(), stream.inner.take()))
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

struct DspJob {
    ticket: u32,
    gains: [f32; 2],
    /// Defensively copied input block for mono 1024-sample convolution.
    input: Option<Box<[f32; BLOCK_SIZE]>>,
    /// Title output pointer stored as `usize` so `DspJob` is `Send`.
    output: usize,
    silence_samples: usize,
}

struct StreamQueueState {
    pending: VecDeque<DspJob>,
    running: bool,
    /// Set by `XDspDeactivate` under this mutex before returning so any
    /// still-in-flight worker skips writing caller-owned `job.output` and
    /// `stream.status`.
    deactivated: bool,
}

struct StreamInner {
    /// Heap-allocated `Status` block owned by `StreamInner`; raw pointer avoids
    /// `&mut` aliasing while the title polls `completed` concurrently.
    status: *mut Status,
    /// Dedicated convolution state; only touched by the single worker that owns
    /// `state.running == true` (never contended with `XDspSubmitCommand`).
    convolution: Mutex<Option<ConvolutionState>>,
    state: Mutex<StreamQueueState>,
    idle_cv: Condvar,
    /// Test-only hook invoked inside the DSP worker's `catch_unwind` boundary
    /// right before executing a job, to test panic recovery and FIFO ordering.
    #[cfg(test)]
    before_job_hook: Mutex<Option<Arc<dyn Fn(u32) + Send + Sync>>>,
}

// SAFETY: `status` is heap-allocated and accessed via volatile operations with
// a release fence before `completed` and freed only after workers drain.
unsafe impl Send for StreamInner {}
unsafe impl Sync for StreamInner {}

impl Drop for StreamInner {
    fn drop(&mut self) {
        // SAFETY: allocated with `Box::into_raw` in `XDspActivate`; all workers
        // and the title have finished with `status` by the time `StreamInner` drops.
        unsafe { drop(Box::from_raw(self.status)) };
    }
}

pub struct Stream {
    #[allow(dead_code)] // kept for the allocation's shape; ownership is the registry's
    dsp: *mut Dsp,
    pool: Option<Arc<DspPool>>,
    frames: u32,
    channels: u32,
    has_convolution: bool,
    has_workers: bool,
    next_ticket: u32,
    inner: Option<Arc<StreamInner>>,
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    let worker_count = dsp_worker_count(max_streams as usize);
    let (pool, workers) = DspPool::new(worker_count);
    tracing::debug!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        workers = workers.len(),
        "audio DSP: connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        pool,
        workers,
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    let dsp_key = dsp as usize;
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    let dsp = unsafe { Box::from_raw(dsp) };
    // Shut down and join all worker threads first so no worker can access any
    // stream state when we release retained stream shells below.
    {
        let mut sched = dsp.pool.sched.lock().unwrap_or_else(|e| e.into_inner());
        sched.shutdown = true;
    }
    dsp.pool.cv.notify_all();
    for worker in dsp.workers {
        let _ = worker.join();
    }
    // Release every address this connection reserved, live or retired (#3123),
    // so the registry does not outlive the connection and retained shells are
    // finally returned to the allocator.
    let owned: Vec<*mut Stream> = {
        let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        let owned = live
            .iter()
            .filter(|(_, slot)| slot.owner == dsp_key)
            .map(|(_, slot)| slot.retained)
            .collect();
        live.retain(|_, slot| slot.owner != dsp_key);
        owned
    };
    for stream in owned {
        // SAFETY: each allocation was made by `XDspActivate` on this connection,
        // all workers have joined, and the registry just released ownership.
        drop(unsafe { Box::from_raw(stream) });
    }
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::trace!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream: activated"
    );
    // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
    let (pool, has_workers) = {
        let dsp_ref = unsafe { &*dsp };
        (Arc::clone(&dsp_ref.pool), !dsp_ref.workers.is_empty())
    };
    let convolution = ConvolutionState::from_desc(desc);
    let has_convolution = convolution.is_some();
    let status_ptr = Box::into_raw(Box::new(Status {
        submitted: 0,
        completed: 0,
        reserved: 0,
        result: S_OK,
    }));
    let inner = Arc::new(StreamInner {
        status: status_ptr,
        convolution: Mutex::new(convolution),
        state: Mutex::new(StreamQueueState {
            pending: VecDeque::new(),
            running: false,
            deactivated: false,
        }),
        idle_cv: Condvar::new(),
        #[cfg(test)]
        before_job_hook: Mutex::new(None),
    });
    let new = Box::new(Stream {
        dsp,
        pool: Some(pool),
        frames: desc.frames,
        channels: desc.channels,
        has_convolution,
        has_workers,
        next_ticket: 0,
        inner: Some(inner),
    });
    let raw = Box::into_raw(new);
    // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
    if !register(unsafe { &*dsp }, raw) {
        return E_OUTOFMEMORY;
    }
    // SAFETY: checked non-null; the stream is live and registered above, and the
    // registry holds the allocation.
    unsafe {
        status.write(status_ptr.cast_const());
        stream.write(raw);
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    deactivate_stream_with_timeout(stream, DEACTIVATE_DRAIN_TIMEOUT)
}

fn deactivate_stream_with_timeout(stream: *mut Stream, timeout: Duration) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // Atomically validate ownership and retire the stream before any dereference:
    // a replayed pointer lands on the dead tombstone and is rejected (#3123),
    // while `retire` leaves the fixed-size shell pinned until `XDspDisconnect`
    // and hands us the heavy worker/convolution/status state to drain and drop.
    let Some((pool, inner)) = retire(stream) else {
        return E_INVALIDARG;
    };
    let (Some(pool), Some(inner)) = (pool, inner) else {
        return S_OK;
    };
    // Drain any in-flight DSP worker jobs before returning, bounded by worker
    // liveness and `timeout`. Before releasing `stream.state`, mark
    // `st.deactivated = true` so any still-running worker that finishes after
    // cancellation/timeout observes `deactivated` under this mutex and performs
    // zero writes to caller-owned `job.output` or `stream.status`.
    {
        let deadline = Instant::now() + timeout;
        let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
        while !st.pending.is_empty() || st.running {
            if pool.live_workers.load(Ordering::Acquire) == 0 {
                tracing::warn!(
                    pending = st.pending.len(),
                    running = st.running,
                    "audio DSP deactivate: no live DSP workers remaining; cancelling queued work"
                );
                break;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                tracing::warn!(
                    pending = st.pending.len(),
                    running = st.running,
                    "audio DSP deactivate: timed out waiting for DSP worker drain; cancelling in-flight work"
                );
                break;
            }
            let wait = remaining.min(Duration::from_millis(50));
            let (guard, _) = inner
                .idle_cv
                .wait_timeout(st, wait)
                .unwrap_or_else(|e| e.into_inner());
            st = guard;
        }
        st.deactivated = true;
        st.pending.clear();
        st.running = false;
    }
    // Eagerly release the impulse response and FFT working set if no timed-out
    // worker is still inside `conv.process`; otherwise the worker drops it with
    // the last `Arc<StreamInner>` when it finishes Phase 1.
    if let Ok(mut conv_guard) = inner.convolution.try_lock() {
        *conv_guard = None;
    }
    S_OK
}

/// Processes one block and publishes completion: mono 1024-sample convolution
/// runs asynchronously on the DSP worker pool; unsupported modes write silence.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&mut *stream, &*command) };
    let (Some(pool), Some(inner)) = (stream.pool.as_ref(), stream.inner.as_ref()) else {
        return E_INVALIDARG;
    };

    let next = stream.next_ticket.wrapping_add(1);
    stream.next_ticket = next;
    // SAFETY: `status` stays allocated until `XDspDeactivate` finishes.
    unsafe {
        std::ptr::write_volatile(&mut (*inner.status).submitted, next);
    }

    let use_async_conv = stream.has_convolution
        && stream.has_workers
        && !command.output.is_null()
        && !command.input.is_null();

    if use_async_conv {
        let mut input_copy = Box::new([0.0f32; BLOCK_SIZE]);
        // SAFETY: mono 1024-sample convolution stream; title provides one `BLOCK_SIZE` block.
        let src = unsafe { std::slice::from_raw_parts(command.input, BLOCK_SIZE) };
        input_copy.copy_from_slice(src);
        let job = DspJob {
            ticket: next,
            gains: command.gains,
            input: Some(input_copy),
            output: command.output as usize,
            silence_samples: 0,
        };
        let need_sched = {
            let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.pending.push_back(job);
            if !st.running {
                st.running = true;
                true
            } else {
                false
            }
        };
        if need_sched {
            pool.enqueue(Arc::clone(inner));
        }
    } else {
        // Check if this stream already has async work in flight; if so, queue
        // completion behind it so `status.completed` never overtakes an earlier ticket.
        let queued_behind = if stream.has_workers {
            let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.running || !st.pending.is_empty() {
                let silence_samples = if command.output.is_null() {
                    0
                } else {
                    (stream.frames * stream.channels) as usize
                };
                st.pending.push_back(DspJob {
                    ticket: next,
                    gains: command.gains,
                    input: None,
                    output: command.output as usize,
                    silence_samples,
                });
                true
            } else {
                false
            }
        } else {
            false
        };

        if !queued_behind {
            if !command.output.is_null() {
                if stream.has_convolution && !command.input.is_null() {
                    let mut conv_guard =
                        inner.convolution.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(conv) = conv_guard.as_mut() {
                        // SAFETY: mono 1024-sample convolution stream.
                        let (input, output) = unsafe {
                            (
                                std::slice::from_raw_parts(command.input, BLOCK_SIZE),
                                std::slice::from_raw_parts_mut(command.output, BLOCK_SIZE),
                            )
                        };
                        if reverb_enabled() {
                            conv.process(input, output, command.gains);
                        } else {
                            dry_passthrough(input, output, command.gains);
                        }
                    }
                } else {
                    let samples = (stream.frames * stream.channels) as usize;
                    // SAFETY: the title's output buffer holds one block of the stream.
                    unsafe { std::ptr::write_bytes(command.output, 0, samples) };
                }
            }
            // SAFETY: the status block is read by title code on other threads;
            // the release fence ensures output samples are visible before `completed`.
            unsafe {
                std::ptr::write_volatile(&mut (*inner.status).result, S_OK);
                fence(Ordering::Release);
                std::ptr::write_volatile(&mut (*inner.status).completed, next);
            }
        }
    }

    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
pub(super) fn test_desc(kind: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
    StreamDesc {
        kind,
        options: 0,
        frames,
        channels,
        ir_floats: ir.len() as u32,
        ir: if ir.is_empty() {
            std::ptr::null()
        } else {
            ir.as_ptr()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::fft::{FFT_SIZE, IFFT_SCALE};
    use super::*;

    fn wait_for_completion(status_ptr: *const Status, expected_ticket: u32) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            // SAFETY: `status_ptr` stays valid until `XDspDeactivate`.
            let completed = unsafe { std::ptr::read_volatile(&(*status_ptr).completed) };
            if completed >= expected_ticket {
                fence(Ordering::Acquire);
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for DSP ticket {expected_ticket}"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn reverb_switch_defaults_on_and_accepts_off_values() {
        assert!(reverb_enabled_value(None));
        assert!(reverb_enabled_value(Some("1")));
        assert!(reverb_enabled_value(Some("true")));
        assert!(!reverb_enabled_value(Some("0")));
        assert!(!reverb_enabled_value(Some("off")));
        assert!(!reverb_enabled_value(Some(" false ")));
    }

    #[test]
    fn dry_bypass_preserves_input_and_gain_ramp() {
        let input = vec![1.0f32; BLOCK_SIZE];
        let mut output = vec![0.0f32; BLOCK_SIZE];
        dry_passthrough(&input, &mut output, [0.25, 0.75]);
        assert!((output[0] - 0.25).abs() < 1e-6);
        assert!((output[BLOCK_SIZE - 1] - (0.25 + 0.5 * 1023.0 / 1024.0)).abs() < 1e-6);
    }

    #[test]
    fn unsupported_modes_output_silence_and_publish_completion() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        let hr = XDspConnectWithMaximumStreamLimit(
            dsp_mem.as_mut_ptr().cast(),
            dsp_mem.len() as u32,
            1,
            4,
            2,
            &mut dsp,
        );
        assert_eq!(hr, S_OK);
        assert!(!dsp.is_null());

        let dummy_ir = vec![1.0f32; FFT_SIZE];
        for (kind, frames, channels, ir) in [
            (CONVOLUTION, BLOCK_SIZE as u32, 2, &[][..]),
            (CONVOLUTION, 0x200, 1, dummy_ir.as_slice()),
            (2, BLOCK_SIZE as u32, 1, &[][..]),
        ] {
            let desc = test_desc(kind, frames, channels, ir);
            let mut status_ptr = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);
            assert!(!status_ptr.is_null());
            assert!(!stream.is_null());

            let samples = (frames * channels) as usize;
            let input = vec![1.0f32; samples];
            let mut output = vec![1.0f32; samples + 16];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: output.as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0u32;
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
            assert_eq!(ticket, 1);
            assert!(output[..samples].iter().all(|&s| s == 0.0));
            assert!(output[samples..].iter().all(|&s| s == 1.0));

            // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
            let status = unsafe { &*status_ptr };
            assert_eq!(status.submitted, 1);
            assert_eq!(status.completed, 1);
            assert_eq!(status.result, S_OK);

            assert_eq!(XDspDeactivate(stream), S_OK);
        }

        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn active_mono_convolution_runs_through_submit_command() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                dsp_mem.as_mut_ptr().cast(),
                dsp_mem.len() as u32,
                1,
                4,
                2,
                &mut dsp,
            ),
            S_OK
        );

        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;
        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);

        let mut input = vec![0.0f32; BLOCK_SIZE];
        input[0] = 1.0;
        let mut output = vec![0.0f32; BLOCK_SIZE];
        let cmd = Command {
            gains: [0.25, 0.75],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0u32;
        assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
        assert_eq!(ticket, 1);
        wait_for_completion(status_ptr, 1);

        // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
        let status = unsafe { &*status_ptr };
        assert_eq!(
            (status.submitted, status.completed, status.result),
            (1, 1, S_OK)
        );

        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let gain = 0.25 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
            let expected = 2.0
                * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos()
                * IFFT_SCALE
                * gain;
            assert!(
                (sample - expected).abs() < 1e-5,
                "sample {i}: {sample} vs {expected}"
            );
        }

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn async_convolution_publishes_completion_and_matches_sync() {
        let mut ir = vec![0.0f32; 4 * FFT_SIZE];
        ir[2 * 4] = 1.0;
        ir[FFT_SIZE + 2 * 7] = 0.5;
        ir[2 * FFT_SIZE + 2 * 11] = -0.25;

        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut ref_conv = ConvolutionState::from_desc(&desc).expect("reference convolution");

        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                dsp_mem.as_mut_ptr().cast(),
                dsp_mem.len() as u32,
                2,
                8,
                2,
                &mut dsp,
            ),
            S_OK
        );

        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);

        let mut input = vec![0.0f32; BLOCK_SIZE];
        for (i, s) in input.iter_mut().enumerate() {
            *s = ((i as f32) * 0.13).sin() * 0.5;
        }
        let mut out_async = vec![0.0f32; BLOCK_SIZE];
        let mut out_sync = vec![0.0f32; BLOCK_SIZE];

        for block in 1u32..=5 {
            let gains = [0.25 * block as f32, 0.25 * (block + 1) as f32];
            ref_conv.process(&input, &mut out_sync, gains);
            let cmd = Command {
                gains,
                input: input.as_ptr(),
                output: out_async.as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0u32;
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
            assert_eq!(ticket, block);
            wait_for_completion(status_ptr, block);

            for i in 0..BLOCK_SIZE {
                assert!(
                    (out_async[i] - out_sync[i]).abs() < 1e-6,
                    "block {block} sample {i}: async={} sync={}",
                    out_async[i],
                    out_sync[i]
                );
            }
        }

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn panicking_dsp_job_publishes_error_and_subsequent_jobs_and_deactivate_complete() {
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;

        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut ref_conv = ConvolutionState::from_desc(&desc).expect("reference convolution");

        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                dsp_mem.as_mut_ptr().cast(),
                dsp_mem.len() as u32,
                1,
                2,
                1,
                &mut dsp,
            ),
            S_OK
        );

        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);
        assert!(unsafe { (*stream).has_convolution });

        // Fault ticket 1 inside the DSP worker; it must zero output and publish E_FAIL,
        // while keeping the worker alive so ticket 2 succeeds and `XDspDeactivate` finishes.
        let inner = unsafe { Arc::clone((&*stream).inner.as_ref().unwrap()) };
        *inner.before_job_hook.lock().unwrap() = Some(Arc::new(|ticket| {
            if ticket == 1 {
                panic!("simulated DSP convolution panic");
            }
        }));

        let input1 = vec![0.5f32; BLOCK_SIZE];
        let mut out1 = vec![9.0f32; BLOCK_SIZE];
        let cmd1 = Command {
            gains: [1.0, 1.0],
            input: input1.as_ptr(),
            output: out1.as_mut_ptr(),
            reserved: 0,
        };
        let mut t1 = 0u32;
        assert_eq!(XDspSubmitCommand(stream, &cmd1, &mut t1), S_OK);
        assert_eq!(t1, 1);
        wait_for_completion(status_ptr, 1);
        let result1 = unsafe { std::ptr::read_volatile(&(*status_ptr).result) };
        assert_eq!(result1, E_FAIL, "panicking DSP ticket must publish E_FAIL");
        assert!(out1.iter().all(|&s| s == 0.0), "panicking DSP ticket must zero output");

        // Ticket 2 on the same stream must still run on the surviving worker and succeed.
        let mut input2 = vec![0.0f32; BLOCK_SIZE];
        input2[0] = 1.0;
        let mut out2 = vec![0.0f32; BLOCK_SIZE];
        let mut expected2 = vec![0.0f32; BLOCK_SIZE];
        ref_conv.process(&input2, &mut expected2, [1.0, 1.0]);
        let cmd2 = Command {
            gains: [1.0, 1.0],
            input: input2.as_ptr(),
            output: out2.as_mut_ptr(),
            reserved: 0,
        };
        let mut t2 = 0u32;
        assert_eq!(XDspSubmitCommand(stream, &cmd2, &mut t2), S_OK);
        assert_eq!(t2, 2);
        wait_for_completion(status_ptr, 2);
        let result2 = unsafe { std::ptr::read_volatile(&(*status_ptr).result) };
        assert_eq!(result2, S_OK);
        for i in 0..BLOCK_SIZE {
            assert!(
                (out2[i] - expected2[i]).abs() < 1e-5,
                "subsequent block sample {i}: got {}, expected {}",
                out2[i],
                expected2[i]
            );
        }

        *inner.before_job_hook.lock().unwrap() = None;
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn deactivate_does_not_hang_when_no_live_workers_remain() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                dsp_mem.as_mut_ptr().cast(),
                dsp_mem.len() as u32,
                1,
                2,
                1,
                &mut dsp,
            ),
            S_OK
        );

        let ir = vec![1.0f32; FFT_SIZE];
        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);

        // Shut down all workers so `live_workers == 0`, then mark the stream as
        // having an uncompleted `running = true` job; `XDspDeactivate` must return promptly.
        unsafe {
            let d = &mut *dsp;
            {
                let mut sched = d.pool.sched.lock().unwrap();
                sched.shutdown = true;
            }
            d.pool.cv.notify_all();
            for w in d.workers.drain(..) {
                let _ = w.join();
            }
            assert_eq!(d.pool.live_workers.load(Ordering::Acquire), 0);
            let stream_ref = &*stream;
            let mut st = stream_ref.inner.as_ref().unwrap().state.lock().unwrap();
            st.running = true;
        }

        let began = Instant::now();
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert!(
            began.elapsed() < Duration::from_secs(1),
            "XDspDeactivate must not hang when no live workers remain"
        );
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn resubmitting_same_output_buffer_preserves_strict_fifo_order() {
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;

        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut ref_conv = ConvolutionState::from_desc(&desc).expect("reference convolution");

        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                dsp_mem.as_mut_ptr().cast(),
                dsp_mem.len() as u32,
                1,
                2,
                1,
                &mut dsp,
            ),
            S_OK
        );

        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);
        assert!(unsafe { (*stream).has_convolution });

        // Pause ticket 1 inside the worker until ticket 2 has been submitted targeting
        // the exact same output buffer; per-stream serialization guarantees ticket 1
        // finishes writing before ticket 2 begins, so ticket 1's tail can never
        // overwrite ticket 2's output samples.
        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let hook_gate = Arc::clone(&gate);
        let inner = unsafe { Arc::clone((&*stream).inner.as_ref().unwrap()) };
        *inner.before_job_hook.lock().unwrap() = Some(Arc::new(move |ticket| {
            if ticket == 1 {
                let (lock, cv) = &*hook_gate;
                let mut st = lock.lock().unwrap();
                st.0 = true;
                cv.notify_all();
                let deadline = Instant::now() + Duration::from_secs(5);
                while !st.1 {
                    let rest = deadline.saturating_duration_since(Instant::now());
                    if rest.is_zero() {
                        break;
                    }
                    let (guard, _) = cv.wait_timeout(st, rest).unwrap();
                    st = guard;
                }
            }
        }));

        let mut input1 = vec![0.0f32; BLOCK_SIZE];
        input1[0] = 0.25;
        let mut input2 = vec![0.0f32; BLOCK_SIZE];
        input2[0] = 0.75;
        let mut expected1 = vec![0.0f32; BLOCK_SIZE];
        let mut expected2 = vec![0.0f32; BLOCK_SIZE];
        ref_conv.process(&input1, &mut expected1, [1.0, 1.0]);
        ref_conv.process(&input2, &mut expected2, [1.0, 1.0]);
        let mut shared_out = vec![0.0f32; BLOCK_SIZE];

        let cmd1 = Command {
            gains: [1.0, 1.0],
            input: input1.as_ptr(),
            output: shared_out.as_mut_ptr(),
            reserved: 0,
        };
        let mut t1 = 0u32;
        assert_eq!(XDspSubmitCommand(stream, &cmd1, &mut t1), S_OK);
        assert_eq!(t1, 1);

        // Wait until worker is actively holding ticket 1.
        {
            let (lock, cv) = &*gate;
            let mut st = lock.lock().unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while !st.0 {
                let rest = deadline.saturating_duration_since(Instant::now());
                assert!(!rest.is_zero(), "timed out waiting for worker to pick up ticket 1");
                let (guard, _) = cv.wait_timeout(st, rest).unwrap();
                st = guard;
            }
        }

        // Resubmit immediately with the SAME `shared_out` buffer while ticket 1 is in flight.
        let cmd2 = Command {
            gains: [1.0, 1.0],
            input: input2.as_ptr(),
            output: shared_out.as_mut_ptr(),
            reserved: 0,
        };
        let mut t2 = 0u32;
        assert_eq!(XDspSubmitCommand(stream, &cmd2, &mut t2), S_OK);
        assert_eq!(t2, 2);

        // Release ticket 1 so both blocks execute strictly in FIFO order (1 then 2).
        {
            let (lock, cv) = &*gate;
            let mut st = lock.lock().unwrap();
            st.1 = true;
            cv.notify_all();
        }

        wait_for_completion(status_ptr, 2);
        for i in 0..BLOCK_SIZE {
            assert!(
                (shared_out[i] - expected2[i]).abs() < 1e-5,
                "sample {i}: expected block 2's {} (not overwritten by block 1), got {}",
                expected2[i],
                shared_out[i]
            );
        }

        *inner.before_job_hook.lock().unwrap() = None;
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn dsp_worker_count_respects_kill_switch_and_low_core_cap() {
        assert_eq!(dsp_worker_count_for(12, 4, false), 0);
        assert_eq!(dsp_worker_count_for(8, 4, false), 0);
        assert_eq!(dsp_worker_count_for(4, 4, true), 1);
        assert_eq!(dsp_worker_count_for(8, 4, true), 1);
        assert_eq!(dsp_worker_count_for(12, 4, true), 2);
        assert_eq!(dsp_worker_count_for(12, 1, true), 1);
        assert_eq!(dsp_worker_count_for(12, 0, true), 0);
    }

    #[test]
    fn deactivate_timeout_cancels_in_flight_job_with_no_late_write() {
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;
        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);

        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                dsp_mem.as_mut_ptr().cast(),
                dsp_mem.len() as u32,
                1,
                2,
                1,
                &mut dsp,
            ),
            S_OK
        );

        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);
        assert!(unsafe { (*stream).has_convolution && (*stream).has_workers });

        // Hold ticket 1 inside the DSP worker until after `deactivate_stream_with_timeout`
        // times out and returns, while `live_workers > 0`.
        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let hook_gate = Arc::clone(&gate);
        let inner = unsafe { Arc::clone((&*stream).inner.as_ref().unwrap()) };
        *inner.before_job_hook.lock().unwrap() = Some(Arc::new(move |ticket| {
            if ticket == 1 {
                let (lock, cv) = &*hook_gate;
                let mut st = lock.lock().unwrap();
                st.0 = true;
                cv.notify_all();
                let deadline = Instant::now() + Duration::from_secs(5);
                while !st.1 {
                    let rest = deadline.saturating_duration_since(Instant::now());
                    if rest.is_zero() {
                        break;
                    }
                    let (guard, _) = cv.wait_timeout(st, rest).unwrap();
                    st = guard;
                }
            }
        }));

        let mut input = vec![0.0f32; BLOCK_SIZE];
        input[0] = 1.0;
        let mut output = vec![-42.0f32; BLOCK_SIZE];
        let cmd = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0u32;
        assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
        assert_eq!(ticket, 1);

        // Wait until the worker is actively holding ticket 1 with `live_workers > 0`.
        {
            let (lock, cv) = &*gate;
            let mut st = lock.lock().unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while !st.0 {
                let rest = deadline.saturating_duration_since(Instant::now());
                assert!(!rest.is_zero(), "timed out waiting for worker to enter ticket 1");
                let (guard, _) = cv.wait_timeout(st, rest).unwrap();
                st = guard;
            }
        }
        assert!(unsafe { (&*dsp).pool.live_workers.load(Ordering::Acquire) } > 0);

        // Deactivate with a short timeout while the worker is still held in Phase 1.
        assert_eq!(deactivate_stream_with_timeout(stream, Duration::from_millis(30)), S_OK);

        // Caller immediately reuses the output buffer with a sentinel pattern after
        // deactivation returns; no late write may overwrite it once the worker resumes.
        const REUSED_SENTINEL: f32 = 123.5;
        output.fill(REUSED_SENTINEL);

        // Release the held worker and join all workers via `XDspDisconnect`, proving
        // the worker ran through completion and skipped writing `output` and `status`.
        {
            let (lock, cv) = &*gate;
            let mut st = lock.lock().unwrap();
            st.1 = true;
            cv.notify_all();
        }
        assert_eq!(XDspDisconnect(dsp), S_OK);

        // `inner` stays alive here so we can also confirm `status.completed` stayed 0.
        let completed = unsafe { std::ptr::read_volatile(&(*inner.status).completed) };
        assert_eq!(completed, 0, "cancelled job must not publish a late status completion");
        assert!(
            output.iter().all(|&s| s == REUSED_SENTINEL),
            "cancelled job must not perform any late write into caller-owned output memory"
        );
        *inner.before_job_hook.lock().unwrap() = None;
    }

    /// Connects one DSP with `max_streams` slots and activates that many
    /// convolution streams on it, returning the connection and the streams.
    fn connect_and_activate(max_streams: u32) -> (*mut Dsp, Vec<*mut Stream>) {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                dsp_mem.as_mut_ptr().cast(),
                dsp_mem.len() as u32,
                1,
                max_streams,
                2,
                &mut dsp,
            ),
            S_OK
        );
        let ir = vec![0.0f32; FFT_SIZE];
        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut streams = Vec::new();
        for _ in 0..max_streams {
            let mut status_ptr = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);
            streams.push(stream);
        }
        (dsp, streams)
    }

    /// Activates one more stream on a connection, asserting it is accepted.
    fn activate_one(dsp: *mut Dsp) -> *mut Stream {
        let ir = vec![0.0f32; FFT_SIZE];
        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);
        stream
    }

    #[test]
    fn single_deactivate_returns_slot_to_pool() {
        let (dsp, streams) = connect_and_activate(1);
        let stream = streams[0];
        assert_eq!(XDspDeactivate(stream), S_OK);

        let second = activate_one(dsp);
        assert_eq!(XDspDeactivate(second), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    /// A repeated deactivation must be rejected by stream identity (#3123), not
    /// by an aggregate count: with two slots, a duplicate deactivation of A must
    /// not take B's slot, and must not free A a second time.
    #[test]
    fn second_deactivate_of_same_stream_is_rejected_and_leaves_other_stream_live() {
        let (dsp, streams) = connect_and_activate(2);
        let (a, b) = (streams[0], streams[1]);

        assert_eq!(XDspDeactivate(a), S_OK);
        assert_eq!(XDspDeactivate(a), E_INVALIDARG);

        assert_eq!(XDspDeactivate(b), S_OK);

        let fresh = [activate_one(dsp), activate_one(dsp)];
        for stream in fresh {
            assert_eq!(XDspDeactivate(stream), S_OK);
        }
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    /// A pointer address is not a stream identity (#3123): once A is deactivated,
    /// its shell stays pinned as a tombstone until `XDspDisconnect`, so a later
    /// stream C cannot reuse A's address and replaying stale A is rejected
    /// without touching C or B.
    #[test]
    fn replayed_handle_after_address_recycling_does_not_free_the_new_stream() {
        let (dsp, streams) = connect_and_activate(2);
        let (a, b) = (streams[0], streams[1]);

        assert_eq!(XDspDeactivate(a), S_OK);
        // Heavyweight worker/convolution state must be dropped at retirement,
        // leaving only the pinned tombstone shell.
        assert!(unsafe { (&*a).inner.is_none() && (&*a).pool.is_none() });

        let c = activate_one(dsp);
        assert_ne!(c as usize, a as usize, "a deactivated stream's address was reused");

        // Replaying stale A's handle must land on the dead tombstone and be rejected,
        // without affecting C or B.
        assert_eq!(XDspDeactivate(a), E_INVALIDARG);
        assert_eq!(XDspDeactivate(a), E_INVALIDARG);

        assert_eq!(XDspDeactivate(c), S_OK);
        assert_eq!(XDspDeactivate(b), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    /// The address of a deactivated stream is never handed to a later stream on
    /// the same connection (#3123), which is what makes the registry key stable.
    #[test]
    fn deactivated_stream_addresses_are_never_reused() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                dsp_mem.as_mut_ptr().cast(),
                dsp_mem.len() as u32,
                1,
                2,
                2,
                &mut dsp,
            ),
            S_OK
        );
        let mut seen: Vec<usize> = Vec::new();
        for _ in 0..32 {
            let stream = activate_one(dsp);
            let address = stream as usize;
            assert!(!seen.contains(&address), "address {address:#x} was reused");
            seen.push(address);
            assert_eq!(XDspDeactivate(stream), S_OK);
        }
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}

/// Sizes and offsets matching GDK `xdspaudio.h`.
#[cfg(test)]
mod abi {
    use super::*;

    #[test]
    fn layouts_match_the_console() {
        assert_layout!(StreamDesc, 28, {
            kind: 0,
            options: 4,
            frames: 8,
            channels: 12,
            ir_floats: 16,
            ir: 20,
        });
        assert_layout!(Status, 16, {
            submitted: 0,
            completed: 4,
            reserved: 8,
            result: 12,
        });
        assert_layout!(Command, 32, {
            gains: 0,
            input: 8,
            output: 16,
            reserved: 24,
        });
    }
}
