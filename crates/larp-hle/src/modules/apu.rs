//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out,
//! and its sample-rate converter (Opus decoded then converted, or float PCM
//! converted), driven by a pitch that ramps toward a target.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. Commands run asynchronously on a small worker pool with per-stream
//! FIFO execution and command-order result publishing, so the title's mixer
//! thread is not blocked on Opus decoding.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds (`XApuProcessType`).
const DECODE_OPUS: u32 = 1;
const DECODE_CONVERT_OPUS: u32 = 2;
const CONVERT_PCM: u32 = 3;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command options: signal the connection's event when the result is ready;
/// give out converted frames without waiting for a whole output; (with a
/// reset) reset the decoder only.
const SIGNAL: u32 = 1;
const FLUSH: u32 = 2;
const RESET_DECODER: u32 = 4;
/// Connect options.
const DEINTERLEAVED_INPUT: u32 = 2;
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    event: HANDLE,
    inner: Arc<Inner>,
    workers: Vec<JoinHandle<()>>,
    has_workers: bool,
    /// Scratch PCM buffer reused when running synchronously (`LARP_AUDIO_ASYNC=0`).
    sync_scratch: Mutex<Vec<f32>>,
}

struct Inner {
    /// Raw event handle stored as `usize` so `Inner` is `Send + Sync`; valid
    /// until `XApuDisconnect` joins all workers.
    event: usize,
    options: u32,
    per_stream: u32,
    /// `XApuProcessType`, and the frames of each converted output.
    process: u32,
    chunk: usize,
    /// Connection address as `usize` for diagnostics logging.
    #[cfg(feature = "diagnostics")]
    conn_addr: usize,
    control: Mutex<Control>,
    streams: Vec<StreamSlot>,
    sched: Mutex<Sched>,
    work_cv: Condvar,
    /// Test-only execution gate holding workers before `execute_work_item` so
    /// shutdown-drain tests deterministically exercise queued work after shutdown.
    #[cfg(test)]
    pause_gate: (Mutex<bool>, Condvar),
    /// Test-only hook invoked in `XApuEnqueueCommand` right before acquiring
    /// `control`, so concurrent-producer tests can confirm a competing producer
    /// has reached the enqueue attempt while the first holds the critical section.
    #[cfg(test)]
    before_enqueue_hook: Mutex<Option<Arc<dyn Fn(&CommandId) + Send + Sync>>>,
    /// Test-only hook invoked right after ticket assignment and right before
    /// per-stream queue insertion so concurrent-producer ordering tests can
    /// force an interleaving window deterministically.
    #[cfg(test)]
    after_ticket_hook: Mutex<Option<Arc<dyn Fn(u64) + Send + Sync>>>,
    /// Test-only hook invoked inside the worker's `catch_unwind` boundary before
    /// `execute_work_item` so panic-recovery tests can fault a specific ticket.
    #[cfg(test)]
    before_execute_hook: Mutex<Option<Arc<dyn Fn(u64) + Send + Sync>>>,
}

struct Control {
    /// Commands enqueued and not yet dequeued, per stream.
    queued: Vec<u32>,
    /// Completed results ready to dequeue, in command order.
    ready: VecDeque<ApuResult>,
    /// Out-of-order completions waiting for an earlier ticket to finish.
    reorder: BTreeMap<u64, ApuResult>,
    /// Next ticket expected to publish into `ready`.
    next_publish: u64,
    /// Total commands enqueued (monotonic ticket counter).
    commands: u64,
    dequeued: u32,
}

struct StreamSlot {
    /// Short-lived queue lock (nanoseconds); never held across decoding.
    queue: Mutex<StreamQueue>,
    /// Decoder/converter state; accessed exclusively by the single worker that
    /// currently owns `queue.running == true`.
    state: Mutex<Option<Stream>>,
}

struct StreamQueue {
    pending: VecDeque<WorkItem>,
    running: bool,
}

struct Sched {
    ready_streams: VecDeque<usize>,
    idle_workers: usize,
    shutdown: bool,
}

enum WorkCmd {
    Activate { channels: u32, start_pitch: f32 },
    Deactivate,
    Reset { decoder_only: bool },
    Notify,
    Process(Process),
}

struct WorkItem {
    ticket: u64,
    id: CommandId,
    cmd: WorkCmd,
}

// SAFETY: `Process` pointers reference `Connection::memory`, which remains
// valid until `XApuDisconnect` joins all worker threads.
unsafe impl Send for WorkItem {}

fn lock_mutex<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Parses `LARP_AUDIO_ASYNC`: `0`, `off`, `false`, or `no` disables async
/// XAPU/CHAD worker offloading and falls back to synchronous mixer execution.
pub(super) fn parse_async_audio(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    })
}

/// Whether async XAPU/CHAD worker offloading is enabled (`LARP_AUDIO_ASYNC`,
/// on by default; set to `0`/`off`/`false`/`no` to run synchronously).
pub(super) fn async_audio_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = parse_async_audio(std::env::var("LARP_AUDIO_ASYNC").ok().as_deref());
        if !on {
            tracing::info!(
                "audio: async worker offload disabled (LARP_AUDIO_ASYNC=0), running XAPU/CHAD synchronously"
            );
        }
        on
    })
}

fn worker_count_for(cpus: usize, streams: usize, async_enabled: bool) -> usize {
    if !async_enabled {
        return 0;
    }
    let target = (cpus / 3).clamp(2, 4);
    target.min(streams.max(1))
}

fn worker_count(streams: usize) -> usize {
    let cpus = std::thread::available_parallelism().map_or(2, |n| n.get());
    worker_count_for(cpus, streams, async_audio_enabled())
}

fn execute_work_item_catching_panic(
    inner: &Inner,
    slot: &StreamSlot,
    stream: usize,
    item: &WorkItem,
    pcm_scratch: &mut Vec<f32>,
) -> ApuResult {
    match catch_unwind(AssertUnwindSafe(|| {
        #[cfg(test)]
        {
            let hook = lock_mutex(&inner.before_execute_hook).clone();
            if let Some(hook) = hook {
                hook(item.ticket);
            }
        }
        execute_work_item(inner, slot, stream, item, pcm_scratch)
    })) {
        Ok(result) => result,
        Err(_) => {
            let kind = item.id.kind;
            tracing::error!(
                stream,
                ticket = item.ticket,
                kind,
                "audio decoder worker panicked; publishing E_FAIL so subsequent results continue draining"
            );
            ApuResult {
                id: item.id,
                state: 0,
                state_data: 0,
                usec: 0,
                error: E_FAIL,
                frames: 0,
                output_length: 0,
                output: std::ptr::null_mut(),
                pitch: 1.0,
                input_length: 0,
                input: std::ptr::null(),
            }
        }
    }
}

fn apu_worker(inner: Arc<Inner>) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        // SAFETY: raising this worker's own priority above normal (below the
        // title's time-critical mixer) so Opus decoding never starves behind
        // GPU/shader compilation workers.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    }
    let mut pcm_scratch = Vec::new();

    loop {
        let stream_idx = {
            let mut sched = lock_mutex(&inner.sched);
            loop {
                if let Some(idx) = sched.ready_streams.pop_front() {
                    break idx;
                }
                if sched.shutdown {
                    return;
                }
                sched.idle_workers += 1;
                sched = inner.work_cv.wait(sched).unwrap_or_else(|e| e.into_inner());
                sched.idle_workers -= 1;
            }
        };

        let slot = &inner.streams[stream_idx];
        let item = {
            let mut q = lock_mutex(&slot.queue);
            match q.pending.pop_front() {
                Some(item) => item,
                None => {
                    q.running = false;
                    continue;
                }
            }
        };

        #[cfg(test)]
        {
            let (lock, cv) = &inner.pause_gate;
            let mut paused = lock_mutex(lock);
            while *paused {
                paused = cv.wait(paused).unwrap_or_else(|e| e.into_inner());
            }
        }

        let result = execute_work_item_catching_panic(&inner, slot, stream_idx, &item, &mut pcm_scratch);
        publish_result(&inner, item.ticket, result);

        // If this stream has more queued items, re-queue at the back of the
        // scheduler for round-robin fairness across streams; otherwise mark idle.
        let requeue = {
            let mut q = lock_mutex(&slot.queue);
            if q.pending.is_empty() {
                q.running = false;
                false
            } else {
                true
            }
        };
        if requeue {
            let mut sched = lock_mutex(&inner.sched);
            sched.ready_streams.push_back(stream_idx);
            if sched.idle_workers > 0 {
                inner.work_cv.notify_one();
            }
        }
    }
}

fn execute_work_item(
    inner: &Inner,
    slot: &StreamSlot,
    stream: usize,
    item: &WorkItem,
    pcm_scratch: &mut Vec<f32>,
) -> ApuResult {
    let mut result = ApuResult {
        id: item.id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    let mut guard = lock_mutex(&slot.state);
    match item.cmd {
        WorkCmd::Activate { channels, start_pitch } => {
            tracing::debug!(stream, channels, process = inner.process, "audio stream activated");
            result.error = if guard.is_some() {
                ALREADY_ACTIVE
            } else {
                match Stream::new(inner.process, channels, start_pitch) {
                    Some(s) => {
                        *guard = Some(s);
                        S_OK
                    }
                    None => {
                        tracing::warn!(
                            stream,
                            channels,
                            process = inner.process,
                            "audio decoder: a stream of these channels is not taken"
                        );
                        E_INVALIDARG
                    }
                }
            };
        }
        WorkCmd::Deactivate => {
            *guard = None;
            #[cfg(feature = "diagnostics")]
            opus_log(inner.conn_addr, stream, None);
        }
        WorkCmd::Reset { decoder_only } => {
            if let Some(s) = &mut *guard {
                s.reset(decoder_only);
            }
        }
        WorkCmd::Notify => {}
        WorkCmd::Process(ref command) => {
            match &mut *guard {
                Some(Stream { decoder: Some(d), converter: None, .. }) => {
                    process(d, inner.options, command, pcm_scratch, &mut result);
                }
                Some(s) => s.convert(inner.options, inner.chunk, command, pcm_scratch, &mut result),
                None => result.error = INVALID_STREAM,
            }
            #[cfg(feature = "diagnostics")]
            opus_log(inner.conn_addr, stream, Some(result.frames));
        }
    }
    report(&item.id, inner.process, &result);
    result
}

fn publish_result(inner: &Inner, ticket: u64, result: ApuResult) {
    let mut signal = false;
    {
        let mut control = lock_mutex(&inner.control);
        if ticket == control.next_publish {
            signal |= result.id.options & SIGNAL != 0;
            control.ready.push_back(result);
            control.next_publish += 1;
            loop {
                let next_ticket = control.next_publish;
                let Some(next) = control.reorder.remove(&next_ticket) else {
                    break;
                };
                signal |= next.id.options & SIGNAL != 0;
                control.ready.push_back(next);
                control.next_publish += 1;
            }
        } else {
            control.reorder.insert(ticket, result);
        }
    }
    if signal && inner.event != 0 {
        // SAFETY: `inner.event` is valid until `XApuDisconnect` joins all workers.
        unsafe { SetEvent(inner.event as HANDLE) };
    }
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    // Converted outputs come in one of these sizes; decoding alone has none.
    match (input.process, input.frames_per_output) {
        (DECODE_OPUS, 0) => {}
        (DECODE_CONVERT_OPUS | CONVERT_PCM, 256 | 480 | 512 | 960 | 1024) => {}
        (DECODE_OPUS | DECODE_CONVERT_OPUS | CONVERT_PCM, _) => return E_INVALIDARG,
        (process, _) => {
            tracing::warn!(process, "audio decoder: unknown processing kind");
            return E_NOTIMPL;
        }
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            // SAFETY: allocated above with `layout`.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        }
        event
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    let n_workers = worker_count(streams);
    tracing::info!(
        streams,
        memory = input.memory,
        options = input.options,
        workers = n_workers,
        "audio decoder connected"
    );
    let inner = Arc::new(Inner {
        event: event as usize,
        options: input.options,
        per_stream: input.commands_per_stream,
        process: input.process,
        chunk: input.frames_per_output as usize,
        #[cfg(feature = "diagnostics")]
        conn_addr: memory as usize,
        control: Mutex::new(Control {
            queued: vec![0; streams],
            ready: VecDeque::new(),
            reorder: BTreeMap::new(),
            next_publish: 0,
            commands: 0,
            dequeued: 0,
        }),
        streams: (0..streams)
            .map(|_| StreamSlot {
                queue: Mutex::new(StreamQueue {
                    pending: VecDeque::new(),
                    running: false,
                }),
                state: Mutex::new(None),
            })
            .collect(),
        sched: Mutex::new(Sched {
            ready_streams: VecDeque::new(),
            idle_workers: 0,
            shutdown: false,
        }),
        work_cv: Condvar::new(),
        #[cfg(test)]
        pause_gate: (Mutex::new(false), Condvar::new()),
        #[cfg(test)]
        before_enqueue_hook: Mutex::new(None),
        #[cfg(test)]
        after_ticket_hook: Mutex::new(None),
        #[cfg(test)]
        before_execute_hook: Mutex::new(None),
    });
    let mut workers = Vec::with_capacity(n_workers);
    for i in 0..n_workers {
        let worker_inner = Arc::clone(&inner);
        match std::thread::Builder::new()
            .name(format!("larp XAPU {i}"))
            .spawn(move || apu_worker(worker_inner))
        {
            Ok(h) => workers.push(h),
            Err(e) => {
                tracing::warn!(%e, worker = i, "failed to spawn XAPU worker thread");
            }
        }
    }
    let has_workers = !workers.is_empty();
    if n_workers > 0 && !has_workers {
        tracing::warn!("audio decoder: no worker threads could be spawned, falling back to synchronous execution");
    }
    let connection = Box::new(Connection {
        memory,
        layout,
        event,
        inner,
        workers,
        has_workers,
        sync_scratch: Mutex::new(Vec::new()),
    });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let connection = unsafe { Box::from_raw(handle) };
    // Signal shutdown and join workers after they drain all already-accepted
    // commands so no queued work is dropped before `memory` and `event` are freed.
    {
        let mut sched = lock_mutex(&connection.inner.sched);
        sched.shutdown = true;
    }
    connection.inner.work_cv.notify_all();
    for worker in connection.workers {
        let _ = worker.join();
    }
    if !connection.event.is_null() {
        // SAFETY: our event; all workers have exited.
        unsafe { CloseHandle(connection.event) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout; all workers have exited.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let inner = &connection.inner;
    let stream = id.stream as usize;
    if stream >= inner.streams.len() {
        return INVALID_STREAM;
    }
    let cmd = match id.kind {
        ACTIVATE => {
            // SAFETY: an activate command is this struct.
            let activate = unsafe { command.cast::<Activate>().read_unaligned() };
            WorkCmd::Activate {
                channels: activate.channels,
                start_pitch: activate.start_pitch,
            }
        }
        DEACTIVATE => WorkCmd::Deactivate,
        RESET => WorkCmd::Reset {
            decoder_only: id.options & RESET_DECODER != 0,
        },
        NOTIFY => WorkCmd::Notify,
        PROCESS => {
            // SAFETY: a process command is this struct.
            let proc_cmd = unsafe { command.cast::<Process>().read_unaligned() };
            WorkCmd::Process(proc_cmd)
        }
        _ => return INVALID_COMMAND,
    };

    #[cfg(test)]
    {
        let hook = lock_mutex(&inner.before_enqueue_hook).clone();
        if let Some(hook) = hook {
            hook(&id);
        }
    }

    if !connection.has_workers {
        let (ticket, total_cmds) = {
            let mut control = lock_mutex(&inner.control);
            if control.queued[stream] >= inner.per_stream {
                return QUEUE_FULL;
            }
            let ticket = control.commands;
            control.queued[stream] += 1;
            control.commands = control.commands.wrapping_add(1);
            (ticket, control.commands as u32)
        };
        let item = WorkItem { ticket, id, cmd };
        let mut pcm_scratch = lock_mutex(&connection.sync_scratch);
        let result = execute_work_item_catching_panic(
            inner,
            &inner.streams[stream],
            stream,
            &item,
            &mut pcm_scratch,
        );
        drop(pcm_scratch);
        publish_result(inner, ticket, result);
        if !total.is_null() {
            // SAFETY: optional out parameter.
            unsafe { total.write(total_cmds) };
        }
        return S_OK;
    }

    // Keep ticket assignment and per-stream FIFO queue insertion inside one
    // `control` critical section so concurrent `XApuEnqueueCommand` callers
    // targeting the same stream can never append commands out of ticket order.
    // Lock hierarchy: `control` -> `streams[stream].queue` (never reversed;
    // workers acquire `queue` and `control` separately).
    let (total_cmds, need_sched) = {
        let mut control = lock_mutex(&inner.control);
        if control.queued[stream] >= inner.per_stream {
            return QUEUE_FULL;
        }
        let ticket = control.commands;
        control.queued[stream] += 1;
        control.commands = control.commands.wrapping_add(1);
        #[cfg(test)]
        {
            let hook = lock_mutex(&inner.after_ticket_hook).clone();
            if let Some(hook) = hook {
                hook(ticket);
            }
        }
        let need_sched = {
            let mut q = lock_mutex(&inner.streams[stream].queue);
            q.pending.push_back(WorkItem { ticket, id, cmd });
            if !q.running {
                q.running = true;
                true
            } else {
                false
            }
        };
        (control.commands as u32, need_sched)
    };
    if need_sched {
        let mut sched = lock_mutex(&inner.sched);
        sched.ready_streams.push_back(stream);
        if sched.idle_workers > 0 {
            inner.work_cv.notify_one();
        }
    }

    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(total_cmds) };
    }
    S_OK
}

/// The first commands of each outcome are logged (CodeFloe #243: music silent while voices and
/// effects play, with nothing in the log): the first packet decoded, and the first 16 refused
/// with what they were.
fn report(id: &CommandId, process: u32, result: &ApuResult) {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    static DECODED: AtomicBool = AtomicBool::new(false);
    static REFUSED: AtomicU32 = AtomicU32::new(0);
    let (kind, stream, error) = (id.kind, id.stream, result.error);
    let (frames, bytes, input) = (result.frames, result.input_length, result.input);
    if error == S_OK {
        if kind == PROCESS && frames > 0 && !DECODED.swap(true, Ordering::Relaxed) {
            tracing::info!(process, frames, bytes, "audio decoder: first packet decoded");
        }
        return;
    }
    if REFUSED.fetch_add(1, Ordering::Relaxed) >= 16 {
        return;
    }
    let head: Vec<u8> = if input.is_null() || bytes == 0 {
        Vec::new()
    } else {
        // SAFETY: the title's input in its connection memory, as decoded above.
        unsafe { std::slice::from_raw_parts(input, (bytes as usize).min(8)) }.to_vec()
    };
    tracing::warn!(
        kind,
        stream,
        process,
        error = format_args!("{error:#x}"),
        bytes,
        head = format_args!("{head:02x?}"),
        "audio decoder: command refused (the first 16 are logged)"
    );
}

/// An active stream: its Opus decoder (decoding kinds) and its converter
/// (converting kinds).
struct Stream {
    decoder: Option<OpusDecoder>,
    converter: Option<Converter>,
}

impl Stream {
    fn new(process: u32, channels: u32, start_pitch: f32) -> Option<Stream> {
        if !(1..=2).contains(&channels) {
            return None;
        }
        let channels = channels as usize;
        let decoder = match process {
            CONVERT_PCM => None,
            _ => Some(OpusDecoder::new(48_000, channels).ok()?),
        };
        let converter = (process != DECODE_OPUS).then(|| Converter::new(channels, start_pitch));
        Some(Stream { decoder, converter })
    }

    /// Back to as activated: the decoder and the converter, or with
    /// `XApuCommandOptions::Decoder` the decoder only.
    fn reset(&mut self, decoder_only: bool) {
        if let Some(d) = &mut self.decoder {
            let _ = d.reset_state();
        }
        if let Some(c) = &mut self.converter
            && !decoder_only
        {
            c.reset();
        }
    }

    /// One command of a converting kind: its frames (an Opus packet decoded,
    /// from `first_frame` on and at most `frame_count`, or the title's float
    /// PCM) go into the converter, and a whole output of converted frames
    /// comes out once there is one (all there is, with `Flush`).
    fn convert(
        &mut self,
        options: u32,
        chunk: usize,
        command: &Process,
        pcm: &mut Vec<f32>,
        result: &mut ApuResult,
    ) {
        let Some(converter) = &mut self.converter else {
            result.error = INVALID_STREAM;
            return;
        };
        let channels = converter.channels;
        let (input, input_length) = (command.input, command.input_length);
        let (output, output_length) = (command.output, command.output_length);
        (result.input, result.input_length, result.output) = (input, input_length, output);
        if output.is_null() || (input_length > 0 && input.is_null()) {
            result.error = E_INVALIDARG;
            return;
        }
        if input_length > 0 {
            // SAFETY: non-null `input` in the title's connection memory with `input_length > 0`.
            let bytes = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
            match &mut self.decoder {
                Some(decoder) => {
                    let Some(kept) = decode_into_scratch(
                        decoder,
                        bytes,
                        pcm,
                        command.first_frame,
                        command.frame_count as usize,
                    ) else {
                        result.error = BAD_PACKET;
                        return;
                    };
                    converter.input.extend_from_slice(kept);
                }
                None => {
                    let chunks = bytes.as_chunks::<4>().0;
                    let count = chunks.len() / channels;
                    converter.input.reserve(count * channels);
                    if options & DEINTERLEAVED_INPUT != 0 && channels == 2 {
                        for i in 0..count {
                            converter.input.push(f32::from_le_bytes(chunks[i]));
                            converter.input.push(f32::from_le_bytes(chunks[count + i]));
                        }
                    } else {
                        converter.input.extend(
                            chunks[..count * channels]
                                .iter()
                                .map(|b| f32::from_le_bytes(*b)),
                        );
                    }
                }
            }
        }
        let total_input_frames = converter.input_frames();
        let used = converter.run(command.target_pitch, command.pitch_ramp);
        let used_here = used.min(total_input_frames);

        let deinterleaved = options & DEINTERLEAVED_OUTPUT != 0 && channels == 2;
        let ready = converter.output.len() / channels;
        let flush = command.id.options & FLUSH != 0;
        let mut give = if ready >= chunk { chunk } else if flush { ready } else { 0 };
        // Room: a deinterleaved output has its second channel at `chunk`.
        let room = output_length as usize / 4;
        give = give.min(if deinterleaved { room.saturating_sub(chunk).min(chunk) } else { room / channels });
        // SAFETY: inside the title's output buffer of `output_length` bytes
        // (checked against `room` above), written as bytes: it need not be
        // aligned.
        let write = |at: usize, v: f32| unsafe { output.add(at * 4).cast::<[u8; 4]>().write_unaligned(v.to_le_bytes()) };
        if deinterleaved {
            let mut out = converter.output.drain(..give * 2);
            for i in 0..give {
                if let (Some(l), Some(r)) = (out.next(), out.next()) {
                    write(i, l);
                    write(chunk + i, r);
                }
            }
        } else {
            for (i, sample) in converter.output.drain(..give * channels).enumerate() {
                write(i, sample);
            }
        }
        let left = converter.output.len() / channels;
        result.frames = give as u32;
        result.output_length = match (give, deinterleaved) {
            (0, _) => 0,
            (_, true) => ((chunk + give) * 4) as u32,
            _ => (give * channels * 4) as u32,
        };
        result.pitch = converter.pitch;
        result.state = (u32::from(give > 0) * OUTPUT_READY)
            | if left >= chunk { MORE_OUTPUT_AVAILABLE } else { NEED_MORE_INPUT };
        // As u16s: converted frames kept, input frames converted by this
        // command, an internal value, input frames kept unconverted.
        let kept = converter.input_frames() as u64;
        result.state_data = (left as u64).min(0xffff) | (used_here as u64).min(0xffff) << 16 | kept.min(0xffff) << 48;
    }
}

/// `XApuStateOptions`.
const OUTPUT_READY: u32 = 1;
const NEED_MORE_INPUT: u32 = 2;
const MORE_OUTPUT_AVAILABLE: u32 = 4;

/// The pitches the converter takes (1/8 to 8/1).
const PITCHES: std::ops::RangeInclusive<f32> = 0.125..=8.0;

/// A stream's sample-rate converter: `pitch` input frames per output frame,
/// read between neighbouring input frames (linear), the pitch moving toward
/// each command's target by its ramp rate per output frame.
struct Converter {
    channels: usize,
    start_pitch: f32,
    pitch: f32,
    /// Input frames not used up yet (interleaved, starting at `input_head`),
    /// and where in them the next output frame is read.
    input: Vec<f32>,
    input_head: usize,
    pos: f64,
    /// Converted frames not given out yet (interleaved).
    output: VecDeque<f32>,
}

impl Converter {
    fn new(channels: usize, start_pitch: f32) -> Converter {
        let start_pitch = if start_pitch.is_finite() { start_pitch.clamp(*PITCHES.start(), *PITCHES.end()) } else { 1.0 };
        Converter {
            channels,
            start_pitch,
            pitch: start_pitch,
            input: Vec::new(),
            input_head: 0,
            pos: 0.0,
            output: VecDeque::new(),
        }
    }

    fn reset(&mut self) {
        self.pitch = self.start_pitch;
        self.input.clear();
        self.input_head = 0;
        self.pos = 0.0;
        self.output.clear();
    }

    fn input_frames(&self) -> usize {
        (self.input.len() - self.input_head) / self.channels
    }

    /// Converts as far as the input reaches (an output frame needs the
    /// input frame after its position); the input frames used up.
    // shortcut: linear interpolation, not the hardware's filter.
    fn run(&mut self, target: f32, ramp: f32) -> usize {
        let channels = self.channels;
        let active = &self.input[self.input_head..];
        let frames = active.len() / channels;
        let target = if target.is_finite() { target.clamp(*PITCHES.start(), *PITCHES.end()) } else { self.pitch };
        let ramp = ramp.abs();
        while (self.pos as usize) + 1 < frames {
            let i = self.pos as usize;
            let t = (self.pos - i as f64) as f32;
            for c in 0..channels {
                let (a, b) = (active[i * channels + c], active[(i + 1) * channels + c]);
                self.output.push_back(a + (b - a) * t);
            }
            self.pos += f64::from(self.pitch);
            // No ramp: straight to the target.
            self.pitch = if ramp == 0.0 {
                target
            } else if self.pitch < target {
                (self.pitch + ramp).min(target)
            } else {
                (self.pitch - ramp).max(target)
            };
        }
        let used = (self.pos as usize).min(frames);
        self.input_head += used * channels;
        self.pos -= used as f64;
        self.compact_input();
        used
    }

    /// Reclaims consumed prefix without shifting on every command: clears
    /// immediately when empty, or compacts once at least half of `input` has
    /// been consumed.
    fn compact_input(&mut self) {
        if self.input_head == 0 {
            return;
        }
        let remaining = self.input.len() - self.input_head;
        if remaining == 0 {
            self.input.clear();
            self.input_head = 0;
        } else if self.input_head * 2 >= self.input.len() {
            self.input.copy_within(self.input_head.., 0);
            self.input.truncate(remaining);
            self.input_head = 0;
        }
    }
}

/// `LARP_VOICE_LOG=<ms>`: every `ms`, a line per active stream with the
/// frames decoded for it since it was activated (`None`: deactivated).
#[cfg(feature = "diagnostics")]
fn opus_log(connection: usize, stream: usize, frames: Option<u32>) {
    use std::collections::BTreeMap;
    use std::time::Instant;
    type Log = (Option<Instant>, BTreeMap<(usize, usize), u64>);
    static LOG: Mutex<Log> = Mutex::new((None, BTreeMap::new()));
    let Some(ms) = super::audio::voice_log_ms() else {
        return;
    };
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    let key = (connection, stream);
    let Some(frames) = frames else {
        log.1.remove(&key);
        return;
    };
    *log.1.entry(key).or_default() += u64::from(frames);
    if log.0.is_some_and(|t| t.elapsed().as_millis() < ms) {
        return;
    }
    log.0 = Some(Instant::now());
    for (&(connection, stream), &frames) in &log.1 {
        tracing::info!(
            connection = format_args!("{connection:#x}"),
            stream,
            frames,
            "Opus stream position"
        );
    }
}

/// Decodes one Opus packet into `pcm`, returning the requested frame slice
/// (`first_frame..`, at most `max_frames` frames), or `None` on a bad packet.
fn decode_into_scratch<'a>(
    decoder: &mut OpusDecoder,
    packet: &[u8],
    pcm: &'a mut Vec<f32>,
    first_frame: u32,
    max_frames: usize,
) -> Option<&'a [f32]> {
    let channels = decoder.channels();
    let needed = MAX_FRAMES * channels;
    if pcm.len() < needed {
        pcm.resize(needed, 0.0);
    }
    let decoded = decoder.decode(packet, MAX_FRAMES, &mut pcm[..needed]).ok()?;
    let first = (first_frame as usize).min(decoded);
    let count = (decoded - first).min(max_frames);
    Some(&pcm[first * channels..(first + count) * channels])
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(
    decoder: &mut OpusDecoder,
    options: u32,
    command: &Process,
    pcm: &mut Vec<f32>,
    result: &mut ApuResult,
) {
    let channels = decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    let max_frames = (command.frame_count as usize).min(output_length as usize / (4 * channels));
    let Some(kept) = decode_into_scratch(decoder, packet, pcm, command.first_frame, max_frames) else {
        result.error = BAD_PACKET;
        return;
    };
    let frames = kept.len() / channels;
    let bytes = kept.len() * 4;
    if bytes > 0 {
        if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
            // SAFETY: `output` is non-null and holds at least `bytes <= output_length` bytes;
            // writing raw bytes avoids requiring 4-byte alignment on the title's `*mut u8`.
            let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
            let (left, right) = out.split_at_mut(frames * 4);
            let (left, _) = left.as_chunks_mut::<4>();
            let (right, _) = right.as_chunks_mut::<4>();
            for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
                left[i] = frame[0].to_le_bytes();
                right[i] = frame[1].to_le_bytes();
            }
        } else {
            // SAFETY: on little-endian hosts, `kept` bytes match IEEE-754 LE f32
            // layout; `copy_nonoverlapping` accepts unaligned `output`.
            #[cfg(target_endian = "little")]
            unsafe {
                std::ptr::copy_nonoverlapping(kept.as_ptr().cast::<u8>(), output, bytes);
            }
            #[cfg(not(target_endian = "little"))]
            {
                let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
                for (dst, &sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(kept) {
                    *dst = sample.to_le_bytes();
                }
            }
        }
    }
    result.frames = frames as u32;
    result.output_length = bytes as u32;
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut control = lock_mutex(&unsafe { &*handle }.inner.control);
    let Some(result) = control.ready.pop_front() else {
        return PENDING_RESULTS;
    };
    let stream = result.id.stream as usize;
    control.queued[stream] -= 1;
    control.dequeued = control.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let control = lock_mutex(&unsafe { &*handle }.inner.control);
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(control.dequeued) };
    }
    control.ready.len() as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    #[test]
    fn the_converter_follows_its_pitch() {
        // Pitch 1: the input as it is (behind by the one frame it needs).
        let mut c = Converter::new(1, 1.0);
        c.input.extend((0..100).map(|i| i as f32));
        assert_eq!(c.run(1.0, 0.0), 99);
        assert_eq!(c.output.iter().copied().collect::<Vec<_>>(), (0..99).map(|i| i as f32).collect::<Vec<_>>());
        // Pitch 2: every other frame; half as many.
        let mut c = Converter::new(2, 2.0);
        c.input.extend((0..200).flat_map(|i| [i as f32, -(i as f32)]));
        c.run(2.0, 0.0);
        assert_eq!(c.output.len() / 2, 100);
        assert_eq!((c.output[2], c.output[3]), (2.0, -2.0));
        // Pitch 0.5: between frames, twice as many.
        let mut c = Converter::new(1, 0.5);
        c.input.extend([0.0, 1.0, 2.0]);
        c.run(0.5, 0.0);
        assert_eq!(c.output.iter().copied().collect::<Vec<_>>(), [0.0, 0.5, 1.0, 1.5]);
        // A ramp moves the pitch by its rate per output frame, up to the target.
        let mut c = Converter::new(1, 1.0);
        c.input.extend(std::iter::repeat_n(0.0, 50));
        c.run(1.5, 0.01);
        assert!((c.pitch - 1.4).abs() < 0.02 || c.pitch == 1.5, "{}", c.pitch);
        c.input.extend(std::iter::repeat_n(0.0, 500));
        c.run(1.5, 0.01);
        assert_eq!(c.pitch, 1.5);
        // Pitches outside 1/8 to 8 are taken to the nearest.
        assert_eq!(Converter::new(1, 20.0).pitch, 8.0);
    }

    fn connect(process: u32, chunk: u32, options: u32) -> (*mut Connection, *mut u8) {
        let input = ConnectInput { process, streams: 2, commands_per_stream: 4, memory: 0x4_0000, frames_per_output: chunk, options };
        let mut output = ConnectOutput { memory: std::ptr::null_mut(), result_event: std::ptr::null_mut() };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        (handle, output.memory.cast())
    }

    fn dequeue_blocking(handle: *mut Connection) -> ApuResult {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        loop {
            let hr = XApuDequeueResult(handle, result.as_mut_ptr());
            if hr == S_OK {
                // SAFETY: written above.
                return unsafe { result.assume_init() };
            }
            assert_eq!(hr, PENDING_RESULTS, "unexpected dequeue error {hr:#x}");
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for XApuDequeueResult"
            );
            std::thread::yield_now();
        }
    }

    fn wait_result_count(handle: *mut Connection, expected: u32) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while XApuGetResultCount(handle, std::ptr::null_mut()) < expected {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for {expected} XAPU results"
            );
            std::thread::yield_now();
        }
    }

    fn run(handle: *mut Connection, command: *const CommandId) -> ApuResult {
        assert_eq!(XApuEnqueueCommand(handle, command, std::ptr::null_mut()), S_OK);
        dequeue_blocking(handle)
    }

    fn activate(stream: u32, channels: u32, pitch: f32) -> Activate {
        Activate {
            id: id(ACTIVATE, stream),
            channels,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: pitch,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        }
    }

    /// Float PCM converted at pitch 1 comes out in whole outputs of the
    /// connection's size, the rest kept; `Flush` gives out what there is.
    #[test]
    fn pcm_converts_in_whole_outputs() {
        // A converting kind needs an output size; decoding alone has none.
        let bad = ConnectInput { process: CONVERT_PCM, streams: 1, commands_per_stream: 1, memory: 0x1000, frames_per_output: 300, options: 0 };
        let mut out = ConnectOutput { memory: std::ptr::null_mut(), result_event: std::ptr::null_mut() };
        let mut h = std::ptr::null_mut();
        assert_eq!(XApuConnect(&bad, &mut out, &mut h), E_INVALIDARG);

        for deinterleaved in [false, true] {
            let options = if deinterleaved { DEINTERLEAVED_OUTPUT } else { 0 };
            let (handle, base) = connect(CONVERT_PCM, 256, options);
            let start = activate(0, 2, 1.0);
            let error = run(handle, (&raw const start).cast()).error;
            assert_eq!(error, S_OK);
            // 200 stereo frames: left counts up, right down.
            let frames = 200usize;
            let samples: Vec<f32> = (0..frames).flat_map(|i| [i as f32, -(i as f32)]).collect();
            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(samples.as_ptr().cast::<u8>(), base, samples.len() * 4) };
            let mut command = Process {
                id: id(PROCESS, 0),
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: frames as u32,
                input_length: (samples.len() * 4) as u32,
                input: base,
                output_length: 256 * 2 * 4,
                output: base.wrapping_add(0x1_0000),
            };
            // 199 converted: less than an output, kept.
            let first = run(handle, (&raw const command).cast());
            let (error, given, state, data) = (first.error, first.frames, first.state, first.state_data);
            assert_eq!((error, given, state & NEED_MORE_INPUT), (S_OK, 0, NEED_MORE_INPUT));
            assert_eq!(data & 0xffff, 199, "converted and kept");
            // 399 converted: one output of 256 frames, 143 kept.
            let second = run(handle, (&raw const command).cast());
            let (given, state, data) = (second.frames, second.state, second.state_data);
            assert_eq!((given, state & OUTPUT_READY), (256, OUTPUT_READY));
            assert_eq!(data & 0xffff, 143);
            // SAFETY: the output just written.
            let pcm = unsafe { std::slice::from_raw_parts(base.wrapping_add(0x1_0000).cast::<f32>(), 512) };
            let frame = |i: usize| if deinterleaved { (pcm[i], pcm[256 + i]) } else { (pcm[2 * i], pcm[2 * i + 1]) };
            for i in [0, 1, 199, 200, 255] {
                assert_eq!(frame(i), ((i % 200) as f32, -((i % 200) as f32)), "frame {i}");
            }
            // Flush: the 143 kept (and what this command adds) at once.
            command.id.options = FLUSH;
            command.input_length = 0;
            let flushed = run(handle, (&raw const command).cast());
            let given = flushed.frames;
            assert_eq!(given, 143);
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    /// Opus decoded and converted at pitch 2: half the frames, in outputs.
    #[test]
    fn decoded_opus_converts_at_its_pitch() {
        let tone: Vec<f32> = (0..960).map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5).collect();
        let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        let (handle, base) = connect(DECODE_CONVERT_OPUS, 480, 0);
        let start = activate(1, 1, 2.0);
        let error = run(handle, (&raw const start).cast()).error;
        assert_eq!(error, S_OK);
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let command = Process {
            id: id(PROCESS, 1),
            pitch_ramp: 0.0,
            target_pitch: 2.0,
            first_frame: 0,
            frame_count: u32::MAX,
            input_length: n as u32,
            input: base,
            output_length: 480 * 4,
            output: base.wrapping_add(0x1_0000),
        };
        // 960 frames at pitch 2: 480 out, one whole output.
        let result = run(handle, (&raw const command).cast());
        let (error, frames, pitch) = (result.error, result.frames, result.pitch);
        assert_eq!((error, frames, pitch), (S_OK, 480, 2.0));
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn decode_convert_opus_drains_and_flushes_empty_input_without_plc() {
        let tone: Vec<f32> = (0..960)
            .map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        let (handle, base) = connect(DECODE_CONVERT_OPUS, 256, 0);
        let start = activate(1, 1, 1.0);
        let error = run(handle, (&raw const start).cast()).error;
        assert_eq!(error, S_OK);
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let mut command = Process {
            id: id(PROCESS, 1),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: u32::MAX,
            input_length: n as u32,
            input: base,
            output_length: 256 * 4,
            output: base.wrapping_add(0x1_0000),
        };
        // First call decodes 960 frames: emits 256, keeps 703 (1 frame held for interpolation).
        let first = run(handle, (&raw const command).cast());
        let (error, frames, state, kept_after_first) = (
            first.error,
            first.frames,
            first.state,
            (first.state_data & 0xffff) as u32,
        );
        assert_eq!((error, frames), (S_OK, 256));
        assert_ne!(state & MORE_OUTPUT_AVAILABLE, 0);
        assert!(kept_after_first >= 512, "expected multiple buffered chunks, got {kept_after_first}");

        // Drain with null input and `input_length == 0` must succeed without `E_INVALIDARG` or PLC.
        command.input = std::ptr::null();
        command.input_length = 0;
        let drain_null = run(handle, (&raw const command).cast());
        let (error, frames, kept_after_second) = (
            drain_null.error,
            drain_null.frames,
            (drain_null.state_data & 0xffff) as u32,
        );
        assert_eq!((error, frames), (S_OK, 256));
        assert_eq!(kept_after_second, kept_after_first - 256);

        // Drain with non-null input and `input_length == 0` must NOT invoke Opus PLC.
        command.input = base;
        let drain_empty = run(handle, (&raw const command).cast());
        let (error, frames, kept_after_third) = (
            drain_empty.error,
            drain_empty.frames,
            (drain_empty.state_data & 0xffff) as u32,
        );
        assert_eq!((error, frames), (S_OK, 256));
        assert_eq!(kept_after_third, kept_after_second - 256);

        // FLUSH with null empty input drains the exact tail and leaves 0 buffered frames.
        command.id.options = FLUSH;
        command.input = std::ptr::null();
        let flushed = run(handle, (&raw const command).cast());
        let (error, frames, left) = (
            flushed.error,
            flushed.frames,
            (flushed.state_data & 0xffff) as u32,
        );
        assert_eq!((error, frames, left), (S_OK, kept_after_third, 0));

        // Non-zero length with null input is still rejected.
        command.id.options = 0;
        command.input_length = 4;
        let bad = run(handle, (&raw const command).cast());
        assert_eq!({ bad.error }, E_INVALIDARG);

        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        // 256 mono/stereo streams, two commands each, as the title connects.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 256,
            commands_per_stream: 2,
            memory: 0x10_4000,
            frames_per_output: 0,
            options: 1,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();

        let activate = Activate {
            id: id(ACTIVATE, 3),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        // A 20 ms stereo packet of a 440 Hz tone.
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let process = Process {
            id: id(PROCESS, 3),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 0xf00 * 2,
            output: base.wrapping_add(0x14000),
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        // Two results queued for stream 3: its queue is full.
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        wait_result_count(handle, 2);
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

        let first = dequeue_blocking(handle);
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        let decoded = dequeue_blocking(handle);
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        // A process on a stream that was never activated fails in its result.
        let mut stray = process;
        stray.id.stream = 4;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            S_OK
        );
        let error = dequeue_blocking(handle).error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn decodes_into_unaligned_output_interleaved_and_deinterleaved() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| {
                let phase = (i / 2) as f32 * std::f32::consts::TAU / 48_000.0;
                if i % 2 == 0 {
                    (phase * 440.0).sin() * 0.5
                } else {
                    (phase * 880.0).sin() * 0.25
                }
            })
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        for (options, deinterleaved) in [(0u32, false), (DEINTERLEAVED_OUTPUT, true)] {
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: 4,
                commands_per_stream: 4,
                memory: 0x4_0000,
                frames_per_output: 0,
                options,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
            let base = output.memory.cast::<u8>();

            // Invalid channel counts fail cleanly without activating the stream.
            for bad_channels in [0u32, 3, u32::MAX] {
                let bad = Activate {
                    id: id(ACTIVATE, 0),
                    channels: bad_channels,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                let err = run(handle, (&raw const bad).cast()).error;
                assert_eq!(err, E_INVALIDARG, "channels={bad_channels}");
            }

            // Activate two identical stereo decoders so aligned and unaligned outputs match bit-for-bit.
            for stream in [0u32, 1] {
                let activate = Activate {
                    id: id(ACTIVATE, stream),
                    channels: 2,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                let err = run(handle, (&raw const activate).cast()).error;
                assert_eq!(err, S_OK);
            }

            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
            let aligned_out = base.wrapping_add(0x10000);
            let unaligned_out = base.wrapping_add(0x20001); // 1 mod 4: misaligned for f32

            for (stream, out_ptr, frame_count) in [
                (0u32, aligned_out, 960u32),
                (1u32, unaligned_out, 960u32),
                (1u32, base.wrapping_add(0x30003), 0u32), // zero frames at misaligned ptr
            ] {
                let proc_cmd = Process {
                    id: id(PROCESS, stream),
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: 0,
                    frame_count,
                    input_length: n as u32,
                    input: base,
                    output_length: 960 * 8,
                    output: out_ptr,
                };
                let decoded = run(handle, (&raw const proc_cmd).cast());
                let (err, frames, len) = (decoded.error, decoded.frames, decoded.output_length);
                assert_eq!((err, frames, len), (S_OK, frame_count, frame_count * 8));
            }

            // SAFETY: both output regions are inside connection memory and hold 960 * 8 bytes.
            let (aligned_bytes, unaligned_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(aligned_out, 960 * 8),
                    std::slice::from_raw_parts(unaligned_out, 960 * 8),
                )
            };
            assert_eq!(
                unaligned_bytes, aligned_bytes,
                "unaligned output must match aligned output (deinterleaved={deinterleaved})"
            );
            let samples: Vec<f32> = unaligned_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let energy: f32 = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
            assert!(
                energy > 0.01,
                "expected decoded tone (deinterleaved={deinterleaved}), energy={energy}"
            );
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    #[test]
    fn parallel_multi_stream_decode_preserves_order_and_output() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        const STREAMS: usize = 32;
        const OUT_STRIDE: usize = 960 * 8;
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: STREAMS as u32,
            commands_per_stream: 4,
            memory: (0x1000 + STREAMS * OUT_STRIDE) as u32,
            frames_per_output: 0,
            options: 0,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();
        // SAFETY: inside connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };

        for s in 0..STREAMS {
            let mut act = activate(s as u32, 2, 1.0);
            act.id.sequence = s as u32;
            assert_eq!(XApuEnqueueCommand(handle, (&raw const act).cast(), std::ptr::null_mut()), S_OK);
        }
        for s in 0..STREAMS {
            let proc_cmd = Process {
                id: CommandId {
                    kind: PROCESS,
                    stream: s as u32,
                    sequence: (100 + s) as u32,
                    options: 0,
                    context: s as u64,
                },
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: 960,
                input_length: n as u32,
                input: base,
                output_length: OUT_STRIDE as u32,
                output: base.wrapping_add(0x1000 + s * OUT_STRIDE),
            };
            assert_eq!(XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), std::ptr::null_mut()), S_OK);
        }

        for s in 0..STREAMS {
            let res = dequeue_blocking(handle);
            let (kind, stream, seq, err) = (res.id.kind, res.id.stream, res.id.sequence, res.error);
            assert_eq!((kind, stream, seq, err), (ACTIVATE, s as u32, s as u32, S_OK));
        }
        for s in 0..STREAMS {
            let res = dequeue_blocking(handle);
            let (kind, stream, seq, err, frames) =
                (res.id.kind, res.id.stream, res.id.sequence, res.error, res.frames);
            assert_eq!((kind, stream, seq, err, frames), (PROCESS, s as u32, (100 + s) as u32, S_OK, 960));
        }
        // SAFETY: all 32 streams decoded identical packets into separate slices.
        let reference = unsafe { std::slice::from_raw_parts(base.wrapping_add(0x1000), OUT_STRIDE) };
        for s in 1..STREAMS {
            let other = unsafe { std::slice::from_raw_parts(base.wrapping_add(0x1000 + s * OUT_STRIDE), OUT_STRIDE) };
            assert_eq!(other, reference, "stream {s} output mismatch");
        }
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn disconnect_drains_queued_commands_before_exiting() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        const STREAMS: usize = 16;
        const PROCS_PER_STREAM: usize = 3;
        const OUT_STRIDE: usize = 960 * 8;
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: STREAMS as u32,
            commands_per_stream: (1 + PROCS_PER_STREAM) as u32,
            memory: (0x1000 + STREAMS * OUT_STRIDE) as u32,
            frames_per_output: 0,
            options: 0,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();
        // SAFETY: inside connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };

        // Keep an `Arc` handle to inspect worker state and gate execution so
        // `sched.shutdown = true` is deterministically set while work is queued.
        // SAFETY: `handle` is live until `XApuDisconnect` below.
        let inner = Arc::clone(&unsafe { &*handle }.inner);
        *lock_mutex(&inner.pause_gate.0) = true;

        let mut expected_seq = 0u32;
        for s in 0..STREAMS {
            let mut act = activate(s as u32, 2, 1.0);
            act.id.sequence = expected_seq;
            expected_seq += 1;
            assert_eq!(
                XApuEnqueueCommand(handle, (&raw const act).cast(), std::ptr::null_mut()),
                S_OK
            );
            for _ in 0..PROCS_PER_STREAM {
                let proc_cmd = Process {
                    id: CommandId {
                        kind: PROCESS,
                        stream: s as u32,
                        sequence: expected_seq,
                        options: 0,
                        context: u64::from(expected_seq),
                    },
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: 0,
                    frame_count: 960,
                    input_length: n as u32,
                    input: base,
                    output_length: OUT_STRIDE as u32,
                    output: base.wrapping_add(0x1000 + s * OUT_STRIDE),
                };
                expected_seq += 1;
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), std::ptr::null_mut()),
                    S_OK
                );
            }
        }

        // Prove work is still queued in both `ready_streams` and per-stream
        // pending queues before disconnect sets `sched.shutdown`.
        assert_eq!(
            lock_mutex(&inner.control).next_publish,
            0,
            "workers must remain gated before shutdown"
        );
        assert!(
            !lock_mutex(&inner.sched).ready_streams.is_empty(),
            "ready_streams must be non-empty when shutdown is set"
        );
        assert!(
            inner.streams.iter().any(|s| !lock_mutex(&s.queue).pending.is_empty()),
            "per-stream pending queues must be non-empty when shutdown is set"
        );

        // Start `XApuDisconnect` on another thread, wait until it sets
        // `sched.shutdown = true`, then release the gate so workers must drain
        // all 64 commands after shutdown.
        let handle_addr = handle as usize;
        let disconnect = std::thread::spawn(move || XApuDisconnect(handle_addr as *mut Connection));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !lock_mutex(&inner.sched).shutdown {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for XApuDisconnect to set shutdown"
            );
            std::thread::yield_now();
        }
        *lock_mutex(&inner.pause_gate.0) = false;
        inner.pause_gate.1.notify_all();
        assert_eq!(disconnect.join().unwrap(), S_OK);

        let total = (STREAMS * (1 + PROCS_PER_STREAM)) as u64;
        let control = lock_mutex(&inner.control);
        assert_eq!(control.next_publish, total, "all accepted commands must publish");
        assert!(control.reorder.is_empty(), "reorder buffer must be empty after drain");
        assert_eq!(control.ready.len(), total as usize, "all results must be in ready queue");
        for (i, res) in control.ready.iter().enumerate() {
            let (seq, err, kind, frames) = (res.id.sequence, res.error, res.id.kind, res.frames);
            assert_eq!((seq, err), (i as u32, S_OK), "result {i} out of order or failed");
            if kind == PROCESS {
                assert_eq!(frames, 960, "result {i} should decode all 960 frames");
            }
        }
        drop(control);

        for (s, slot) in inner.streams.iter().enumerate() {
            let q = lock_mutex(&slot.queue);
            assert!(q.pending.is_empty(), "stream {s} still has pending work");
            assert!(!q.running, "stream {s} still marked running");
        }
        let sched = lock_mutex(&inner.sched);
        assert!(sched.ready_streams.is_empty(), "scheduler queue must be empty");
    }

    #[test]
    fn converter_compacts_input_lazily_and_reuses_capacity() {
        let mut conv = Converter::new(2, 1.0);
        for f in 0..8 {
            conv.input.push(f as f32);
            conv.input.push(-(f as f32));
        }
        let cap_before = conv.input.capacity();
        // Advance halfway: input_head < len / 2 until consumed >= len / 2.
        let used = conv.run(1.0, 0.0);
        assert_eq!(used, 7);
        assert_eq!(conv.input_head, 0, ">= half consumed should trigger compaction");
        assert_eq!(conv.input_frames(), 1);
        assert_eq!(&conv.input, &[7.0, -7.0]);
        assert_eq!(conv.input.capacity(), cap_before);

        // Append lots so remaining keeps input_head < half, then check output consistency.
        for f in 8..20 {
            conv.input.push(f as f32);
            conv.input.push(-(f as f32));
        }
        conv.input_head = 0;
        // Consume only 2 of 13 frames by temporarily checking compact_input threshold directly.
        conv.input_head = 4; // 4 < 26 / 2
        conv.compact_input();
        assert_eq!(conv.input_head, 4, "prefix under half stays unshifted");
        assert_eq!(conv.input_frames(), 11);

        conv.reset();
        assert_eq!(conv.input_head, 0);
        assert_eq!(conv.input_frames(), 0);
        assert!(conv.output.is_empty());
    }

    #[test]
    fn decode_into_scratch_reuses_buffer_without_shrinking() {
        let tone: Vec<f32> = (0..960)
            .map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        let mut decoder = OpusDecoder::new(48_000, 1).unwrap();
        let mut scratch = Vec::new();
        let first_len = decode_into_scratch(&mut decoder, &packet[..n], &mut scratch, 0, 960)
            .expect("first decode")
            .len();
        assert_eq!(first_len, 960);
        let cap = scratch.capacity();
        let ptr = scratch.as_ptr();
        assert!(cap >= MAX_FRAMES);

        let second = decode_into_scratch(&mut decoder, &packet[..n], &mut scratch, 10, 100)
            .expect("second decode");
        assert_eq!(second.len(), 100);
        assert_eq!(scratch.capacity(), cap);
        assert_eq!(scratch.as_ptr(), ptr, "scratch buffer should be reused in place");
    }

    #[test]
    fn concurrent_enqueues_preserve_per_stream_fifo_order() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        const OUT_STRIDE: usize = 960 * 8;
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 4,
            commands_per_stream: 4,
            memory: (0x1000 + 4 * OUT_STRIDE) as u32,
            frames_per_output: 0,
            options: 0,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();
        // SAFETY: inside connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };

        // SAFETY: `handle` stays live until `XApuDisconnect` below.
        let inner = Arc::clone(&unsafe { &*handle }.inner);

        struct Handshake {
            p1_has_ticket: bool,
            p2_reached_enqueue: bool,
            p2_saw_control_locked: bool,
            p2_completed_enqueue: bool,
        }

        let install_handshake = |inner: &Arc<Inner>, p1_ticket: u64, p2_seq: u32| {
            let gate = Arc::new((
                Mutex::new(Handshake {
                    p1_has_ticket: false,
                    p2_reached_enqueue: false,
                    p2_saw_control_locked: false,
                    p2_completed_enqueue: false,
                }),
                Condvar::new(),
            ));

            // Producer 2 runs this hook right before acquiring `inner.control`.
            // It proves Producer 2 reached the enqueue attempt while Producer 1
            // is paused inside the critical section, and checks non-blockingly
            // that `inner.control` is still held by Producer 1.
            let before_gate = Arc::clone(&gate);
            let before_inner = Arc::clone(inner);
            *lock_mutex(&inner.before_enqueue_hook) = Some(Arc::new(move |id| {
                if id.sequence == p2_seq {
                    let control_locked =
                        matches!(before_inner.control.try_lock(), Err(std::sync::TryLockError::WouldBlock));
                    let (lock, cv) = &*before_gate;
                    let mut state = lock_mutex(lock);
                    state.p2_saw_control_locked = control_locked;
                    state.p2_reached_enqueue = true;
                    cv.notify_all();
                }
            }));

            // Producer 1 pauses after ticket assignment and before queue push
            // until Producer 2 has explicitly signaled arrival at the enqueue
            // path (no fixed sleep as proof of ordering).
            let after_gate = Arc::clone(&gate);
            *lock_mutex(&inner.after_ticket_hook) = Some(Arc::new(move |ticket| {
                if ticket == p1_ticket {
                    let (lock, cv) = &*after_gate;
                    let mut state = lock_mutex(lock);
                    state.p1_has_ticket = true;
                    cv.notify_all();
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                    while !state.p2_reached_enqueue {
                        let rest = deadline.saturating_duration_since(std::time::Instant::now());
                        if rest.is_zero() {
                            break;
                        }
                        let (guard, _) = cv.wait_timeout(state, rest).unwrap_or_else(|e| e.into_inner());
                        state = guard;
                    }
                    assert!(
                        state.p2_reached_enqueue,
                        "timed out waiting for producer 2 (seq {p2_seq}) to reach XApuEnqueueCommand"
                    );
                    assert!(
                        state.p2_saw_control_locked,
                        "producer 2 (seq {p2_seq}) observed `control` unlocked before producer 1 pushed ticket {p1_ticket}"
                    );
                    assert!(
                        !state.p2_completed_enqueue,
                        "producer 2 (seq {p2_seq}) completed enqueue before producer 1 pushed ticket {p1_ticket}"
                    );
                }
            }));

            gate
        };

        let clear_handshake = |inner: &Arc<Inner>| {
            *lock_mutex(&inner.before_enqueue_hook) = None;
            *lock_mutex(&inner.after_ticket_hook) = None;
        };

        let handle_addr = handle as usize;
        let base_addr = base as usize;

        // Case 1: Producer 1 enqueues ACTIVATE (ticket 0) on stream 0 and pauses
        // between ticket assignment and queue push until Producer 2 explicitly
        // reaches `XApuEnqueueCommand` for PROCESS on stream 0. If `control`
        // were released before the queue push, Producer 2 would observe it
        // unlocked and could push PROCESS ahead of ACTIVATE (`INVALID_STREAM`).
        let gate1 = install_handshake(&inner, 0, 2);
        let p2_gate1 = Arc::clone(&gate1);
        let p2 = std::thread::spawn(move || {
            let (lock, cv) = &*p2_gate1;
            let mut state = lock_mutex(lock);
            while !state.p1_has_ticket {
                state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            drop(state);
            let proc_cmd = Process {
                id: CommandId {
                    kind: PROCESS,
                    stream: 0,
                    sequence: 2,
                    options: 0,
                    context: 2,
                },
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: 960,
                input_length: n as u32,
                input: base_addr as *const u8,
                output_length: OUT_STRIDE as u32,
                output: (base_addr + 0x1000) as *mut u8,
            };
            let mut p2_total = 0u32;
            assert_eq!(
                XApuEnqueueCommand(
                    handle_addr as *mut Connection,
                    (&raw const proc_cmd).cast(),
                    &mut p2_total,
                ),
                S_OK
            );
            let mut state = lock_mutex(lock);
            state.p2_completed_enqueue = true;
            cv.notify_all();
            p2_total
        });

        let mut act = activate(0, 2, 1.0);
        act.id.sequence = 1;
        let mut p1_total = 0u32;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const act).cast(), &mut p1_total),
            S_OK
        );
        let p2_total = p2.join().unwrap();
        clear_handshake(&inner);
        assert_eq!((p1_total, p2_total), (1, 2));
        {
            let state = lock_mutex(&gate1.0);
            assert!(state.p2_reached_enqueue && state.p2_saw_control_locked && state.p2_completed_enqueue);
        }

        let r0 = dequeue_blocking(handle);
        let r1 = dequeue_blocking(handle);
        let (k0, e0, s0) = (r0.id.kind, r0.error, r0.id.sequence);
        let (k1, e1, s1, f1) = (r1.id.kind, r1.error, r1.id.sequence, r1.frames);
        assert_eq!((k0, e0, s0), (ACTIVATE, S_OK, 1));
        assert_eq!((k1, e1, s1, f1), (PROCESS, S_OK, 2, 960));

        // Case 2: On the now-active stream 0, Producer 1 enqueues PROCESS
        // (ticket 2) and waits for Producer 2 to reach `XApuEnqueueCommand` for
        // DEACTIVATE before releasing the critical section. PROCESS must
        // execute before DEACTIVATE rather than failing with `INVALID_STREAM`.
        let gate2 = install_handshake(&inner, 2, 4);
        let p2_gate2 = Arc::clone(&gate2);
        let p2 = std::thread::spawn(move || {
            let (lock, cv) = &*p2_gate2;
            let mut state = lock_mutex(lock);
            while !state.p1_has_ticket {
                state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            drop(state);
            let deact = CommandId {
                kind: DEACTIVATE,
                stream: 0,
                sequence: 4,
                options: 0,
                context: 4,
            };
            let mut p2_total = 0u32;
            assert_eq!(
                XApuEnqueueCommand(
                    handle_addr as *mut Connection,
                    &raw const deact,
                    &mut p2_total,
                ),
                S_OK
            );
            let mut state = lock_mutex(lock);
            state.p2_completed_enqueue = true;
            cv.notify_all();
            p2_total
        });

        let proc_cmd = Process {
            id: CommandId {
                kind: PROCESS,
                stream: 0,
                sequence: 3,
                options: 0,
                context: 3,
            },
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: OUT_STRIDE as u32,
            output: base.wrapping_add(0x1000 + OUT_STRIDE),
        };
        let mut p1_total = 0u32;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), &mut p1_total),
            S_OK
        );
        let p2_total = p2.join().unwrap();
        clear_handshake(&inner);
        assert_eq!((p1_total, p2_total), (3, 4));
        {
            let state = lock_mutex(&gate2.0);
            assert!(state.p2_reached_enqueue && state.p2_saw_control_locked && state.p2_completed_enqueue);
        }

        let r2 = dequeue_blocking(handle);
        let r3 = dequeue_blocking(handle);
        let (k2, e2, s2, f2) = (r2.id.kind, r2.error, r2.id.sequence, r2.frames);
        let (k3, e3, s3) = (r3.id.kind, r3.error, r3.id.sequence);
        assert_eq!((k2, e2, s2, f2), (PROCESS, S_OK, 3, 960));
        assert_eq!((k3, e3, s3), (DEACTIVATE, S_OK, 4));

        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn panicking_worker_command_publishes_error_and_subsequent_commands_drain() {
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 4,
            commands_per_stream: 8,
            memory: 0x4000,
            frames_per_output: 0,
            options: 0,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);

        // Inject a panic on ticket 1 (the second command); tickets 0, 2, 3 must still succeed
        // and publish in exact ticket order without stalling `next_publish` / `reorder`.
        let inner = unsafe { Arc::clone(&(*handle).inner) };
        *lock_mutex(&inner.before_execute_hook) = Some(Arc::new(|ticket| {
            if ticket == 1 {
                panic!("simulated opus decode panic");
            }
        }));

        for (seq, stream) in [(10u32, 0u32), (11, 1), (12, 1), (13, 2)] {
            let cmd = CommandId {
                kind: NOTIFY,
                stream,
                sequence: seq,
                options: 0,
                context: u64::from(seq),
            };
            let mut total = 0u32;
            assert_eq!(XApuEnqueueCommand(handle, &cmd, &mut total), S_OK);
        }

        let r0 = dequeue_blocking(handle);
        let r1 = dequeue_blocking(handle);
        let r2 = dequeue_blocking(handle);
        let r3 = dequeue_blocking(handle);

        let (s0, e0) = (r0.id.sequence, r0.error);
        let (s1, e1) = (r1.id.sequence, r1.error);
        let (s2, e2) = (r2.id.sequence, r2.error);
        let (s3, e3) = (r3.id.sequence, r3.error);
        assert_eq!((s0, e0), (10, S_OK));
        assert_eq!((s1, e1), (11, E_FAIL), "panicking ticket must publish E_FAIL");
        assert_eq!((s2, e2), (12, S_OK), "following command on the same stream must still drain");
        assert_eq!((s3, e3), (13, S_OK), "following command on another stream must not stall behind reorder");

        *lock_mutex(&inner.before_execute_hook) = None;
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn async_audio_kill_switch_and_synchronous_fallback_work() {
        assert!(parse_async_audio(None));
        assert!(parse_async_audio(Some("1")));
        assert!(parse_async_audio(Some("on")));
        assert!(!parse_async_audio(Some("0")));
        assert!(!parse_async_audio(Some(" off ")));
        assert!(!parse_async_audio(Some("FALSE")));
        assert!(!parse_async_audio(Some("no")));

        assert_eq!(worker_count_for(12, 8, false), 0);
        assert_eq!(worker_count_for(8, 8, true), 2);
        assert_eq!(worker_count_for(12, 8, true), 4);

        // Simulate `LARP_AUDIO_ASYNC=0` by running a connection with `has_workers = false`
        // and verifying commands execute inline and are immediately dequeuable.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 2,
            commands_per_stream: 4,
            memory: 0x2000,
            frames_per_output: 0,
            options: 0,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        // Stop worker threads and flip to synchronous mode to test the inline path deterministically.
        unsafe {
            let conn = &mut *handle;
            {
                let mut sched = lock_mutex(&conn.inner.sched);
                sched.shutdown = true;
            }
            conn.inner.work_cv.notify_all();
            for w in conn.workers.drain(..) {
                let _ = w.join();
            }
            conn.has_workers = false;
        }
        let cmd = CommandId {
            kind: NOTIFY,
            stream: 0,
            sequence: 77,
            options: 0,
            context: 99,
        };
        let mut total = 0u32;
        assert_eq!(XApuEnqueueCommand(handle, &cmd, &mut total), S_OK);
        assert_eq!(total, 1);

        let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
        let res = unsafe { res.assume_init() };
        let (seq, err) = (res.id.sequence, res.error);
        assert_eq!((seq, err), (77, S_OK));

        assert_eq!(XApuDisconnect(handle), S_OK);
    }
}

/// Sizes and offsets as the console lays them out.
#[cfg(test)]
mod abi {
    use super::*;

    #[test]
    fn layouts_match_the_console() {
        assert_layout!(ConnectInput, 24, {
            process: 0, streams: 4, commands_per_stream: 8, memory: 12, frames_per_output: 16, options: 20,
        });
        assert_layout!(ConnectOutput, 16, { memory: 0, result_event: 8 });
        assert_layout!(CommandId, 24, { kind: 0, stream: 4, sequence: 8, options: 12, context: 16 });
        assert_layout!(Activate, 56, {
            id: 0, channels: 24, init_length: 28, init: 32, start_pitch: 40, processing_length: 44,
            processing: 48,
        });
        assert_layout!(Process, 64, {
            id: 0, pitch_ramp: 24, target_pitch: 28, first_frame: 32, frame_count: 36,
            input_length: 40, input: 44, output_length: 52, output: 56,
        });
        assert_layout!(ApuResult, 80, {
            id: 0, state: 24, state_data: 28, usec: 36, error: 44, frames: 48, output_length: 52,
            output: 56, pitch: 64, input_length: 68, input: 72,
        });
    }
}
