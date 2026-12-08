//! Direct 1:1 mouse camera (`LARP_MOUSE_CAMERA=direct`, default on when MnK is
//! active), for build 1.0.2.1 (RVAs from the preferred base `0x140000000`). Set
//! `LARP_MOUSE_CAMERA=stick` (or `0`/`off`) to restore emulated right-stick
//! camera control (`gameinput::mouse`).
//!
//! Ported from Darner (`crates/darner-hle/src/mousehook.rs`, GPL-3.0,
//! TrustNo1, git.gtahub.st/trustno1/Darner): the look hook and the radial
//! wheel check.
//!
//! Hooks `look_pull` (`0x140e4e3d0`), the one consumer that fills the
//! `LookInputBlock` `(dHeading, dPitch)` radian deltas for both of the
//! title's look cameras. When it returns, the raw mouse motion since the last
//! call, times the sensitivity and the title's own zoom scale (`[block +
//! 0x30]`, `[block + 0x34]`), is added to the deltas `[block + 0x00]`
//! (heading) and `[block + 0x04]` (pitch): no stick, no dead zone, no
//! smoothing, no acceleration. While the weapon / radio wheel is open, or
//! the title has not asked for the camera lately (menus, the map), the mouse
//! goes to the right stick as before. Nothing is hooked unless the hook's
//! prologue matches that build's bytes.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

use larp_loader::callhook::{self, Regs};

use crate::modules::gameinput::mouse;

const PREFERRED: usize = 0x1_4000_0000;
const LOOK_PULL: usize = 0x00e4_e3d0;
const LOOK_PULL_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

const ENGINE_TIME_MS: usize = 0x0abb_ef40;
const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
const USER_PAUSE: usize = 0x0abb_e2e0;
const MENU_PAUSE: usize = 0x0abb_e2e1;
const SYS_PAUSE: usize = 0x0744_6278;
const LOCAL_PLAYER: usize = 0x0ab5_6e38;
const UI_HUD_MGR: usize = 0x0999_abd8;
const HUD_STD_STATE_VFN: usize = 0x04df_8430;

const HUD_QUICK_SELECT: u32 = 0x2c79_0e9c; // joaat("hud_quick_select"): weapon / equipment / radio wheel
const HUD_PAUSE_MENU: u32 = 0x01c4_6ad2; // joaat("pause_menu")
const HUD_SHOP_MENU: u32 = 0x4ce0_2008; // joaat("shop_menu")

/// Radians per mouse count at `sensitivity = 1.0` (Darner's default).
const DEFAULT_CAMERA_SENS: f32 = 0.0015;
/// The camera counts as live while the title asked for it this recently.
const LIVE_US: u64 = 100_000;
/// A second look camera that asks within this time gets the same motion.
const BLEND_US: u64 = 1_500;
/// Maximum age of the cached radial-wheel hint before falling back to a live HUD check.
const RADIAL_HINT_MAX_AGE_US: u64 = 50_000;

/// The image, once the look hook is in (0: not hooked).
static BASE: AtomicUsize = AtomicUsize::new(0);
static AFTER: AtomicUsize = AtomicUsize::new(0);
/// Cached radial-wheel flag refreshed on the 8 ms poll so `look_returned` avoids
/// walking the HUD table on the camera thread.
static RADIAL_WHEEL_CACHED: AtomicBool = AtomicBool::new(false);
static RADIAL_WHEEL_CACHED_US: AtomicU64 = AtomicU64::new(0);
/// Mouse counts not yet given to the camera.
static CAM_DX: AtomicI32 = AtomicI32::new(0);
static CAM_DY: AtomicI32 = AtomicI32::new(0);
/// When the title last asked for the camera (µs since [`START`]; 0: never).
static LAST_LOOK_US: AtomicU64 = AtomicU64::new(0);
/// `(block, when, dx, dy)` of the last hand-out, for the second camera.
static BLEND_LATCH: Mutex<(usize, u64, f32, f32)> = Mutex::new((0, 0, 0.0, 0.0));
/// When the title last pumped its window's messages (µs since [`START`]; 0: never seen): the
/// only place a mouse report reaches us, so the even hand-out dates the motion by it.
static PUMPED_US: AtomicU64 = AtomicU64::new(0);

/// The title pumped its window's messages (`PeekMessageA`).
pub fn pump_note() {
    PUMPED_US.store(now_us(), Ordering::Relaxed);
}
static START: LazyLock<Instant> = LazyLock::new(Instant::now);

fn parse_direct_camera(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => true,
        Some(v) if v.is_empty() => true,
        Some(v) => !matches!(v.as_str(), "0" | "off" | "false" | "no" | "stick" | "emulated"),
    }
}

/// Direct 1:1 mouse camera is on by default when mouse and keyboard are active,
/// unless opted out via `LARP_MOUSE_CAMERA=stick|0|off|false|emulated`.
static WANTED: LazyLock<bool> = LazyLock::new(|| {
    mouse::mnk_enabled() && parse_direct_camera(std::env::var("LARP_MOUSE_CAMERA").ok().as_deref())
});
/// Radians per count at `sensitivity = 1.0` (`LARP_MOUSE_CAMERA_SENS`).
static CAMERA_SENS: LazyLock<f32> = LazyLock::new(|| {
    std::env::var("LARP_MOUSE_CAMERA_SENS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && (0.00005..=0.05).contains(v))
        .unwrap_or(DEFAULT_CAMERA_SENS)
});

thread_local! {
    /// Calls of `look_pull` under way on this thread: `(real_ret, block)`.
    static LOOK_CALLS: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

fn now_us() -> u64 {
    START.elapsed().as_micros() as u64 + 1
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

/// The mapped image's size, from its headers.
fn image_size(base: usize) -> usize {
    // SAFETY: a mapped image keeps its headers: `e_lfanew` at 0x3c, and the
    // 64-bit optional header's `SizeOfImage` at NT headers + 0x50.
    unsafe {
        let nt = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((nt + 0x50) as *const u32).read_unaligned() as usize
    }
}

fn bytes(base: usize, rva: usize, n: usize) -> Vec<u8> {
    if rva.saturating_add(n) > image_size(base) {
        return Vec::new();
    }
    // SAFETY: inside the mapped image, whose headers gave its size.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, n) }.to_vec()
}

/// Whether the direct 1:1 mouse camera hook is installed (`LARP_MOUSE_CAMERA=direct`).
pub fn active() -> bool {
    BASE.load(Ordering::Acquire) != 0
}

/// Refreshes the cached radial-wheel state from the 8 ms input poll thread.
pub fn refresh_radial_wheel_cache() -> bool {
    let open = is_radial_wheel_active();
    RADIAL_WHEEL_CACHED.store(open, Ordering::Relaxed);
    RADIAL_WHEEL_CACHED_US.store(now_us(), Ordering::Release);
    open
}

fn cached_radial_wheel_active() -> bool {
    let last = RADIAL_WHEEL_CACHED_US.load(Ordering::Acquire);
    if last != 0 && now_us().saturating_sub(last) <= RADIAL_HINT_MAX_AGE_US {
        RADIAL_WHEEL_CACHED.load(Ordering::Relaxed)
    } else {
        is_radial_wheel_active()
    }
}

/// Raw mouse motion (counts), from `WM_INPUT` while the mouse is captured.
pub fn add_motion(dx: i32, dy: i32) {
    if BASE.load(Ordering::Relaxed) != 0 {
        CAM_DX.fetch_add(dx, Ordering::Relaxed);
        CAM_DY.fetch_add(dy, Ordering::Relaxed);
    }
}

/// Drops motion not yet given to the camera (the mouse was let go).
pub fn clear_motion() {
    CAM_DX.store(0, Ordering::Relaxed);
    CAM_DY.store(0, Ordering::Relaxed);
    let mut even = EVEN.lock().unwrap_or_else(|e| e.into_inner());
    if !even.lumps.is_empty() || even.carry != (0.0, 0.0) {
        even.lumps.clear();
        even.carry = (0.0, 0.0);
    }
}

/// Whether the mouse turns the camera directly now: the hook is in, the
/// title asked for the camera lately, and no weapon / radio wheel is open.
/// Otherwise the mouse goes to the right stick.
pub fn camera_live() -> bool {
    if BASE.load(Ordering::Relaxed) == 0 || mouse::right_stick_mouse_active() {
        return false;
    }
    let last = LAST_LOOK_US.load(Ordering::Relaxed);
    last != 0 && now_us().saturating_sub(last) < LIVE_US && !cached_radial_wheel_active()
}

/// How strongly the even hand-out's clock is pulled to where it should be, per ask.
const EVEN_PULL: f64 = 0.125;
/// How fast the even hand-out's delay shrinks again, in ask intervals per ask.
const EVEN_DELAY_DECAY: f64 = 0.02;
/// An ask interval this many times the smoothed one is a hitch, not the asks' pace.
const EVEN_LONG: f64 = 1.75;
/// Behind its place by this many ask intervals, the hand-out catches up at once.
const EVEN_BEHIND: f64 = 0.75;

/// The even hand-out of mouse motion (`LARP_MOUSE_CAMERA_EVEN`, on unless `0`).
///
/// Mouse reports reach us when the thread that owns the window pumps its messages: the
/// title's, once a frame, and not the thread that asks for the camera. Handing an ask all the
/// motion since the last ask therefore hands it the mouse time between two pumps, and the
/// pump's place in the frame is not fixed. Measured under vkd3d-proton with a steady hand
/// simulated on the title's real pump and ask times (a 30 ms frame): the mouse time handed to an
/// ask changed by 1 ms from one ask to the next at the median and 3 ms at the 95th percentile;
/// with the title's list calls translated on other threads (#2837) the pump moved from 19 ms
/// before the ask to 25-29 ms and wandered, the change became 2.5 and 8 ms standing and 28 and
/// 62 ms in play, where the pump fell on either side of the ask: a third of the asks were
/// handed nothing and the next ones two frames' motion, so the camera turned in jerks while
/// the world, which moves by the title's own time step, stayed smooth.
///
/// So the motion is kept with the time it arrived in (between the pump before and the pump
/// that brought it, taken as coming evenly in between), and an ask is handed the motion up to
/// a moment that runs one smoothed ask interval further each ask and is held behind the ask
/// by as much as a pump has lately been behind its ask at most, so that it is always a moment
/// whose motion is known. The camera then turns by one ask interval of mouse time each ask
/// whatever the pump does (the same measurement: 0.4 and 1.3-1.9 ms standing, 0.4 and 3.5 ms
/// in play, no ask handed nothing), about 3 ms later than before. Without a pump seen
/// (`PeekMessageA` is not how the title pumps) the motion is handed out whole, as before.
///
/// A hitch (an ask much later than the pace, or far more motion known than handed out) is
/// handed its whole time at once, as before, and does not move the delay: the camera is not
/// left behind the hand after it.
#[derive(Default)]
struct Even {
    /// Motion by when it arrived: `(from, to, dx, dy)`, microseconds and counts.
    lumps: VecDeque<(f64, f64, f32, f32)>,
    /// Motion with no new pump to date it by: handed out whole.
    carry: (f32, f32),
    /// The newest pump whose motion is in `lumps`.
    last_pumped: u64,
    /// The last ask (0: none yet).
    last_ask: u64,
    /// The mouse time handed out so far.
    tau: f64,
    /// The asks' interval, smoothed.
    step: f64,
    /// How far behind the ask the hand-out runs.
    delay: f64,
}

impl Even {
    /// The motion for the ask at `now`: `dx`, `dy` came since the last ask, and the title last
    /// pumped at `pumped` (all in microseconds). Motion gathered while the camera was not
    /// asked for (menus, the map) is dropped, so the view does not jump afterwards.
    fn take(&mut self, now: u64, pumped: u64, dx: i32, dy: i32) -> (f32, f32) {
        let pumped = pumped.min(now);
        if self.last_ask == 0 || now.saturating_sub(self.last_ask) >= LIVE_US {
            *self = Even { last_pumped: pumped, last_ask: now, tau: pumped as f64, step: self.step, ..Default::default() };
            return (0.0, 0.0);
        }
        let interval = (now - self.last_ask) as f64;
        // A frame that took much longer than the ones before it (a hitch) is not the asks' pace.
        let long = self.step != 0.0 && interval > EVEN_LONG * self.step;
        self.step = if self.step == 0.0 {
            interval
        } else {
            self.step + (interval.min(EVEN_LONG * self.step) - self.step) / 8.0
        };
        self.last_ask = now;
        if pumped > self.last_pumped {
            let to = pumped as f64;
            // A pump after a silence dates its motion over a few asks at most.
            let from = (self.last_pumped as f64).max(to - 4.0 * self.step).min(to - 1.0);
            self.lumps.push_back((from, to, dx as f32, dy as f32));
            self.last_pumped = pumped;
        } else {
            self.carry.0 += dx as f32;
            self.carry.1 += dy as f32;
        }
        // The delay follows how far a pump is behind its ask in the usual run of frames (at most
        // a pump that slipped behind the ask before: under two intervals), not a hitch: that
        // would leave the camera behind the hand for seconds after it.
        let decayed = self.delay - self.step * EVEN_DELAY_DECAY;
        self.delay = if long { decayed.max(0.0) } else { ((now - pumped) as f64).min(2.0 * self.step).max(decayed) };
        let target = now as f64 - self.delay;
        let ahead = self.tau + self.step;
        let mut tau = ahead + (target - ahead) * EVEN_PULL;
        // Far behind where it should be (after a hitch, or the frame after one, whose pump
        // brings the hitch's motion): all of it now, as a frame that long turns the camera.
        if target - ahead > EVEN_BEHIND * self.step || (target - tau).abs() > 4.0 * self.step {
            tau = target;
        }
        let tau = tau.min(pumped as f64).max(self.tau);
        let (mut x, mut y) = std::mem::take(&mut self.carry);
        for &(from, to, dx, dy) in &self.lumps {
            let (a, b) = (from.max(self.tau), to.min(tau));
            if b > a {
                let share = ((b - a) / (to - from)) as f32;
                x += dx * share;
                y += dy * share;
            }
        }
        while self.lumps.front().is_some_and(|lump| lump.1 <= tau) {
            self.lumps.pop_front();
        }
        self.tau = tau;
        (x, y)
    }
}

/// `LARP_MOUSE_CAMERA_EVEN=0`: an ask is handed all the motion since the last one.
fn even_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let on = std::env::var("LARP_MOUSE_CAMERA_EVEN").map_or(true, |v| v.trim() != "0");
        tracing::info!(on, "mouse camera: motion is handed out on an even clock (LARP_MOUSE_CAMERA_EVEN)");
        on
    });
    *ON
}

static EVEN: LazyLock<Mutex<Even>> = LazyLock::new(|| Mutex::new(Even::default()));

/// The motion for this ask; repeated for the second camera that asks within [`BLEND_US`].
/// Motion gathered while the camera was not asked for (menus, the map) is dropped, so the view
/// does not jump afterwards.
fn take_motion(block: usize) -> (f32, f32) {
    let now = now_us();
    let last = LAST_LOOK_US.swap(now, Ordering::Relaxed);
    let mut latch = BLEND_LATCH.lock().unwrap_or_else(|e| e.into_inner());
    let (last_block, last_us, last_dx, last_dy) = *latch;
    if block != last_block && last_block != 0 && now.saturating_sub(last_us) < BLEND_US {
        return (last_dx, last_dy);
    }
    let pumped = PUMPED_US.load(Ordering::Relaxed);
    let dx = CAM_DX.swap(0, Ordering::AcqRel);
    let dy = CAM_DY.swap(0, Ordering::AcqRel);
    let (dx, dy) = if even_on() {
        EVEN.lock().unwrap_or_else(|e| e.into_inner()).take(now, pumped, dx, dy)
    } else if last == 0 || now.saturating_sub(last) >= LIVE_US {
        (0.0, 0.0)
    } else {
        (dx as f32, dy as f32)
    };
    *latch = (block, now, dx, dy);
    (dx, dy)
}

unsafe extern "C" fn look_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers and stack return slot.
    let regs = unsafe { &mut *regs };
    let block = regs.rcx;
    if !ptr_ok(block) {
        return;
    }
    LOOK_CALLS.with(|c| c.borrow_mut().push((regs.ret, block)));
    regs.ret = AFTER.load(Ordering::Relaxed) as u64;
}

unsafe extern "C" fn look_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, block)) = LOOK_CALLS.with(|c| c.borrow_mut().pop()) else {
        crate::hook_return_lost("the mouse look hook (mousehook)");
    };
    // SAFETY: `after_code`'s return-address slot on the stack.
    unsafe { *slot = ret };

    if !mouse::mouse_captured() {
        clear_motion();
        LAST_LOOK_US.store(now_us(), Ordering::Relaxed);
        return;
    }
    if cached_radial_wheel_active() || mouse::right_stick_mouse_active() {
        clear_motion();
        return;
    }
    let (dx, dy) = take_motion(block as usize);
    if dx == 0.0 && dy == 0.0 {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        let base = BASE.load(Ordering::Relaxed);
        let sens = *CAMERA_SENS * mouse::camera_look_sensitivity();
        let invert_y = mouse::look_invert_y();
        // SAFETY: `block` is the live `LookInputBlock` whose callee just
        // filled `+0x00..+0x38`; `base + ENGINE_TIME_MS` lies inside mapped `.data`.
        unsafe {
            let zoom_x = (block as *const u8).add(0x30).cast::<f32>().read_unaligned();
            let zoom_y = (block as *const u8).add(0x34).cast::<f32>().read_unaligned();
            let sx = if zoom_x.is_finite() && (0.02..=2.0).contains(&zoom_x) { zoom_x } else { 1.0 };
            let sy = if zoom_y.is_finite() && (0.02..=2.0).contains(&zoom_y) { zoom_y } else { 1.0 };
            // Z up, right handed: the mouse right (+dx) turns clockwise
            // (-heading), the mouse up (-dy) raises the pitch.
            let dh = -dx * sens * sx;
            let dp = if invert_y { dy } else { -dy } * sens * sy;
            let heading_ptr = (block as *mut u8).cast::<f32>();
            let pitch_ptr = (block as *mut u8).add(0x04).cast::<f32>();
            let cur_h = heading_ptr.read_unaligned();
            let cur_p = pitch_ptr.read_unaligned();
            heading_ptr.write_unaligned(if cur_h.is_finite() { cur_h + dh } else { dh });
            pitch_ptr.write_unaligned(if cur_p.is_finite() { cur_p + dp } else { dp });
            // The block's "looked lately" fields, as a stick that moved.
            let now_ms = ((base + ENGINE_TIME_MS) as *const u32).read_unaligned();
            (block as *mut u8).add(0x8c).cast::<f32>().write_unaligned(1.0);
            (block as *mut u8).add(0x90).cast::<u32>().write_unaligned(now_ms);
            (block as *mut u8).add(0x94).write(1);
        }
    });
}

/// Whether the HUD component `hash` is shown, from the HUD manager's sorted
/// table (`count` entries at `entries`).
unsafe fn hud_comp_visible(base: usize, entries: u64, count: usize, hash: u32) -> bool {
    let (mut lo, mut hi) = (0usize, count);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = entries + (mid * 16) as u64;
        // SAFETY: the caller checked `entries` points at a table of `count` entries.
        let entry_hash = unsafe { (entry as *const u32).read_unaligned() };
        match entry_hash.cmp(&hash) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                // SAFETY: each pointer is checked before it is read through.
                unsafe {
                    let comp = ((entry + 8) as *const u64).read_unaligned();
                    if !ptr_ok(comp) {
                        return false;
                    }
                    let vtbl = (comp as *const u64).read_unaligned();
                    if !ptr_ok(vtbl)
                        || ((vtbl + 0x28) as *const u64).read_unaligned()
                            != (base + HUD_STD_STATE_VFN) as u64
                    {
                        return false;
                    }
                    if ((comp + 0x3a) as *const u8).read() != 2
                        || ((comp + 0x38) as *const u16).read_unaligned() != 0
                    {
                        return false;
                    }
                    let vis = ((comp + 0x34) as *const u32).read_unaligned();
                    return (vis & 2) != 0 || (vis & 1) == 0;
                }
            }
        }
    }
    false
}

/// The HUD table, when it is there: `(entries, count)`.
unsafe fn hud_table(base: usize) -> Option<(u64, usize)> {
    // SAFETY: `base + UI_HUD_MGR` lies in the known build's `.data`; the
    // manager is checked before it is read through.
    unsafe {
        let mgr = ((base + UI_HUD_MGR) as *const u64).read_unaligned();
        if !ptr_ok(mgr) {
            return None;
        }
        let entries = ((mgr + 0x20) as *const u64).read_unaligned();
        let count = ((mgr + 0x28) as *const u16).read_unaligned() as usize;
        ((1..=4096).contains(&count) && ptr_ok(entries)).then_some((entries, count))
    }
}

/// Whether the title shows its weapon / equipment / radio wheel
/// (`hud_quick_select`), and no pause or shop menu.
pub fn is_radial_wheel_active() -> bool {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return false;
    }
    // SAFETY: `BASE` is set only for the known build; the RVAs lie in its `.data`.
    unsafe {
        if *((base + UI_FRONTEND_ACTIVE) as *const u8) != 0
            || *((base + USER_PAUSE) as *const u8) != 0
            || *((base + MENU_PAUSE) as *const u8) != 0
            || *((base + SYS_PAUSE) as *const u8) != 0
            || ((base + LOCAL_PLAYER) as *const u64).read_unaligned() == 0
        {
            return false;
        }
        if let Some((entries, count)) = hud_table(base) {
            if hud_comp_visible(base, entries, count, HUD_PAUSE_MENU)
                || hud_comp_visible(base, entries, count, HUD_SHOP_MENU)
            {
                return false;
            }
            return hud_comp_visible(base, entries, count, HUD_QUICK_SELECT);
        }
    }
    false
}

/// Places the look hook when `LARP_MOUSE_CAMERA=direct` and the image is
/// build 1.0.2.1 (its hook's prologue matches).
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(base: usize) {
    if !*WANTED {
        return;
    }
    let found = bytes(base, LOOK_PULL, LOOK_PULL_PROLOGUE.len());
    if found != LOOK_PULL_PROLOGUE {
        tracing::warn!(
            ?found,
            "mouse camera: the title's look function differs (another build?): the mouse stays on the right stick"
        );
        return;
    }
    let stub = match callhook::after_stub(look_returned) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "mouse camera: no direct camera (after_stub failed)");
            return;
        }
    };
    AFTER.store(stub, Ordering::Relaxed);
    BASE.store(base, Ordering::Release);
    // SAFETY: the caller's promise; `hook_entry` checks the 8-byte prologue again.
    match unsafe { callhook::hook_entry(base + LOOK_PULL, &LOOK_PULL_PROLOGUE, look_entered) } {
        Ok(()) => tracing::info!(
            at = format_args!("{:#x}", PREFERRED + LOOK_PULL),
            radians_per_count = *CAMERA_SENS,
            "mouse camera: direct 1:1 camera hook installed (LARP_MOUSE_CAMERA=direct)"
        ),
        Err(e) => {
            BASE.store(0, Ordering::Release);
            tracing::warn!(error = %e, "mouse camera: hook not placed; the mouse stays on the right stick");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Even, LIVE_US, parse_direct_camera};

    /// A steady hand (`RATE` counts a millisecond) through pumps and asks at the given times
    /// (microseconds): what each ask is handed by the even hand-out, and by handing out all
    /// the motion since the last ask.
    const RATE: f64 = 2.0;
    fn run(asks: &[u64], pumps: &[u64]) -> (Vec<f32>, Vec<f32>) {
        let mut even = Even::default();
        let (mut out, mut plain) = (Vec::new(), Vec::new());
        let (mut next, mut pumped, mut brought, mut fed) = (0, 0u64, 0i32, 0u64);
        for &ask in asks {
            while next < pumps.len() && pumps[next] <= ask {
                // The reports that arrived up to this pump.
                let upto = (pumps[next] as f64 * RATE / 1000.0) as u64;
                brought += (upto - fed) as i32;
                fed = upto;
                pumped = pumps[next];
                next += 1;
            }
            out.push(even.take(ask, pumped, brought, 0).0);
            plain.push(brought as f32);
            brought = 0;
        }
        (out, plain)
    }

    #[test]
    fn a_steady_hand_turns_the_camera_evenly_when_the_pump_wanders() {
        // Asks every 30 ms; the pump 20 to 28 ms before its ask, wandering.
        let wander = [20_000u64, 27_000, 22_000, 28_000, 21_000, 25_000, 28_000, 20_000];
        let asks: Vec<u64> = (1..=200u64).map(|i| 1_000_000 + i * 30_000).collect();
        let pumps: Vec<u64> = asks.iter().enumerate().map(|(i, a)| a - wander[i % wander.len()]).collect();
        let (even, plain) = run(&asks, &pumps);
        let settled = &even[40..];
        let mean = settled.iter().sum::<f32>() / settled.len() as f32;
        assert!((mean - 60.0).abs() < 1.0, "an ask's interval of motion each ask: {mean}");
        for v in settled {
            assert!((v - mean).abs() < 0.05 * mean, "even hand-out: {v} of {mean}");
        }
        // Handing out all the motion since the last ask follows the pump.
        let rough = plain[40..].iter().filter(|v| (**v - 60.0).abs() > 6.0).count();
        assert!(rough > 80, "the plain hand-out is uneven here: {rough}");
    }

    #[test]
    fn a_pump_that_slips_behind_its_ask_does_not_stop_the_camera() {
        // Every tenth pump comes 1 ms after its ask instead of 26 ms before the next.
        let asks: Vec<u64> = (1..=200u64).map(|i| 1_000_000 + i * 30_000).collect();
        let pumps: Vec<u64> =
            asks.iter().enumerate().map(|(i, a)| if i % 10 == 5 { a + 1_000 } else { a - 26_000 }).collect();
        let (even, plain) = run(&asks, &pumps);
        assert!(plain[40..].iter().any(|v| *v == 0.0), "the plain hand-out hands such an ask nothing");
        assert!(plain[40..].iter().any(|v| *v > 100.0), "and the next one twice as much");
        for v in &even[40..] {
            assert!((v - 60.0).abs() < 9.0, "even hand-out: {v}");
        }
    }

    #[test]
    fn a_hitch_turns_the_camera_by_its_whole_time_and_leaves_no_lag() {
        // Asks every 30 ms, the pump 26 ms before its ask; one ask comes 80 ms after the last
        // (its pump at the usual place, early in that long frame; from 100 ms on the camera
        // counts as not asked for and the motion is dropped, as before).
        let mut asks = Vec::new();
        let mut at = 1_000_000u64;
        for i in 0..160 {
            at += if i == 100 { 80_000 } else { 30_000 };
            asks.push(at);
        }
        let pumps: Vec<u64> =
            asks.iter().enumerate().map(|(i, a)| if i == 100 { a - 76_000 } else { a - 26_000 }).collect();
        let (even, plain) = run(&asks, &pumps);
        // The plain hand-out: the hitch's motion comes with the next frame's pump, at once.
        assert!((plain[101] - 160.0).abs() < 2.0, "plain, the frame after the hitch: {}", plain[101]);
        // The even one hands the hitch what is known and the next frame the rest, as the plain
        // one does, not spread over the frames that follow.
        let around: f32 = even[100..102].iter().sum();
        assert!((around - 220.0).abs() < 12.0, "the hitch and the frame after it: {:?}", &even[100..102]);
        for v in &even[102..] {
            assert!((v - 60.0).abs() < 6.0, "after the hitch: {v}");
        }
    }

    #[test]
    fn a_hitch_does_not_leave_the_camera_further_behind_the_hand() {
        let mut even = Even::default();
        let mut at = 1_000_000u64;
        let mut before = 0.0;
        for i in 0..200u64 {
            // The ask of frame 100 comes 50 ms late, after its pump.
            let late = if i == 100 { 50_000 } else { 0 };
            at += 30_000 + late;
            let _ = even.take(at, at - 26_000 - late, 60, 0);
            if i == 99 {
                before = at as f64 - even.tau;
            }
            if i > 102 {
                let behind = at as f64 - even.tau;
                assert!(behind < before + 3_000.0, "ask {i}: {behind} us behind, {before} before the hitch");
            }
        }
    }

    #[test]
    fn no_motion_is_lost_or_made() {
        let wander = [20_000u64, 27_000, 22_000, 28_000, 21_000, 25_000, 28_000, 20_000];
        let asks: Vec<u64> = (1..=120u64).map(|i| 1_000_000 + i * 30_000).collect();
        let pumps: Vec<u64> = asks.iter().take(100).enumerate().map(|(i, a)| a - wander[i % wander.len()]).collect();
        // The hand stops after the hundredth pump; the asks go on and drain what is kept.
        let mut even = Even::default();
        let (mut handed, mut given) = (0.0f64, 0i64);
        let (mut next, mut pumped) = (0, 0u64);
        for (i, &ask) in asks.iter().enumerate() {
            let mut brought = 0;
            while next < pumps.len() && pumps[next] <= ask {
                brought += 50;
                pumped = pumps[next];
                next += 1;
            }
            if next == pumps.len() && i >= 100 {
                // Pumps go on with no motion.
                pumped = ask - 25_000;
            }
            let (x, _) = even.take(ask, pumped, brought, 0);
            // The first ask starts the clock: what came before it is dropped.
            if i > 0 {
                given += i64::from(brought);
                handed += f64::from(x);
            }
        }
        assert!((handed - given as f64).abs() < 0.5, "handed {handed} of {given}");
    }

    #[test]
    fn motion_gathered_while_the_camera_was_not_asked_for_is_dropped() {
        let mut even = Even::default();
        assert_eq!(even.take(1_000_000, 990_000, 500, 500), (0.0, 0.0));
        let _ = even.take(1_030_000, 1_020_000, 60, 0);
        let _ = even.take(1_060_000, 1_050_000, 60, 0);
        // A menu: no ask for longer than the camera counts as live.
        let later = 1_060_000 + LIVE_US + 1;
        assert_eq!(even.take(later, later - 5_000, 10_000, 10_000), (0.0, 0.0));
        let (x, _) = even.take(later + 30_000, later + 25_000, 60, 0);
        assert!(x <= 60.0, "nothing of the menu's motion comes back: {x}");
    }

    #[test]
    fn without_a_pump_to_date_it_motion_is_handed_out_whole() {
        // The title's pump was never seen (0): as before the even hand-out.
        let mut even = Even::default();
        let _ = even.take(1_000_000, 0, 0, 0);
        assert_eq!(even.take(1_030_000, 0, 40, -8), (40.0, -8.0));
        assert_eq!(even.take(1_060_000, 0, 0, 0), (0.0, 0.0));
    }

    #[test]
    fn pumps_on_either_side_of_the_ask_in_turn_still_turn_the_camera_evenly() {
        // As measured in play with #2837's deferred lists: the pump comes at the ask, a little
        // before it or a little after, so every third ask or so is handed nothing.
        let slip = [-1_500i64, 1_200, -800, 2_000, 900, -2_500, 1_500, -600, -1_000, 700];
        let asks: Vec<u64> = (1..=300u64).map(|i| 1_000_000 + i * 30_000).collect();
        let pumps: Vec<u64> =
            asks.iter().enumerate().map(|(i, a)| (*a as i64 + slip[i % slip.len()]) as u64).collect();
        let (even, plain) = run(&asks, &pumps);
        let none = plain[60..].iter().filter(|v| **v == 0.0).count();
        assert!(none > 40, "the plain hand-out hands many asks nothing: {none}");
        for v in &even[60..] {
            assert!((v - 60.0).abs() < 9.0, "even hand-out: {v}");
        }
    }

    #[test]
    fn direct_camera_defaults_on_with_stick_opt_out() {
        assert!(parse_direct_camera(None));
        assert!(parse_direct_camera(Some("")));
        assert!(parse_direct_camera(Some("direct")));
        assert!(parse_direct_camera(Some("1")));
        assert!(parse_direct_camera(Some("native")));
        assert!(!parse_direct_camera(Some("stick")));
        assert!(!parse_direct_camera(Some("emulated")));
        assert!(!parse_direct_camera(Some("0")));
        assert!(!parse_direct_camera(Some("off")));
        assert!(!parse_direct_camera(Some("false")));
        assert!(!parse_direct_camera(Some(" OFF ")));
    }
}
