//! Live crowd/traffic population scaling (`larp_game::hooks::Population`) for
//! reducing dense-scene CPU and draw overhead.
//!
//! Population density getters in the title return a `f32` multiplier in `xmm0`.
//! Multiplying those return values live scales ambient pedestrian counts,
//! scenario peds, active traffic vehicles, and parked vehicles without waiting
//! for a restart or modifying assets.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const MAX_DENSITY_SCALE: f32 = 1.5;

struct HookTargets {
    crowd_cap: &'static AtomicU32,
    crowd: &'static AtomicU32,
    traffic: &'static AtomicU32,
}

struct PopulationState {
    crowd_scale_bits: AtomicU32,
    crowd_cap_scale_bits: AtomicU32,
    traffic_scale_bits: AtomicU32,
    crowd_hooked: AtomicBool,
    traffic_hooked: AtomicBool,
    targets: OnceLock<HookTargets>,
}

static STATE: PopulationState = PopulationState::new();

fn clamp_scale(scale: Option<f32>) -> f32 {
    match scale {
        Some(v) if v.is_finite() => v.clamp(0.0, MAX_DENSITY_SCALE),
        _ => 1.0,
    }
}

impl PopulationState {
    const fn new() -> Self {
        Self {
            crowd_scale_bits: AtomicU32::new(1.0_f32.to_bits()),
            crowd_cap_scale_bits: AtomicU32::new(1.0_f32.to_bits()),
            traffic_scale_bits: AtomicU32::new(1.0_f32.to_bits()),
            crowd_hooked: AtomicBool::new(false),
            traffic_hooked: AtomicBool::new(false),
            targets: OnceLock::new(),
        }
    }

    fn set_hook_targets(
        &self,
        crowd_cap: &'static AtomicU32,
        crowd: &'static AtomicU32,
        traffic: &'static AtomicU32,
    ) {
        let _ = self.targets.set(HookTargets {
            crowd_cap,
            crowd,
            traffic,
        });
        self.sync_targets();
    }

    fn mark_hooked(&self, crowd: bool, traffic: bool) {
        self.crowd_hooked.store(crowd, Ordering::Release);
        self.traffic_hooked.store(traffic, Ordering::Release);
        self.sync_targets();
    }

    fn sync_targets(&self) {
        if let Some(t) = self.targets.get() {
            t.crowd_cap.store(self.effective_crowd_cap().to_bits(), Ordering::Release);
            t.crowd.store(self.effective_crowd().to_bits(), Ordering::Release);
            t.traffic.store(self.effective_traffic().to_bits(), Ordering::Release);
        }
    }

    fn set_crowd(&self, scale: Option<f32>) {
        let s = clamp_scale(scale);
        let cap = s.min(1.0).to_bits();
        let dens = s.to_bits();
        self.crowd_cap_scale_bits.store(cap, Ordering::Release);
        self.crowd_scale_bits.store(dens, Ordering::Release);
        self.sync_targets();
    }

    fn crowd(&self) -> f32 {
        f32::from_bits(self.crowd_scale_bits.load(Ordering::Acquire))
    }

    fn crowd_cap(&self) -> f32 {
        f32::from_bits(self.crowd_cap_scale_bits.load(Ordering::Acquire))
    }

    fn is_crowd_hooked(&self) -> bool {
        self.crowd_hooked.load(Ordering::Acquire)
    }

    fn effective_crowd(&self) -> f32 {
        if self.is_crowd_hooked() {
            self.crowd()
        } else {
            1.0
        }
    }

    fn effective_crowd_cap(&self) -> f32 {
        if self.is_crowd_hooked() {
            self.crowd_cap()
        } else {
            1.0
        }
    }

    fn set_traffic(&self, scale: Option<f32>) {
        let dens = clamp_scale(scale).to_bits();
        self.traffic_scale_bits.store(dens, Ordering::Release);
        self.sync_targets();
    }

    fn traffic(&self) -> f32 {
        f32::from_bits(self.traffic_scale_bits.load(Ordering::Acquire))
    }

    fn is_traffic_hooked(&self) -> bool {
        self.traffic_hooked.load(Ordering::Acquire)
    }

    fn effective_traffic(&self) -> f32 {
        if self.is_traffic_hooked() {
            self.traffic()
        } else {
            1.0
        }
    }

    fn crowd_status(&self) -> String {
        if self.is_crowd_hooked() {
            String::new()
        } else {
            "Crowd density hooks are unavailable for this build.".to_owned()
        }
    }

    fn traffic_status(&self) -> String {
        if self.is_traffic_hooked() {
            String::new()
        } else {
            "Traffic density hooks are unavailable for this build.".to_owned()
        }
    }

    fn status(&self) -> String {
        match (self.is_crowd_hooked(), self.is_traffic_hooked()) {
            (true, true) => String::new(),
            (false, false) => "Population density hooks are unavailable for this build.".to_owned(),
            (false, true) => self.crowd_status(),
            (true, false) => self.traffic_status(),
        }
    }
}

/// Registers local hook atomics in the binary crate so naked detours can
/// load scale factors with a single local RIP-relative `vmulss`.
pub fn set_hook_targets(
    crowd_cap: &'static AtomicU32,
    crowd: &'static AtomicU32,
    traffic: &'static AtomicU32,
) {
    STATE.set_hook_targets(crowd_cap, crowd, traffic);
}

/// Marks whether crowd (`ped_desired_scale`, `ped_density`, `ped_scenario_density`)
/// and traffic (`vehicle_density`, `vehicle_parked_density`) hook groups were all
/// placed cleanly for this executable build. Incomplete groups stay locked at `1.0`.
pub fn mark_hooked(crowd: bool, traffic: bool) {
    STATE.mark_hooked(crowd, traffic);
}

/// Whether all crowd population hooks are installed and active.
pub fn is_crowd_hooked() -> bool {
    STATE.is_crowd_hooked()
}

/// Whether all traffic population hooks are installed and active.
pub fn is_traffic_hooked() -> bool {
    STATE.is_traffic_hooked()
}

/// Sets the live ambient pedestrian & scenario crowd density multiplier (`0.0..=1.5`, `None` -> `1.0`).
/// Desired active-pool cap scale is clamped to `<= 1.0` so pool capacity is never exceeded.
pub fn set_crowd(scale: Option<f32>) {
    STATE.set_crowd(scale);
}

/// Current requested pedestrian crowd density multiplier.
pub fn crowd() -> f32 {
    STATE.crowd()
}

/// Current requested pedestrian desired-cap multiplier (clamped to `<= 1.0`).
pub fn crowd_cap() -> f32 {
    STATE.crowd_cap()
}

/// Effective live crowd density multiplier applied to hook targets (`1.0` when unhooked).
pub fn effective_crowd() -> f32 {
    STATE.effective_crowd()
}

/// Effective live crowd desired-cap multiplier applied to hook targets (`1.0` when unhooked).
pub fn effective_crowd_cap() -> f32 {
    STATE.effective_crowd_cap()
}

/// Sets the live road & parked traffic density multiplier (`0.0..=1.5`, `None` -> `1.0`).
pub fn set_traffic(scale: Option<f32>) {
    STATE.set_traffic(scale);
}

/// Current requested vehicle traffic density multiplier.
pub fn traffic() -> f32 {
    STATE.traffic()
}

/// Effective live traffic density multiplier applied to hook targets (`1.0` when unhooked).
pub fn effective_traffic() -> f32 {
    STATE.effective_traffic()
}

/// Status string for F10 `crowd_density` diagnostics when crowd hooks are unavailable.
pub fn crowd_status() -> String {
    STATE.crowd_status()
}

/// Status string for F10 `traffic_density` diagnostics when traffic hooks are unavailable.
pub fn traffic_status() -> String {
    STATE.traffic_status()
}

/// Combined status string for F10 menu diagnostics when population hooks are unavailable.
pub fn status() -> String {
    STATE.status()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crowd_and_traffic_scales_clamp_safely() {
        set_crowd(None);
        assert_eq!(crowd(), 1.0);
        assert_eq!(crowd_cap(), 1.0);

        set_crowd(Some(-0.5));
        assert_eq!(crowd(), 0.0);
        assert_eq!(crowd_cap(), 0.0);

        set_crowd(Some(0.4));
        assert!((crowd() - 0.4).abs() < 1e-6);
        assert!((crowd_cap() - 0.4).abs() < 1e-6);

        // Elevated crowd density scales spawners up to 1.5x while capping desired active cap at 1.0x.
        set_crowd(Some(2.5));
        assert_eq!(crowd(), 1.5);
        assert_eq!(crowd_cap(), 1.0);

        set_crowd(Some(f32::NAN));
        assert_eq!(crowd(), 1.0);
        assert_eq!(crowd_cap(), 1.0);

        set_traffic(None);
        assert_eq!(traffic(), 1.0);
        set_traffic(Some(-1.0));
        assert_eq!(traffic(), 0.0);
        set_traffic(Some(1.25));
        assert_eq!(traffic(), 1.25);
        set_traffic(Some(3.0));
        assert_eq!(traffic(), 1.5);
        set_traffic(Some(f32::INFINITY));
        assert_eq!(traffic(), 1.0);

        set_crowd(None);
        set_traffic(None);
    }

    #[test]
    fn partial_hook_readiness_locks_failed_group_scales_and_reports_accurate_status() {
        static TEST_CROWD_CAP: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
        static TEST_CROWD: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
        static TEST_TRAFFIC: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());

        let state = PopulationState::new();
        let bits = |a: &AtomicU32| f32::from_bits(a.load(Ordering::Acquire));

        // Pre-hook slider values are retained in state, while hook atomics stay locked at 1.0.
        state.set_crowd(Some(0.4));
        state.set_traffic(Some(0.6));
        state.set_hook_targets(&TEST_CROWD_CAP, &TEST_CROWD, &TEST_TRAFFIC);
        assert_eq!(bits(&TEST_CROWD_CAP), 1.0);
        assert_eq!(bits(&TEST_CROWD), 1.0);
        assert_eq!(bits(&TEST_TRAFFIC), 1.0);
        assert!(!state.crowd_status().is_empty());
        assert!(!state.traffic_status().is_empty());
        assert_eq!(state.status(), "Population density hooks are unavailable for this build.");

        // Partial failure in crowd (e.g. 1 of 3 crowd detours failed) with traffic healthy:
        // crowd atomics stay locked at 1.0 while traffic scales cleanly and reports ready.
        state.mark_hooked(false, true);
        assert!(!state.is_crowd_hooked());
        assert!(state.is_traffic_hooked());
        assert_eq!(bits(&TEST_CROWD_CAP), 1.0);
        assert_eq!(bits(&TEST_CROWD), 1.0);
        assert!((bits(&TEST_TRAFFIC) - 0.6).abs() < 1e-6);
        assert_eq!(state.effective_crowd(), 1.0);
        assert_eq!(state.effective_crowd_cap(), 1.0);
        assert!((state.effective_traffic() - 0.6).abs() < 1e-6);
        assert_eq!(state.crowd_status(), "Crowd density hooks are unavailable for this build.");
        assert_eq!(state.traffic_status(), "");
        assert_eq!(state.status(), "Crowd density hooks are unavailable for this build.");

        // Subsequent live updates keep failed crowd group locked at 1.0 while updating traffic.
        state.set_crowd(Some(0.25));
        state.set_traffic(Some(1.25));
        assert_eq!(bits(&TEST_CROWD_CAP), 1.0);
        assert_eq!(bits(&TEST_CROWD), 1.0);
        assert!((bits(&TEST_TRAFFIC) - 1.25).abs() < 1e-6);

        // Partial failure in traffic with crowd healthy:
        // traffic atomic immediately resets and locks to 1.0 while crowd activates.
        state.mark_hooked(true, false);
        assert!(state.is_crowd_hooked());
        assert!(!state.is_traffic_hooked());
        assert!((bits(&TEST_CROWD_CAP) - 0.25).abs() < 1e-6);
        assert!((bits(&TEST_CROWD) - 0.25).abs() < 1e-6);
        assert_eq!(bits(&TEST_TRAFFIC), 1.0);
        assert_eq!(state.crowd_status(), "");
        assert_eq!(state.traffic_status(), "Traffic density hooks are unavailable for this build.");
        assert_eq!(state.status(), "Traffic density hooks are unavailable for this build.");

        // Both groups ready: elevated crowd clamps cap <= 1.0 while scaling crowd & traffic.
        state.set_crowd(Some(1.5));
        state.mark_hooked(true, true);
        assert_eq!(bits(&TEST_CROWD_CAP), 1.0);
        assert!((bits(&TEST_CROWD) - 1.5).abs() < 1e-6);
        assert!((bits(&TEST_TRAFFIC) - 1.25).abs() < 1e-6);
        assert_eq!(state.crowd_status(), "");
        assert_eq!(state.traffic_status(), "");
        assert_eq!(state.status(), "");

        // Re-marking both unhooked resets every hook atomic back to 1.0.
        state.mark_hooked(false, false);
        assert_eq!(bits(&TEST_CROWD_CAP), 1.0);
        assert_eq!(bits(&TEST_CROWD), 1.0);
        assert_eq!(bits(&TEST_TRAFFIC), 1.0);
    }
}
