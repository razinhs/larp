//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "system"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `larp census` over your titles to see what is still missing.
//!
//! Planned areas (driven by census results, not by completeness):
//! `file` (package paths), `thread` (TLS callbacks for title threads),
//! `xaudio2`, `xstore` stubs.

pub mod apu;
pub mod audio;
pub mod bink;
pub mod d3d12x;
pub mod display;
pub mod dsp;
pub mod dstorage;
pub mod files;
pub mod gameinput;
pub mod kernel;
pub mod lifecycle;
pub mod media;
pub mod net;
pub mod placement;
pub mod speech;
pub mod storage;
pub mod theme;
pub mod waits;
pub mod xasync;
pub mod xg;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
pub mod xmem;
pub mod xnetworking;
pub mod xpackage;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

use crate::HleModule;

pub(crate) fn all() -> Vec<HleModule> {
    all_with(xmem::report_title_memory())
}

/// The modules; the title's `VirtualFree` is hooked only when it is told its
/// own memory (`title_memory`, `LARP_TITLE_MEMORY=title`).
pub(crate) fn all_with(title_memory: bool) -> Vec<HleModule> {
    let mut all = vec![
        kernel::module(),
        xgameruntime::module(),
        gameinput::module(),
        d3d12x::module(),
        audio::module(),
        dsp::module(),
        xg::module(),
        apu::module(),
        media::module(),
        dstorage::module(),
        files::module(),
        lifecycle::module(),
        lifecycle::message_module(),
        net::module(),
        placement::module(),
        waits::module(),
        xmem::module(),
        xsystem::module(),
    ];
    if title_memory {
        all.push(xmem::release_module());
    }
    all
}

/// `LARP_TRAINER=1` (off by default): maps a shared controller page at `0x5A52_4F58_0000`
/// for mod menus (Z-ROX) so controller navigation inside the menu is held back from the title.
pub(crate) fn trainer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        trainer_said(std::env::var_os("LARP_TRAINER").as_deref())
            || trainer_said(std::env::var_os("DARNER_TRAINER").as_deref())
    })
}

/// Whether a value of `LARP_TRAINER` turns it on.
fn trainer_said(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
#[test]
fn the_trainer_switch_ignores_surrounding_whitespace() {
    use std::ffi::OsStr;
    // cmd keeps the space in `set LARP_TRAINER=1 && larp ...`.
    for on in ["1", "1 ", " 1", "1\r\n"] {
        assert!(trainer_said(Some(OsStr::new(on))), "{on:?} turns it on");
    }
    for off in ["0", "", " ", "10", "on"] {
        assert!(
            !trainer_said(Some(OsStr::new(off))),
            "{off:?} leaves it off"
        );
    }
    assert!(!trainer_said(None));
}
