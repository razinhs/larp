# Frequently Asked Questions (Community Q&A)

Answers to the most common questions from Reddit and GitHub Issues.

---

### 1. Why is `larp`'s RAM usage (~10 GB) and FPS so much better than earlier builds? How does it handle UMA?
Console titles expect a 16 GB **Unified Memory Architecture (UMA)** where CPU and GPU share the same physical RAM. Earlier layers spent heavy CPU/PCIe time comparing, guarding, and mirroring memory pages every frame. `larp` avoids that overhead in four ways:
1. **Direct Graphics Heap Feed (`heapfeed.rs`):** Feeds the title's graphics heap (`0x10340000+0xae00000`) into a single GPU buffer over the async copy queue at title announcements — no page guards, no byte-by-byte CPU diffing, and no readbacks.
2. **D3D12 Tiled / Reserved Resources (`sparse.rs`):** Ray-tracing acceleration structures (BVH), triangle position pools, and streamed geometry use hardware tiled resources (`Tier 2+`), mapping physical VRAM tiles only where used.
3. **Pooled Placed Textures (`texheap.rs`):** Cuts textures from 64 MB `D3D12MemAlloc` heaps within your GPU's VRAM budget.
4. **Disk-Backed PSO Release + Hot Drawn-Pipeline Residency (`pipeline/make.rs`):** Unasked graphics pipelines are compiled once to disk blobs and immediately freed from host RAM — saving **~11.7 GB of system RAM** compared to keeping all ~95,000 PSOs resident. Since **v1.1.11**, `larp` records only the graphics pipelines actual draws use (`drawn-pipelines.txt`) and keeps that hot subset resident from your 2nd launch onward (with an automatic 4 GiB Windows commit-headroom guard for 16–32 GB PCs; opt-out via `LARP_KEEP_DRAWN_PIPELINES=0`).

---

### 2. Is Ray Tracing on by default? What resolution does `series-s` vs `series-x` run at?
- **Ray Tracing:** **Yes!** Hardware Ray Tracing (DXR `Tier 1.1+` via `bvh.rs` / `rt.rs`) is **enabled automatically** in both `series-s` and `series-x`; it needs DXR tier 1.1. On a tier 1.0 GPU the game runs with host ray tracing off (dark indirect lighting), and on a GPU with no DXR larp stops at start (exit code 78, see the troubleshooting guide).
- **Resolution:**
  - **`series-s.cmd`** outputs a `1920x1080` picture (upscaled via DLSS or FSR from internal render scale, e.g. 720p at Quality or 540p at Performance).
  - **`series-x.cmd`** defaults to `3840x2160` (4K) output (upscaled via DLSS or FSR from internal render scale, e.g. 1440p at Quality or 1080p at Performance).
  - **Playing Series X below 4K (to reduce VRAM usage):** You can set output resolution to `2560x1440` (`1440p`), `1920x1080` (`1080p`), `1664x936` (`936p`), or `1280x720` (`720p`) via **`F10` → Picture → `Resolution`** (requires restart), `settings.ini` (`resolution = 1440p`), or `$env:LARP_RESOLUTION = '1440p'`. The retail UI pool (`+0x247AD4A`) is patched automatically so HUD/menus stay scaled properly while render-target/G-buffer VRAM drops substantially. Combine with **`--card-budget <MB>`** / **`--stream-budget <MB>`** or **`Texture Detail`** in `F10` if needed.
  - When you press **`Alt + Enter`** for Borderless Fullscreen, the window stretches cleanly to fill your monitor.

---

### 3. How do I go Fullscreen?
- Press **`Alt + Enter`** at any time in-game to toggle Borderless Fullscreen.
- Or, in LarpCity's `larp.exe`, add `$env:LARP_DISPLAY_MODE = 'borderless'` inside `Larp\bin\launch.ps1` to start in Borderless Fullscreen automatically every time.

---

### 4. I don't see `series-s.cmd`, `series-x.cmd`, or `configure.cmd`!
Two possibilities:
1. **Windows hides file extensions by default:** Look for files simply named **`configure`**, **`series-s`**, and **`series-x`** (with gear/command icons) in your `Larp\` folder.
2. **You downloaded the GitHub *Source code* ZIP instead of the release FULL ZIP:** Always download the **`...-FULL.zip`** asset from [**Releases**](https://github.com/larpcity/larp/releases/latest) (not "Source code (zip)"). The FULL zip contains the complete `Larp\` folder (`configure.cmd`, `series-s.cmd`, `series-x.cmd`, `bin\larp.exe`, `bin\dlss\`, `bin\fsr\`, `bin\D3D12\`, and `bin\shader-replace\`). Use the smaller **`...-UPDATE.zip`** only when updating an existing `Larp\` folder.

---

### 5. Do I still need NVIDIA Profile Inspector? Why did Profile Inspector not stop my crashes?
- **With LarpCity's `larp.exe`:** **No** — just run `& "C:\path\to\Larp\bin\larp.exe" nv-profile --mb 2048` (or `1024` on 8 GB GPUs) once from an **Administrator PowerShell**.
- **Why manual Profile Inspector failed for many people:** Early guides copied from older builds told users to add `victory.exe` in step 10 instead of **`larp.exe`**! Because the executable is named **`larp.exe`**, adding `victory.exe` leaves `larp.exe` at the default 512 MiB heap (our startup `[advisor]` warns you if `larp.exe` is still at 512 MiB).
- **Manual NVIDIA Profile Inspector steps (if using stock `larp.exe`):**
  1. Open `nvidiaProfileInspector.exe`, click **Create new profile** (sun/star icon), name it `larp`.
  2. Enable the **Show unknown settings** filter icon (top bar) so hidden driver hex keys appear.
  3. Find **`0x001ABC0F`** and set it to **`0x80000000`** (2 GB, for 12 GB+ GPUs) or **`0x40000000`** (1 GB, for 8–10 GB GPUs).
  4. Click **Add application to current profile** and select **`Larp\bin\larp.exe`** *(NOT `victory.exe`!)*.
  5. Click **Apply changes** (top right).
- **If an NVIDIA device-removal crash persists after correcting the shader heap:** follow the [D3D12 device-removal diagnostics](troubleshooting-and-crashes.md#2-detailed-fixes-for-common-errors). `LARP_D3D12_DRED=1` records the command list and faulting GPU address. In older logs, `no breadcrumbs (0x887A0004)` means DRED data was unavailable; it is not necessarily the device-removal reason.

---

### 6. Why does my game crash after 5–10 minutes on an 8 GB GPU (e.g., RTX 3070 Laptop / 4060), or have random frame drops while driving?
- **Crashes after 5–10 minutes:**
  1. Verify the NVIDIA shader heap (`0x001ABC0F`) is actually applied to **`larp.exe`** (`& "C:\path\to\Larp\bin\larp.exe" nv-profile` should say `1024 MiB` or `2048 MiB`, not `512 MiB`).
  2. Open `Larp\options.ini` and set **`stream_budget = 2000`** (or `2200`) so streamed textures don't exceed 8 GB VRAM as you drive across the map.
  3. Press **`F10`** in-game and set **Texture Detail** to **`-1`** if VRAM still hits 100%.
  4. On 16 GB RAM PCs, make sure your Windows **Pagefile (Virtual Memory)** is enabled on an SSD (System Managed or 16–32 GB).
- **Stutters / frame drops in new areas:**
  - Update to **v1.1.11+** (or **v1.1.11-amd** on AMD), which includes `drawn-pipelines.txt` hot-PSO residency (eliminates first-use driving hitches from launch #2 onward on 16–32 GB PCs), the `v1.1.9` CPU/frame-time speedups (+12% FPS, -41% spikes), the `v1.1.8` RAM leak (`#795`/`#826`) and 5-second GPU settle hitch (`#464`) fixes, and decoupled XMA audio (`#515` + `LARP_AUDIO_LOCK=1`).
  - Optional tuning flags that **actually exist in `larp`**: `LARP_PIPELINE_WAIT_MS=8` (8 ms per-frame graphics pipeline wait budget), `LARP_KEPT_MIPS_MB=512` (8–12 GB VRAM relief), `LARP_KEEP_GRAPHICS_PIPELINES=1` (keep *all* ~100k warmed graphics PSOs — **64 GB+ RAM only**), and `LARP_WAIT_SPIN_US=50` (opt-in polling for all title-imported non-alertable single-object waits; no caller-RVA filter yet; set it in the process environment before launch; off by default, capped at 200 µs; start at 50 µs and benchmark the same route because longer spins can hurt frame time). Finite wait timeouts can be extended by the configured spin window plus one in-flight polling call. *(The older `LARP_WAIT_SPIN` name without `_US`, plus flags copied from other chats/forks such as `LARP_SUBMIT_SPLIT`, `LARP_PASSES_HOT`, `LARP_QUIET_WAITS`, `LARP_TEXTURE_ROOM_PERCENT`, or `LARP_KEEP_PIPELINES`, remain no-ops in `larp`.)*
  - Ensure the game and `Larp\cache` are on an **NVMe SSD** (you can move `cache\pipelines` to another SSD with `LARP_PIPELINE_CACHE_DIR` or `pipeline_cache_dir` in `settings.ini`), and optionally run `2b-Optional-Defender-Exclusion-RunAsAdmin.bat` to stop Windows Defender from scanning 75,000 `.blob` writes.
  - Since **v1.1.7 (#376)**, native Windows caches are automatically scoped by GPU and driver version (`blobs-windows-v1-...`), so you no longer need to manually wipe `cache\` after updating GPU drivers (though you can delete old legacy `cache\pipelines\blobs\` folders afterwards to reclaim ~6 GB).

---

### 7. How do I switch between Gamepad and Keyboard/Mouse?
- **Automatic (default, `LARP_CONTROLS=auto`):** Both controller and keyboard/mouse work at the same time — just press a button on your controller or move the mouse. Direct 1:1 mouse camera (`LARP_MOUSE_CAMERA=direct`) is on by default in `v1.1.10+` (set `LARP_MOUSE_CAMERA=stick` to restore emulated right-stick).
- **Force Gamepad-only or KBM-only:** Pick **Input mode** (`Auto` / `Keyboard & Mouse` / `Gamepad`) under **`F10` → Controls → Controller** (takes effect on next start), or set `$env:LARP_CONTROLS = 'pad'` (or `'mnk'`) in `Larp\bin\launch.ps1`. You can also choose button prompt icons (`Auto`, `Xbox`, `PlayStation`, `Keys`) right beside it in `F10`.

---

### 8. Copying saves crashed Larp or started a new game from scratch!
- **Started from scratch:** The active profile directory is normally `Larp\data\7952987A\` when using the bundled `series-s.cmd` / `series-x.cmd` launchers, which set `LARP_DATA_DIR` to the package's `data` folder. For a custom launcher, check its `LARP_DATA_DIR`; `larp.exe config` prints the effective `data_dir` when run in the same environment. If `LARP_DATA_DIR` is unset, the Windows default is `%LOCALAPPDATA%\larp\data`. Copy **both** `saves\` **and** `storage\` into that profile directory, with no extra nested folder.
- **Crashed on launch after copying:** Do **NOT** copy `settings.ini` or `temp\` from Darner/VIctory — only copy the **`saves`** and **`storage`** folders! Delete `Larp\data\7952987A\settings.ini` if you accidentally copied another port's settings file.

---

### 9. Where did the source code come from, and what if I don't trust prebuilt `.exe` files?
- The original `src.zip` (`commit 1c2a608`, `GPL-3.0-or-later`) was published by CNF in Fluxer announcements.
- The [`stock-original`](https://github.com/larpcity/larp/tree/stock-original) branch is the **exact, unmodified** source archive.
- Every single line added in LarpCity (`main`) is public and auditable via GitHub commit diffs. If you never run prebuilt `.exe` binaries from the internet (good security practice!), simply install Rust + Visual Studio C++ Build Tools + Windows SDK and run `cargo build --release -p larp` yourself.

---

### 10. Can I disable lens flares or the vignette effect?
There is currently no confirmed setting that disables the title's vignette or lens-flare effects. The settings menu exposes an **Untested** option named **Lens flare resolution shift** (`lens_flares_screen_res_div_exponent`, values `0`–`4`); its description says it divides the flare resolution by a power of two. This is a resolution control, not an on/off switch, and the project marks it untested, so it is not a verified fix for HDR or frame-generation artifacts. If you experiment with it, change only this value at a time and restore the original value if the image gets worse. For a useful bug report, include the Larp build, GPU/driver, HDR state, frame-generation mode, and a comparison with HDR or frame generation disabled.

---

### 11. Why does one key trigger two actions (for example, Space both jumps and confirms)?
On foot, `controls.ini` bindings are independent, not context-sensitive overrides: if the same physical key is assigned to several actions, every matching Xbox button is sent while that key is held. (In a vehicle some keys change role: the handbrake key sends **A**, and Shift and Ctrl lean.) In the reported configuration, `sprint = SPACE` and `confirm = SPACE` both send **A**, while `jump = SPACE` sends **X**, which is melee in this title, not jump; together, Space sends **A + X**. With the **Modern PC** layout (the default), give actions that should stay separate different keys, for example `sprint = SHIFT`, `confirm = ENTER` and `jump = SPACE` (`jump` is Xbox X), as that layout ships. The **Classic PC** layout binds `sprint = SPACE` on purpose, because under the title's Default pad scheme **A** jumps; on Classic, keep `sprint` on Space and move `confirm` and `jump` off it instead. See [Controls & Input](controls-and-input.md) for the default layout and custom binding instructions.

### 12. Where are the cache and data folders, and can I move them?
- **Defaults:** a direct `larp.exe` run uses `%LOCALAPPDATA%\larp\cache` for derived data and `%LOCALAPPDATA%\larp\data` for saves and settings; on Linux both default under `$XDG_CACHE_HOME/larp`, else `~/.cache/larp`. The packaged Windows launchers set them to `Larp\cache` and `Larp\data`.
- **Moving them:** set `LARP_CACHE_DIR` and `LARP_DATA_DIR` in the environment that starts `larp.exe`, or launch `larp.exe` directly. The compiled pipeline cache can be moved separately with `LARP_PIPELINE_CACHE_DIR` or `pipeline_cache_dir` in `data\<title id>\settings.ini`. `larp.exe config` prints the paths actually in use.
- **What is safe:** `cache` is derived data and can be recreated; `data` holds saves and must be kept. Both must stay outside the larp source tree, which refuses game-derived output inside it.
