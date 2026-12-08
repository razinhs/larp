#!/usr/bin/env bash
# Tests that linux/run.sh keeps the screen awake while the game runs and leaves
# the user's settings as they were (linux/common.sh: larp_inhibit_idle_*).
# Everything the launcher would talk to is a stand-in on a private PATH, and
# the launcher runs under `env -i`: no real xset, D-Bus session or X display is
# reachable from here.
#
#   ./linux/tests/inhibit-idle.sh
#
# LINUX_SRC=<dir with run.sh and common.sh> tests another copy of the scripts.
#
# No `set -e`: a failed assertion must not stop the ones after it.
set -uo pipefail

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LINUX_SRC="${LINUX_SRC:-$TESTS_DIR/..}"

WORK="$(cd "$(mktemp -d)" && pwd -P)"
cleanup() {
  [[ -z "${KEEP:-}" ]] || { echo "kept $WORK" >&2; return; }
  # A case that failed half-way may have left stand-ins running.
  pkill -f -- "$WORK/" 2>/dev/null
  rm -rf "$WORK"
}
trap cleanup EXIT

FAILED=0

fail() {
  printf 'FAIL: %s\n' "$1" >&2
  FAILED=1
}

assert_eq() {
  local what="$1" expected="$2" actual="$3"
  if [[ "$expected" == "$actual" ]]; then
    printf 'ok: %s\n' "$what"
  else
    fail "$what"
    printf '  expected: %s\n  actual:   %s\n' "$expected" "$actual" >&2
  fi
}

# --- the private PATH -------------------------------------------------------

BIN="$WORK/bin"
mkdir -p "$BIN"
for tool in bash env dirname basename mkdir mktemp rm sed tr realpath cat sleep \
  nproc tail head cut grep awk uname id ls date find sort seq touch pkill wc; do
  path="$(command -v "$tool" 2>/dev/null || true)"
  [[ "$path" == /* ]] && ln -s "$path" "$BIN/$tool"
done

# A model of the X server's screensaver and DPMS, kept in $XSET_STATE as
# "<timeout> <cycle> <dpms: on|off|none>", for any display named ":fake*".
# It reads and prints what `xset q`
# does, and records every call in $LOG/xset.calls.
cat > "$BIN/xset" <<'EOF'
#!/usr/bin/env bash
[[ -n "${XSET_NOLOG:-}" ]] || printf '%s\n' "$*" >> "$LOG/xset.calls"
[[ "${DISPLAY:-}" == ":fake"* ]] || { echo "xset: unable to open display" >&2; exit 1; }
read -r timeout cycle dpms < "$XSET_STATE"
case "$*" in
  q)
    printf 'Keyboard Control:\n  auto repeat:  on    key click percent:  0    LED mask:  00000000\n'
    printf 'Screen Saver:\n  prefer blanking:  yes    allow exposures:  yes\n'
    printf '  timeout:  %s    cycle:  %s\nColors:\n  default colormap:  0x20    BlackPixel:  0x0    WhitePixel:  0xffffff\n' "$timeout" "$cycle"
    printf 'DPMS (Display Power Management Signaling):\n'
    case "$dpms" in
      none) printf '  Server does not have the DPMS Extension\n' ;;
      on) printf '  Standby: 600    Suspend: 600    Off: 600\n  DPMS is Enabled\n  Monitor is On\n' ;;
      off) printf '  Standby: 600    Suspend: 600    Off: 600\n  DPMS is Disabled\n' ;;
    esac
    exit 0
    ;;
esac
[[ -z "${XSET_FAIL:-}" ]] || exit 1
case "$*" in
  "s off") timeout=0 ;;
  "s "[0-9]*" "[0-9]*) set -- $*; timeout="$2"; cycle="$3" ;;
  "-dpms") [[ "$dpms" != none ]] || { echo "server does not have extension for -dpms option" >&2; exit 1; }; dpms=off ;;
  "+dpms") [[ "$dpms" != none ]] || exit 1; dpms=on ;;
  *) echo "xset stand-in: unexpected arguments: $*" >&2; exit 2 ;;
esac
printf '%s %s %s\n' "$timeout" "$cycle" "$dpms" > "$XSET_STATE"
# $XSET_SLOW: the change is made, but xset has not returned yet.
if [[ -n "${XSET_SLOW:-}" && "$*" == "s off" ]]; then
  touch "$LOG/xset.changed"
  sleep 3
fi
EOF

# gnome-session-inhibit and kde-inhibit: record the arguments, run the command
# given after the options as a child (as the real tools do), and mark
# themselves alive until they are killed. With $INHIBIT_EXIT set they fail at
# once instead, as the real tools do without a session bus.
for tool in gnome-session-inhibit kde-inhibit; do
  cat > "$BIN/$tool" <<'EOF'
#!/usr/bin/env bash
name="$(basename "$0")"
printf '%s\n' "$*" > "$LOG/$name.args"
[[ -z "${INHIBIT_EXIT:-}" ]] || exit 1
touch "$LOG/$name.alive"
trap 'rm -f "$LOG/$name.alive"; exit 143' TERM INT HUP
while [[ $# -gt 0 ]]; do
  case "$1" in
    --inhibit | --reason) shift 2 ;;
    --power | --screenSaver) shift ;;
    *) break ;;
  esac
done
"$@" &
printf '%s\n' "$!" > "$LOG/$name.child"
wait
rm -f "$LOG/$name.alive"
EOF
done

# umu-run: snapshots what the game would see, then returns $UMU_RC, or waits
# for a signal when $UMU_HOLD is set. $LOG/umu.started is written last, once
# the snapshots are complete.
cat > "$BIN/umu-run" <<'EOF'
#!/usr/bin/env bash
if [[ -n "${EXPECT_TOOL:-}" ]]; then
  for _ in $(seq 1 30); do
    [[ -e "$LOG/$EXPECT_TOOL.alive" ]] && break
    sleep 0.1
  done
fi
XSET_NOLOG=1 DISPLAY=:fake "$(dirname "$0")/xset" q > "$LOG/during.xset" 2>/dev/null || true
for tool in gnome-session-inhibit kde-inhibit; do
  [[ -e "$LOG/$tool.alive" ]] && echo "$tool" >> "$LOG/during.tools"
done
printf 'started\n' > "$LOG/umu.started"
if [[ -n "${UMU_HOLD:-}" ]]; then
  sleep 30 &
  wait
fi
exit "${UMU_RC:-0}"
EOF
chmod +x "$BIN"/*

# --- a launcher checkout the scripts can run in ------------------------------

REL="$WORK/rel"
mkdir -p "$REL/linux" "$REL/bin" "$WORK/proton" "$WORK/game"
cp "$LINUX_SRC/run.sh" "$LINUX_SRC/common.sh" "$REL/linux/"
printf 'binary\n' > "$REL/bin/larp.exe"
printf 'proton\n' > "$WORK/proton/proton"
printf 'exe\n' > "$WORK/game/game_scarlett_master.exe"
# An initialized prefix, so that run.sh has nothing to warn about before the
# game starts (the closed standard error case).
mkdir -p "$WORK/home/larp/pfx/pfx"
printf 'reg\n' > "$WORK/home/larp/pfx/pfx/system.reg"
mkdir -p "$WORK/home/larp/pfx/pfx/drive_c/windows/system32"
truncate -s 1000000 "$WORK/home/larp/pfx/pfx/drive_c/windows/system32/d3dcompiler_47.dll"

# What `xset q` printed on a desktop with the screensaver and DPMS at 600 s.
INITIAL="600 600 on"

# run_case <name> [VAR=value ...] -- [run.sh args...]
# Runs run.sh under `env -i` with a fresh $LOG and $XSET_STATE; leaves its exit
# code in $RC and its standard error in $LOG/err.
run_case() {
  local name="$1"
  shift
  local -a envs=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do
    envs+=("$1")
    shift
  done
  shift
  LOG="$WORK/log-$name"
  mkdir -p "$LOG"
  [[ -e "$LOG/state" ]] || printf '%s\n' "${INITIAL_STATE:-$INITIAL}" > "$LOG/state"
  env -i PATH="$BIN" HOME="$WORK/home" LARP_HOME="$WORK/home/larp" \
    LARP_LINUX_CONFIG=/dev/null LARP_NO_NIX_AUTO=1 LARP_LINUX_GPU=amd \
    PROTONPATH="$WORK/proton" LOG="$LOG" XSET_STATE="$LOG/state" \
    "${envs[@]}" \
    bash "$REL/linux/run.sh" --no-tail "$@" "$WORK/game" > "$LOG/out" 2> "$LOG/err"
  RC=$?
}

# hide <tool...> / unhide: take stand-ins off the private PATH and put them back.
hide() { for t in "$@"; do mv "$BIN/$t" "$WORK/$t.away"; done; }
unhide() { for t in "$@"; do mv "$WORK/$t.away" "$BIN/$t"; done; }

# start_bg <name> [VAR=value ...] : run.sh in the background, as run_case does,
# with job control on (set -m); leaves its PID in $pid.
start_bg() {
  local name="$1"
  shift
  LOG="$WORK/log-$name"
  mkdir -p "$LOG"
  [[ -e "$LOG/state" ]] || printf '%s\n' "${INITIAL_STATE:-$INITIAL}" > "$LOG/state"
  env -i PATH="$BIN" HOME="$WORK/home" LARP_HOME="$WORK/home/larp" \
    LARP_LINUX_CONFIG=/dev/null LARP_NO_NIX_AUTO=1 LARP_LINUX_GPU=amd \
    PROTONPATH="$WORK/proton" LOG="$LOG" XSET_STATE="$LOG/state" "$@" \
    bash "$REL/linux/run.sh" --no-tail "$WORK/game" > "$LOG/out" 2> "$LOG/err" &
  pid=$!
}

wait_for() { # <file> : up to 5 s
  for _ in $(seq 1 50); do
    [[ -e "$1" ]] && return 0
    sleep 0.1
  done
  return 1
}

infos() { grep '^info:' "$LOG/err" | tr '\n' '|'; }
started() { [[ -e "$LOG/umu.started" ]] && echo yes || echo no; }

xset_during() { sed -n 's/^  timeout:  \([0-9]*\) .*/\1/p;s/^  DPMS is \(.*\)/\1/p' "$LOG/during.xset" | tr '\n' ' '; }
state_after() { cat "$LOG/state"; }
calls() { cat "$LOG/xset.calls" 2>/dev/null | tr '\n' '|'; }
tools_during() { cat "$LOG/during.tools" 2>/dev/null | tr '\n' ' '; }

wait_gone() { # <pid> : up to 5 s
  for _ in $(seq 1 50); do
    kill -0 "$1" 2>/dev/null || return 0
    sleep 0.1
  done
  return 1
}

# What became of the watchdog a stand-in inhibitor started: gone, running or
# missing (never started).
watchdog_state() { # <tool>
  local pid
  pid="$(cat "$LOG/$1.child" 2>/dev/null)"
  [[ -n "$pid" ]] || { echo missing; return; }
  wait_gone "$pid" && echo gone || echo running
}

# --- larp_xset_idle_state ------------------------------------------------------

parse() {
  printf '%s\n' "$1" > "$WORK/parse-state"
  # shellcheck disable=SC2016
  env -i PATH="$BIN" LOG="$WORK" XSET_STATE="$WORK/parse-state" DISPLAY=:fake \
    bash -c 'source "$1"; larp_xset_idle_state' _ "$REL/linux/common.sh" 2>&1
}
assert_eq "xset q parsing: screensaver and DPMS on" "600 600 on" "$(parse '600 600 on')"
assert_eq "xset q parsing: odd values, DPMS off" "321 123 off" "$(parse '321 123 off')"
assert_eq "xset q parsing: screensaver already off, no DPMS extension" "0 600 none" "$(parse '0 600 none')"

# --- X11 without a desktop environment ---------------------------------------

run_case x11 DISPLAY=:fake XDG_SESSION_TYPE=x11 -- ; rc_x11=$RC
assert_eq "X11, no DE: the screensaver and DPMS are off while the game runs" "0 Disabled " "$(xset_during)"
assert_eq "X11, no DE: settings are exactly as they were afterwards" "$INITIAL" "$(state_after)"
assert_eq "X11, no DE: no desktop inhibitor is started" "" "$(tools_during)"
assert_eq "X11, no DE: the screensaver is switched off, then put back" "q|s off|-dpms|s 600 600|+dpms|" "$(calls)"
assert_eq "X11, no DE: the launcher says so" "info: keeping the screen awake while the game runs (xset; restored on exit)." "$(grep '^info:' "$LOG/err")"

# The game's exit code still reaches the caller.
run_case x11-rc DISPLAY=:fake XDG_SESSION_TYPE=x11 UMU_RC=7 -- ; rc_x11=$RC
assert_eq "X11: the game's exit code is returned" "7" "$rc_x11"
assert_eq "X11: settings are restored after a failing game" "$INITIAL" "$(state_after)"

# Odd values are put back exactly.
INITIAL_STATE="321 123 on" run_case x11-odd DISPLAY=:fake XDG_SESSION_TYPE=x11 --
assert_eq "X11: unusual timeout and cycle are restored exactly" "321 123 on" "$(state_after)"

# A session whose type is not set, but with a display, is X11.
run_case x11-notype DISPLAY=:fake --
assert_eq "X11 without XDG_SESSION_TYPE: handled as X11" "0 Disabled " "$(xset_during)"

# --- opt-out -------------------------------------------------------------------

for value in 0 off OFF false no; do
  run_case "optout-$value" DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_CURRENT_DESKTOP=GNOME \
    LARP_LINUX_INHIBIT_IDLE="$value" EXPECT_TOOL=never --
  assert_eq "LARP_LINUX_INHIBIT_IDLE=$value: xset is never called" "" "$(calls)"
  assert_eq "LARP_LINUX_INHIBIT_IDLE=$value: no inhibitor is started" "" "$(tools_during)"
done
printf 'LARP_LINUX_INHIBIT_IDLE=0\n' > "$WORK/optout.env"
run_case optout-conf DISPLAY=:fake XDG_SESSION_TYPE=x11 LARP_LINUX_CONFIG="$WORK/optout.env" --
assert_eq "LARP_LINUX_INHIBIT_IDLE=0 in linux.env: xset is never called" "" "$(calls)"

# --- Wayland ---------------------------------------------------------------------

run_case gnome-wl DISPLAY=:fake WAYLAND_DISPLAY=wayland-0 XDG_SESSION_TYPE=wayland \
  XDG_CURRENT_DESKTOP=GNOME EXPECT_TOOL=gnome-session-inhibit UMU_RC=5 --
assert_eq "GNOME Wayland: the game's exit code is returned" "5" "$RC"
assert_eq "GNOME Wayland: gnome-session-inhibit is up while the game runs" "gnome-session-inhibit " "$(tools_during)"
assert_eq "GNOME Wayland: it inhibits idle, around a watchdog" \
  "--inhibit idle --reason larp is running bash -c while kill -0 \"\$1\" 2>/dev/null; do sleep 1; done _ $(sed -n 's/.* _ \([0-9]*\)$/\1/p' "$LOG/gnome-session-inhibit.args")" \
  "$(cat "$LOG/gnome-session-inhibit.args")"
assert_eq "GNOME Wayland: the inhibitor is gone afterwards" "no" "$([[ -e "$LOG/gnome-session-inhibit.alive" ]] && echo yes || echo no)"
assert_eq "GNOME Wayland: the X server (Xwayland) is left alone" "" "$(calls)"
assert_eq "GNOME Wayland: the watchdog does not outlive the launcher" "gone" "$(watchdog_state gnome-session-inhibit)"

run_case kde-wl DISPLAY=:fake WAYLAND_DISPLAY=wayland-0 XDG_SESSION_TYPE=wayland \
  XDG_CURRENT_DESKTOP=KDE EXPECT_TOOL=kde-inhibit UMU_RC=5 --
assert_eq "KDE Wayland: the game's exit code is returned" "5" "$RC"
assert_eq "KDE Wayland: kde-inhibit is up while the game runs" "kde-inhibit " "$(tools_during)"
assert_eq "KDE Wayland: it inhibits power management and the screensaver" "--power --screenSaver" \
  "$(cut -d' ' -f1,2 "$LOG/kde-inhibit.args")"
assert_eq "KDE Wayland: the inhibitor is gone afterwards" "no" "$([[ -e "$LOG/kde-inhibit.alive" ]] && echo yes || echo no)"
assert_eq "KDE Wayland: the X server is left alone" "" "$(calls)"

run_case sway-wl DISPLAY=:fake WAYLAND_DISPLAY=wayland-0 XDG_SESSION_TYPE=wayland \
  XDG_CURRENT_DESKTOP=sway EXPECT_TOOL=never --
assert_eq "other Wayland compositor: nothing is started or changed" "|" "$(tools_during)|$(calls)"

# Each Wayland signal on its own is enough to leave the X server (Xwayland) alone.
run_case wl-display-only DISPLAY=:fake WAYLAND_DISPLAY=wayland-0 \
  XDG_CURRENT_DESKTOP=sway EXPECT_TOOL=never --
assert_eq "Wayland by WAYLAND_DISPLAY alone: the X server is left alone" "" "$(calls)"

run_case wl-type-only DISPLAY=:fake XDG_SESSION_TYPE=wayland \
  XDG_CURRENT_DESKTOP=sway EXPECT_TOOL=never --
assert_eq "Wayland by XDG_SESSION_TYPE alone: the X server is left alone" "" "$(calls)"

# --- GNOME / KDE on X11 ------------------------------------------------------------

run_case gnome-x11 DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_CURRENT_DESKTOP=ubuntu:GNOME \
  EXPECT_TOOL=gnome-session-inhibit --
assert_eq "GNOME X11 (ubuntu:GNOME): the inhibitor is held, the X server is left alone" \
  "gnome-session-inhibit |600 Enabled |" "$(tools_during)|$(xset_during)|$(calls)"

run_case kde-x11 DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_CURRENT_DESKTOP=KDE \
  EXPECT_TOOL=kde-inhibit --
assert_eq "KDE X11: the inhibitor is held, the X server is left alone" \
  "kde-inhibit |600 Enabled |" "$(tools_during)|$(xset_during)|$(calls)"

# Without a working session inhibitor, X11 falls back to xset.
hide gnome-session-inhibit
run_case gnome-x11-missing DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_CURRENT_DESKTOP=GNOME \
  EXPECT_TOOL=never UMU_RC=5 --
unhide gnome-session-inhibit
assert_eq "GNOME X11 without gnome-session-inhibit: xset instead, game's exit code returned" \
  "0 Disabled |$INITIAL|5" "$(xset_during)|$(state_after)|$RC"

run_case kde-x11-dies DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_CURRENT_DESKTOP=KDE \
  INHIBIT_EXIT=1 EXPECT_TOOL=never UMU_RC=6 --
assert_eq "KDE X11, inhibitor exits at once: xset instead, game's exit code returned" \
  "0 Disabled |$INITIAL|6" "$(xset_during)|$(state_after)|$RC"
assert_eq "KDE X11, inhibitor exits at once: the launcher says so, and claims xset only" \
  "info: kde-inhibit exited at once, so it is not keeping the screen awake.|info: keeping the screen awake while the game runs (xset; restored on exit).|" \
  "$(infos)"

# --- an inhibitor that exits at once ------------------------------------------------

run_case gnome-wl-dies DISPLAY=:fake WAYLAND_DISPLAY=wayland-0 XDG_SESSION_TYPE=wayland \
  XDG_CURRENT_DESKTOP=GNOME INHIBIT_EXIT=1 EXPECT_TOOL=never UMU_RC=7 --
assert_eq "GNOME Wayland, inhibitor exits at once: the game runs, its exit code is returned" \
  "yes|7" "$(started)|$RC"
assert_eq "GNOME Wayland, inhibitor exits at once: no claim to keep the screen awake" \
  "info: gnome-session-inhibit exited at once, so it is not keeping the screen awake.|" "$(infos)"

# A PID the inhibitor left behind may belong to another process by the time
# the launcher exits; that process must not be signalled.
sleep 30 &
victim=$!
# shellcheck disable=SC2016
env -i PATH="$BIN" LOG="$WORK" XDG_CURRENT_DESKTOP=GNOME INHIBIT_EXIT=1 \
  bash -c 'source "$1"; larp_inhibit_idle_start 2>/dev/null; sleep 0.5
    LARP_IDLE_HOLDER_PID="$2"; larp_inhibit_idle_stop' _ "$REL/linux/common.sh" "$victim"
sleep 0.2
assert_eq "an inhibitor that is no longer our child is not killed (stale PID)" "alive" \
  "$(kill -0 "$victim" 2>/dev/null && echo alive || echo killed)"
kill "$victim" 2>/dev/null
wait "$victim" 2>/dev/null

# --- tools missing, bare environments ---------------------------------------------

hide xset
run_case no-xset DISPLAY=:fake XDG_SESSION_TYPE=x11 UMU_RC=4 --
unhide xset
assert_eq "X11 without xset: the game runs, its exit code is returned, nothing is claimed" \
  "yes|4|" "$(started)|$RC|$(infos)"

hide xset gnome-session-inhibit kde-inhibit
run_case no-tools DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_CURRENT_DESKTOP=GNOME \
  EXPECT_TOOL=never UMU_RC=4 --
unhide xset gnome-session-inhibit kde-inhibit
assert_eq "no xset, gnome-session-inhibit or kde-inhibit: the game runs, its exit code is returned" \
  "yes|4" "$(started)|$RC"
assert_eq "no xset, gnome-session-inhibit or kde-inhibit: only the missing tool is reported" \
  "info: gnome-session-inhibit is not installed, so the desktop may blank the screen mid-game (gamepad input is not idle input).|" \
  "$(infos)"

run_case bare UMU_RC=4 --
assert_eq "bare env -i (no display, desktop or session variables): the game runs untouched" \
  "yes|4||" "$(started)|$RC|$(calls)|$(infos)"

# A closed standard error must not stop the launch before the game starts.
LOG="$WORK/log-closed-stderr"
mkdir -p "$LOG"
printf '%s\n' "$INITIAL" > "$LOG/state"
env -i PATH="$BIN" HOME="$WORK/home" LARP_HOME="$WORK/home/larp" \
  LARP_LINUX_CONFIG=/dev/null LARP_NO_NIX_AUTO=1 LARP_LINUX_GPU=amd \
  PROTONPATH="$WORK/proton" LOG="$LOG" XSET_STATE="$LOG/state" \
  DISPLAY=:fake XDG_SESSION_TYPE=x11 UMU_RC=4 \
  bash "$REL/linux/run.sh" --no-tail "$WORK/game" > "$LOG/out" 2>&-
RC=$?
assert_eq "closed standard error: the game still starts, its exit code is returned" "yes|4" "$(started)|$RC"
assert_eq "closed standard error: settings are restored" "$INITIAL" "$(state_after)"

# --- gamescope (Steam Deck Game Mode) ----------------------------------------------

run_case gamescope-wl DISPLAY=:fake XDG_SESSION_TYPE=x11 GAMESCOPE_WAYLAND_DISPLAY=gamescope-0 --
assert_eq "gamescope (GAMESCOPE_WAYLAND_DISPLAY): xset is never called, nothing is claimed" \
  "|" "$(calls)|$(infos)"
run_case gamescope-desktop DISPLAY=:fake XDG_CURRENT_DESKTOP=gamescope --
assert_eq "gamescope (XDG_CURRENT_DESKTOP=gamescope): xset is never called, nothing is claimed" \
  "|" "$(calls)|$(infos)"
run_case gamescope-case DISPLAY=:fake XDG_CURRENT_DESKTOP=Gamescope --
assert_eq "gamescope (XDG_CURRENT_DESKTOP=Gamescope, any case): xset is never called" "" "$(calls)"
run_case gamescope-list DISPLAY=:fake XDG_CURRENT_DESKTOP=KDE:gamescope EXPECT_TOOL=kde-inhibit \
  INHIBIT_EXIT=1 --
assert_eq "gamescope (XDG_CURRENT_DESKTOP=KDE:gamescope, a list): xset is never called" "" "$(calls)"

hide gnome-session-inhibit
run_case gnome-missing DISPLAY=:fake WAYLAND_DISPLAY=wayland-0 XDG_SESSION_TYPE=wayland \
  XDG_CURRENT_DESKTOP=GNOME EXPECT_TOOL=never --
unhide gnome-session-inhibit
assert_eq "GNOME without gnome-session-inhibit: the game still runs" "0|" "$RC|$(tools_during)"
assert_eq "GNOME without gnome-session-inhibit: the launcher says the tool is missing" "1" \
  "$(grep -c 'gnome-session-inhibit is not installed' "$LOG/err")"

# --- only what is needed is changed ----------------------------------------------------

INITIAL_STATE="600 600 none" run_case nodpms DISPLAY=:fake XDG_SESSION_TYPE=x11 --
assert_eq "X11 without the DPMS extension: only the screensaver is touched" "q|s off|s 600 600|" "$(calls)"
assert_eq "X11 without the DPMS extension: restored" "600 600 none" "$(state_after)"

INITIAL_STATE="0 600 off" run_case alreadyoff DISPLAY=:fake XDG_SESSION_TYPE=x11 --
assert_eq "screensaver and DPMS already off: nothing is changed or restored" "q|" "$(calls)"

INITIAL_STATE="600 600 off" run_case dpmsoff DISPLAY=:fake XDG_SESSION_TYPE=x11 --
assert_eq "DPMS disabled by the user stays disabled" "600 600 off" "$(state_after)"
assert_eq "DPMS disabled by the user: dpms is never switched" "q|s off|s 600 600|" "$(calls)"

run_case xset-fails DISPLAY=:fake XDG_SESSION_TYPE=x11 XSET_FAIL=1 UMU_RC=3 --
assert_eq "xset refusing changes: the game still runs and its exit code is returned" "3" "$RC"
assert_eq "xset refusing changes: nothing is restored that was not changed" "q|s off|-dpms|" "$(calls)"

run_case no-display XDG_SESSION_TYPE=x11 --
assert_eq "no DISPLAY: xset is never called" "" "$(calls)"

# --- no effect outside a real run ------------------------------------------------------

run_case dry DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_CURRENT_DESKTOP=GNOME -- --dry-run
assert_eq "--dry-run: nothing is started or changed" "|" "$(tools_during)|$(calls)"

run_case printenv DISPLAY=:fake XDG_SESSION_TYPE=x11 -- --print-env
assert_eq "--print-env: xset is never called" "" "$(calls)"

# --- leaving early ------------------------------------------------------------------------

# Ctrl-C and `kill` reach the launcher and the game together, as they do from a
# terminal: the game is the foreground child, the whole group is signalled.
# Job control gives each background job its own process group and leaves
# SIGINT enabled, which a plain `&` would not. Each signal is tried with xset
# (X11, no desktop) and with an inhibitor (KDE on Wayland).
set -m
signum() { case "$1" in INT) echo 2 ;; TERM) echo 15 ;; HUP) echo 1 ;; esac; }
for sig in INT TERM HUP; do
  start_bg "sig-$sig-x11" DISPLAY=:fake XDG_SESSION_TYPE=x11 UMU_HOLD=1
  wait_for "$LOG/umu.started"
  assert_eq "SIG$sig, X11: the game is running with the screen held awake" "0 Disabled " "$(xset_during)"
  kill -"$sig" -- "-$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  RC=$?
  assert_eq "SIG$sig, X11: the launcher ends by the signal" "$((128 + $(signum "$sig")))" "$RC"
  assert_eq "SIG$sig, X11: settings are restored" "$INITIAL" "$(state_after)"

  start_bg "sig-$sig-kde" DISPLAY=:fake WAYLAND_DISPLAY=wayland-0 XDG_SESSION_TYPE=wayland \
    XDG_CURRENT_DESKTOP=KDE EXPECT_TOOL=kde-inhibit UMU_HOLD=1
  wait_for "$LOG/umu.started"
  assert_eq "SIG$sig, KDE: the game is running with the inhibitor held" "kde-inhibit " "$(tools_during)"
  kill -"$sig" -- "-$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  RC=$?
  assert_eq "SIG$sig, KDE: the launcher ends by the signal" "$((128 + $(signum "$sig")))" "$RC"
  assert_eq "SIG$sig, KDE: the inhibitor is gone" "no" "$([[ -e "$LOG/kde-inhibit.alive" ]] && echo yes || echo no)"
  assert_eq "SIG$sig, KDE: the watchdog is gone" "gone" "$(watchdog_state kde-inhibit)"
done

# A signal while xset is changing the settings: what was changed is put back.
start_bg sig-mid-xset DISPLAY=:fake XDG_SESSION_TYPE=x11 XSET_SLOW=1
wait_for "$LOG/xset.changed"
kill -TERM "$pid" 2>/dev/null
wait "$pid" 2>/dev/null
assert_eq "SIGTERM while xset is switching the screensaver off: settings are restored" \
  "$INITIAL" "$(state_after)"

# SIGKILL cannot be caught, so settings stay changed, but the inhibitor's
# watchdog must still end by itself.
start_bg kill DISPLAY=:fake WAYLAND_DISPLAY=wl XDG_SESSION_TYPE=wayland \
  XDG_CURRENT_DESKTOP=GNOME UMU_HOLD=1
wait_for "$LOG/umu.started"
kill -KILL "$pid" 2>/dev/null
wait "$pid" 2>/dev/null
assert_eq "SIGKILL of the launcher: the watchdog ends by itself" "gone" "$(watchdog_state gnome-session-inhibit)"
kill -KILL -- "-$pid" 2>/dev/null

# After SIGKILL on X11 the settings stay changed; the next launch puts them
# back first (from \$XDG_RUNTIME_DIR), then holds the screen awake as usual.
mkdir -p "$WORK/runtime"
start_bg kill-x11 DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_RUNTIME_DIR="$WORK/runtime" UMU_HOLD=1
wait_for "$LOG/umu.started"
kill -KILL "$pid" 2>/dev/null
wait "$pid" 2>/dev/null
kill -KILL -- "-$pid" 2>/dev/null
assert_eq "SIGKILL on X11: the settings stay changed" "0 600 off" "$(state_after)"
run_case kill-x11 DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_RUNTIME_DIR="$WORK/runtime" --
assert_eq "SIGKILL on X11: the next launch holds the screen awake, then restores the old settings" \
  "0 Disabled |$INITIAL" "$(xset_during)|$(state_after)"
assert_eq "SIGKILL on X11: nothing is left saved after a clean exit" "" "$(ls "$WORK/runtime")"

# kill_x11 <name> [VAR=value ...] : a launcher on X11 that is SIGKILLed while
# the game runs, leaving the screen held awake and the old settings saved.
kill_x11() {
  local name="$1"
  shift
  start_bg "$name" DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_RUNTIME_DIR="$WORK/runtime" UMU_HOLD=1 "$@"
  wait_for "$LOG/umu.started"
  kill -KILL "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  kill -KILL -- "-$pid" 2>/dev/null
}

# The saved settings are put back even when this launch does not change them.
kill_x11 kill-optout
run_case kill-optout DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_RUNTIME_DIR="$WORK/runtime" \
  LARP_LINUX_INHIBIT_IDLE=0 --
assert_eq "SIGKILL on X11, next launch with LARP_LINUX_INHIBIT_IDLE=0: the old settings are restored" \
  "$INITIAL|" "$(state_after)|$(ls "$WORK/runtime")"

kill_x11 kill-inhibitor
run_case kill-inhibitor DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_RUNTIME_DIR="$WORK/runtime" \
  XDG_CURRENT_DESKTOP=KDE EXPECT_TOOL=kde-inhibit --
assert_eq "SIGKILL on X11, next launch holds an inhibitor: the old settings are restored" \
  "kde-inhibit |$INITIAL|" "$(tools_during)|$(state_after)|$(ls "$WORK/runtime")"

# One display's saved settings are not another display's to use or drop.
kill_x11 kill-display
run_case kill-display-other DISPLAY=:fake2 XDG_SESSION_TYPE=x11 XDG_RUNTIME_DIR="$WORK/runtime" --
run_case kill-display DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_RUNTIME_DIR="$WORK/runtime" --
assert_eq "SIGKILL on X11, a launch on another display first: the next launch here still restores" \
  "$INITIAL|" "$(state_after)|$(ls "$WORK/runtime")"

# The saved file names a PID that a later process may get once the launcher is
# dead; only the PID together with its start time means the launcher is alive.
# reown <file> <pid> [start time] : points the saved settings at <pid>.
reown() {
  local file="$1" new_pid="$2" start="${3:-}" fields
  read -r -a fields < "$file"
  fields[0]="$new_pid"
  [[ -z "$start" ]] || fields[1]="$start"
  printf '%s\n' "${fields[*]}" > "$file"
}
proc_start() { local s f; read -r s < "/proc/$1/stat"; read -r -a f <<< "${s##*) }"; echo "${f[19]}"; }
saved_file() { ls "$WORK/runtime"/larp-xset-idle* 2>/dev/null; }

kill_x11 kill-reused
sleep 0.1
sleep 30 &
reuser=$!
reown "$(saved_file)" "$reuser"
run_case kill-reused DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_RUNTIME_DIR="$WORK/runtime" --
assert_eq "SIGKILL on X11, its PID reused by another process: the next launch restores" \
  "$INITIAL|" "$(state_after)|$(saved_file)"
kill "$reuser" 2>/dev/null

# Positive control: a PID whose start time matches is a launcher still
# running, and its settings are left alone.
kill_x11 kill-alive
command rm -f "$LOG/xset.calls"
sleep 30 &
alive=$!
reown "$(saved_file)" "$alive" "$(proc_start "$alive")"
run_case kill-alive DISPLAY=:fake XDG_SESSION_TYPE=x11 XDG_RUNTIME_DIR="$WORK/runtime" --
assert_eq "a launcher still running on this display: its saved settings are left alone" \
  "0 600 off|1|" "$(state_after)|$(saved_file | wc -l | tr -d ' ')|$(calls)"
kill "$alive" 2>/dev/null
command rm -f "$WORK/runtime"/larp-xset-idle*
set +m

if [[ "$FAILED" -ne 0 ]]; then
  printf '\ninhibit-idle: FAILED\n' >&2
  exit 1
fi
printf '\ninhibit-idle: all passed\n'
