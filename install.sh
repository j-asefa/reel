#!/bin/sh
# Install reel on this machine: circuitreel, rentguard and reel in one environment, `reel` and `rentguard`
# commands on the PATH, and optionally the provider tools (SkyPilot, Modal) in an environment of their own.
#
#   ./install.sh                  pinned install at HEAD (DEFAULT): exports HEAD via `git archive` and installs
#                                 non-editably into $REEL_HOME/venv so checkout edits never change live commands
#   ./install.sh --pin <commit>   pinned install at a specific commit, branch, or ref (e.g. origin/main or a SHA)
#   ./install.sh --editable       in-place editable install from this checkout (for local development on a
#                                 private checkout; `git pull` updates it immediately)
#   ./install.sh --providers      also SkyPilot (with Lambda) and Modal, to rent GPUs
#   ./install.sh --cuda           a torch that uses this machine's NVIDIA GPU (default on Linux is the CPU build:
#                                 the machine reel runs on does not train, the rented one does)
#   ./install.sh --force          reinstall even if the existing venv's `rentguard status` reports a live watcher
#   REEL_HOME=/somewhere ./install.sh    where it goes (default ~/.reel); REEL_BIN is where the commands are linked
#                                 (default ~/.local/bin)
#
# Default mode is pinned (at HEAD): on a shared machine, agents switch branches or leave uncommitted edits in
# checkouts, and an editable install would silently change `rentguard` or `reel` under active GPU rentals.
# Pinned mode pins our three packages (circuitreel, rentguard, reel), not third-party dependencies (those
# resolve fresh on each install). Pinned installs record commit, date, mode, and source repo in
# $REEL_HOME/INSTALLED; re-run with a new commit from a persistent checkout (e.g. ~/projects/reel) to upgrade.
# Refuses to overwrite an existing $REEL_HOME/venv while `rentguard status` reports a running watcher unless
# --force is passed. Never touches credentials: `reel doctor` says which are missing and how to add them.
set -eu

ROOT=$(cd "$(dirname "$0")" && pwd)
HOME_DIR=${REEL_HOME:-$HOME/.reel}
BIN=${REEL_BIN:-$HOME/.local/bin}
PROVIDERS=0
CUDA=0
FORCE=0
MODE="pinned"
PIN_SET=0
EDITABLE_SET=0
PIN_REF="HEAD"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --pin)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        echo "install.sh: --pin requires a commit or ref (e.g. --pin origin/main)" >&2
        exit 2
      fi
      MODE="pinned"
      PIN_SET=1
      PIN_REF="$2"
      shift 2
      ;;
    --pin=*)
      PIN_REF="${1#--pin=}"
      if [ -z "$PIN_REF" ]; then
        echo "install.sh: --pin requires a commit or ref (e.g. --pin=origin/main)" >&2
        exit 2
      fi
      MODE="pinned"
      PIN_SET=1
      shift
      ;;
    --editable)
      MODE="editable"
      EDITABLE_SET=1
      shift
      ;;
    --providers)
      PROVIDERS=1
      shift
      ;;
    --cuda)
      CUDA=1
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      awk 'NR>1{if(/^#/){sub(/^# ?/,""); print} else exit}' "$0"
      exit 0
      ;;
    *)
      echo "install.sh: unknown option $1 (see --help)" >&2
      exit 2
      ;;
  esac
done

if [ "$PIN_SET" = 1 ] && [ "$EDITABLE_SET" = 1 ]; then
  echo "install.sh: --pin and --editable cannot be combined" >&2
  exit 2
fi

say() { printf '%s\n' "reel: $*"; }

STAGE=""
cleanup() {
  if [ -n "$STAGE" ] && [ -d "$STAGE" ]; then
    rm -rf "$STAGE"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 129' HUP
trap 'exit 143' TERM

COMMIT="unknown"
SHORT_COMMIT="unknown"

if [ "$MODE" = "pinned" ]; then
  if ! command -v git >/dev/null 2>&1; then
    echo "install.sh: git is required for pinned installs (or pass --editable)" >&2
    exit 2
  fi
  if ! git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "install.sh: $ROOT is not a git checkout; pinned installs require git (or pass --editable)" >&2
    exit 2
  fi
  if ! COMMIT=$(git -C "$ROOT" rev-parse --verify "${PIN_REF}^{commit}" 2>/dev/null); then
    echo "install.sh: cannot resolve commit '$PIN_REF' in $ROOT" >&2
    exit 2
  fi
  SHORT_COMMIT=$(git -C "$ROOT" rev-parse --short "$COMMIT")
else
  if command -v git >/dev/null 2>&1 && git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    COMMIT=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo "unknown")
    SHORT_COMMIT=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo "unknown")
  fi
fi

if [ "$FORCE" = 0 ] && [ -x "$HOME_DIR/venv/bin/rentguard" ] && [ -x "$HOME_DIR/venv/bin/python" ]; then
  # Run `rentguard status` directly from Python so large fleet JSON (>128 KB Linux MAX_ARG_STRLEN)
  # never crosses execve argv/environ, while preserving rentguard's exit code under POSIX sh.
  RG_CHECK=$("$HOME_DIR/venv/bin/python" -c '
import json, subprocess, sys
try:
    proc = subprocess.run([sys.argv[1], "status", "--json", "--no-refresh"], capture_output=True, text=True)
except OSError:
    print("empty 126 0")
    sys.exit(0)
out = (proc.stdout or "").strip()
if not out:
    print(f"empty {proc.returncode} 0")
    sys.exit(0)
try:
    rows = json.loads(out)
except Exception:
    print(f"error {proc.returncode} 0")
    sys.exit(0)
if not isinstance(rows, list):
    print(f"error {proc.returncode} 0")
    sys.exit(0)
active = sum(1 for r in rows if isinstance(r, dict) and str(r.get("watcher", "")).startswith("running"))
print(f"ok {proc.returncode} {active}")
' "$HOME_DIR/venv/bin/rentguard") || RG_CHECK="empty 1 0"
  IFS=' ' read -r RG_KIND RG_STATUS_RC ACTIVE_WATCHERS <<EOF
$RG_CHECK
EOF
  if [ "$RG_KIND" = "empty" ]; then
    say "warning: could not read rentguard status (exit $RG_STATUS_RC); proceeding (pass --force to silence)"
  elif [ "$RG_KIND" = "error" ]; then
    say "warning: could not read rentguard status (invalid JSON, exit $RG_STATUS_RC); proceeding (pass --force to silence)"
  elif [ "$ACTIVE_WATCHERS" -gt 0 ]; then
    echo "install.sh: refusing to reinstall into $HOME_DIR while $ACTIVE_WATCHERS rentguard watcher(s) are running: reinstalling under a live watcher can break its lazy imports. Wait until \`rentguard status\` shows no running watchers, or pass --force to override." >&2
    exit 1
  elif [ "$RG_STATUS_RC" -ne 0 ]; then
    say "warning: rentguard status exited $RG_STATUS_RC with 0 running watchers; proceeding (pass --force to silence)"
  fi
fi

if ! command -v uv >/dev/null 2>&1; then
  if [ -x "$HOME/.local/bin/uv" ]; then
    PATH="$HOME/.local/bin:$PATH"
  else
    say "installing uv (the Python installer this uses) into ~/.local/bin"
    (curl -LsSf https://astral.sh/uv/install.sh || wget -qO- https://astral.sh/uv/install.sh) | sh
    PATH="$HOME/.local/bin:$PATH"
  fi
fi

mkdir -p "$HOME_DIR/bin"
say "environment in $HOME_DIR/venv ($MODE at $SHORT_COMMIT)"
uv venv --quiet --allow-existing --python 3.12 "$HOME_DIR/venv"
PY="$HOME_DIR/venv/bin/python"

if [ "$(uname -s)" = "Linux" ] && [ "$CUDA" = 0 ]; then
  uv pip install --quiet --python "$PY" torch --index-url https://download.pytorch.org/whl/cpu
else
  uv pip install --quiet --python "$PY" torch
fi
APP=""
[ "$(uname -s)" = "Darwin" ] && APP=",app"

if [ "$MODE" = "pinned" ]; then
  STAGE=$(mktemp -d "${TMPDIR:-/tmp}/reel-install-XXXXXX")
  say "exporting commit $SHORT_COMMIT ($PIN_REF) to temporary stage"
  # Export only the three package directories (not the root workspace pyproject.toml,
  # whose [tool.uv.sources] workspace=true entries would make uv install them editably).
  git -C "$ROOT" archive --format=tar "$COMMIT" -- \
    packages/circuitreel packages/rentguard packages/reel | tar -xf - -C "$STAGE"
  uv pip install --quiet --python "$PY" --no-sources \
    --reinstall-package circuitreel --reinstall-package rentguard --reinstall-package reel \
    "$STAGE/packages/circuitreel" "$STAGE/packages/rentguard" "$STAGE/packages/reel[local$APP]"
else
  uv pip install --quiet --python "$PY" -e "$ROOT/packages/circuitreel" -e "$ROOT/packages/rentguard" \
    -e "$ROOT/packages/reel[local$APP]"
fi

if [ "$PROVIDERS" = 1 ]; then
  # Their own environment: SkyPilot pins versions of shared packages that differ from reel's.
  say "provider tools in $HOME_DIR/tools"
  uv venv --quiet --allow-existing --python 3.12 "$HOME_DIR/tools"
  uv pip install --quiet --python "$HOME_DIR/tools/bin/python" "skypilot[lambda]" modal
fi

INSTALLED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
cat > "$HOME_DIR/INSTALLED.tmp" <<META
commit=$COMMIT
short_commit=$SHORT_COMMIT
ref=$PIN_REF
mode=$MODE
installed_at=$INSTALLED_AT
repo=$ROOT
META
mv "$HOME_DIR/INSTALLED.tmp" "$HOME_DIR/INSTALLED"

# The commands: they point reel and rentguard at this installation and its provider tools, when present.
cat > "$HOME_DIR/bin/rentguard" <<WRAP
#!/bin/sh
# written by install.sh; run it again to change this
export REEL_INSTALLED="$HOME_DIR/INSTALLED"
[ -x "$HOME_DIR/tools/bin/modal" ] && export RENTGUARD_MODAL="\${RENTGUARD_MODAL:-$HOME_DIR/tools/bin/modal}"
exec "$HOME_DIR/venv/bin/rentguard" "\$@"
WRAP
chmod +x "$HOME_DIR/bin/rentguard"

cat > "$HOME_DIR/bin/reel" <<WRAP
#!/bin/sh
# written by install.sh; run it again to change this
export REEL_INSTALLED="$HOME_DIR/INSTALLED"
[ -x "$HOME_DIR/tools/bin/sky" ] && export REEL_SKY="\${REEL_SKY:-$HOME_DIR/tools/bin/sky}"
[ -x "$HOME_DIR/tools/bin/modal" ] && export REEL_MODAL="\${REEL_MODAL:-$HOME_DIR/tools/bin/modal}"
export REEL_RENTGUARD="\${REEL_RENTGUARD:-$HOME_DIR/bin/rentguard}"
exec "$HOME_DIR/venv/bin/reel" "\$@"
WRAP
chmod +x "$HOME_DIR/bin/reel"
mkdir -p "$BIN"
ln -sf "$HOME_DIR/bin/reel" "$BIN/reel"
ln -sf "$HOME_DIR/bin/rentguard" "$BIN/rentguard"

if [ "$(uname -s)" = "Darwin" ]; then
  # A double-clickable app: a folder macOS treats as an application, whose program starts `reel app`.
  APPDIR="$HOME/Applications/Reel.app"
  mkdir -p "$APPDIR/Contents/MacOS"
  cat > "$APPDIR/Contents/MacOS/Reel" <<RUN
#!/bin/sh
exec "$HOME_DIR/bin/reel" app >> "$HOME_DIR/app.log" 2>&1
RUN
  chmod +x "$APPDIR/Contents/MacOS/Reel"
  cat > "$APPDIR/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Reel</string>
  <key>CFBundleDisplayName</key><string>Reel</string>
  <key>CFBundleIdentifier</key><string>dev.reel.app</string>
  <key>CFBundleExecutable</key><string>Reel</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.0.1</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
  say "the app is $APPDIR (open it from Finder, or: open -a Reel); its log is $HOME_DIR/app.log"
fi

say "installed ($MODE at $SHORT_COMMIT). The commands are $BIN/reel and $BIN/rentguard"
say "metadata recorded in $HOME_DIR/INSTALLED"
case ":$PATH:" in
  *":$BIN:"*) ;;
  *) say "$BIN is not on your PATH: add it, or run $HOME_DIR/bin/reel and $HOME_DIR/bin/rentguard" ;;
esac
echo
"$HOME_DIR/bin/reel" doctor || true
