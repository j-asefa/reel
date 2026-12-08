#!/bin/sh
# Install reel on this machine: circuitreel, rentguard and reel in one environment, `reel` and `rentguard`
# commands on the PATH, and optionally the provider tools (SkyPilot, Modal) in an environment of their own.
#
#   ./install.sh                 reel and rentguard: the MCP server, the page, the guard, checks, local training and probing
#   ./install.sh --providers     also SkyPilot (with Lambda) and Modal, to rent GPUs
#   ./install.sh --cuda          a torch that uses this machine's NVIDIA GPU (default on Linux is the CPU build:
#                                the machine reel runs on does not train, the rented one does)
#   REEL_HOME=/somewhere ./install.sh    where it goes (default ~/.reel); REEL_BIN is where the commands are linked
#                                (default ~/.local/bin)
#
# It installs from this checkout in place, so `git pull` updates it. Run it again after a pull that changes
# dependencies. It never touches credentials: `reel doctor` says which are missing and how to add them.
set -eu

ROOT=$(cd "$(dirname "$0")" && pwd)
HOME_DIR=${REEL_HOME:-$HOME/.reel}
BIN=${REEL_BIN:-$HOME/.local/bin}
PROVIDERS=0
CUDA=0
for arg in "$@"; do
  case "$arg" in
    --providers) PROVIDERS=1 ;;
    --cuda) CUDA=1 ;;
    -h|--help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "install.sh: unknown option $arg (see --help)" >&2; exit 2 ;;
  esac
done

say() { printf '%s\n' "reel: $*"; }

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
say "environment in $HOME_DIR/venv"
uv venv --quiet --allow-existing --python 3.12 "$HOME_DIR/venv"
PY="$HOME_DIR/venv/bin/python"

if [ "$(uname -s)" = "Linux" ] && [ "$CUDA" = 0 ]; then
  uv pip install --quiet --python "$PY" torch --index-url https://download.pytorch.org/whl/cpu
else
  uv pip install --quiet --python "$PY" torch
fi
APP=""
[ "$(uname -s)" = "Darwin" ] && APP=",app"
uv pip install --quiet --python "$PY" -e "$ROOT/packages/circuitreel" -e "$ROOT/packages/rentguard" \
  -e "$ROOT/packages/reel[local$APP]"

if [ "$PROVIDERS" = 1 ]; then
  # Their own environment: SkyPilot pins versions of shared packages that differ from reel's.
  say "provider tools in $HOME_DIR/tools"
  uv venv --quiet --allow-existing --python 3.12 "$HOME_DIR/tools"
  uv pip install --quiet --python "$HOME_DIR/tools/bin/python" "skypilot[lambda]" modal
fi

# The commands: they point reel and rentguard at the provider tools installed above, when they are there.
cat > "$HOME_DIR/bin/rentguard" <<WRAP
#!/bin/sh
# written by install.sh; run it again to change this
[ -x "$HOME_DIR/tools/bin/modal" ] && export RENTGUARD_MODAL="\${RENTGUARD_MODAL:-$HOME_DIR/tools/bin/modal}"
exec "$HOME_DIR/venv/bin/rentguard" "\$@"
WRAP
chmod +x "$HOME_DIR/bin/rentguard"

cat > "$HOME_DIR/bin/reel" <<WRAP
#!/bin/sh
# written by install.sh; run it again to change this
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

say "installed. The commands are $BIN/reel and $BIN/rentguard"
case ":$PATH:" in
  *":$BIN:"*) ;;
  *) say "$BIN is not on your PATH: add it, or run $HOME_DIR/bin/reel and $HOME_DIR/bin/rentguard" ;;
esac
echo
"$HOME_DIR/bin/reel" doctor || true
