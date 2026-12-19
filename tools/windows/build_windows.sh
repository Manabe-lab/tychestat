#!/bin/sh
# Builds the Windows installer (TycheStat-<version>-setup.exe) on Linux.
#
#   tools/windows/build_windows.sh [build-dir]
#
# No Windows machine is needed: the official Windows "embeddable" Python and Windows wheels of
# every dependency (the versions in backend/requirements.txt and the local .venv) are downloaded
# and put next to the app; NSIS (makensis) turns the folder into a per-user installer that needs
# no administrator rights. The result is written to dist/.
#
# Needs: the project's .venv (for pip), curl, unzip, and makensis. makensis can be unpacked
# without root:  apt-get download nsis nsis-common && dpkg-deb -x <each .deb> <dir>
# then set MAKENSIS=<dir>/usr/bin/makensis NSISDIR=<dir>/usr/share/nsis.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BUILD=${1:-$ROOT/build/windows}
PYVER=${PYVER:-3.12.10}                     # last 3.12 release with Windows binaries
PYZIP_SHA256=4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3
MAKENSIS=${MAKENSIS:-makensis}
VERSION=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$ROOT/backend/statbench/server.py")
PIP="$ROOT/.venv/bin/python -m pip"

echo "TycheStat $VERSION -> $BUILD"
mkdir -p "$BUILD/downloads/python" "$BUILD/downloads/wheels" "$ROOT/dist"
STAGE="$BUILD/TycheStat"
rm -rf -- "$STAGE"
mkdir -p "$STAGE/python" "$STAGE/app"

# 1. Python (embeddable package from python.org), checked against its known SHA-256
ZIP="$BUILD/downloads/python/python-$PYVER-embed-amd64.zip"
[ -f "$ZIP" ] || curl -sSfL -o "$ZIP" "https://www.python.org/ftp/python/$PYVER/python-$PYVER-embed-amd64.zip"
if [ "$PYVER" = 3.12.10 ]; then
    echo "$PYZIP_SHA256  $ZIP" | sha256sum -c -
fi
unzip -q "$ZIP" -d "$STAGE/python"
PTH=$(ls "$STAGE"/python/python3*._pth)
ZIPNAME=$(basename "$PTH" ._pth).zip
# where the embedded Python looks for modules: its own library, the packages, and the app
printf '%s\r\n' "$ZIPNAME" "." "Lib\\site-packages" "..\\app" "import site" > "$PTH"

# 2. Windows wheels of every dependency, pinned to the versions tested on Linux
$ROOT/.venv/bin/python -m pip freeze --exclude-editable | grep -vE '^(pytest|httpx|httpcore|iniconfig|pluggy|certifi|sniffio|pygments)==' > "$BUILD/constraints.txt"
$PIP download -q --only-binary=:all: --platform win_amd64 --python-version 3.12 --implementation cp \
    --abi cp312 --abi abi3 --abi none -r "$ROOT/backend/requirements.txt" -c "$BUILD/constraints.txt" -d "$BUILD/downloads/wheels"
$PIP install -q --no-index --find-links "$BUILD/downloads/wheels" --only-binary=:all: --platform win_amd64 --python-version 3.12 \
    --implementation cp --target "$STAGE/python/Lib/site-packages" -r "$ROOT/backend/requirements.txt" -c "$BUILD/constraints.txt"
rm -rf -- "$STAGE/python/Lib/site-packages/bin"
# the libraries' own test suites are not needed to run TycheStat (checked: TycheStat's tests pass
# without them); removing them saves ~150 MB and keeps paths well below Windows' 260-character limit
find "$STAGE/python/Lib/site-packages" -mindepth 2 -type d -name tests -prune -exec rm -rf -- {} +

# 3. The app, its documents, the launcher and the icon
cp -r "$ROOT/backend/statbench" "$STAGE/app/statbench"
find "$STAGE/app" -name __pycache__ -type d -prune -exec rm -rf -- {} +
mkdir -p "$STAGE/tools"
cp "$ROOT/README.md" "$ROOT/README.ja.md" "$ROOT/LICENSE" "$STAGE/"
cp "$ROOT/tools/install_r_packages.R" "$STAGE/tools/install_r_packages.R"
sed 's/$/\r/' "$ROOT/tools/windows/TycheStat.bat" > "$STAGE/TycheStat.bat"   # Windows line endings
"$ROOT/.venv/bin/python" -c "
from PIL import Image
im = Image.open('$ROOT/backend/statbench/static/logo-mark.png').convert('RGBA')
im.save('$STAGE/tychestat.ico', sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
"

# 4. The installer
OUT="$ROOT/dist/TycheStat-$VERSION-setup.exe"
"$MAKENSIS" -V2 -DVERSION="$VERSION" -DSTAGE="$STAGE" -DOUTFILE="$OUT" "$ROOT/tools/windows/tychestat.nsi"

# 5. The portable version: the same folder as a zip, plus a short how-to
sed 's/$/\r/' "$ROOT/tools/windows/README_portable.txt" > "$STAGE/README_portable.txt"
ZIPOUT="$ROOT/dist/TycheStat-$VERSION-portable.zip"
rm -f -- "$ZIPOUT"
(cd "$BUILD" && zip -q -r -9 "$ZIPOUT" TycheStat)
rm -f -- "$STAGE/README_portable.txt"

ls -la "$OUT" "$ZIPOUT"
sha256sum "$OUT" "$ZIPOUT"
