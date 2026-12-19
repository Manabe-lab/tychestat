#!/bin/sh
# Builds TycheStat.app for macOS on Apple silicon (arm64), on Linux.
#
#   tools/macos/build_macos.sh [build-dir]
#
# The app bundles a relocatable CPython (python-build-standalone, the builds uv uses), macOS wheels
# of every dependency pinned to the locally tested versions, and the app. Its executable is a small
# script that starts the server in the background (it stops by itself 5 minutes after the last
# TycheStat page is closed) and opens the browser. The result is a zip in dist/.
# Not signed or notarized: see tools/macos/README_macos.txt for the first start.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BUILD=${1:-$ROOT/build/macos}
PBS_TAG=${PBS_TAG:-20261201}
PBS_FILE=${PBS_FILE:-cpython-3.12.16+20261201-aarch64-apple-darwin-install_only.tar.gz}
VERSION=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$ROOT/backend/statbench/server.py")
PIP="$ROOT/.venv/bin/python -m pip"

echo "TycheStat $VERSION (macOS arm64) -> $BUILD"
mkdir -p "$BUILD/downloads/wheels" "$ROOT/dist"
APP="$BUILD/TycheStat.app"
rm -rf -- "$APP"
RES="$APP/Contents/Resources"
mkdir -p "$APP/Contents/MacOS" "$RES/app"

# 1. Python, checked against the SHA256SUMS of the release
TGZ="$BUILD/downloads/$PBS_FILE"
URL="https://github.com/astral-sh/python-build-standalone/releases/download/$PBS_TAG"
[ -f "$TGZ" ] || curl -sSfL -o "$TGZ" "$URL/$(printf %s "$PBS_FILE" | sed 's/+/%2B/')"
[ -f "$BUILD/downloads/SHA256SUMS-$PBS_TAG" ] || curl -sSfL -o "$BUILD/downloads/SHA256SUMS-$PBS_TAG" "$URL/SHA256SUMS"
(cd "$BUILD/downloads" && grep " $PBS_FILE\$" "SHA256SUMS-$PBS_TAG" | sha256sum -c -)
tar -xzf "$TGZ" -C "$RES"          # -> Resources/python/bin/python3 ...
SITE="$RES/python/lib/python3.12/site-packages"

# 2. macOS wheels (arm64), pinned to the versions tested on Linux
$ROOT/.venv/bin/python -m pip freeze --exclude-editable | grep -vE '^(pytest|httpx|httpcore|iniconfig|pluggy|certifi|sniffio|pygments)==' > "$BUILD/constraints.txt"
PLAT="--platform macosx_11_0_arm64 --platform macosx_12_0_arm64 --platform macosx_13_0_arm64 --platform macosx_14_0_arm64 --platform macosx_10_9_universal2 --platform macosx_11_0_universal2"
# scikit-survival depends on ecos, which has no macOS arm64 wheel for Python 3.12. ecos is only
# used by its survival SVM models; TycheStat uses only kaplan_meier_estimator. So scikit-survival
# goes in without dependency resolution, and its other dependencies are listed here.
REQ="$BUILD/requirements_macos.txt"
grep -v '^scikit-survival==' "$ROOT/backend/requirements.txt" > "$REQ"
printf 'osqp\nnumexpr\nnarwhals\njoblib\n' >> "$REQ"
SKSURV=$(grep '^scikit-survival==' "$ROOT/backend/requirements.txt")
# shellcheck disable=SC2086
$PIP download -q --only-binary=:all: $PLAT --python-version 3.12 --implementation cp --abi cp312 --abi abi3 --abi none \
    -r "$REQ" -c "$BUILD/constraints.txt" -d "$BUILD/downloads/wheels"
# shellcheck disable=SC2086
$PIP download -q --no-deps --only-binary=:all: $PLAT --python-version 3.12 --implementation cp --abi cp312 --abi abi3 --abi none \
    "$SKSURV" -d "$BUILD/downloads/wheels"
# shellcheck disable=SC2086
$PIP install -q --no-index --find-links "$BUILD/downloads/wheels" --only-binary=:all: $PLAT --python-version 3.12 --implementation cp \
    --upgrade --target "$SITE" -r "$REQ" -c "$BUILD/constraints.txt"
# shellcheck disable=SC2086
$PIP install -q --no-index --no-deps --find-links "$BUILD/downloads/wheels" --only-binary=:all: $PLAT --python-version 3.12 --implementation cp \
    --target "$SITE" "$SKSURV"
rm -rf -- "$SITE/bin"
find "$SITE" -mindepth 2 -type d -name tests -prune -exec rm -rf -- {} +   # the libraries' test suites (not needed)
# the oldest macOS every wheel supports
MINOS=$(ls "$BUILD/downloads/wheels" | sed -n 's/.*macosx_\([0-9]*\)_\([0-9]*\)_\(arm64\|universal2\).*/\1.\2/p' | sort -t. -k1,1n -k2,2n | tail -1)
MINOS=${MINOS:-11.0}

# 3. The app, the documents, the launcher, the icon and Info.plist
cp -r "$ROOT/backend/statbench" "$RES/app/statbench"
find "$RES/app" -name __pycache__ -type d -prune -exec rm -rf -- {} +
mkdir -p "$RES/tools"
cp "$ROOT/README.md" "$ROOT/README.ja.md" "$ROOT/LICENSE" "$RES/"
cp "$ROOT/tools/install_r_packages.R" "$RES/tools/install_r_packages.R"
cp "$ROOT/tools/macos/TycheStat.sh" "$APP/Contents/MacOS/TycheStat"
chmod 755 "$APP/Contents/MacOS/TycheStat"
"$ROOT/.venv/bin/python" -c "
from PIL import Image
im = Image.open('$ROOT/backend/statbench/static/logo-mark.png').convert('RGBA').resize((1024, 1024), Image.LANCZOS)
im.save('$RES/tychestat.icns')
"
sed -e "s/@VERSION@/$VERSION/g" -e "s/@MINOS@/$MINOS/g" "$ROOT/tools/macos/Info.plist" > "$APP/Contents/Info.plist"

# 4. Zip (keeps the symbolic links and the executable bits of the bundle)
OUT="$ROOT/dist/TycheStat-$VERSION-macos-arm64.zip"
rm -f -- "$OUT"
cp "$ROOT/tools/macos/README_macos.txt" "$BUILD/README_macos.txt"
(cd "$BUILD" && zip -q -r -y -9 "$OUT" TycheStat.app README_macos.txt)
echo "minimum macOS: $MINOS"
ls -la "$OUT"
sha256sum "$OUT"
