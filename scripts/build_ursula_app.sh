#!/usr/bin/env bash
# Package a clean, self-contained, double-clickable macOS dist/UrsulaGlass.app bundle.
# Uses existing release builds when present, or compiles them on demand (pass --rebuild to force).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

FORCE_REBUILD=0
for arg in "$@"; do
  case "$arg" in
    --rebuild)
      FORCE_REBUILD=1
      ;;
    -h|--help)
      cat <<'EOF'
Usage: scripts/build_ursula_app.sh [--rebuild]

Builds (or reuses existing) release artifacts and assembles dist/UrsulaGlass.app:
  - Contents/Info.plist
  - Contents/MacOS/UrsulaGlass
  - Contents/Frameworks/libursula_engine.dylib
  - Contents/Resources/ursula
EOF
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

SWIFT_PKG_DIR="${REPO_ROOT}/apps/UrsulaGlass"
SWIFT_BIN="${SWIFT_PKG_DIR}/.build/release/UrsulaGlass"
RUST_MANIFEST="${REPO_ROOT}/crates/ursula-engine/Cargo.toml"
RUST_RELEASE_DIR="${REPO_ROOT}/crates/ursula-engine/target/release"
RUST_DYLIB="${RUST_RELEASE_DIR}/libursula_engine.dylib"
RUST_CLI="${RUST_RELEASE_DIR}/ursula"

DIST_DIR="${REPO_ROOT}/dist"
APP_NAME="UrsulaGlass"
APP_DIR="${DIST_DIR}/${APP_NAME}.app"
CONTENTS_DIR="${APP_DIR}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
FRAMEWORKS_DIR="${CONTENTS_DIR}/Frameworks"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"

echo "[1/4] Checking release artifacts..."

if [[ "${FORCE_REBUILD}" -eq 1 || ! -x "${RUST_CLI}" || ! -f "${RUST_DYLIB}" ]]; then
  echo "  -> Building ursula-engine (release: ursula + libursula_engine.dylib)..."
  cargo build --release --manifest-path "${RUST_MANIFEST}"
else
  echo "  -> Reusing existing Rust release artifacts in ${RUST_RELEASE_DIR}"
fi

if [[ "${FORCE_REBUILD}" -eq 1 || ! -x "${SWIFT_BIN}" ]]; then
  echo "  -> Building UrsulaGlass SwiftUI app (release)..."
  (cd "${SWIFT_PKG_DIR}" && swift build -c release)
else
  echo "  -> Reusing existing Swift release binary ${SWIFT_BIN}"
fi

for required in "${SWIFT_BIN}" "${RUST_DYLIB}" "${RUST_CLI}"; do
  if [[ ! -e "${required}" ]]; then
    echo "ERROR: Required build artifact missing: ${required}" >&2
    exit 1
  fi
done

echo "[2/4] Assembling ${APP_DIR}..."
rm -rf "${APP_DIR}"
mkdir -p "${MACOS_DIR}" "${FRAMEWORKS_DIR}" "${RESOURCES_DIR}"

cp -f "${SWIFT_BIN}" "${MACOS_DIR}/${APP_NAME}"
chmod 755 "${MACOS_DIR}/${APP_NAME}"

cp -f "${RUST_DYLIB}" "${FRAMEWORKS_DIR}/libursula_engine.dylib"
chmod 755 "${FRAMEWORKS_DIR}/libursula_engine.dylib"

cp -f "${RUST_CLI}" "${RESOURCES_DIR}/ursula"
chmod 755 "${RESOURCES_DIR}/ursula"

printf 'APPL????' > "${CONTENTS_DIR}/PkgInfo"

cat > "${CONTENTS_DIR}/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>UrsulaGlass</string>
  <key>CFBundleExecutable</key>
  <string>UrsulaGlass</string>
  <key>CFBundleIdentifier</key>
  <string>io.ursula.glass</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>UrsulaGlass</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>0.2.0</string>
  <key>CFBundleVersion</key>
  <string>0.2.0</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSPrincipalClass</key>
  <string>NSApplication</string>
</dict>
</plist>
PLIST

echo "[3/4] Configuring dylib install name & ad-hoc signature..."
if command -v install_name_tool >/dev/null 2>&1; then
  install_name_tool -id "@rpath/libursula_engine.dylib" "${FRAMEWORKS_DIR}/libursula_engine.dylib" || true
  if ! otool -l "${MACOS_DIR}/${APP_NAME}" 2>/dev/null | grep -q "@executable_path/../Frameworks"; then
    install_name_tool -add_rpath "@executable_path/../Frameworks" "${MACOS_DIR}/${APP_NAME}" 2>/dev/null || true
  fi
else
  echo "  -> install_name_tool not available; skipping dylib ID rewrite"
fi

if command -v codesign >/dev/null 2>&1; then
  codesign --force --deep --sign - "${APP_DIR}" >/dev/null 2>&1 || true
fi

echo "[4/4] Verifying bundle..."
if command -v plutil >/dev/null 2>&1; then
  plutil -lint "${CONTENTS_DIR}/Info.plist"
fi

BUNDLE_SIZE="$(du -sh "${APP_DIR}" | awk '{print $1}')"
echo "Bundle path: ${APP_DIR}"
echo "Bundle size: ${BUNDLE_SIZE}"
ls -lh "${MACOS_DIR}/${APP_NAME}" "${FRAMEWORKS_DIR}/libursula_engine.dylib" "${RESOURCES_DIR}/ursula" "${CONTENTS_DIR}/Info.plist"
file "${MACOS_DIR}/${APP_NAME}" "${FRAMEWORKS_DIR}/libursula_engine.dylib" "${RESOURCES_DIR}/ursula"

if command -v otool >/dev/null 2>&1; then
  echo "Dylib install ID: $(otool -D "${FRAMEWORKS_DIR}/libursula_engine.dylib" | tail -n +2 | tr -d '\n')"
fi

if command -v codesign >/dev/null 2>&1; then
  if codesign --verify --deep --strict --verbose=2 "${APP_DIR}" 2>&1; then
    echo "Codesign verification: OK (ad-hoc)"
  else
    echo "Codesign verification: non-fatal warning (unsigned/ad-hoc environment)"
  fi
fi

echo "Done: ${APP_DIR} (${BUNDLE_SIZE})"
