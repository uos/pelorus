#!/usr/bin/env bash
# Release build step, run by .forgejo/workflows/release.yml from the repository root.
set -eo pipefail
. scripts/release/transitional.bash

# Install libpelorus. apt resolves the runtime libraries the build links.
VERSION=$(toml get --raw Cargo.toml workspace.package.version)
VERSION=$VERSION-1
apt-get update
apt-get install -y \
  "./deb-artifacts/$ARCH/libpelorus_${VERSION}_${ARCH}.deb" \
  "./deb-artifacts/$ARCH/libpelorus-dev_${VERSION}_${ARCH}.deb"

# Build
ulimit -n 65536
mkdir -p dist/${ARCH}
rustup self update
rustup toolchain uninstall stable
rustup toolchain install stable
rustup default stable
rustc --version

WD=$(pwd)
BUILD_DIR="$WD/glim_integration/pelorus_glim_odometry/build"
mkdir -p $BUILD_DIR
cd $BUILD_DIR
cmake ..
make -j2
cd $WD
cp "$BUILD_DIR/libodometry_estimation_pelorus.so" dist/${ARCH}/

# ------- DEB
updatetoml=glim_integration/pelorus_glim_odometry/Cargo.toml
DEB_NAME="libpelorus_glim_odometry"

set_deb_metadata() {
  local key=$1 value=$2 tmp
  tmp=$(mktemp)
  toml set "$updatetoml" "package.metadata.deb.$key" "$value" > "$tmp"
  mv "$tmp" "$updatetoml"
}

set_deb_metadata name "$DEB_NAME"
set_deb_metadata depends "libpelorus ( = ${VERSION} )"

# The plugin takes over the shared object of the former accelerated plugins.
mapfile -t former < <(former_packages "${DEB_NAME}-%s")
takeover=$(older_than "$VERSION" "${former[@]}")
set_deb_metadata breaks "$takeover"
set_deb_metadata replaces "$takeover"

cargo deb --package pelorus_glim_odometry --no-build
mv target/debian/*.deb dist/${ARCH}/

# ------- TRANSITIONAL
for name in "${former[@]}"; do
  build_transitional_deb "dist/${ARCH}" "$ARCH" "$VERSION" "$DEB_NAME" "$name"
done
