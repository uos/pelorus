#!/usr/bin/env bash
# Release build step, run by .forgejo/workflows/release.yml from the repository root.
set -eo pipefail

# Install libpelorus
VERSION=$(toml get --raw Cargo.toml workspace.package.version)
VERSION=$VERSION-1
dpkg -i "./deb-artifacts/$ARCH/libpelorus_${VERSION}_${ARCH}.deb"
dpkg -i "./deb-artifacts/$ARCH/libpelorus-dev_${VERSION}_${ARCH}.deb"

# Build
ulimit -n 65536
VERSION=$(toml get --raw Cargo.toml workspace.package.version)
VERSION=$VERSION-1
mkdir -p dist/${ARCH}
rustup self update
rustup toolchain uninstall stable
rustup toolchain install stable
rustup default stable
rustc --version

# - set name
updatetoml=glim_integration/pelorus_glim_odometry/Cargo.toml
DEB_NAME="libpelorus_glim_odometry"
tmp=$(mktemp)
toml set "$updatetoml" 'package.metadata.deb.name' "$DEB_NAME" >"$tmp"
mv "$tmp" "$updatetoml"

WD=$(pwd)
BUILD_DIR="$WD/glim_integration/pelorus_glim_odometry/build"
mkdir -p $BUILD_DIR
cd $BUILD_DIR
cmake ..
make -j2
cd $WD
cp "$BUILD_DIR/libodometry_estimation_pelorus.so" dist/${ARCH}/

# ---- CPU
DEB_NAME="libpelorus_glim_odometry"
LIB_DEB="libpelorus"

tmp=$(mktemp)
toml set "$updatetoml" 'package.metadata.deb.name' "$DEB_NAME" >"$tmp"
mv "$tmp" "$updatetoml"
tmp=$(mktemp)
toml set "$updatetoml" 'package.metadata.deb.depends' "${LIB_DEB} ( = ${VERSION} )" >"$tmp"
mv "$tmp" "$updatetoml"
cargo deb --package pelorus_glim_odometry --no-build
mv target/debian/*.deb dist/${ARCH}/

# ---- GPU
DEB_NAME="libpelorus-glim-odometry-gpu"
LIB_DEB="libpelorus-gpu"

tmp=$(mktemp)
toml set "$updatetoml" 'package.metadata.deb.name' "$DEB_NAME" >"$tmp"
mv "$tmp" "$updatetoml"
tmp=$(mktemp)
toml set "$updatetoml" 'package.metadata.deb.depends' "${LIB_DEB} ( = ${VERSION} )" >"$tmp"
mv "$tmp" "$updatetoml"

# GPU and CPU versions of the plugin install the same shared object.
replaces='libpelorus-glim-odometry, libpelorus-glim-odometry-cuda12-6, libpelorus-glim-odometry-cuda12-8, libpelorus-glim-odometry-vulkan'
for key in conflicts replaces; do
  tmp=$(mktemp)
  toml set "$updatetoml" "package.metadata.deb.$key" "$replaces" >"$tmp"
  mv "$tmp" "$updatetoml"
done

cargo deb --package pelorus_glim_odometry --no-build
mv target/debian/*.deb dist/${ARCH}/
