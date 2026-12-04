#!/usr/bin/env bash
# Release build step, run by .forgejo/workflows/release.yml from the repository root.
set -euo pipefail
: "${CUDA_HOME:?Set CUDA_HOME to the release toolkit}"
test -x "$CUDA_HOME/bin/nvcc"
ulimit -n 65536
apt-get update
apt-get install -y cmake dpkg-dev libvulkan-dev
VERSION=$(toml get --raw Cargo.toml workspace.package.version)
VERSION=$VERSION-1
rustup self update
rustup toolchain uninstall stable
rustup toolchain install stable
rustup default stable
rustc --version
mkdir -p "dist/${ARCH}"

# ------- RAW
cargo build -p pelorus_c --release --features gpu
mv target/release/libpelorus.so dist/${ARCH}/
mv target/release/libpelorus.a dist/${ARCH}/

cargo build -p pelorus_cli --release --features gpu,rerun
mv target/release/pelorus dist/${ARCH}/

# An ELF dependency on libcuda would stop the loader before backend selection.
if readelf -d "dist/${ARCH}/pelorus" "dist/${ARCH}/libpelorus.so" | grep 'NEEDED.*libcuda'; then
  echo "GPU release artifacts must load the CUDA driver at runtime" >&2
  exit 1
fi

# ------- DEB
set_deb_metadata() {
  local manifest=$1 key=$2 value=$3 tmp
  tmp=$(mktemp)
  toml set "$manifest" "package.metadata.deb.$key" "$value" >"$tmp"
  mv "$tmp" "$manifest"
}

# The CLI, C libraries, and development files share paths with earlier variants.
set_package_variant() {
  local manifest=$1 name=$2 replaces=$3
  set_deb_metadata "$manifest" name "$name"
  set_deb_metadata "$manifest" conflicts "$replaces"
  set_deb_metadata "$manifest" replaces "$replaces"
}

set_package_variant pelorus_c/Cargo.toml libpelorus-gpu \
  'libpelorus, libpelorus-cuda12-6, libpelorus-cuda12-8, libpelorus-cuda13-1, libpelorus-vulkan'
set_deb_metadata pelorus_c/Cargo.toml depends 'libvulkan1, $auto'
cargo deb --package pelorus_c --features gpu

set_package_variant pelorus_c/deb-dev/Cargo.toml libpelorus-gpu-dev \
  'libpelorus-dev, libpelorus-cuda12-6-dev, libpelorus-cuda12-8-dev, libpelorus-cuda13-1-dev, libpelorus-vulkan-dev'
# shaderc-sys can either bundle shaderc or link the system library. Export
# that library to static consumers only when Cargo linked it dynamically.
shaderc_library=$(readelf -d "dist/${ARCH}/libpelorus.so" |
  sed -nE 's/.*Shared library: \[lib(shaderc[^.]*)\.so[^]]*\].*/\1/p')
dev_depends="libpelorus-gpu ( = ${VERSION} ), libvulkan-dev"
if [[ -n "$shaderc_library" ]]; then
  dev_depends+=", libshaderc-dev"
fi
set_deb_metadata pelorus_c/deb-dev/Cargo.toml depends "$dev_depends"

cmake -S pelorus_c -B pelorus_c/build -DCMAKE_INSTALL_PREFIX=/usr \
  -DPELORUS_FEATURE_CUDA=ON -DPELORUS_FEATURE_VULKAN=ON \
  -DPELORUS_STATIC_SHADERC_LIBRARY="$shaderc_library"
cp pelorus_c/build/pelorus.pc pelorus_c/deb-dev/pelorus.pc
cp pelorus_c/build/pelorusConfig.cmake pelorus_c/deb-dev/pelorusConfig.cmake
cp pelorus_c/build/pelorusConfigVersion.cmake pelorus_c/deb-dev/pelorusConfigVersion.cmake
cargo deb --package libpelorus-dev

set_package_variant pelorus_cli/Cargo.toml pelorus-gpu \
  'pelorus, pelorus-cuda12-6, pelorus-cuda12-8, pelorus-cuda13-1, pelorus-vulkan'
set_deb_metadata pelorus_cli/Cargo.toml depends 'minot (>= 0.16.0), minot (<< 0.17.0~), libvulkan1, $auto'
cargo deb --package pelorus_cli --features gpu,rerun

mv target/debian/*.deb "dist/${ARCH}/"
