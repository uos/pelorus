#!/usr/bin/env bash
# Release build step, run by .forgejo/workflows/release.yml from the repository root.
set -euo pipefail
: "${CUDA_HOME:?Set CUDA_HOME to the release toolkit}"
test -x "$CUDA_HOME/bin/nvcc"
. scripts/release/transitional.bash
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

# An ELF dependency on libcuda or libvulkan would stop the loader before
# backend selection, so both are opened at runtime.
if readelf -d "dist/${ARCH}/pelorus" "dist/${ARCH}/libpelorus.so" | grep -E 'NEEDED.*lib(cuda|vulkan)'; then
  echo "Release artifacts must load the CUDA driver and the Vulkan loader at runtime" >&2
  exit 1
fi

# ------- DEB
set_deb_metadata() {
  local manifest=$1 key=$2 value=$3 tmp
  tmp=$(mktemp)
  toml set "$manifest" "package.metadata.deb.$key" "$value" > "$tmp"
  mv "$tmp" "$manifest"
}

# The CLI, C libraries, and development files take over the paths of the
# former accelerated packages.
set_takeover() {
  local manifest=$1 pattern=$2 former
  mapfile -t former < <(former_packages "$pattern")
  former=$(older_than "$VERSION" "${former[@]}")
  set_deb_metadata "$manifest" breaks "$former"
  set_deb_metadata "$manifest" replaces "$former"
}

set_deb_metadata pelorus_c/Cargo.toml name libpelorus
set_takeover pelorus_c/Cargo.toml 'libpelorus-%s'
set_deb_metadata pelorus_c/Cargo.toml depends '$auto'
set_deb_metadata pelorus_c/Cargo.toml recommends 'libvulkan1'
cargo deb --package pelorus_c --features gpu

set_deb_metadata pelorus_c/deb-dev/Cargo.toml name libpelorus-dev
set_takeover pelorus_c/deb-dev/Cargo.toml 'libpelorus-%s-dev'
# shaderc-sys can either bundle shaderc or link the system library. Export
# that library to static consumers only when Cargo linked it dynamically.
shaderc_library=$(readelf -d "dist/${ARCH}/libpelorus.so" \
  | sed -nE 's/.*Shared library: \[lib(shaderc[^.]*)\.so[^]]*\].*/\1/p')
dev_depends="libpelorus ( = ${VERSION} )"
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

set_deb_metadata pelorus_cli/Cargo.toml name pelorus
set_takeover pelorus_cli/Cargo.toml 'pelorus-%s'
set_deb_metadata pelorus_cli/Cargo.toml depends 'minot (>= 0.17.0), minot (<< 0.18.0~), dedrunk, marina, $auto'
set_deb_metadata pelorus_cli/Cargo.toml recommends 'libvulkan1'
cargo deb --package pelorus_cli --features gpu,rerun

mv target/debian/*.deb "dist/${ARCH}/"

# ------- TRANSITIONAL
for former in $(former_packages 'libpelorus-%s'); do
  build_transitional_deb "dist/${ARCH}" "$ARCH" "$VERSION" libpelorus "$former"
done
for former in $(former_packages 'libpelorus-%s-dev'); do
  build_transitional_deb "dist/${ARCH}" "$ARCH" "$VERSION" libpelorus-dev "$former"
done
for former in $(former_packages 'pelorus-%s'); do
  build_transitional_deb "dist/${ARCH}" "$ARCH" "$VERSION" pelorus "$former"
done
