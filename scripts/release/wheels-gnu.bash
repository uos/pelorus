#!/usr/bin/env bash
# Release build step, run by .forgejo/workflows/release.yml from the repository root.
#
# Builds the glibc Linux wheels with CUDA, Vulkan and CPU backends. Built on
# jammy with glibc 2.35, maturin tags them manylinux_2_35 or lower, which covers Ubuntu 22.04 and newer,
# Debian 12 and newer, and JetPack 6. maturin calls patchelf to bundle libraries
# outside the manylinux policy, such as libgcc_s, into the wheel.
set -euo pipefail
: "${CUDA_HOME:?Set CUDA_HOME to the release toolkit}"
test -x "$CUDA_HOME/bin/nvcc"
ulimit -n 65536
apt-get update
apt-get install -y cmake libvulkan-dev patchelf
rustup self update
rustup toolchain uninstall stable
rustup toolchain install stable
rustup default stable
rustc --version
rustup target add "$TARGET"

# for ring
export CFLAGS_aarch64_unknown_linux_gnu="-D__ARM_ARCH=8"

maturin build --manifest-path pelorus_cli/Cargo.toml --release --features gpu,rerun --target "$TARGET"
maturin build --manifest-path pelorus_py/Cargo.toml --release --features gpu --target "$TARGET"

# PyPI rejects wheels without a manylinux tag.
for wheel in target/wheels/*.whl; do
  case "$wheel" in
    *manylinux*) ;;
    *)
      echo "$wheel has no manylinux platform tag" >&2
      exit 1
      ;;
  esac
done
