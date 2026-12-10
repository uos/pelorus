#!/usr/bin/env bash
# Release build step, run by .forgejo/workflows/release.yml from the repository root.
set -euo pipefail
: "${CUDA_HOME:?Set CUDA_HOME to the release toolkit}"
test -x "$CUDA_HOME/bin/nvcc"
ulimit -n 65536
apt-get update
apt-get install -y cmake libvulkan-dev

for distro in lyrical jazzy humble; do
  if [ -f "/opt/ros/$distro/setup.bash" ]; then
    echo "Sourcing ROS distro: $distro"
    set +eu
    . "/opt/ros/$distro/setup.bash"
    set -eu
    export ROS_DISTRO="$distro"
    break
  fi
done

if [ -z "${ROS_DISTRO:-}" ]; then
  echo "No supported ROS distro found" >&2
  exit 1
fi

rustup self update
rustup toolchain uninstall stable
rustup toolchain install stable
rustup default stable
rustc --version

sed -i 's|<name>pelorus</name>|<name>pelorus-gpu</name>|' package.xml
sed -i 's|project(pelorus)|project(pelorus-gpu)|' CMakeLists.txt
sed -i '/^\[features\]/i [[bin]]\nname = "pelorus-gpu"\npath = "src/main.rs"\n' pelorus_cli/Cargo.toml

# The installed launch file resolves the GPU package and executable.
sed -i 's/package="pelorus"/package="pelorus-gpu"/; s/executable="pelorus"/executable="pelorus-gpu"/; s/FindPackageShare("pelorus")/FindPackageShare("pelorus-gpu")/' launch/pelorus.launch.py

export PELORUS_GPU=1
bash ./scripts/make-deb.bash
