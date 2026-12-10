#!/usr/bin/env bash
# Release build step, run by .forgejo/workflows/release.yml from the repository root.
set -euo pipefail
: "${CUDA_HOME:?Set CUDA_HOME to the release toolkit}"
test -x "$CUDA_HOME/bin/nvcc"
# make-deb.bash moves the checkout into pelorus-src, so the helpers are loaded first.
. scripts/release/transitional.bash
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

export PELORUS_GPU=1
bash ./scripts/make-deb.bash

# The former accelerated ROS packages installed under their own package
# directories, so the plain package shares no files with them.
deb=$(ls "ros-${ROS_DISTRO}-pelorus_"*.deb)
package=$(dpkg-deb -f "$deb" Package)
version=$(dpkg-deb -f "$deb" Version)
arch=$(dpkg-deb -f "$deb" Architecture)
for former in $(former_packages "${package}-%s"); do
  build_transitional_deb . "$arch" "$version" "$package" "$former"
done
