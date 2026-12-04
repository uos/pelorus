#!/bin/bash
# assuming sourced ros environment and starting from the package root directory
# creates the deb in the current dir

apt-get update -y

# needed for creating the deb
apt-get install -y debhelper sed grep

# deps from the package.xml
apt-get install -y cargo libclang-dev python3-catkin-pkg-modules

cargo_ver=$(grep -Po '^\s*version\s*=\s*"\K[^"]+' Cargo.toml)
xml_ver=$(grep -Po '<\s*version\s*>\K[^<]+' package.xml)
package_name=$(grep -Po '<\s*name\s*>\K[^<]+' package.xml)

if [[ "$cargo_ver" != "$xml_ver" ]]; then
    echo "Versions differ!" >&2
    echo "   Cargo.toml  : $cargo_ver" >&2
    echo "   package.xml : $xml_ver" >&2
    exit 1
fi

shopt -s dotglob nullglob
mkdir pelorus-src
mv -- * pelorus-src/
shopt -u dotglob nullglob

tar -cJf "ros-${ROS_DISTRO}-${package_name}_${xml_ver}.orig.tar.xz" pelorus-src

cd pelorus-src

bloom-generate rosdebian

# dpkg-buildflags enables -flto=auto on newer Ubuntu releases. The C++ deps built
# by cargo build scripts (shaderc-sys) then link with LTO under cargo's jobserver,
# which crashes lto1 in GCC 15
export DEB_BUILD_MAINT_OPTIONS="${DEB_BUILD_MAINT_OPTIONS:+$DEB_BUILD_MAINT_OPTIONS }optimize=-lto"

dpkg-buildpackage -us -uc
