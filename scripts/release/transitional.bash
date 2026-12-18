#!/usr/bin/env bash
# Sourced by the release build steps in scripts/release.
#
# Release 0.2.0 shipped the accelerated builds under their own package names,
# for example libpelorus-cuda12-6 or pelorus-vulkan. The plain packages carry
# the build with CUDA, Vulkan and CPU backends. Each former name stays
# published as an empty transitional package that depends on the plain one,
# so `apt upgrade` moves existing installations over.

# Suffixes of the package names the former accelerated builds used.
FORMER_VARIANTS=(cuda12-6 cuda12-8 cuda13-1 vulkan)

# Prints the former package names for a pattern, with %s standing for the
# variant suffix, one per line.
former_packages() {
  local pattern=$1 variant
  for variant in "${FORMER_VARIANTS[@]}"; do
    # shellcheck disable=SC2059
    printf "${pattern}\n" "$variant"
  done
}

# Prints a relation field that matches every given package below a version,
# for Breaks and Replaces of the plain package.
older_than() {
  local version=$1 field="" name
  shift
  for name in "$@"; do
    field+="${field:+, }${name} (<< ${version})"
  done
  printf '%s\n' "$field"
}

# Builds an empty transitional package named $5 that depends on $4 at the same
# version, and writes it to the directory $1. The archive is assembled with ar
# like cargo-deb does, because dpkg-deb refuses the underscore of the former
# GLIM plugin names, which dpkg itself installs.
build_transitional_deb() {
  local out_dir=$1 arch=$2 version=$3 target=$4 name=$5 work
  work=$(mktemp -d)
  mkdir -p "$work/control" "$work/data" "$out_dir"
  chmod 755 "$work/control" "$work/data"
  cat > "$work/control/control" << EOF
Package: ${name}
Version: ${version}
Architecture: ${arch}
Maintainer: stelzo <stelzo@steado.de>
Installed-Size: 0
Depends: ${target} (= ${version})
Section: oldlibs
Priority: optional
Description: transitional package for ${target}
 ${target} contains the build with CUDA, Vulkan and CPU
 backends, which picks its backend at startup. This empty package moves
 installations of ${name} to it and can be removed safely.
EOF
  chmod 644 "$work/control/control"
  printf '2.0\n' > "$work/debian-binary"
  tar --owner=0 --group=0 --numeric-owner -czf "$work/control.tar.gz" -C "$work/control" .
  tar --owner=0 --group=0 --numeric-owner -czf "$work/data.tar.gz" -C "$work/data" .
  (cd "$work" && ar rc package.deb debian-binary control.tar.gz data.tar.gz)
  mv -f "$work/package.deb" "${out_dir}/${name}_${version}_${arch}.deb"
  dpkg-deb --info "${out_dir}/${name}_${version}_${arch}.deb" > /dev/null
  echo "Built transitional package ${name} for ${target}"
}
