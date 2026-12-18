# Installation

## Ubuntu packages

Install Pelorus from the [steado PPA](https://ppa.steado.tech/) for your Ubuntu LTS version and receive updates automatically. The Linux packages carry CUDA and Vulkan and run on any machine. Pelorus picks the backend at startup and uses the CPU when no GPU driver is installed, see [GPU drivers](#gpu-drivers).

??? note "Set up the PPA"

    Run this once on Ubuntu 22.04, 24.04 or 26.04.

    ~~~sh
    curl -fsSL "https://ppa.steado.tech/ubuntu/key.gpg" | gpg --dearmor \
      | sudo tee /usr/share/keyrings/steado-archive-keyring.gpg >/dev/null
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/steado-archive-keyring.gpg] https://ppa.steado.tech/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
      | sudo tee /etc/apt/sources.list.d/steado.list
    sudo apt update
    ~~~

=== "ROS 2 node"

    Available for Humble, Jazzy and Lyrical.

    ~~~sh
    sudo apt install ros-$ROS_DISTRO-pelorus
    ~~~

=== "CLI and C library"

    ~~~sh
    sudo apt install pelorus

    # the C library and its headers
    sudo apt install libpelorus-dev
    ~~~

=== "GLIM plugin"

    Available for Ubuntu 22.04 and 24.04.

    ~~~sh
    sudo apt install libpelorus_glim_odometry
    ~~~

## PyPI

Two packages are published on PyPI, and which one you want depends on what you
are doing. `pelorus` is the library you import. `pelorus-cli` carries the
`pelorus` executable. The glibc wheels for Linux amd64 and arm64 carry CUDA
and Vulkan like the Ubuntu packages and need glibc 2.35 or newer, as on Ubuntu
22.04, Debian 12 and JetPack 6. The macOS wheels carry Metal. The musl and armv7
wheels run on the CPU.

We recommend `uv`:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

=== "The `pelorus` command"

    `uv tool` installs applications, so the package to name here is
    `pelorus-cli`. The `rerun` extra adds the Rerun viewer, so we can use
    `output.rerun = true`.

    ~~~sh
    uv tool install "pelorus-cli[rerun]"
    ~~~

=== "The Python library"

    This one goes into a project or a virtual environment. The `all` extra adds
    MCAP bag reading and pulls in the CLI as well, so the `pelorus` command ends
    up on the environment's path too.

    ~~~sh
    uv venv
    uv pip install "pelorus[all]"

    # without uv
    pip install "pelorus[all]"
    ~~~

    Inside a uv project, `uv add "pelorus[all]"` does the same and records the
    dependency. The extras are `mcap` for bag reading, `cli` for the executable,
    and `all` for both.

## macOS

The [uos Homebrew tap](https://github.com/uos/homebrew-tools) carries the CLI
and the C library for Apple Silicon, built with Metal support. It pulls in
[`minot`](https://minot.steado.tech/docs/), [`dedrunk`](https://dedrunk.steado.tech/docs/) and [`marina`](https://marina.steado.tech/docs/) as well.

```sh
brew install uos/tools/pelorus
```

## Arch Linux

The [`pelorus-bin`](https://aur.archlinux.org/packages/pelorus-bin) package on
the AUR installs the CLI and the C library for x86_64 and aarch64, the same
build as the Ubuntu packages. Install it with an AUR helper of your choice.

```sh
yay -S pelorus-bin
```

## Prebuilt archives

Every [release on Codeberg](https://codeberg.org/stelzo/pelorus/releases)
comes with `.tar.gz` archives of the CLI and the C library, for amd64 and arm64
where the platform offers both.

| Archive | Contents |
| --- | --- |
| `pelorus-<version>-linux-<series>-<arch>` | CLI and C library with CUDA and Vulkan for Ubuntu `resolute`, `noble` or `jammy` |
| `pelorus-<version>-linux-musl-<arch>` | Statically linked CLI for any Linux distribution, CPU only |
| `pelorus-<version>-linux-musl-dds-<arch>` | Static CLI that runs as a ROS 2 node over DDS |
| `pelorus-<version>-linux-musl-hiroz-<arch>` | Static CLI that talks to ROS 2 over Zenoh without a ROS installation, see [standalone](standalone.md) |
| `pelorus-<version>-macos-arm64` | CLI, C library, headers and CMake files for Apple Silicon with Metal |
| `pelorus-glim-<version>-linux-<series>-<arch>` | GLIM plugin for `noble` and `jammy` |

The musl and macOS archives are mirrored at
[ppa.steado.tech/bin](https://ppa.steado.tech/bin/).

## GPU drivers

The Linux packages, wheels and glibc archives bring their own CUDA runtime and load the GPU drivers when Pelorus starts. They need no CUDA toolkit and no Vulkan package to install or run. Which backend registration uses depends on the drivers installed on the machine:

| Installed | Backend |
| --- | --- |
| NVIDIA driver | CUDA |
| Vulkan loader and a Vulkan driver for the GPU | Vulkan |
| Neither | CPU |

`parallelism.backend` in the configuration picks a backend by name instead. A named backend whose driver is missing stops Pelorus with an error.

CUDA needs the NVIDIA driver 580 or newer for the Ubuntu 26.04 packages and 525 or newer for 22.04 and 24.04. Check the installed driver with `nvidia-smi`.

For Vulkan, install the loader and the driver for your GPU:

```sh
sudo apt install libvulkan1 vulkan-tools
```

- **NVIDIA.** Install the `libnvidia-gl-<branch>` package matching your installed driver. Despite the name, this package contains the Vulkan ICD, which is the vendor driver the loader uses. Compute-only installations often lack it. Check your driver branch and the available package versions first, and do not copy a version number from elsewhere:

    ```sh
    nvidia-smi
    apt-cache policy libnvidia-gl-570   # replace 570 with your branch
    ```

    See the [Ubuntu package description](https://packages.ubuntu.com/noble/amd64/libnvidia-gl-570) and the [NVIDIA package repository](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/) for details.

- **AMD and Intel.** Install `mesa-vulkan-drivers`.

Check which device Vulkan sees:

```sh
vulkaninfo --summary
```

Under `Devices`, check that `deviceName` names your intended GPU and that `deviceType` is a discrete or integrated GPU. Pelorus requires Vulkan 1.2 or newer.

If the only device is `llvmpipe` with `PHYSICAL_DEVICE_TYPE_CPU`, Vulkan is running through Mesa's Lavapipe software implementation. Pelorus skips such devices and runs on its CPU backend instead, which is much faster than a GPU emulated on the CPU.

### Building from source

Building `cuda` needs the CUDA toolkit. Building `vulkan` needs Vulkan headers and a shader compiler:

```sh
sudo apt install build-essential pkg-config libshaderc-dev libvulkan-dev
```

### ROCm

ROCm runs on supported AMD GPUs on Linux. It is built from source and needs an
installed ROCm runtime. The prebuilt Linux packages and wheels include CUDA and
Vulkan, not ROCm. The Cargo `gpu` feature also enables only CUDA and Vulkan.

The `rocm` feature builds the ROCm backend for AMD GPUs. It needs the HIP
compiler and runtime, hipCUB and rocPRIM of ROCm 7.2.4 or later. Install
ROCm 10.2 from AMD's repository, here for Ubuntu 26.04 and a gfx1151 GPU:

```sh
sudo mkdir --parents --mode=0755 /etc/apt/keyrings
wget -qO - https://stable.repo.amd.com/rocm/gpg/packages.gpg \
  | gpg --dearmor | sudo tee /etc/apt/keyrings/amdrocm.gpg > /dev/null
printf '%s\n' 'Types: deb' \
  'URIs: https://stable.repo.amd.com/rocm/core/packages/ubuntu2604/' \
  'Suites: stable' 'Components: main' 'Architectures: amd64' \
  'Signed-By: /etc/apt/keyrings/amdrocm.gpg' \
  | sudo tee /etc/apt/sources.list.d/amdrocm-stable.sources > /dev/null
sudo apt update
sudo apt install amdrocm-core-dev10.2-gfx1151
echo /opt/rocm/core-10.2/lib | sudo tee /etc/ld.so.conf.d/rocm-10.2.conf
sudo ldconfig
```

For Ubuntu 24.04 or 22.04, use `ubuntu2404` or `ubuntu2204` in the URI. The
package name ends in your GPU target, for example `gfx1100` or `gfx1201`.
AMD's [install guide](https://rocm.docs.amd.com/en/latest/install/rocm.html)
lists the targets and the supported GPUs. ROCm installs to
`/opt/rocm/core-10.2`, where the build finds it without further setup. The
`ld.so.conf.d` entry lets Pelorus load the HIP runtime from there.

Don't use the ROCm 7.1 packages in the Ubuntu 26.04 archive (`hipcc`,
`libamdhip64-dev` and the rest). Their HIP runtime leaks host memory and HSA
signals in long-running processes, so Pelorus on ROCm grows by a few megabytes
per second. If they are installed, remove them. Their `libamdhip64.so.7` has
the same filename as AMD's runtime and may be loaded instead.

Without root, install AMD's self-contained tarball into any directory instead,
and point the build and the runtime at it:

```sh
mkdir -p ~/opt/rocm-10.2.0
curl -L https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.2.0.tar.gz \
  | tar -xz -C ~/opt/rocm-10.2.0          # the tarball for your GPU target
export ROCM_PATH=~/opt/rocm-10.2.0        # compiler and headers for the build
export LD_LIBRARY_PATH=$ROCM_PATH/lib     # HIP runtime when Pelorus runs
cargo build --release --features rocm
```

The build compiles the kernels for the GPU architectures in `PELORUS_ROCM_ARCHS`,
a comma-separated list such as `gfx1151,gfx1100`. Without it, the build targets
the GPU that `rocminfo` reports. To run it, your user needs access to
`/dev/kfd` and `/dev/dri/renderD*`, which the `render` and `video` groups grant.
Check that ROCm sees the GPU:

```sh
/opt/rocm/core-10.2/bin/rocminfo | grep gfx
```

A binary built with `rocm` links the HIP runtime, so it only starts where ROCm
is installed. Build the CLI and select ROCm explicitly:

```sh
cargo build --release --bin pelorus --features rocm
target/release/pelorus offline path/to/recording.mcap -c pelorus.rl \
  -o parallelism.backend=ROCm
```

Or set `parallelism.backend = ROCm` in the configuration file. `Auto` prefers
Vulkan on AMD GPUs when both are available. An unavailable named backend is an
error rather than a CPU fallback.

For other interfaces, use `--features rocm` with Cargo or Maturin,
`-DPELORUS_FEATURE_ROCM=ON` for the C/C++ library and GLIM plugin, or
`-DPELORUS_ROCM=ON` for the ROS 2 node. These builds use the same ROCm installation
and `parallelism.backend` setting.
