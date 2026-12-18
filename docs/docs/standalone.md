# Standalone

Pelorus runs on Linux and macOS without ROS. Input can come from recordings, live sensors, or the C, C++ and Python bindings.

## Running a recording

[Installing Pelorus with uv](./index.md#how-to-run) includes these tools:

- [`marina`](https://marina.steado.tech/docs/) for managing bags
- [`dedrunk`](https://dedrunk.steado.tech/docs/) for calibrating the IMU, cameras and lidar
- [`minot`](https://minot.steado.tech/docs/) for synchronized playback of bags

Download a dataset:

```sh
marina pull wachsbleiche/parking_25:hunter
```

!!! tip
    Just run `marina` without any additional command for a TUI of available datasets and `marina completions` to install autocompletions in your shell.

Run the recording:

```sh
pelorus offline wachsbleiche/parking_25:hunter -c $(marina resolve wachsbleiche/parking_25:hunter)/pelorus.rl
```

### Shell completions

```sh
pelorus completions
```

This detects the current shell and installs self-refreshing completions for the current user. Restart the shell afterwards.

## Processing backend

Select registration with `parallelism.backend` in the configuration or with
`-o parallelism.backend=ROCm` on the command line.

| Backend | Hardware |
| --- | --- |
| `CPU` | CPU |
| `CUDA` | NVIDIA GPU |
| `Vulkan` | GPU with Vulkan 1.2 support |
| `ROCm` | Supported AMD GPU on Linux with ROCm installed |
| `Metal` | Apple Silicon on macOS |

`Auto` tries CUDA, Vulkan, ROCm and Metal before CPU. ROCm needs a
[source build](install.md#rocm) with `--features rocm`. The `gpu` feature and
prebuilt Linux packages include CUDA and Vulkan. Select `ROCm` explicitly to
use it when Vulkan is also available.

## Running with the ROS 2 Zenoh middleware

[hiroz](https://github.com/ZettaScaleLabs/hiroz) connects to ROS 2 nodes without a ROS installation.

The default `pelorus` and `minot` builds talk Minot's own publish/subscribe, not ROS 2. For Zenoh, replace them with builds that have the hiroz features. Remove the default ones the way you installed them, for example with `uv pip uninstall pelorus-cli minot-cli` in the environment of the quick start. Building the replacements needs [Rust](https://www.rust-lang.org/tools/install).

```sh
cargo install minot --no-default-features --features default-hiroz

cargo install --git https://codeberg.org/stelzo/pelorus pelorus_cli --no-default-features --features rayon,offline-hiroz
```

Start a Zenoh router:

```sh
cargo install zenohd@1.10.1
zenohd
```

Run Pelorus online:

```sh
pelorus online -c $(marina resolve wachsbleiche/parking_25:hunter)/pelorus.rl
```

Play a bag into it:
```sh
minot async $(marina resolve wachsbleiche/parking_25:hunter) --clock --rate 1.0
```

RViz, started from a ROS-enabled shell, then shows the result with the Pelorus view:

```sh
curl -fsSLO https://codeberg.org/stelzo/pelorus/raw/branch/main/pelorus_cli/rviz/lio.rviz
rviz2 -d lio.rviz
```

## C and C++ library

The C library is built and installed with CMake and ships a C++ header alongside the C one.

```sh
cd pelorus_c
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
sudo cmake --install build
```

Acceleration backends are CMake options on this build:

| Option | Effect |
| --- | --- |
| `PELORUS_FEATURE_CUDA` | CUDA acceleration |
| `PELORUS_FEATURE_VULKAN` | Vulkan acceleration, see [building from source](install.md#building-from-source) |
| `PELORUS_FEATURE_ROCM` | ROCm acceleration on AMD GPUs, see [building from source](install.md#building-from-source) |
| `PELORUS_FEATURE_METAL` | Metal acceleration, macOS only |
| `PELORUS_FEATURE_RAYON` | CPU parallelism, on by default |
| `PELORUS_FEATURE_LARGE_PROCESSING_QUEUE` | Larger internal processing queues |

```sh
cmake -S . -B build -DPELORUS_FEATURE_CUDA=ON
```

In your own project, link against the installed package:

```cmake
find_package(pelorus REQUIRED)

add_executable(my_app main.c)
target_link_libraries(my_app pelorus::pelorus)
```

`pkg-config` and `add_subdirectory` both work as well. Include `pelorus.h` from C and `pelorus.hpp` from C++, where the header adds helpers for Eigen and PCL. Working examples for the synchronous and the callback-driven API are in `pelorus_c/examples`, including one that feeds Eigen and PCL types directly.

## Python

The Python package is on [PyPI](install.md#pypi) and uses the same configuration file as the CLI.

```sh
uv venv
uv pip install "pelorus[all]"
```

`pelorus` is a library, so it goes into an environment. The `pelorus` command
comes from a separate package, `pelorus-cli`, which the `all` extra pulls in.

Examples covering the blocking API, the callback API and reading from an MCAP bag are in `pelorus_py/examples`.
