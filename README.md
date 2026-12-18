<img src="docs/docs/images/pelorus.svg" alt="Pelorus logo" width="160" align="right">

# Pelorus

**Resource-Aware Lidar-Inertial Odometry**, written in Rust with CUDA, Vulkan, ROCm and Metal backends. Developed by the Computer Engineering Group at Osnabrück University.

[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![Docs](https://img.shields.io/badge/docs-pelorus.steado.tech-e5c65c)](https://pelorus.steado.tech/docs/)
[![Demo](https://img.shields.io/badge/demo-in%20your%20browser-e5c65c)](https://pelorus.steado.tech/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.22850-b31b1b)](https://arxiv.org/abs/2611.22850)

Pelorus supports 3D lidar sensors, IMUs, wheel odometry and kinematic constraints. The online mode reaches more than 20 Hz on a Jetson Orin Nano with a 128-layer Ouster lidar.

Run on one CPU core, multiple cores or a GPU from NVIDIA, AMD, Intel or Apple.

For AMD GPUs on Linux, [build with ROCm](docs/docs/install.md#rocm)
and select `parallelism.backend=ROCm`. Prebuilt Linux packages include CUDA and
Vulkan. ROCm requires a source build and an installed ROCm runtime.

Try it in the [browser demo](https://pelorus.steado.tech/): Pelorus runs locally in the tab on public datasets or on your own ROS 2 MCAP bag.

![Pelorus banner](docs/docs/images/pelorus_banner.jpg)

## Ways to use

Prebuilt Linux packages and wheels include CUDA and Vulkan with CPU fallback. macOS builds include Metal:

- **[ROS 2 package](https://pelorus.steado.tech/docs/ros/)**: drop-in integration for existing ROS 2 systems
- **[Standalone CLI](https://pelorus.steado.tech/docs/standalone/)**: offline and online modes, no ROS required
- **[C / C++ library](https://pelorus.steado.tech/docs/standalone/#c-and-c-library)**: CMake integration with Eigen and PCL helpers
- **[Python package](https://pelorus.steado.tech/docs/standalone/#python)**: published on PyPI for quick prototyping and offline processing
- **[GLIM plugin](https://pelorus.steado.tech/docs/glim/)**: odometry source for [GLIM](https://koide3.github.io/glim/) mapping

## ROS 2 quick start

First, install **[Rust](https://www.rust-lang.org/tools/install)** if you haven't already.

Pelorus builds with your standard **ROS 2 CMake** toolchain.

<details>
<summary>Set up the PPA</summary>

Add the [steado PPA](https://ppa.steado.tech/).

```sh
curl -fsSL "https://ppa.steado.tech/ubuntu/key.gpg" | gpg --dearmor \
  | sudo tee /usr/share/keyrings/steado-archive-keyring.gpg >/dev/null
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/steado-archive-keyring.gpg] https://ppa.steado.tech/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
  | sudo tee /etc/apt/sources.list.d/steado.list
sudo apt update
```

</details>

```sh
# available for Humble, Jazzy and Lyrical
sudo apt install ros-$ROS_DISTRO-pelorus

# Set topics, frame IDs and sensor parameters in pelorus.rl.
ros2 run pelorus pelorus config generate recommended > pelorus.rl

ros2 launch pelorus pelorus.launch.py config_path:=pelorus.rl rviz:=false
```

## Standalone quick start

```sh
uv pip install "pelorus[all]"
```

Generate a config, then run it against a recorded MCAP bag:

```sh
pelorus config generate recommended > pelorus.rl

pelorus offline path/to/your.mcap -c pelorus.rl
```

See the [standalone docs](https://pelorus.steado.tech/docs/standalone/) for pulling sample bags with [Marina](https://marina.steado.tech/docs/), running Zenoh/ROS-compatible middleware, and visualizing results with Rerun or RViz.

Please see the **[docs](https://pelorus.steado.tech/docs/)** for more info about ROS, standalone usage, libraries, [sensor/IMU calibration](https://pelorus.steado.tech/docs/calibration/) and [configuration](https://pelorus.steado.tech/docs/configuration/).

## Citation

The paper is under review at IEEE Robotics and Automation Letters (RA-L). Please cite the [arXiv preprint](https://arxiv.org/abs/2611.22850) when you use Pelorus:

```bibtex
@misc{sieh2026pelorus,
  title         = {Pelorus: Resource-Aware Lidar-Inertial Odometry},
  author        = {Sieh, Charlotte and Porrmann, Mario},
  year          = {2026},
  eprint        = {2611.22850},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.22850},
}
```

## License

Pelorus is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
