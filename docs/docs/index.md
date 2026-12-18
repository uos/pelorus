---
hide:
  - toc
---

<div class="sk-intro">
  <div class="sk-intro-copy">

<div class="sk-wordmark"><img src="images/pelorus.svg" alt="" width="72" height="72"><h1>Pelorus</h1></div>

<p class="sk-tagline">Resource-Aware<br>Lidar-Inertial Odometry</p>

<p>Lidar-inertial odometry for embedded and desktop systems, with optional GPU acceleration.</p>

<div class="sk-actions">
  <a class="md-button md-button--primary" href="https://pelorus.steado.tech">Try in your browser ↗</a>
  <a class="md-button" href="#how-to-run">Get started</a>
</div>

<p class="sk-note">Run Pelorus on a recording, directly in your browser.</p>

  </div>
  <figure class="sk-intro-visual">
    <img src="images/pelorus-header.webp" alt="Pelorus lidar reconstruction of the Institute of Computer Science at Osnabrück University, with the trajectory shown in yellow." width="1346" height="1020">
    <figcaption>Institute of Computer Science · Osnabrück University</figcaption>
  </figure>
</div>

<div class="sk-highlights">
  <div><strong>Accurate odometry</strong><span>Lidar and IMU motion estimation.</span></div>
  <div><strong>Lightweight &amp; fast</strong><span>20+ Hz on Jetson Orin Nano with a 128-layer Ouster lidar.</span></div>
  <div><strong>GPU accelerated</strong><span>CUDA, Vulkan, ROCm and Metal, alongside the CPU pipeline.</span></div>
</div>

<p class="sk-links">Runs as: <a href="ros/">ROS 2</a> · <a href="standalone/">Standalone CLI &amp; bag playback</a> · <a href="standalone/#c-and-c-library">C / C++</a> · <a href="standalone/#python">Python</a> · <a href="glim/">GLIM</a> · <a href="nostd/">Embedded</a></p>

## About

**Pelorus**{ .small-caps } is a resource-aware lidar-inertial odometry written in Rust with optional GPU support for NVIDIA, AMD, Apple and Intel. It is developed and maintained by the [Computer Engineering Group](https://www.uni-osnabrueck.de/fb6/informatik/en/research-groups/computer-engineering) at Osnabrück University.

The online mode reaches more than 20 Hz on a Jetson Orin Nano with a 128-layer Ouster lidar. Pelorus runs on embedded and desktop systems with CPU or GPU processing.

## How to run

For a quick start, install the following package containing the CLI, Python library, playback and visualization tools.

```bash
uv pip install "pelorus[all]"
```

Available interfaces:

- **[ROS 2 package](ros.md)**: drop-in integration for existing ROS 2 systems
- **[Standalone CLI](standalone.md)**: offline and online modes, no ROS required
- **[C and C++ library](standalone.md#c-and-c-library)**: CMake integration, with helpers for Eigen and PCL
- **[Python package](standalone.md#python)**: on PyPI, for prototyping and offline processing
- **[GLIM plugin](glim.md)**: odometry source for [GLIM](https://koide3.github.io/glim/) mapping
- **[Embedded](nostd.md)**: `no_std` Rust library for microcontrollers

Prebuilt packages for Ubuntu, PyPI, Homebrew and the AUR, and release archives, are listed under [installation](install.md).

Download the sample dataset and configuration with [`marina`](https://marina.steado.tech/docs/), included in the package:

```bash
marina pull wachsbleiche/parking_25:hunter
```

Start Rerun, then run Pelorus in another terminal:
```bash
# optional gui visualization
rerun

# in other terminal
pelorus offline wachsbleiche/parking_25:hunter \
    -c $(marina resolve wachsbleiche/parking_25:hunter)/pelorus.rl \
    -o output.rerun=true
```

Offline processing runs as fast as possible. Select `sensor_time` and `1x` in Rerun to view the result at recording speed.

Add `-o output.rerun.map=true` to display the local map. Map visualization slows processing, especially with GPU acceleration.

Use the local map display to inspect [map capacity](configuration/reference/registration.md#registration-map-capacity). Use the [GLIM plugin](glim.md) for globally consistent mapping.


## Architecture

<!-- Use translucent fills for both themes. Mermaid frontmatter breaks rendering. -->

```mermaid
flowchart TB
    IN["Lidar + IMU"] --> PRE["Filter<br/>and deskew"]
    PRE --> DS{{"Downsample"}}
    DS --> NN{{"Neighbour search<br/>and plane fit"}}
    NN --> EQF["Equivariant<br/>filter update"]
    EQF --> OUT["Odometry, TF<br/>registered cloud"]
    EQF --> INS{{"Map insert<br/>and eviction"}}
    INS --> MAP[("Distribution Map")]
    MAP --> NN
    classDef gpu fill:#e5c65c40,stroke:#b68e24,stroke-width:3px
    class DS,NN,INS,MAP gpu
```

Highlighted stages have CPU, CUDA, Vulkan, ROCm and Metal implementations.

The map holds a [fixed number of voxels](configuration/reference/registration.md#registration-map-capacity)
and evicts the least relevant cells to keep memory bounded.

The state is estimated through an [iterated equivariant Kalman filter](https://arxiv.org/abs/2409.06948). Wheel odometry or kinematic constraints can be added for additional constraints, which helps most where the geometry is degenerate, such as a long corridor. Wheel odometry is still unstable due to a lack of test data.


## Getting started

Generate a [configuration](configuration/index.md) for your topics, frame IDs and sensors. Test it on a recording before running on the robot. See [calibration](calibration/index.md) for IMU measurements and extrinsics.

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
