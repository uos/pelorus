# Experimental WebGPU backend

`pelorus_wgpu` runs correspondence search, scan preprocessing and intensity
images on the GPU. Deskewing, map updates and the iterated filter run on the CPU.
See [Pelorus](https://arxiv.org/abs/2611.22850) for the odometry and
[COIN-BIEVR](https://icra2026-rigorous-perception.github.io/pdf/pfreundschuh2026.pdf)
for photometric registration.

## SDK

Enable the `webgpu` feature, call `enable_webgpu().await`, then use
`next_scan_async().await`. WASM exports are `enableWebGpu()`, `nextScanAsync()`
and `webGpuStatus()`. Synchronous APIs keep their CPU/native behavior.

The backend supports the multiresolution pyramid and single-resolution Nearby26
maps. KD-tree and other neighborhoods are rejected without changing configuration.
Shader errors, device loss, readback failures and oversized inputs fall back to
the current CPU map. After device loss, intensity images rebuild from later scans.

With `preprocessing.backend = Backend`, asynchronous scan processing also runs
normalization and downsampling on the device. Failed steps run on the CPU.

## Numerical differences

- Raw-image normalization matches the CPU bit for bit except when subnormal
  intermediate values are flushed to zero.
- Full-scan normalization can differ from atomic-sum rounding. Tests allow
  differences within `1e-6` on the normalized `0..1` scale.
- Downsampling sums points in scan order rather than CPU time/coordinate order.
  Rounding can select another medoid. About 4% differ on the Oxford Spires scans.
  Voxel assignments are unchanged.
- Image views and photometric rows agree with the CPU to about `1e-12`.
  Nearly degenerate planes can produce different image frames.
- Plane agreement depends on fused `fma`, which D3D12 may not provide.

## Browser

Build with `web/build.sh` and serve `web/` from localhost or HTTPS. The page uses
a hardware WebGPU adapter when available and otherwise falls back to WASM CPU.
The status view reports the backend and logs fallbacks. Initialization times out
after 15 seconds. The worker serializes commands and awaits GPU readbacks.

The full map is uploaded once per scan. Each filter iteration reads back its
correspondences and photometric rows. Map settings are unchanged by GPU selection.

## Verification

```sh
cargo test -p pelorus_wgpu --lib
cargo test -p pelorus_wgpu --lib -- --ignored --nocapture
cargo test -p pelorus_reg --no-default-features --features webgpu --test webgpu -- --ignored
cargo check -p pelorus_web --features webgpu --target wasm32-unknown-unknown
```

Ignored tests require a compute adapter. They cover CPU/GPU agreement, map and
buffer edge cases, registration and recovery after simulated device loss.
Software Vulkan can check correctness but does not measure hardware performance.

Open `web/benchmark.html` to replay the same data and map settings on CPU and
WebGPU without the 3D renderer. It reports replay time, scan mean/p50/p95 and
maximum position difference at matched timestamps. Downloads and initialization
are excluded. Display-point extraction and transfer remain included. A CPU
fallback disables speedup comparisons.

Repeat benchmarks on the target hardware. CPU agreement does not measure accuracy
against ground truth. In the regular demo, rendering and display-point extraction
also affect the reported frequency.
