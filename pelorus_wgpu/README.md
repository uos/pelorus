# Experimental WebGPU correspondence backend

`pelorus_wgpu` accelerates single- and multiresolution point-to-plane
correspondence search and the scan preprocessing using portable WGSL compute.
It is a hybrid backend: deskewing, map updates and the f64 iterated filter run
on the CPU.

The CPU map and deskewed cloud are uploaded once per registered scan and reused
across filter iterations. Each query returns one 16-byte plane per input point,
and CPU compaction preserves point order. Original voxel keys are exported (full
grid coordinates for the pyramid, hashes for single-resolution maps) rather
than reconstructed from distribution means. Buffers grow and are reused.
There is no global device or map. Shader compilation errors, device loss,
readback failures and oversized inputs fall back to the current CPU map.

## Intensity images

With photometric registration enabled, the intensity images of the map's
image-level voxels live on the device. The full scan goes to the device once
per scan. The device downsamples it for the selection, with the voxels and f64
distances the host computes, so it picks the same points as the CPU. For the
integration it transforms the scan, groups it by image-level voxel with a
stable radix sort and reads back only the voxels and their point counts. The
host keeps the pool bookkeeping of the CPU reference on these. One workgroup
per image fits the plane frame, reprojects, updates and smooths the pixels and
computes the structure tensor. The views of the updated images read back with
the integration and wait until the next selection needs them. The device
transforms the selected points at each filter pose, and their photometric rows
read back together with the correspondences, one readback per filter
iteration. A scan awaits the voxels of its integration and the downsampling of
its selection besides. WGSL has no f64, so the frames run in double-float arithmetic on
coordinates local to each voxel, with the point sums and outer products
accumulated in double-float. Pixels use the CPU's f32 operations in the same
order. Views and rows agree with the CPU to about 1e-12. Planes that are
degenerate at rounding level, such as a sliver of points at a voxel edge, get
frames from rounding noise on either side and can differ. When the device fails,
the CPU map takes the images back and rebuilds them from the following scans.

## Preprocessing

`Correspondence::normalize_photometric` runs the photometric brightness
normalization of the raw scan intensities and `Correspondence::downsample` the
voxel downsampling, as the CUDA, Vulkan and Metal backends do. Each uploads its
input, runs as one submission and awaits one readback. The kernels follow the
CPU's f32 operations in order, pin products and sums against fusion and
reassociation, and compute division and square root with integer arithmetic
and the arc tangent with the libm algorithm.

The photometric normalization matches the CPU reference bit for bit. Its box
sums slide along rows and columns as on the CPU. Only subnormal intermediate
results, which a GPU may flush to zero, can differ.

The downsampling sorts the points by voxel hash, as the Metal backend does,
and returns the medoids in the CPU's order by voxel hash. Each voxel sums its
points in scan order. The CPU sums them in the order of their time and
coordinates, so where points of a voxel share a time the centroid can round
differently and another point of the voxel becomes its medoid. On the scans of
Oxford Spires that is about 4% of the medoids. The voxels are the same.

`Correspondence::load_intensity_scan` brings the intensities of the full scan
onto the 0..1 scale of photometric registration on the device, as
`pelorus_localmap::normalize_scan_intensity` does. The points add to the
sums of their cells with atomics in no particular order, so the intensities
match the CPU to rounding, within 1e-6 on the 0..1 scale in the tests. It runs
on the scan the intensity images hold, so the host keeps the raw scan and
reads back the normalized intensities with the selection candidates.

In the SDK, `enable_webgpu` with `preprocessing.backend = Backend` lets
`next_scan_async` run these three steps on the device. The `add_*` calls then
only queue a cloud. A step the device fails runs on the CPU.

## Browser

Build with `web/build.sh` and serve `web/` from localhost or HTTPS. The page
uses WebGPU when the browser offers a hardware adapter and the WebAssembly CPU
path otherwise. Both preserve the recording's map settings. The four-level pyramid uses
the finest valid patch, falling back to coarser levels for sparse or degenerate
support. The shader applies the CPU thickness, spread, finite-patch and residual
gates, including full grid-key comparisons at each level. The multiresolution
map amplifies single rounding differences, so the shader reproduces the CPU's
arithmetic: the same evaluation order, no fused multiply-add, correctly rounded
division and square root, and the f64 eigensolver in double-float arithmetic.
Per query, nearly all planes are bit-identical to the CPU. The rest differ by
one ulp in an eigenvector component. This relies on a fused `fma`, which
D3D12 may not provide. Map updates and eviction remain shared CPU code.
The status view reports the actual backend and logs any CPU fallback.
Browser initialization times out after 15 seconds and releases the odometer
borrow before continuing on CPU, including when adapter discovery never resolves.

The SDK feature is `webgpu`. Call `enable_webgpu().await`, then
`next_scan_async().await`. WASM exports are `enableWebGpu()`, `nextScanAsync()`
and `webGpuStatus()`. The synchronous APIs retain their CPU/native behavior.
The SDK supports the multiresolution pyramid and single-resolution Nearby26 maps.
It rejects KD-tree and other single-resolution neighborhoods without changing
the caller's configuration.
The browser worker serializes commands and awaits each GPU readback.

## Verification

```sh
cargo test -p pelorus_wgpu --lib
cargo test -p pelorus_wgpu --lib -- --ignored --nocapture
cargo test -p pelorus_reg --no-default-features --features webgpu --test webgpu -- --ignored
cargo check -p pelorus_web --features webgpu --target wasm32-unknown-unknown
```

The ignored tests require a compute adapter. They check CPU/GPU plane agreement,
pose changes, buffer growth/reuse, empty inputs/maps, rejected points, unsupported
maps, sparse/coarse support, finite patch bounds, degenerate and thick geometry,
map eviction, hash collisions, iterated registration and continuation after
simulated device loss. Software Vulkan is useful for correctness but not a
hardware speed claim.

Open `web/benchmark.html` on the same server to replay a demo on CPU and WebGPU
sequentially with identical map settings and no 3D renderer. Choose
**Multiresolution** (default) or **Single resolution** in the benchmark.
It reports full replay wall time, scan mean/p50/p95, and maximum position
difference at matched timestamps. It refuses a speedup comparison if WebGPU
falls back to CPU. Download and initialization are excluded. Extracting and
transferring display points still contribute to replay wall time. Repeat runs
on the target hardware before drawing conclusions. Position agreement with
CPU is not a ground-truth accuracy evaluation.

For comparisons in the regular demo, use the same browser, GPU and view layout.
Rendering and extracting display points can dominate the displayed frequency.
This prototype still uploads the full map per scan and reads back per iteration.
Moving map maintenance and measurement reductions to the GPU is future work.
