// Brightness normalization of the scan of photometric registration, the
// device version of normalize_scan_intensity in pelorus_localmap.
//
// Each point falls in a cell of a coarse sphere and adds its intensity to the
// sum of its cell with an atomic compare and swap. The sums add up in no
// particular order, so they match the CPU to rounding. The cells and the
// arithmetic of a point follow the CPU, every product passes through rounded().

const WORKGROUP: u32 = 64u;
// Words per point of the scan, x, y, z, weight and intensity.
const SCAN: u32 = 5u;
const SCAN_INTENSITY: u32 = 4u;
const COLS: u32 = 90u;
const ROWS: u32 = 45u;
const CELLS: u32 = COLS * ROWS;
// The words of `counts` ahead of the point count of each cell, the bounds of
// the raw intensities by their bits.
const LOW: u32 = 0u;
const HIGH: u32 = 1u;
const COUNT: u32 = 2u;
const NO_LOW: u32 = 0x7f800000u;

struct Params {
    count: u32,
    // Factor on the raw intensity.
    scale: f32,
    // Always zero. See rounded().
    zero: u32,
    padding: u32,
}

// The scan of the intensity images. The raw intensity goes in, the
// normalized one times 255 comes out, -1 where it is unusable.
@group(0) @binding(0) var<storage, read_write> points: array<f32>;
// The cell of each point.
@group(0) @binding(1) var<storage, read_write> cells: array<u32>;
// The bounds of the raw intensities, then the point count of each cell.
@group(0) @binding(2) var<storage, read_write> counts: array<atomic<u32>>;
// The bits of the sum of each cell, then of the mean of its neighbourhood.
@group(0) @binding(3) var<storage, read_write> sums: array<atomic<u32>>;
// The normalized intensity of each point on 0..1, NaN where it is unusable.
@group(0) @binding(4) var<storage, read_write> normalized: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

fn usable(value: f32) -> bool {
    return is_finite(value) && value > 0.0;
}

fn raw_intensity(i: u32) -> f32 {
    return points[i * SCAN + SCAN_INTENSITY];
}

fn scaled(i: u32) -> f32 {
    return rounded(raw_intensity(i) * params.scale);
}

// Store the normalized intensity of point i, in the convention of the scan
// upload of the intensity images.
fn store(i: u32, intensity: f32) {
    normalized[i] = intensity;
    points[i * SCAN + SCAN_INTENSITY] =
        select(-1.0, rounded(intensity * 255.0), is_finite(intensity) && intensity >= 0.0);
}

// normalization_bin in pelorus_localmap.
fn cell_of(i: u32) -> u32 {
    let tau = bitcast<f32>(0x40c90fdbu);
    let pi = bitcast<f32>(0x40490fdbu);
    let x = points[i * SCAN];
    let y = points[i * SCAN + 1u];
    let z = points[i * SCAN + 2u];
    let az = rounded(exact_div(atan2_libm(y, x), tau) + 0.5);
    let radius = exact_sqrt(rounded(rounded(x * x) + rounded(y * y)));
    let el = rounded(exact_div(atan2_libm(z, radius), pi) + 0.5);
    let col = to_index(rounded(az * f32(COLS))) % COLS;
    let row = min(to_index(rounded(el * f32(ROWS))), ROWS - 1u);
    return row * COLS + col;
}

// A scan the synchronization normalized already only changes scale.
@compute @workgroup_size(64)
fn preprocessed(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= params.count) { return; }
    zero = params.zero;
    store(i, exact_div(raw_intensity(i), 255.0));
}

@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < COUNT + CELLS) {
        atomicStore(&counts[i], select(0u, NO_LOW, i == LOW));
    }
    if (i < CELLS) {
        atomicStore(&sums[i], 0u);
    }
}

// Add `value` to the sum of `cell`.
fn add_to_cell(cell: u32, value: f32) {
    var old = atomicLoad(&sums[cell]);
    loop {
        let sum = bitcast<u32>(rounded(bitcast<f32>(old) + value));
        let exchanged = atomicCompareExchangeWeak(&sums[cell], old, sum);
        if (exchanged.exchanged) { break; }
        old = exchanged.old_value;
    }
}

var<workgroup> low_bits: atomic<u32>;
var<workgroup> high_bits: atomic<u32>;

// The cell of each point, the sums and counts of the cells, and the bounds
// of the usable raw intensities. Positive floats order like their bits.
@compute @workgroup_size(64)
fn accumulate(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    let i = id.x;
    if (t == 0u) {
        atomicStore(&low_bits, NO_LOW);
        atomicStore(&high_bits, 0u);
    }
    workgroupBarrier();
    if (i < params.count) {
        zero = params.zero;
        let cell = cell_of(i);
        cells[i] = cell;
        let value = scaled(i);
        if (usable(value)) {
            add_to_cell(cell, value);
            atomicAdd(&counts[COUNT + cell], 1u);
        }
        let raw = raw_intensity(i);
        if (usable(raw)) {
            atomicMin(&low_bits, bitcast<u32>(raw));
            atomicMax(&high_bits, bitcast<u32>(raw));
        }
    }
    workgroupBarrier();
    if (t == 0u) {
        let low = atomicLoad(&low_bits);
        let high = atomicLoad(&high_bits);
        if (low != NO_LOW) { atomicMin(&counts[LOW], low); }
        if (high != 0u) { atomicMax(&counts[HIGH], high); }
    }
}

// The mean of each cell over its neighbourhood, in the CPU order.
@compute @workgroup_size(64)
fn cell_means(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = id.x;
    if (cell >= CELLS) { return; }
    zero = params.zero;
    let row = cell / COLS;
    let col = cell % COLS;
    let first = select(0u, row - 1u, row > 0u);
    let last = min(row + 1u, ROWS - 1u);
    let xs = array<u32, 3>((col + COLS - 1u) % COLS, col, (col + 1u) % COLS);
    var sum = 0.0;
    var count = 0u;
    for (var y = first; y <= last; y++) {
        for (var k = 0u; k < 3u; k++) {
            let c = y * COLS + xs[k];
            sum = rounded(sum + bitcast<f32>(atomicLoad(&sums[c])));
            count += atomicLoad(&counts[COUNT + c]);
        }
    }
    atomicStore(&sums[CELLS + cell], bitcast<u32>(exact_div(sum, f32(count + 1u))));
}

@compute @workgroup_size(64)
fn apply(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= params.count) { return; }
    zero = params.zero;
    // Some point layouts supply a constant placeholder for missing intensity.
    let spread = rounded(
        bitcast<f32>(atomicLoad(&counts[HIGH])) - bitcast<f32>(atomicLoad(&counts[LOW])),
    );
    if (spread < bitcast<f32>(0x38d1b717u)) {
        store(i, bitcast<f32>(NAN_BITS));
        return;
    }
    let value = scaled(i);
    var intensity = bitcast<f32>(NAN_BITS);
    if (usable(value)) {
        // 140 / 255 and 1 / 255 as f32.
        let numerator = rounded(bitcast<f32>(0x3f0c8c8du) * value);
        let mean = bitcast<f32>(atomicLoad(&sums[CELLS + cells[i]]));
        let denominator = rounded(mean + bitcast<f32>(0x3b808081u));
        let ratio = exact_div(numerator, denominator);
        // f32::min, which takes 1 for NaN.
        intensity = select(1.0, ratio, ratio <= 1.0);
    }
    store(i, intensity);
}
