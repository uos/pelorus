// Intensity images of the image-level cells of the CPU map, following
// IntensityImage in pelorus_localmap/src/intensity.rs step by step.
//
// WGSL has no f64. Geometry runs in double-float numbers (a vec2 of an f32
// value and its f32 remainder, about 44 significant bits) on coordinates local
// to the cell of each image, so recentering the map leaves them unchanged. The
// running point sums and outer products accumulate in double-float, which
// compensates every addition. Pixels stay f32 as on the CPU, with the same
// operations in the same order, so equal pixel assignments give equal pixels.
//
// The host prepends SIDE, the largest image side, PIXELS = SIDE * SIDE,
// PER_THREAD = ceil(PIXELS / 64) and SCRATCH = max(2 * PIXELS, 9 * 64).

const WORKGROUP: u32 = 64u;
// u32 words per image header. Double-float fields take two words per value.
const HEADER: u32 = 84u;
// Point sums from the cell centre: 3 double-floats.
const H_SUM: u32 = 0u;
// Outer products xx, xy, xz, yy, yz, zz: 6 double-floats.
const H_OUTER: u32 = 6u;
const H_COUNT: u32 = 18u;
const H_OBSERVED: u32 = 19u;
const H_WIDTH: u32 = 20u;
const H_HEIGHT: u32 = 21u;
// Rows are the plane axes, the last row is the normal: 9 double-floats.
const H_ROTATION: u32 = 22u;
// Image origin, pixel (0, 0), from the cell corner: 3 double-floats.
const H_ORIGIN: u32 = 40u;
const H_PREVIOUS_ROTATION: u32 = 46u;
const H_PREVIOUS_ORIGIN: u32 = 64u;
// Mean of the points from the cell corner: 3 double-floats.
const H_CENTROID: u32 = 70u;
// Structure tensor xx, xy, yy: 3 double-floats.
const H_STRUCTURE: u32 = 76u;
// Floats per point record: x, y, z as double-floats, weight, raw intensity.
const RECORD: u32 = 8u;
// Words per view: observed flag, rotation, centroid, structure.
const VIEW: u32 = 32u;
// Words per sample: lidar-frame position and raw intensity, as double-floats.
const SAMPLE: u32 = 8u;
// Floats per row: valid flag, residual and gradient.
const ROW: u32 = 9u;
const NONE: u32 = 0xffffffffu;
const CHANGED: u32 = 1u;
const DILATED: u32 = 2u;
const GAUSS_EDGE: f32 = 0.4578336;
const GAUSS_CORNER: f32 = 0.2096114;

struct Params {
    pixel_size: vec2<f32>,
    inverse_pixel: vec2<f32>,
    resolution: vec2<f32>,
    cos_tolerance: vec2<f32>,
    weight: vec2<f32>,
    huber: vec2<f32>,
    count: u32,
    // Always zero. See rounded().
    zero: u32,
    table_mask: u32,
    padding: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> headers: array<u32>;
// Weight, intensity weight, intensity and smoothed intensity of each pixel.
@group(0) @binding(2) var<storage, read_write> pixels: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> records: array<f32>;
// Slot, first record, end record and whether the slot holds a new image.
@group(0) @binding(4) var<storage, read> work: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> pixel_of: array<u32>;
@group(0) @binding(6) var<storage, read> view_slots: array<i32>;
@group(0) @binding(7) var<storage, read_write> view_out: array<u32>;
// Cell and slot + 1 per entry, zero marks a free entry.
@group(0) @binding(9) var<storage, read> table: array<vec4<i32>>;
@group(0) @binding(10) var<storage, read> samples: array<u32>;
@group(0) @binding(11) var<storage, read_write> row_out: array<f32>;
// A pose of the lidar in the map: rotation rows and translation as
// double-floats, the image-level cells the map moved by and the inverse cell
// edge as a double-float.
struct Pose {
    words: array<vec4<f32>, 6>,
    shift: vec4<i32>,
    inverse: vec4<f32>,
}
@group(0) @binding(20) var<uniform> pose: Pose;

// WGSL lets the compiler fuse a product into a following addition and
// reassociate sums, which changes the rounding. Passing an intermediate result
// through an opaque identity pins the order of operations and the separate
// roundings the CPU performs.
fn rounded(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ params.zero);
}
// Division on GPUs is an approximation. The exact residual of fma corrects it
// to the correctly rounded result the CPU computes.
fn divide(a: f32, b: f32) -> f32 {
    var q = rounded(a / b);
    for (var i = 0u; i < 2u; i++) {
        q = rounded(q + rounded(fma(-q, b, a)) / b);
    }
    return q;
}

// Double-float arithmetic.
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = rounded(a + b);
    let v = rounded(s - a);
    return vec2(s, rounded(a - rounded(s - v)) + rounded(b - v));
}
fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = rounded(a + b);
    return vec2(s, b - rounded(s - a));
}
fn df(x: f32) -> vec2<f32> {
    return vec2(x, 0.0);
}
fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    let u = quick_two_sum(s.x, rounded(s.y + t.x));
    return quick_two_sum(u.x, rounded(u.y + t.y));
}
fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, -b);
}
fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = rounded(a.x * b.x);
    let e = rounded(fma(a.x, b.x, -p)) + rounded(rounded(a.x * b.y) + rounded(a.y * b.x));
    return quick_two_sum(p, rounded(e));
}
fn df_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q1 = rounded(a.x / b.x);
    let r = df_sub(a, df_mul(b, df(q1)));
    let q2 = rounded(r.x / b.x);
    let r2 = df_sub(r, df_mul(b, df(q2)));
    let q3 = r2.x / b.x;
    return df_add(quick_two_sum(q1, q2), df(q3));
}
fn df_sqrt(a: vec2<f32>) -> vec2<f32> {
    if (!(a.x > 0.0)) { return vec2(0.0); }
    let x = rounded(sqrt(a.x));
    let r = df_sub(a, df_mul(df(x), df(x)));
    return quick_two_sum(x, rounded(r.x / (2.0 * x)));
}
fn df_abs(a: vec2<f32>) -> vec2<f32> {
    return select(a, -a, a.x < 0.0);
}
fn df_less(a: vec2<f32>, b: vec2<f32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}
fn df_min(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return select(b, a, df_less(a, b));
}
fn df_max(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return select(b, a, df_less(b, a));
}
// Largest integer not above a, for the small magnitudes of pixel coordinates.
fn df_floor(a: vec2<f32>) -> f32 {
    let f = floor(a.x);
    if (f == a.x && a.y < 0.0) { return f - 1.0; }
    return f;
}
fn df_ceil(a: vec2<f32>) -> f32 {
    return -df_floor(-a);
}
// Round half away from zero, as f64::round.
fn df_round(a: vec2<f32>) -> f32 {
    let r = df_floor(df_add(df_abs(a), df(0.5)));
    return select(r, -r, a.x < 0.0);
}
fn finite(x: f32) -> bool {
    return abs(x) <= 3.402823e38;
}
fn df3_dot(a: array<vec2<f32>, 3>, b: array<vec2<f32>, 3>) -> vec2<f32> {
    return df_add(df_add(df_mul(a[0], b[0]), df_mul(a[1], b[1])), df_mul(a[2], b[2]));
}

fn pose_df(word: u32) -> vec2<f32> {
    return vec2(pose.words[word / 4u][word % 4u], pose.words[(word + 1u) / 4u][(word + 1u) % 4u]);
}
// A lidar-frame point in the map.
fn transform(p: array<vec2<f32>, 3>) -> array<vec2<f32>, 3> {
    var out: array<vec2<f32>, 3>;
    for (var r = 0u; r < 3u; r++) {
        out[r] = df_add(
            df_add(df_add(df_mul(pose_df(6u * r), p[0]), df_mul(pose_df(6u * r + 2u), p[1])),
                   df_mul(pose_df(6u * r + 4u), p[2])),
            pose_df(18u + 2u * r));
    }
    return out;
}

// Header access. Double-float fields hold two words per value.
fn header_df(base: u32, field: u32, k: u32) -> vec2<f32> {
    let at = base + field + 2u * k;
    return vec2(bitcast<f32>(headers[at]), bitcast<f32>(headers[at + 1u]));
}
fn set_header_df(base: u32, field: u32, k: u32, value: vec2<f32>) {
    let at = base + field + 2u * k;
    headers[at] = bitcast<u32>(value.x);
    headers[at + 1u] = bitcast<u32>(value.y);
}
fn header_df3(base: u32, field: u32) -> array<vec2<f32>, 3> {
    return array(header_df(base, field, 0u), header_df(base, field, 1u), header_df(base, field, 2u));
}
fn header_row(base: u32, field: u32, row: u32) -> array<vec2<f32>, 3> {
    return array(
        header_df(base, field, 3u * row),
        header_df(base, field, 3u * row + 1u),
        header_df(base, field, 3u * row + 2u));
}

// Eigenvector of the smallest eigenvalue by the cyclic Jacobi rotations of
// smallest_eigenvector on the CPU. Element (r, c) is at index 3 * r + c.
var<private> jacobi: array<vec2<f32>, 9>;
var<private> eigenvector: array<vec2<f32>, 3>;
fn smallest_eigenvector() -> bool {
    for (var k = 0u; k < 9u; k++) {
        if (!finite(jacobi[k].x)) { return false; }
    }
    var v: array<vec2<f32>, 9>;
    for (var k = 0u; k < 9u; k++) {
        v[k] = df(select(0.0, 1.0, k % 4u == 0u));
    }
    let one = df(1.0);
    for (var iteration = 0u; iteration < 32u; iteration++) {
        var p = 0u;
        var q = 1u;
        if (df_less(df_abs(jacobi[3u * p + q]), df_abs(jacobi[2]))) { p = 0u; q = 2u; }
        if (df_less(df_abs(jacobi[3u * p + q]), df_abs(jacobi[5]))) { p = 1u; q = 2u; }
        let apq = jacobi[3u * p + q];
        let app = jacobi[4u * p];
        let aqq = jacobi[4u * q];
        let diagonal = df_add(df_add(df_abs(jacobi[0]), df_abs(jacobi[4])), df_abs(jacobi[8]));
        // The CPU stops at 1e-15 of the diagonal. Double-float noise sits near
        // 1e-14, where further rotations change nothing that matters.
        if (df_less(df_abs(apq), df_mul(df(1e-14), df_add(diagonal, df(1e-30))))) { break; }
        let tau = df_div(df_sub(aqq, app), df_add(apq, apq));
        let sign = select(one, -one, tau.x < 0.0);
        var t: vec2<f32>;
        if (abs(tau.x) > 1e12) {
            // tau * tau would overflow. The rotation is then 1 / (2 tau).
            t = df_div(sign, df_add(df_abs(tau), df_abs(tau)));
        } else {
            t = df_div(sign, df_add(df_abs(tau), df_sqrt(df_add(one, df_mul(tau, tau)))));
        }
        let c = df_div(one, df_sqrt(df_add(one, df_mul(t, t))));
        let s = df_mul(t, c);
        jacobi[4u * p] = df_sub(app, df_mul(t, apq));
        jacobi[4u * q] = df_add(aqq, df_mul(t, apq));
        jacobi[3u * p + q] = vec2(0.0);
        jacobi[3u * q + p] = vec2(0.0);
        for (var k = 0u; k < 3u; k++) {
            if (k != p && k != q) {
                let kp = jacobi[3u * k + p];
                let kq = jacobi[3u * k + q];
                jacobi[3u * k + p] = df_sub(df_mul(c, kp), df_mul(s, kq));
                jacobi[3u * p + k] = jacobi[3u * k + p];
                jacobi[3u * k + q] = df_add(df_mul(s, kp), df_mul(c, kq));
                jacobi[3u * q + k] = jacobi[3u * k + q];
            }
            let vp = v[3u * k + p];
            let vq = v[3u * k + q];
            v[3u * k + p] = df_sub(df_mul(c, vp), df_mul(s, vq));
            v[3u * k + q] = df_add(df_mul(s, vp), df_mul(c, vq));
        }
    }
    var smallest = 0u;
    for (var k = 1u; k < 3u; k++) {
        if (df_less(jacobi[4u * k], jacobi[4u * smallest])) { smallest = k; }
    }
    for (var k = 0u; k < 3u; k++) {
        eigenvector[k] = v[3u * k + smallest];
        if (!finite(eigenvector[k].x) || !finite(eigenvector[k].y)) { return false; }
    }
    return true;
}

// Integration of one scan, one workgroup per image.
var<workgroup> scratch: array<vec2<f32>, SCRATCH>;
var<workgroup> flags: array<atomic<u32>, PIXELS>;
var<workgroup> go: u32;
var<workgroup> frame_changed: u32;
var<workgroup> old_width: u32;
var<workgroup> old_height: u32;

fn record(k: u32) -> array<vec2<f32>, 3> {
    let at = k * RECORD;
    return array(
        vec2(records[at], records[at + 1u]),
        vec2(records[at + 2u], records[at + 3u]),
        vec2(records[at + 4u], records[at + 5u]));
}
// Pixel coordinates of a point from the cell corner in the frame of an image.
fn camera(base: u32, field_rotation: u32, field_origin: u32, p: array<vec2<f32>, 3>) -> vec2<f32> {
    let o = header_df3(base, field_origin);
    let d = array(df_sub(p[0], o[0]), df_sub(p[1], o[1]), df_sub(p[2], o[2]));
    let cx = df3_dot(header_row(base, field_rotation, 0u), d);
    let cy = df3_dot(header_row(base, field_rotation, 1u), d);
    return vec2(df_round(df_mul(cx, params.inverse_pixel)), df_round(df_mul(cy, params.inverse_pixel)));
}

// Refit the plane frame from the sums and lay out the image when it moved.
// Runs on one invocation. Returns whether the image goes on.
fn refit(base: u32) -> bool {
    let n = df(f32(headers[base + H_COUNT]));
    if (headers[base + H_COUNT] < 4u) { return false; }
    let half = df_mul(params.resolution, df(0.5));
    var mean: array<vec2<f32>, 3>;
    for (var a = 0u; a < 3u; a++) {
        mean[a] = df_div(header_df(base, H_SUM, a), n);
        set_header_df(base, H_CENTROID, a, df_add(mean[a], half));
    }
    var outer_index = array(0u, 1u, 2u, 1u, 3u, 4u, 2u, 4u, 5u);
    let n1 = df_sub(n, df(1.0));
    for (var r = 0u; r < 3u; r++) {
        for (var c = 0u; c < 3u; c++) {
            jacobi[3u * r + c] = df_div(
                df_sub(header_df(base, H_OUTER, outer_index[3u * r + c]),
                       df_mul(header_df(base, H_SUM, r), mean[c])),
                n1);
        }
    }
    let observed = headers[base + H_OBSERVED] != 0u;
    var changed = false;
    if (smallest_eigenvector()) {
        var normal = eigenvector;
        // One sign makes every backend lay out the same image.
        var largest = 0u;
        for (var k = 1u; k < 3u; k++) {
            if (df_less(df_abs(normal[largest]), df_abs(normal[k]))) { largest = k; }
        }
        if (normal[largest].x < 0.0) {
            for (var k = 0u; k < 3u; k++) { normal[k] = -normal[k]; }
        }
        let alignment = df_min(df_abs(df3_dot(header_row(base, H_ROTATION, 2u), normal)), df(1.0));
        changed = !observed || df_less(alignment, params.cos_tolerance);
        headers[base + H_OBSERVED] = 1u;
        if (changed) {
            // unit_orthogonal, as Eigen's unitOrthogonal.
            var x: array<vec2<f32>, 3>;
            let limit = df_mul(df_abs(normal[2]), df(1e-12));
            if (!(!df_less(limit, df_abs(normal[0])) && !df_less(limit, df_abs(normal[1])))) {
                let inv = df_div(df(1.0), df_sqrt(df_add(df_mul(normal[0], normal[0]), df_mul(normal[1], normal[1]))));
                x = array(df_mul(-normal[1], inv), df_mul(normal[0], inv), vec2(0.0));
            } else {
                let inv = df_div(df(1.0), df_sqrt(df_add(df_mul(normal[1], normal[1]), df_mul(normal[2], normal[2]))));
                x = array(vec2(0.0), df_mul(-normal[2], inv), df_mul(normal[1], inv));
            }
            var y = array(
                df_sub(df_mul(normal[1], x[2]), df_mul(normal[2], x[1])),
                df_sub(df_mul(normal[2], x[0]), df_mul(normal[0], x[2])),
                df_sub(df_mul(normal[0], x[1]), df_mul(normal[1], x[0])));
            let norm = df_sqrt(df3_dot(y, y));
            for (var k = 0u; k < 3u; k++) { y[k] = df_div(y[k], norm); }
            for (var k = 0u; k < 9u; k++) {
                set_header_df(base, H_PREVIOUS_ROTATION, k, header_df(base, H_ROTATION, k));
            }
            for (var k = 0u; k < 3u; k++) {
                set_header_df(base, H_PREVIOUS_ORIGIN, k, header_df(base, H_ORIGIN, k));
                set_header_df(base, H_ROTATION, k, x[k]);
                set_header_df(base, H_ROTATION, 3u + k, y[k]);
                set_header_df(base, H_ROTATION, 6u + k, normal[k]);
            }
            // Image bounds from the cell corners projected into the plane, whose
            // frame origin is the mean.
            var r0 = header_row(base, H_ROTATION, 0u);
            var r1 = header_row(base, H_ROTATION, 1u);
            for (var k = 0u; k < 3u; k++) { mean[k] = df_add(mean[k], half); }
            let big = df(3.0e38);
            var u_min = big;
            var u_max = -big;
            var v_min = big;
            var v_max = -big;
            for (var corner = 0u; corner < 8u; corner++) {
                let offset = vec3(f32(corner >> 2u), f32((corner >> 1u) & 1u), f32(corner & 1u));
                let d = array(
                    df_sub(df_mul(params.resolution, df(offset.x)), mean[0]),
                    df_sub(df_mul(params.resolution, df(offset.y)), mean[1]),
                    df_sub(df_mul(params.resolution, df(offset.z)), mean[2]));
                let u = df3_dot(r0, d);
                let v = df3_dot(r1, d);
                u_min = df_min(u_min, u);
                u_max = df_max(u_max, u);
                v_min = df_min(v_min, v);
                v_max = df_max(v_max, v);
            }
            for (var k = 0u; k < 3u; k++) {
                mean[k] = df_add(mean[k], df_add(df_mul(r0[k], u_min), df_mul(r1[k], v_min)));
                set_header_df(base, H_ORIGIN, k, mean[k]);
            }
            let width = min(u32(df_ceil(df_mul(df_sub(u_max, u_min), params.inverse_pixel))) + 1u, SIDE);
            let height = min(u32(df_ceil(df_mul(df_sub(v_max, v_min), params.inverse_pixel))) + 1u, SIDE);
            headers[base + H_WIDTH] = width;
            headers[base + H_HEIGHT] = height;
        }
    } else if (!observed) {
        return false;
    }
    frame_changed = select(0u, 1u, changed);
    return true;
}

@compute @workgroup_size(64)
fn integrate(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    let item = group.y * groups.x + group.x;
    if (item >= params.count) { return; }
    let slot = work[item].x;
    let begin = work[item].y;
    let end = work[item].z;
    let fresh = work[item].w != 0u;
    let base = slot * HEADER;
    let pix = slot * PIXELS;
    if (t == 0u) {
        old_width = 0u;
        old_height = 0u;
        if (fresh) {
            for (var k = 0u; k < HEADER; k++) { headers[base + k] = 0u; }
            for (var k = 0u; k < 9u; k += 4u) {
                set_header_df(base, H_ROTATION, k, df(1.0));
                set_header_df(base, H_PREVIOUS_ROTATION, k, df(1.0));
            }
        }
    }
    if (fresh) {
        for (var k = t; k < PIXELS; k += WORKGROUP) { pixels[pix + k] = vec4(0.0); }
    }
    // Sums of this scan's points from the cell centre, reduced in a tree.
    let half = df_mul(params.resolution, df(0.5));
    var acc: array<vec2<f32>, 9>;
    for (var k = begin + t; k < end; k += WORKGROUP) {
        let p = record(k);
        let c = array(df_sub(p[0], half), df_sub(p[1], half), df_sub(p[2], half));
        acc[0] = df_add(acc[0], c[0]);
        acc[1] = df_add(acc[1], c[1]);
        acc[2] = df_add(acc[2], c[2]);
        acc[3] = df_add(acc[3], df_mul(c[0], c[0]));
        acc[4] = df_add(acc[4], df_mul(c[0], c[1]));
        acc[5] = df_add(acc[5], df_mul(c[0], c[2]));
        acc[6] = df_add(acc[6], df_mul(c[1], c[1]));
        acc[7] = df_add(acc[7], df_mul(c[1], c[2]));
        acc[8] = df_add(acc[8], df_mul(c[2], c[2]));
    }
    for (var i = 0u; i < 9u; i++) { scratch[9u * t + i] = acc[i]; }
    storageBarrier();
    workgroupBarrier();
    for (var stride = WORKGROUP / 2u; stride > 0u; stride /= 2u) {
        if (t < stride) {
            for (var i = 0u; i < 9u; i++) {
                scratch[9u * t + i] = df_add(scratch[9u * t + i], scratch[9u * (t + stride) + i]);
            }
        }
        workgroupBarrier();
    }
    if (t == 0u) {
        for (var i = 0u; i < 3u; i++) {
            set_header_df(base, H_SUM, i, df_add(header_df(base, H_SUM, i), scratch[i]));
        }
        for (var i = 0u; i < 6u; i++) {
            set_header_df(base, H_OUTER, i, df_add(header_df(base, H_OUTER, i), scratch[3u + i]));
        }
        headers[base + H_COUNT] += end - begin;
        old_width = headers[base + H_WIDTH];
        old_height = headers[base + H_HEIGHT];
        go = select(0u, 1u, refit(base));
    }
    storageBarrier();
    if (workgroupUniformLoad(&go) == 0u) { return; }
    let changed = workgroupUniformLoad(&frame_changed) != 0u;
    let width = headers[base + H_WIDTH];
    let height = headers[base + H_HEIGHT];
    let pixel_count = width * height;
    for (var k = t; k < PIXELS; k += WORKGROUP) { atomicStore(&flags[k], 0u); }
    workgroupBarrier();
    if (changed) {
        // Reproject the old pixels, lifted onto the old plane, into the new
        // frame. A later old pixel overwrites an earlier one, as on the CPU.
        let previous = old_width * old_height;
        for (var k = t; k < previous; k += WORKGROUP) {
            if (pixels[pix + k].x == 0.0) { continue; }
            let i = k / old_width;
            let j = k % old_width;
            let oc = array(df_mul(df(f32(j)), params.pixel_size), df_mul(df(f32(i)), params.pixel_size));
            var world: array<vec2<f32>, 3>;
            for (var r = 0u; r < 3u; r++) {
                world[r] = df_add(
                    df_add(df_mul(header_df(base, H_PREVIOUS_ROTATION, r), oc[0]),
                           df_mul(header_df(base, H_PREVIOUS_ROTATION, 3u + r), oc[1])),
                    header_df(base, H_PREVIOUS_ORIGIN, r));
            }
            let destination = camera(base, H_ROTATION, H_ORIGIN, world);
            if (destination.x < 0.0 || destination.y < 0.0 || destination.x >= f32(width) || destination.y >= f32(height)) {
                continue;
            }
            atomicMax(&flags[u32(destination.y) * width + u32(destination.x)], k + 1u);
        }
        workgroupBarrier();
        var kept: array<vec4<f32>, PER_THREAD>;
        for (var q = 0u; q < PER_THREAD; q++) {
            let k = t + q * WORKGROUP;
            if (k < PIXELS) {
                let source = atomicLoad(&flags[k]);
                if (source != 0u) { kept[q] = vec4(pixels[pix + source - 1u].xyz, 0.0); }
            }
        }
        storageBarrier();
        workgroupBarrier();
        for (var q = 0u; q < PER_THREAD; q++) {
            let k = t + q * WORKGROUP;
            if (k < PIXELS) {
                pixels[pix + k] = kept[q];
                atomicStore(&flags[k], select(0u, CHANGED, atomicLoad(&flags[k]) != 0u));
            }
        }
    }
    // Pixels of this scan's points.
    for (var k = begin + t; k < end; k += WORKGROUP) {
        let destination = camera(base, H_ROTATION, H_ORIGIN, record(k));
        if (destination.x < 0.0 || destination.y < 0.0 || destination.x >= f32(width) || destination.y >= f32(height)) {
            pixel_of[k] = NONE;
        } else {
            pixel_of[k] = u32(destination.y) * width + u32(destination.x);
        }
    }
    for (var k = t; k < PIXELS; k += WORKGROUP) {
        scratch[2u * k] = vec2(0.0);
        scratch[2u * k + 1u] = vec2(0.0);
    }
    storageBarrier();
    workgroupBarrier();
    // This scan's sums per pixel in point order, then one update of each pixel mean.
    if (t == 0u) {
        for (var k = begin; k < end; k++) {
            let index = pixel_of[k];
            if (index == NONE) { continue; }
            let w = records[k * RECORD + 6u];
            let value = records[k * RECORD + 7u];
            var support = scratch[2u * index];
            support.x = rounded(support.x + w);
            if (value >= 0.0) {
                support.y = rounded(support.y + w);
                scratch[2u * index + 1u].x = rounded(scratch[2u * index + 1u].x + rounded(w * value));
            }
            scratch[2u * index] = support;
            atomicOr(&flags[index], CHANGED);
        }
    }
    workgroupBarrier();
    for (var k = t; k < pixel_count; k += WORKGROUP) {
        let support = scratch[2u * k];
        if ((atomicLoad(&flags[k]) & CHANGED) == 0u || support.x == 0.0) { continue; }
        var pixel = pixels[pix + k];
        pixel.x = rounded(pixel.x + support.x);
        let old = pixel.y;
        let total = rounded(old + support.y);
        if (total > 0.0) {
            pixel.z = divide(rounded(rounded(pixel.z * old) + scratch[2u * k + 1u].x), total);
            pixel.y = total;
        }
        pixels[pix + k] = pixel;
    }
    storageBarrier();
    workgroupBarrier();
    // Smooth the changed pixels and their observed neighbours.
    for (var k = t; k < pixel_count; k += WORKGROUP) {
        var dilated = (atomicLoad(&flags[k]) & CHANGED) != 0u;
        if (!changed && pixels[pix + k].x > 0.0) {
            let i = i32(k / width);
            let j = i32(k % width);
            for (var ii = max(i - 1, 0); ii <= min(i + 1, i32(height) - 1); ii++) {
                for (var jj = max(j - 1, 0); jj <= min(j + 1, i32(width) - 1); jj++) {
                    if ((atomicLoad(&flags[u32(ii) * width + u32(jj)]) & CHANGED) != 0u) { dilated = true; }
                }
            }
        } else if (!changed) {
            dilated = false;
        }
        if (dilated) { atomicOr(&flags[k], DILATED); }
    }
    workgroupBarrier();
    for (var k = t; k < pixel_count; k += WORKGROUP) {
        if ((atomicLoad(&flags[k]) & DILATED) == 0u) { continue; }
        let i = i32(k / width);
        let j = i32(k % width);
        var sum = 0.0;
        var total = 0.0;
        for (var ki = 0; ki < 3; ki++) {
            for (var kj = 0; kj < 3; kj++) {
                let ii = i - 1 + ki;
                let jj = j - 1 + kj;
                if (ii < 0 || jj < 0 || ii >= i32(height) || jj >= i32(width)) { continue; }
                let pixel = pixels[pix + u32(ii) * width + u32(jj)];
                if (pixel.x > 0.0) {
                    var gauss = GAUSS_CORNER;
                    if (ki == 1 && kj == 1) { gauss = 1.0; } else if (ki == 1 || kj == 1) { gauss = GAUSS_EDGE; }
                    sum = rounded(sum + rounded(pixel.z * gauss));
                    total = rounded(total + gauss);
                }
            }
        }
        if (total > 0.0) { pixels[pix + k].w = divide(sum, total); }
    }
    storageBarrier();
    workgroupBarrier();
    // Structure tensor of the smoothed image from central differences, exact
    // differences of the f32 pixels as the CPU takes them in f64.
    var sxx = vec2(0.0);
    var sxy = vec2(0.0);
    var syy = vec2(0.0);
    for (var k = t; k < pixel_count; k += WORKGROUP) {
        let i = k / width;
        let j = k % width;
        if (i < 1u || j < 1u || i + 1u >= height || j + 1u >= width) { continue; }
        let at = pix + k;
        if (!(pixels[at].x > 0.0 && pixels[at - 1u].x > 0.0 && pixels[at + 1u].x > 0.0
              && pixels[at - width].x > 0.0 && pixels[at + width].x > 0.0)) {
            continue;
        }
        let gx = two_sum(pixels[at + 1u].w, -pixels[at - 1u].w);
        let gy = two_sum(pixels[at + width].w, -pixels[at - width].w);
        sxx = df_add(sxx, df_mul(gx, gx));
        sxy = df_add(sxy, df_mul(gx, gy));
        syy = df_add(syy, df_mul(gy, gy));
    }
    workgroupBarrier();
    scratch[3u * t] = sxx;
    scratch[3u * t + 1u] = sxy;
    scratch[3u * t + 2u] = syy;
    workgroupBarrier();
    for (var stride = WORKGROUP / 2u; stride > 0u; stride /= 2u) {
        if (t < stride) {
            for (var i = 0u; i < 3u; i++) {
                scratch[3u * t + i] = df_add(scratch[3u * t + i], scratch[3u * (t + stride) + i]);
            }
        }
        workgroupBarrier();
    }
    if (t == 0u) {
        for (var i = 0u; i < 3u; i++) { set_header_df(base, H_STRUCTURE, i, scratch[i]); }
    }
}

// What the selection needs of the image in each slot.
@compute @workgroup_size(64)
fn views(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= params.count) { return; }
    let out = VIEW * i;
    for (var k = 0u; k < VIEW; k++) { view_out[out + k] = 0u; }
    let slot = view_slots[i];
    if (slot < 0) { return; }
    let base = u32(slot) * HEADER;
    if (headers[base + H_OBSERVED] == 0u) { return; }
    view_out[out] = 1u;
    for (var k = 0u; k < 18u; k++) { view_out[out + 1u + k] = headers[base + H_ROTATION + k]; }
    for (var k = 0u; k < 6u; k++) {
        view_out[out + 19u + k] = headers[base + H_CENTROID + k];
        view_out[out + 25u + k] = headers[base + H_STRUCTURE + k];
    }
}

fn hash_cell(key: vec3<i32>) -> u32 {
    let u = bitcast<vec3<u32>>(key);
    var h = u.x * 73856093u + u.y * 471943u + u.z * 83492791u;
    h = (h ^ (h >> 16u)) * 0x85ebca6bu;
    h = (h ^ (h >> 13u)) * 0xc2b2ae35u;
    return h ^ (h >> 16u);
}
// The observed image of a cell, or -1.
fn observed_image(key: vec3<i32>) -> i32 {
    var entry = hash_cell(key) & params.table_mask;
    for (var probe = 0u; probe <= params.table_mask; probe++) {
        let e = table[entry];
        if (e.w == 0) { return -1; }
        if (all(e.xyz == key)) {
            let slot = u32(e.w - 1);
            if (headers[slot * HEADER + H_OBSERVED] == 0u) { return -1; }
            return e.w - 1;
        }
        entry = (entry + 1u) & params.table_mask;
    }
    return -1;
}

// Masked bilinear sample with central-difference gradients in pixels, as
// sample_value_and_gradient on the CPU.
var<private> sample_pix: u32;
var<private> sample_width: i32;
fn valid_at(xx: i32, yy: i32) -> vec2<f32> {
    return df(select(0.0, 1.0, pixels[sample_pix + u32(yy * sample_width + xx)].x > 0.0));
}
fn value_at(xx: i32, yy: i32) -> vec2<f32> {
    return df(pixels[sample_pix + u32(yy * sample_width + xx)].w);
}
fn weighted4(w: array<vec2<f32>, 4>, v: array<vec2<f32>, 4>, total: vec2<f32>) -> vec2<f32> {
    return df_div(df_add(df_add(df_add(df_mul(w[0], v[0]), df_mul(w[1], v[1])), df_mul(w[2], v[2])),
                         df_mul(w[3], v[3])), total);
}
fn sum4(w: array<vec2<f32>, 4>) -> vec2<f32> {
    return df_add(df_add(df_add(w[0], w[1]), w[2]), w[3]);
}

@compute @workgroup_size(64)
fn rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= params.count) { return; }
    let out = ROW * i;
    for (var k = 0u; k < ROW; k++) { row_out[out + k] = 0.0; }
    let s = SAMPLE * i;
    var local: array<vec2<f32>, 3>;
    for (var k = 0u; k < 3u; k++) {
        local[k] = vec2(bitcast<f32>(samples[s + 2u * k]), bitcast<f32>(samples[s + 2u * k + 1u]));
    }
    let intensity = vec2(bitcast<f32>(samples[s + 6u]), bitcast<f32>(samples[s + 7u]));
    // The sample in the map at the pose of this iteration, then its cell and
    // its position in the cell, as the CPU computes them in f64.
    let world = transform(local);
    var p: array<vec2<f32>, 3>;
    var key: vec3<i32>;
    for (var k = 0u; k < 3u; k++) {
        let c = df_floor(df_mul(world[k], vec2(pose.inverse.x, pose.inverse.y)));
        key[k] = i32(c);
        p[k] = df_sub(world[k], df_mul(df(c), params.resolution));
    }
    key += pose.shift.xyz;
    var slot = observed_image(key);
    var shift = vec3(0);
    if (slot < 0) {
        // The neighbour whose centroid lies closest, as IVoxHashMap::image_near.
        var offsets = array(vec3(1, 0, 0), vec3(-1, 0, 0), vec3(0, 1, 0), vec3(0, -1, 0),
                            vec3(0, 0, 1), vec3(0, 0, -1));
        var best = vec2(0.0);
        for (var n = 0u; n < 6u; n++) {
            let candidate = observed_image(key + offsets[n]);
            if (candidate < 0) { continue; }
            var centroid = header_df3(u32(candidate) * HEADER, H_CENTROID);
            var distance = vec2(0.0);
            for (var k = 0u; k < 3u; k++) {
                let d = df_sub(df_sub(p[k], df_mul(params.resolution, df(f32(offsets[n][k])))), centroid[k]);
                distance = df_add(distance, df_mul(d, d));
            }
            if (slot < 0 || !df_less(best, distance)) {
                best = distance;
                slot = candidate;
                shift = offsets[n];
            }
        }
        if (slot < 0) { return; }
    }
    for (var k = 0u; k < 3u; k++) {
        p[k] = df_sub(p[k], df_mul(params.resolution, df(f32(shift[k]))));
    }
    let base = u32(slot) * HEADER;
    let o = header_df3(base, H_ORIGIN);
    let d = array(df_sub(p[0], o[0]), df_sub(p[1], o[1]), df_sub(p[2], o[2]));
    var r0 = header_row(base, H_ROTATION, 0u);
    var r1 = header_row(base, H_ROTATION, 1u);
    let x = df_mul(df3_dot(r0, d), params.inverse_pixel);
    let y = df_mul(df3_dot(r1, d), params.inverse_pixel);
    sample_pix = u32(slot) * PIXELS;
    let width = i32(headers[base + H_WIDTH]);
    let height = i32(headers[base + H_HEIGHT]);
    sample_width = width;
    let x0 = i32(df_floor(x));
    let y0 = i32(df_floor(y));
    let x1 = x0 + 1;
    let y1 = y0 + 1;
    let max_x = width - 1;
    let max_y = height - 1;
    if (x0 < 0 || y0 < 0 || x1 > max_x || y1 > max_y) { return; }
    let dx = df_sub(x, df(f32(x0)));
    let dy = df_sub(y, df(f32(y0)));
    let dx1 = df_sub(df(1.0), dx);
    let dy1 = df_sub(df(1.0), dy);
    let a = df_mul(dx1, dy1);
    let b = df_mul(dx, dy1);
    let c = df_mul(dx1, dy);
    let e = df_mul(dx, dy);
    let v00 = valid_at(x0, y0);
    let v01 = valid_at(x1, y0);
    let v10 = valid_at(x0, y1);
    let v11 = valid_at(x1, y1);
    let w = array(df_mul(a, v00), df_mul(b, v01), df_mul(c, v10), df_mul(e, v11));
    let ws = sum4(w);
    if (ws.x == 0.0) { return; }
    let value = weighted4(w, array(value_at(x0, y0), value_at(x1, y0), value_at(x0, y1), value_at(x1, y1)), ws);
    var gx = vec2(0.0);
    var gy = vec2(0.0);
    if (x0 >= 1 && x1 < max_x) {
        let xm = x0 - 1;
        let xp = x1 + 1;
        let wm = array(df_mul(a, valid_at(xm, y0)), df_mul(b, v00), df_mul(c, valid_at(xm, y1)), df_mul(e, v10));
        let wp = array(df_mul(a, v01), df_mul(b, valid_at(xp, y0)), df_mul(c, v11), df_mul(e, valid_at(xp, y1)));
        let wms = sum4(wm);
        let wps = sum4(wp);
        if (wms.x > 0.0 && wps.x > 0.0) {
            let vm = weighted4(wm, array(value_at(xm, y0), value_at(x0, y0), value_at(xm, y1), value_at(x0, y1)), wms);
            let vp = weighted4(wp, array(value_at(x1, y0), value_at(xp, y0), value_at(x1, y1), value_at(xp, y1)), wps);
            gx = df_mul(df(0.5), df_sub(vp, vm));
        }
    }
    if (y0 >= 1 && y1 < max_y) {
        let ym = y0 - 1;
        let yp = y1 + 1;
        let wm = array(df_mul(a, valid_at(x0, ym)), df_mul(b, valid_at(x1, ym)), df_mul(c, v00), df_mul(e, v01));
        let wp = array(df_mul(a, v10), df_mul(b, v11), df_mul(c, valid_at(x0, yp)), df_mul(e, valid_at(x1, yp)));
        let wms = sum4(wm);
        let wps = sum4(wp);
        if (wms.x > 0.0 && wps.x > 0.0) {
            let vm = weighted4(wm, array(value_at(x0, ym), value_at(x1, ym), value_at(x0, y0), value_at(x1, y0)), wms);
            let vp = weighted4(wp, array(value_at(x0, y1), value_at(x1, y1), value_at(x0, yp), value_at(x1, yp)), wps);
            gy = df_mul(df(0.5), df_sub(vp, vm));
        }
    }
    // The square root of the Huber weight scales residual and gradient alike.
    let residual = df_mul(df_sub(intensity, value), params.weight);
    let huber = df_sqrt(df_div(params.huber, df_max(df_abs(residual), params.huber)));
    let scale = df_mul(params.weight, huber);
    row_out[out] = 1.0;
    let weighted = df_mul(residual, huber);
    row_out[out + 1u] = weighted.x;
    row_out[out + 2u] = weighted.y;
    for (var k = 0u; k < 3u; k++) {
        let g = df_mul(-df_mul(df_add(df_mul(r0[k], gx), df_mul(r1[k], gy)), params.inverse_pixel), scale);
        row_out[out + 3u + 2u * k] = g.x;
        row_out[out + 4u + 2u * k] = g.y;
    }
}

// The full scan on the device, grouped by image-level cell for the
// integration and downsampled for the selection.
//
// Each scan point holds x, y, z, the inverse-range weight of the images (zero
// when the images skip the point) and the raw intensity, all f32.
const SCAN: u32 = 5u;
// Elements per workgroup of the radix sort.
const TILE: u32 = 1024u;

struct ScanParams {
    count: u32,
    table_mask: u32,
    tiles: u32,
    // Bit offset of the digit of this radix pass.
    shift: u32,
    // Image-level cell edge as the CPU groups with it, in f32.
    resolution: f32,
    padding0: u32,
    padding1: u32,
    padding2: u32,
}

@group(0) @binding(12) var<storage, read> scan: array<f32>;
// The cell of each point.
@group(0) @binding(13) var<storage, read_write> keys: array<i32>;
// A point of the cell in each table entry plus one, zero for a free entry.
@group(0) @binding(14) var<storage, read_write> table_rep: array<atomic<u32>>;
// The table entry of each point, NONE for a point that takes no part.
@group(0) @binding(15) var<storage, read_write> entry_of: array<u32>;
// Per entry: the complemented order of the nearest distance and index for the
// downsampling, or the point count and group of the grouping.
@group(0) @binding(16) var<storage, read_write> best: array<atomic<u32>>;
// The downsampling voxel of each point and the high and low word of its f64
// squared distance to the voxel centre, as the host computes them. A high
// word of all ones marks a point without a finite position.
@group(0) @binding(17) var<storage, read> down_input: array<u32>;
// Word 0 flags a downsampling the device could not complete. Bit i of the
// words from 1 on marks point i as chosen.
@group(0) @binding(18) var<storage, read_write> chosen: array<atomic<u32>>;
// Word 0 counts the groups. Each group has its cell and point count.
@group(0) @binding(19) var<storage, read_write> groups_out: array<atomic<u32>>;
@group(0) @binding(21) var<uniform> scan_params: ScanParams;
// (group, point) pairs in and out of a radix pass.
@group(0) @binding(22) var<storage, read> sort_in: array<vec2<u32>>;
@group(0) @binding(23) var<storage, read_write> sort_out: array<vec2<u32>>;
// Digit counts of each tile, digit-major, then their exclusive prefix sums.
@group(0) @binding(24) var<storage, read_write> histogram: array<u32>;
@group(0) @binding(25) var<storage, read_write> records_out: array<f32>;

fn scan_point(i: u32) -> vec3<f32> {
    return vec3(scan[SCAN * i], scan[SCAN * i + 1u], scan[SCAN * i + 2u]);
}
fn scan_key(i: u32) -> vec3<i32> {
    return vec3(keys[3u * i], keys[3u * i + 1u], keys[3u * i + 2u]);
}
fn set_scan_key(i: u32, key: vec3<i32>) {
    keys[3u * i] = key.x;
    keys[3u * i + 1u] = key.y;
    keys[3u * i + 2u] = key.z;
}
// The entry of the cell of point i, inserted when new. The keys of all points
// are written by an earlier dispatch.
fn insert(i: u32) -> u32 {
    let key = scan_key(i);
    var entry = hash_cell(key) & scan_params.table_mask;
    for (var probe = 0u; probe <= scan_params.table_mask; probe++) {
        let result = atomicCompareExchangeWeak(&table_rep[entry], 0u, i + 1u);
        if (result.exchanged) { return entry; }
        if (result.old_value == 0u) {
            // A spurious failure of the weak exchange. Try the entry again.
            probe--;
            continue;
        }
        if (all(scan_key(result.old_value - 1u) == key)) { return entry; }
        entry = (entry + 1u) & scan_params.table_mask;
    }
    return NONE;
}

// Downsampling as IntensityCandidates::new: the point nearest the centre of
// each voxel in the lidar frame, ties to the lower index. The host computes
// voxels and distances in f64, so the device decides exactly as the CPU. The
// bits of a non-negative f64 order as its value, high word first.
const DOWN: u32 = 5u;
fn down_distance(i: u32) -> vec2<u32> {
    return vec2(down_input[DOWN * i + 3u], down_input[DOWN * i + 4u]);
}
@compute @workgroup_size(64)
fn down_keys(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= scan_params.count) { return; }
    entry_of[i] = NONE;
    if (down_input[DOWN * i + 3u] == NONE) { return; }
    set_scan_key(i, vec3(
        bitcast<i32>(down_input[DOWN * i]),
        bitcast<i32>(down_input[DOWN * i + 1u]),
        bitcast<i32>(down_input[DOWN * i + 2u])));
    entry_of[i] = 0u;
}

@compute @workgroup_size(64)
fn down_insert(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= scan_params.count || entry_of[i] == NONE) { return; }
    let entry = insert(i);
    entry_of[i] = entry;
    if (entry == NONE) { atomicOr(&chosen[0], 1u); }
}

// Three rounds of minima, each among the points that tie in the round before:
// the high word of the distance, its low word and the index. Complements turn
// them into maxima over a zeroed table.
@compute @workgroup_size(64)
fn down_nearest_high(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= scan_params.count || entry_of[i] == NONE) { return; }
    atomicMax(&best[3u * entry_of[i]], ~down_distance(i).x);
}
@compute @workgroup_size(64)
fn down_nearest_low(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= scan_params.count || entry_of[i] == NONE) { return; }
    let e = entry_of[i];
    let d = down_distance(i);
    if (~atomicLoad(&best[3u * e]) != d.x) { return; }
    atomicMax(&best[3u * e + 1u], ~d.y);
}
@compute @workgroup_size(64)
fn down_nearest_index(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= scan_params.count || entry_of[i] == NONE) { return; }
    let e = entry_of[i];
    let d = down_distance(i);
    if (~atomicLoad(&best[3u * e]) != d.x || ~atomicLoad(&best[3u * e + 1u]) != d.y) {
        return;
    }
    atomicMax(&best[3u * e + 2u], ~i);
}
@compute @workgroup_size(64)
fn down_mark(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= scan_params.count || entry_of[i] == NONE) { return; }
    if (~atomicLoad(&best[3u * entry_of[i] + 2u]) == i) {
        atomicOr(&chosen[1u + i / 32u], 1u << (i % 32u));
    }
}

// Grouping as group_scan: the map point of each scan point, its cell from the
// f32 world point and the f32 edge, then a stable sort by cell.
fn world_point(i: u32) -> array<vec2<f32>, 3> {
    let x = scan_point(i);
    return transform(array(df(x.x), df(x.y), df(x.z)));
}
@compute @workgroup_size(64)
fn group_keys(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= scan_params.count) { return; }
    entry_of[i] = NONE;
    if (!(scan[SCAN * i + 3u] > 0.0)) { return; }
    // The leading f32 of a double-float is the f64 value rounded to f32.
    let world = world_point(i);
    var key: vec3<i32>;
    for (var k = 0u; k < 3u; k++) {
        if (!finite(world[k].x)) { return; }
        key[k] = i32(floor(divide(world[k].x, scan_params.resolution)));
    }
    set_scan_key(i, key);
    entry_of[i] = 0u;
}
@compute @workgroup_size(64)
fn group_insert(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= scan_params.count || entry_of[i] == NONE) { return; }
    let entry = insert(i);
    entry_of[i] = entry;
    if (entry != NONE) { atomicAdd(&best[2u * entry], 1u); }
}
@compute @workgroup_size(64)
fn group_ids(@builtin(global_invocation_id) id: vec3<u32>) {
    let entry = id.x;
    if (entry > scan_params.table_mask) { return; }
    let point = atomicLoad(&table_rep[entry]);
    if (point == 0u) { return; }
    let group = atomicAdd(&groups_out[0], 1u);
    atomicStore(&best[2u * entry + 1u], group);
    let key = scan_key(point - 1u);
    atomicStore(&groups_out[1u + 4u * group], bitcast<u32>(key.x));
    atomicStore(&groups_out[2u + 4u * group], bitcast<u32>(key.y));
    atomicStore(&groups_out[3u + 4u * group], bitcast<u32>(key.z));
    atomicStore(&groups_out[4u + 4u * group], atomicLoad(&best[2u * entry]));
}
// Pairs of group and point in scan order. Points without a group sort last.
@compute @workgroup_size(64)
fn group_pairs(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= scan_params.count) { return; }
    let entry = entry_of[i];
    var group = scan_params.count;
    if (entry != NONE) { group = atomicLoad(&best[2u * entry + 1u]); }
    sort_out[i] = vec2(group, i);
}
// The image record of each sorted point: its position from the corner of its
// cell, weight and raw intensity.
@compute @workgroup_size(64)
fn group_records(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.x;
    if (k >= scan_params.count) { return; }
    let pair = sort_in[k];
    if (pair.x >= scan_params.count) { return; }
    let i = pair.y;
    let world = world_point(i);
    let key = scan_key(i);
    let at = k * RECORD;
    for (var c = 0u; c < 3u; c++) {
        let local = df_sub(world[c], df_mul(df(f32(key[c])), params.resolution));
        records_out[at + 2u * c] = local.x;
        records_out[at + 2u * c + 1u] = local.y;
    }
    records_out[at + 6u] = scan[SCAN * i + 3u];
    records_out[at + 7u] = scan[SCAN * i + 4u];
}

// The radix sort of the pairs, see radix.wgsl.
fn radix_count() -> u32 { return scan_params.count; }
fn radix_tiles() -> u32 { return scan_params.tiles; }
fn radix_shift() -> u32 { return scan_params.shift; }
