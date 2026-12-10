// Brightness normalization of the raw scan intensity image, the device
// version of pelorus_sync/src/photometric.rs.
//
// The normalized intensities match the CPU bit for bit, apart from
// subnormal intermediate results a GPU may flush to zero. The float operations follow the CPU reference
// in order. Every product passes through rounded(), so the compiler neither
// fuses it into an addition nor reassociates the sums. Division and square
// root use integer arithmetic for correct rounding, and the arc tangent is the
// libm (musl) algorithm.

// Word indices of the parameter block header, see
// pelorus_sync::photometric::device_params.
const P_ORGANIZED: u32 = 0u;
const P_WIDTH: u32 = 1u;
const P_HEIGHT: u32 = 2u;
const P_FOV_UP: u32 = 3u;
const P_FOV_DOWN: u32 = 4u;
const P_FOV_RANGE: u32 = 5u;
const P_WIDTH_F: u32 = 6u;
const P_HEIGHT_F: u32 = 7u;
const P_SCALE: u32 = 8u;
const P_RX: u32 = 9u;
const P_RY: u32 = 10u;
const P_HP_LEN: u32 = 11u;
const P_LP_LEN: u32 = 12u;
const P_MASK_COUNT: u32 = 13u;
const P_COUNT: u32 = 14u;
const P_OFF_START: u32 = 15u;
const P_HP_START: u32 = 16u;
const P_LP_START: u32 = 17u;
const P_MASK_START: u32 = 18u;
// The last header word is always zero. See rounded().
const P_ZERO: u32 = 19u;

@group(0) @binding(0) var<storage, read_write> points: array<f32>;
// The pixel of each point, -1 for a point without one.
@group(0) @binding(1) var<storage, read_write> pixel_of: array<i32>;
// The last point in scan order of each pixel.
@group(0) @binding(2) var<storage, read_write> winner: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> image: array<f32>;
// The vertical high-pass of the image.
@group(0) @binding(4) var<storage, read_write> high: array<f32>;
// The box sum and the box count of valid pixels along each row.
@group(0) @binding(5) var<storage, read_write> row_box: array<vec2<f32>>;
// The normalized intensity of each point.
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<storage, read_write> p: array<u32>;

fn pf(i: u32) -> f32 {
    return bitcast<f32>(p[i]);
}

fn reflect(index: i32, size: u32, repeat_edge: bool) -> u32 {
    if (size == 1u) { return 0u; }
    let period = select(i32(2u * size - 2u), i32(2u * size), repeat_edge);
    var i: i32;
    if (index >= 0) {
        i = index % period;
    } else {
        i = period - 1 - (-index - 1) % period;
    }
    if (i < i32(size)) { return u32(i); }
    if (repeat_edge) { return u32(i32(2u * size) - i - 1); }
    return u32(i32(2u * size) - i - 2);
}

fn masked(col: u32, row: u32) -> bool {
    let count = p[P_MASK_COUNT];
    let start = p[P_MASK_START];
    for (var i = 0u; i < count; i++) {
        let m = start + 4u * i;
        if (col >= p[m] && col < p[m + 1u] && row >= p[m + 2u] && row < p[m + 3u]) {
            return true;
        }
    }
    return false;
}

fn pixels() -> u32 {
    return p[P_WIDTH] * p[P_HEIGHT];
}

@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= pixels()) { return; }
    atomicStore(&winner[i], -1);
    image[i] = 0.0;
}

@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= p[P_COUNT]) { return; }
    zero = p[P_ZERO];
    let width = p[P_WIDTH];
    let height = p[P_HEIGHT];
    var pixel = -1;
    if (p[P_ORGANIZED] != 0u) {
        let row = i / width;
        let col = (i % width + p[p[P_OFF_START] + row]) % width;
        pixel = i32(row * width + col);
    } else {
        let x = points[POINT * i];
        let y = points[POINT * i + 1u];
        let z = points[POINT * i + 2u];
        let horizontal = exact_sqrt(rounded(x * x) + rounded(y * y));
        // f32::to_degrees multiplies by 180 / pi rounded to f32.
        let elevation = rounded(atan2_libm(z, horizontal) * bitcast<f32>(0x42652ee1u));
        let azimuth = atan2_libm(y, x);
        let fov_up = pf(P_FOV_UP);
        let row_f = rounded(exact_div(fov_up - elevation, pf(P_FOV_RANGE)) * pf(P_HEIGHT_F));
        let col_f = rounded(
            exact_div(azimuth + bitcast<f32>(0x40490fdbu), bitcast<f32>(0x40c90fdbu))
                * pf(P_WIDTH_F));
        let row = to_index(row_f);
        let col = to_index(col_f) % width;
        if (is_finite(elevation) && is_finite(azimuth) && elevation <= fov_up
            && elevation >= pf(P_FOV_DOWN) && row < height) {
            pixel = i32(row * width + col);
        }
    }
    pixel_of[i] = pixel;
    if (pixel >= 0) {
        atomicMax(&winner[pixel], i32(i));
    }
}

// The last point of a pixel in scan order writes it, as on the CPU.
@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= p[P_COUNT]) { return; }
    zero = p[P_ZERO];
    let pixel = pixel_of[i];
    if (pixel < 0 || atomicLoad(&winner[pixel]) != i32(i)) { return; }
    let width = p[P_WIDTH];
    if (p[P_ORGANIZED] == 0u && masked(u32(pixel) % width, u32(pixel) / width)) { return; }
    let value = rounded(rounded(points[POINT * i + 3u] * 255.0) * pf(P_SCALE));
    var stored = 0.0;
    if (is_finite(value) && value > 0.0) { stored = value; }
    image[pixel] = stored;
}

@compute @workgroup_size(64)
fn fir_vertical(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= pixels()) { return; }
    zero = p[P_ZERO];
    let width = p[P_WIDTH];
    let height = p[P_HEIGHT];
    let x = i % width;
    let y = i32(i / width);
    let len = p[P_HP_LEN];
    let start = p[P_HP_START];
    let radius = i32(len / 2u);
    var value = 0.0;
    for (var k = 0u; k < len; k++) {
        let v = reflect(y + i32(k) - radius, height, false);
        value = rounded(value + rounded(pf(start + k) * image[v * width + x]));
    }
    high[i] = value;
}

@compute @workgroup_size(64)
fn fir_horizontal(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= pixels()) { return; }
    zero = p[P_ZERO];
    let width = p[P_WIDTH];
    let x = i32(i % width);
    let row = i - u32(x);
    let len = p[P_LP_LEN];
    let start = p[P_LP_START];
    let radius = i32(len / 2u);
    var line = 0.0;
    for (var k = 0u; k < len; k++) {
        let u = reflect(x + i32(k) - radius, width, false);
        line = rounded(line + rounded(pf(start + k) * high[row + u]));
    }
    let value = image[i] - line;
    image[i] = select(0.0, value, value > 0.0);
}

fn valid(v: f32) -> f32 {
    return select(0.0, 1.0, v > 0.0);
}

// Box sums as the CPU computes them: a sliding sum along each row, one
// invocation per row, then along each column, one invocation per column. The
// counts of valid pixels slide alongside.
@compute @workgroup_size(64)
fn box_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let y = id.x;
    if (y >= p[P_HEIGHT]) { return; }
    zero = p[P_ZERO];
    let width = p[P_WIDTH];
    let row = y * width;
    let rx = i32(p[P_RX]);
    var sum = 0.0;
    var count = 0.0;
    for (var x = -rx; x <= rx; x++) {
        let v = image[row + reflect(x, width, true)];
        sum = rounded(sum + v);
        count += valid(v);
    }
    for (var x = 0; x < i32(width); x++) {
        row_box[row + u32(x)] = vec2(sum, count);
        let entering = image[row + reflect(x + rx + 1, width, true)];
        let leaving = image[row + reflect(x - rx, width, true)];
        sum = rounded(sum + rounded(entering - leaving));
        count += valid(entering) - valid(leaving);
    }
}

// The sliding sums along each column and the normalization of its pixels.
@compute @workgroup_size(64)
fn box_columns(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let width = p[P_WIDTH];
    if (x >= width) { return; }
    zero = p[P_ZERO];
    let height = p[P_HEIGHT];
    let ry = i32(p[P_RY]);
    var sum = 0.0;
    var count = 0.0;
    for (var y = -ry; y <= ry; y++) {
        let b = row_box[reflect(y, height, true) * width + x];
        sum = rounded(sum + b.x);
        count += b.y;
    }
    for (var y = 0; y < i32(height); y++) {
        let i = u32(y) * width + x;
        var value = exact_div(rounded(140.0 * image[i]), exact_div(sum, count + 1.0) + 1.0);
        if (value < 0.0) { value = 0.0; }
        if (value > 255.0) { value = 255.0; }
        value = exact_div(value, 255.0);
        if (p[P_ORGANIZED] != 0u && masked(x, u32(y))) {
            value = -1.0;
        }
        let entering = row_box[reflect(y + ry + 1, height, true) * width + x];
        let leaving = row_box[reflect(y - ry, height, true) * width + x];
        sum = rounded(sum + rounded(entering.x - leaving.x));
        count += entering.y - leaving.y;
        image[i] = value;
    }
}

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= p[P_COUNT]) { return; }
    let pixel = pixel_of[i];
    var value = -1.0;
    if (pixel >= 0) { value = image[pixel]; }
    out[i] = value;
}
