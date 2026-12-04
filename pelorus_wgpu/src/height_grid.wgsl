// The CPU owns tile frames. One invocation integrates each tile in observation order.
struct Pixel { height: f32, state: u32, last_scan: u32 }
struct Tile { batch: vec4<u32>, center: vec4<f32>, axes: array<vec4<f32>, 3> }
struct Query { x: f32, y: f32, z: f32, slot: u32 }
struct Params { count: u32, scan: u32, slots: u32, zero: u32 }
@group(0) @binding(0) var<storage, read_write> pixels: array<Pixel>;
@group(0) @binding(1) var<storage, read> tiles: array<Tile>;
@group(0) @binding(2) var<storage, read> observations: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<storage, read> queries: array<Query>;
@group(0) @binding(5) var<storage, read_write> results: array<vec4<f32>>;

// Keep CPU rounding boundaries opaque to shader multiply-add contraction.
fn rounded(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ params.zero);
}
fn project(a: vec3<f32>, b: vec3<f32>) -> f32 {
    return rounded(rounded(rounded(a.x*b.x) + rounded(a.y*b.y)) + rounded(a.z*b.z));
}
// All divisors used here are positive normal f32 values. Integer long division
// supplies guard and sticky bits, including exact halfway cases.
fn divide(value: f32, divisor: f32) -> f32 {
    let bits = bitcast<u32>(value);
    let magnitude = bits & 0x7fffffffu;
    if (magnitude == 0u || magnitude >= 0x7f800000u) { return value; }
    let denominator_bits = bitcast<u32>(divisor);
    let denominator = (denominator_bits & 0x7fffffu) | 0x800000u;
    var exponent = i32(magnitude >> 23u) - i32(denominator_bits >> 23u) + 127;
    var numerator = (magnitude & 0x7fffffu) | 0x800000u;
    if (magnitude < 0x800000u) {
        let shift = countLeadingZeros(magnitude) - 8u;
        numerator = magnitude << shift;
        exponent += 1 - i32(shift);
    }
    if (numerator < denominator) { numerator <<= 1u; exponent -= 1; }
    let sign = bits & 0x80000000u;
    if (exponent >= 255) { return bitcast<f32>(sign | 0x7f800000u); }
    if (exponent < -23) { return bitcast<f32>(sign); }
    var quotient = 1u;
    var remainder = numerator - denominator;
    for (var byte = 0u; byte < 3u; byte++) {
        remainder <<= 8u;
        let digit = remainder / denominator;
        remainder -= digit * denominator;
        quotient = (quotient << 8u) | digit;
    }
    let shift = u32(max(1, 2 - exponent));
    let half_bit = 1u << (shift - 1u);
    let tail = quotient & ((1u << shift) - 1u);
    var result = quotient >> shift;
    if (tail > half_bit || (tail == half_bit && (remainder != 0u || (result & 1u) != 0u))) { result++; }
    return bitcast<f32>(sign | ((u32(max(exponent - 1, 0)) << 23u) + result));
}

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.count) { return; }
    let tile = tiles[id.x];
    let start = tile.batch.x * 400u;
    if (tile.batch.w != 0u) {
        for (var i = 0u; i < 400u; i++) { pixels[start + i] = Pixel(0.0, 0u, 0u); }
    }
    for (var i = tile.batch.y; i < tile.batch.z; i++) {
        let point = observations[i].xyz - tile.center.xyz;
        let x = rounded(divide(project(point, tile.axes[0].xyz), 0.05) + 10.0);
        let y = rounded(divide(project(point, tile.axes[1].xyz), 0.05) + 10.0);
        if (!(x >= 0.0 && y >= 0.0 && x < 20.0 && y < 20.0)) { continue; }
        let index = start + u32(x) * 20u + u32(y);
        var pixel = pixels[index];
        var supported = pixel.state & 128u;
        var weight = pixel.state & 127u;
        if (weight != 0u && pixel.last_scan != params.scan) { supported = 128u; }
        weight = min(weight + 1u, 64u);
        pixel.height = rounded(pixel.height + divide(rounded(project(point, tile.axes[2].xyz) - pixel.height), f32(weight)));
        pixel.state = weight | supported;
        pixel.last_scan = params.scan;
        pixels[index] = pixel;
    }
}

@compute @workgroup_size(64)
fn query(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.count) { return; }
    let q = queries[id.x];
    results[id.x] = vec4(0.0);
    if (q.slot >= params.slots || !(q.x >= 0.0 && q.y >= 0.0 && q.x < 19.0 && q.y < 19.0)) { return; }
    let i = u32(q.x);
    let j = u32(q.y);
    let start = q.slot * 400u + i * 20u + j;
    let a = pixels[start];
    let b = pixels[start + 20u];
    let c = pixels[start + 1u];
    let d = pixels[start + 21u];
    if ((a.state & b.state & c.state & d.state & 128u) == 0u) { return; }
    let u = rounded(q.x - f32(i));
    let v = rounded(q.y - f32(j));
    let left = rounded(a.height + rounded(v * rounded(c.height - a.height)));
    let right = rounded(b.height + rounded(v * rounded(d.height - b.height)));
    let height = rounded(left + rounded(u * rounded(right - left)));
    let du = divide(rounded(right - left), 0.05);
    let dv = divide(rounded(rounded(rounded(1.0 - u) * rounded(c.height - a.height)) + rounded(u * rounded(d.height - b.height))), 0.05);
    let residual = rounded(q.z - height);
    if (abs(residual) > 0.08 || rounded(rounded(du * du) + rounded(dv * dv)) > 1.0) { return; }
    results[id.x] = vec4(residual, -du, -dv, 1.0);
}
