#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

constant uint HEIGHT_SIDE = 20;
constant uint HEIGHT_TILE_PIXELS = HEIGHT_SIDE * HEIGHT_SIDE;
constant uint HEIGHT_SUPPORTED = 128;

struct HeightPixel { float height; uint state; uint last_scan; };
struct HeightCachedPixel { float height; uint supported; };
struct HeightTile { uint4 batch; float4 center; float4 axes[3]; };
struct HeightQuery { float x; float y; float z; uint slot; };
struct HeightUpdate { uint scan; uint host_cache; };

// The denominators are positive normal f32 values. Divide the significands
// one byte at a time, retaining a guard bit and remainder for ties-to-even.
inline float height_divide(float value, float divisor) {
    uint bits = as_type<uint>(value);
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude == 0 || magnitude >= 0x7f800000u) return value;
    uint denominator_bits = as_type<uint>(divisor);
    uint denominator = (denominator_bits & 0x7fffffu) | 0x800000u;
    int exponent = int(magnitude >> 23) - int(denominator_bits >> 23) + 127;
    uint numerator = (magnitude & 0x7fffffu) | 0x800000u;
    if (magnitude < 0x800000u) {
        uint shift = clz(magnitude) - 8;
        numerator = magnitude << shift;
        exponent += 1 - int(shift);
    }
    if (numerator < denominator) {
        numerator <<= 1;
        --exponent;
    }
    uint sign = bits & 0x80000000u;
    if (exponent >= 255) return as_type<float>(sign | 0x7f800000u);
    if (exponent < -23) return as_type<float>(sign);

    uint quotient = 1;
    uint remainder = numerator - denominator;
    for (uint byte = 0; byte < 3; ++byte) {
        remainder <<= 8;
        uint digit = remainder / denominator;
        remainder -= digit * denominator;
        quotient = (quotient << 8) | digit;
    }
    uint shift = uint(max(1, 2 - exponent));
    uint half_bit = 1u << (shift - 1);
    uint tail = quotient & ((1u << shift) - 1u);
    uint rounded = quotient >> shift;
    if (tail > half_bit || (tail == half_bit && (remainder != 0 || (rounded & 1u)))) ++rounded;
    uint exponent_bits = uint(max(exponent - 1, 0)) << 23;
    return as_type<float>(sign | (exponent_bits + rounded));
}

inline float height_project(float3 point, float3 axis) {
    return point.x * axis.x + point.y * axis.y + point.z * axis.z;
}

kernel void height_grid_update(device HeightPixel *pixels [[buffer(0)]],
                               const device HeightTile *tiles [[buffer(1)]],
                               const device float4 *observations [[buffer(2)]],
                               device HeightCachedPixel *cache [[buffer(3)]],
                               constant HeightUpdate &params [[buffer(4)]],
                               uint index [[thread_position_in_grid]]) {
    HeightTile tile = tiles[index];
    uint start = tile.batch.x * HEIGHT_TILE_PIXELS;
    if (tile.batch.w != 0) {
        for (uint i = 0; i < HEIGHT_TILE_PIXELS; ++i) {
            pixels[start + i] = {0, 0, 0};
            if (params.host_cache != 0) cache[start + i] = {0, 0};
        }
    }
    // One writer per tile preserves the CPU observation order for each pixel.
    for (uint i = tile.batch.y; i < tile.batch.z; ++i) {
        float3 point = observations[i].xyz - tile.center.xyz;
        float x = height_divide(height_project(point, tile.axes[0].xyz), 0.05f) + 10.0f;
        float y = height_divide(height_project(point, tile.axes[1].xyz), 0.05f) + 10.0f;
        if (!(x >= 0 && y >= 0 && x < HEIGHT_SIDE && y < HEIGHT_SIDE)) continue;
        uint id = start + uint(x) * HEIGHT_SIDE + uint(y);
        HeightPixel pixel = pixels[id];
        uint supported = pixel.state & HEIGHT_SUPPORTED;
        uint weight = pixel.state & 127u;
        if (weight != 0 && pixel.last_scan != params.scan) supported = HEIGHT_SUPPORTED;
        weight = min(weight + 1u, 64u);
        pixel.height += height_divide(height_project(point, tile.axes[2].xyz) - pixel.height,
                                      float(weight));
        pixel.state = weight | supported;
        pixel.last_scan = params.scan;
        pixels[id] = pixel;
        if (params.host_cache != 0) cache[id] = {pixel.height, supported};
    }
}

kernel void height_grid_query(const device HeightPixel *pixels [[buffer(0)]],
                              const device HeightQuery *queries [[buffer(1)]],
                              device float4 *results [[buffer(2)]],
                              constant uint &slots [[buffer(3)]],
                              uint index [[thread_position_in_grid]]) {
    HeightQuery q = queries[index];
    results[index] = float4(0);
    if (q.slot >= slots || !(q.x >= 0 && q.y >= 0 &&
          q.x < HEIGHT_SIDE - 1 && q.y < HEIGHT_SIDE - 1)) return;
    uint i = uint(q.x), j = uint(q.y);
    uint start = q.slot * HEIGHT_TILE_PIXELS + i * HEIGHT_SIDE + j;
    HeightPixel a = pixels[start];
    HeightPixel b = pixels[start + HEIGHT_SIDE];
    HeightPixel c = pixels[start + 1];
    HeightPixel d = pixels[start + HEIGHT_SIDE + 1];
    if ((a.state & b.state & c.state & d.state & HEIGHT_SUPPORTED) == 0) return;

    float u = q.x - float(i), v = q.y - float(j);
    float left = a.height + v * (c.height - a.height);
    float right = b.height + v * (d.height - b.height);
    float height = left + u * (right - left);
    float du = height_divide(right - left, 0.05f);
    float dv = height_divide((1.0f - u) * (c.height - a.height) + u * (d.height - b.height), 0.05f);
    float residual = q.z - height;
    if (abs(residual) > 0.08f || du * du + dv * dv > 1.0f) return;
    results[index] = float4(residual, -du, -dv, 1.0f);
}
