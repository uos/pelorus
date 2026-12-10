// The arc tangent of libm (musl) and Rust's float to index conversion, bit
// for bit, for kernels that include float.wgsl.

const ATAN_HI = array<u32, 4>(0x3eed6338u, 0x3f490fdau, 0x3f7b985eu, 0x3fc90fdau);
const ATAN_LO = array<u32, 4>(0x31ac3769u, 0x33222168u, 0x33140fb4u, 0x33a22168u);

// musl atanf.
fn atan_libm(x_in: f32) -> f32 {
    let at0 = bitcast<f32>(0x3eaaaaa9u);
    let at1 = bitcast<f32>(0xbe4cca98u);
    let at2 = bitcast<f32>(0x3e11f50du);
    let at3 = bitcast<f32>(0xbdda1247u);
    let at4 = bitcast<f32>(0x3d7cac25u);

    var x = x_in;
    var ix = bitcast<u32>(x);
    let negative = (ix >> 31u) != 0u;
    ix &= 0x7fffffffu;
    if (ix >= 0x4c800000u) {
        if (ix > 0x7f800000u) { return x; }
        let hi = bitcast<f32>(ATAN_HI[3]);
        return select(hi, -hi, negative);
    }
    var id: i32;
    if (ix < 0x3ee00000u) {
        if (ix < 0x39800000u) { return x; }
        id = -1;
    } else {
        x = abs(x);
        if (ix < 0x3f980000u) {
            if (ix < 0x3f300000u) {
                x = exact_div(rounded(2.0 * x) - 1.0, 2.0 + x);
                id = 0;
            } else {
                x = exact_div(x - 1.0, x + 1.0);
                id = 1;
            }
        } else if (ix < 0x401c0000u) {
            x = exact_div(x - 1.5, 1.0 + rounded(1.5 * x));
            id = 2;
        } else {
            x = exact_div(-1.0, x);
            id = 3;
        }
    }
    let z = rounded(x * x);
    let w = rounded(z * z);
    let s1 = rounded(z * (at0 + rounded(w * (at2 + rounded(w * at4)))));
    let s2 = rounded(w * (at1 + rounded(w * at3)));
    let s = rounded(s1 + s2);
    if (id < 0) {
        return rounded(x - rounded(x * s));
    }
    let r = rounded(bitcast<f32>(ATAN_HI[id])
        - rounded(rounded(rounded(x * s) - bitcast<f32>(ATAN_LO[id])) - x));
    return select(r, -r, negative);
}

// musl atan2f.
fn atan2_libm(y: f32, x: f32) -> f32 {
    let pi = bitcast<f32>(0x40490fdbu);
    let pi_lo = bitcast<f32>(0xb3bbbd2eu);
    let pi_2 = bitcast<f32>(0x3fc90fdbu);
    let pi_4 = bitcast<f32>(0x3f490fdbu);
    let pi3_4 = bitcast<f32>(0x4016cbe4u);

    if (is_nan(x) || is_nan(y)) { return bitcast<f32>(NAN_BITS); }
    var ix = bitcast<u32>(x);
    var iy = bitcast<u32>(y);
    if (ix == 0x3f800000u) { return atan_libm(y); }
    let m = ((iy >> 31u) & 1u) | ((ix >> 30u) & 2u);
    ix &= 0x7fffffffu;
    iy &= 0x7fffffffu;
    if (iy == 0u) {
        if (m < 2u) { return y; }
        return select(-pi, pi, m == 2u);
    }
    if (ix == 0u) { return select(pi_2, -pi_2, (m & 1u) != 0u); }
    if (ix == 0x7f800000u) {
        if (iy == 0x7f800000u) {
            switch m {
                case 0u: { return pi_4; }
                case 1u: { return -pi_4; }
                case 2u: { return pi3_4; }
                default: { return -pi3_4; }
            }
        }
        switch m {
            case 0u: { return 0.0; }
            case 1u: { return -0.0; }
            case 2u: { return pi; }
            default: { return -pi; }
        }
    }
    if (ix + (26u << 23u) < iy || iy == 0x7f800000u) {
        return select(pi_2, -pi_2, (m & 1u) != 0u);
    }
    var z: f32;
    if ((m & 2u) != 0u && iy + (26u << 23u) < ix) {
        z = 0.0;
    } else {
        z = atan_libm(abs(exact_div(y, x)));
    }
    switch m {
        case 0u: { return z; }
        case 1u: { return -z; }
        case 2u: { return pi - rounded(z - pi_lo); }
        default: { return rounded(z - pi_lo) - pi; }
    }
}

// Rust's saturating float to unsigned conversion, capped at u32.
fn to_index(v: f32) -> u32 {
    if (!(v > 0.0)) { return 0u; }
    if (v >= 4294967296.0) { return 0xffffffffu; }
    return u32(v);
}
