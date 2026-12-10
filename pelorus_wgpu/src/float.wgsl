// Exact f32 arithmetic for kernels that reproduce the CPU bit for bit.
// Kernels that call rounded() set `zero` to a zero word the compiler cannot
// see through.

// Words per point: x, y, z, intensity and time.
const POINT: u32 = 5u;
const NAN_BITS: u32 = 0x7fc00000u;

var<private> zero: u32;

// WGSL lets the compiler fuse a product into a following addition and
// reassociate sums and products, which changes the rounding. Passing an
// intermediate result through an opaque identity pins the order of operations
// and the separate roundings the CPU performs.
fn rounded(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ zero);
}

fn is_nan(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}

fn is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

// Correctly rounded a / b, round to nearest even.
fn exact_div(a: f32, b: f32) -> f32 {
    let ua = bitcast<u32>(a);
    let ub = bitcast<u32>(b);
    let sign = (ua ^ ub) & 0x80000000u;
    let ea = (ua >> 23u) & 0xffu;
    let eb = (ub >> 23u) & 0xffu;
    var ma = ua & 0x7fffffu;
    var mb = ub & 0x7fffffu;
    if (ea == 255u) {
        if (ma != 0u || eb == 255u) { return bitcast<f32>(NAN_BITS); }
        return bitcast<f32>(sign | 0x7f800000u);
    }
    if (eb == 255u) {
        if (mb != 0u) { return bitcast<f32>(NAN_BITS); }
        return bitcast<f32>(sign);
    }
    let a_zero = ea == 0u && ma == 0u;
    let b_zero = eb == 0u && mb == 0u;
    if (a_zero) {
        if (b_zero) { return bitcast<f32>(NAN_BITS); }
        return bitcast<f32>(sign);
    }
    if (b_zero) { return bitcast<f32>(sign | 0x7f800000u); }
    var exp_a = i32(ea);
    var exp_b = i32(eb);
    if (ea == 0u) {
        let shift = 23u - firstLeadingBit(ma);
        ma <<= shift;
        exp_a = 1 - i32(shift);
    } else {
        ma |= 0x800000u;
    }
    if (eb == 0u) {
        let shift = 23u - firstLeadingBit(mb);
        mb <<= shift;
        exp_b = 1 - i32(shift);
    } else {
        mb |= 0x800000u;
    }
    var e = exp_a - exp_b + 127;
    if (ma < mb) {
        ma <<= 1u;
        e -= 1;
    }
    // 26 quotient bits of ma * 2^25 / mb by long division: 24 of the
    // significand, a guard bit and one more. ma < 2 mb, so the remainder
    // stays below 2^25.
    var r = ma;
    var q = 0u;
    for (var k = 0u; k < 26u; k++) {
        q <<= 1u;
        if (r >= mb) {
            r -= mb;
            q |= 1u;
        }
        r <<= 1u;
    }
    var sticky = r != 0u;
    if (e <= 0) {
        let s = u32(1 - e);
        if (s >= 32u) {
            sticky = sticky || q != 0u;
            q = 0u;
        } else {
            sticky = sticky || (q & ((1u << s) - 1u)) != 0u;
            q >>= s;
        }
        e = 0;
    }
    var mant = q >> 2u;
    let guard = ((q >> 1u) & 1u) != 0u;
    let rest = (q & 1u) != 0u || sticky;
    if (guard && (rest || (mant & 1u) != 0u)) {
        mant += 1u;
    }
    var bits: u32;
    if (e == 0) {
        bits = mant;
    } else {
        if (e >= 255) { return bitcast<f32>(sign | 0x7f800000u); }
        bits = (u32(e - 1) << 23u) + mant;
        if (bits >= 0x7f800000u) { bits = 0x7f800000u; }
    }
    return bitcast<f32>(sign | bits);
}

// Correctly rounded square root, bit by bit as FreeBSD's e_sqrtf.c.
fn exact_sqrt(x: f32) -> f32 {
    var ix = bitcast<i32>(x);
    if ((ix & 0x7f800000) == 0x7f800000) {
        if (ix == 0x7f800000) { return x; }
        return bitcast<f32>(NAN_BITS);
    }
    if (ix <= 0) {
        if ((ix & 0x7fffffff) == 0) { return x; }
        return bitcast<f32>(NAN_BITS);
    }
    var m = ix >> 23u;
    if (m == 0) {
        var i = 0;
        while ((ix & 0x00800000) == 0) {
            ix <<= 1u;
            i += 1;
        }
        m -= i - 1;
    }
    m -= 127;
    ix = (ix & 0x007fffff) | 0x00800000;
    if ((m & 1) != 0) { ix += ix; }
    m >>= 1u;
    ix += ix;
    var q = 0;
    var s = 0;
    var r = 0x01000000;
    while (r != 0) {
        let t = s + r;
        if (t <= ix) {
            s = t + r;
            ix -= t;
            q += r;
        }
        ix += ix;
        r >>= 1u;
    }
    if (ix != 0) { q += q & 1; }
    ix = (q >> 1u) + 0x3f000000;
    ix += m << 23u;
    return bitcast<f32>(ix);
}
