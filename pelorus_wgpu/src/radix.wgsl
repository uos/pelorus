// A stable LSD radix sort of (key, value) pairs by key, eight bits a pass.
// The including module declares the pairs `sort_in` and `sort_out`, the digit
// counts `histogram` of 256 words a tile, the functions radix_count(),
// radix_tiles() and radix_shift(), the bit offset of the digit of a pass, and
// the constants WORKGROUP and TILE.
//
// radix_histogram and radix_scatter run a workgroup per tile of TILE pairs,
// radix_prefix one workgroup.
var<workgroup> digit_count: array<atomic<u32>, 256>;
var<workgroup> running: array<u32, 256>;
// The invocations of a chunk that hold each digit, two words a digit.
var<workgroup> digit_lanes: array<atomic<u32>, 512>;
var<workgroup> partial: array<u32, 64>;

@compute @workgroup_size(64)
fn radix_histogram(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    let tile = group.x;
    for (var d = t; d < 256u; d += WORKGROUP) { atomicStore(&digit_count[d], 0u); }
    workgroupBarrier();
    let begin = tile * TILE;
    let end = min(begin + TILE, radix_count());
    for (var k = begin + t; k < end; k += WORKGROUP) {
        atomicAdd(&digit_count[(sort_in[k].x >> radix_shift()) & 255u], 1u);
    }
    workgroupBarrier();
    for (var d = t; d < 256u; d += WORKGROUP) {
        histogram[d * radix_tiles() + tile] = atomicLoad(&digit_count[d]);
    }
}

@compute @workgroup_size(64)
fn radix_prefix(@builtin(local_invocation_index) t: u32) {
    let total = 256u * radix_tiles();
    let per = (total + WORKGROUP - 1u) / WORKGROUP;
    let begin = min(t * per, total);
    let end = min(begin + per, total);
    var sum = 0u;
    for (var k = begin; k < end; k++) { sum += histogram[k]; }
    partial[t] = sum;
    workgroupBarrier();
    if (t == 0u) {
        var run = 0u;
        for (var k = 0u; k < WORKGROUP; k++) {
            let value = partial[k];
            partial[k] = run;
            run += value;
        }
    }
    workgroupBarrier();
    var run = partial[t];
    for (var k = begin; k < end; k++) {
        let value = histogram[k];
        histogram[k] = run;
        run += value;
    }
}

@compute @workgroup_size(64)
fn radix_scatter(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    let tile = group.x;
    for (var d = t; d < 256u; d += WORKGROUP) {
        running[d] = histogram[d * radix_tiles() + tile];
        atomicStore(&digit_lanes[2u * d], 0u);
        atomicStore(&digit_lanes[2u * d + 1u], 0u);
    }
    workgroupBarrier();
    let begin = tile * TILE;
    let word = t / 32u;
    let bit = 1u << (t % 32u);
    // Chunks of the tile in order, and within a chunk the rank among the
    // earlier pairs of the same digit, keep the sort stable. The rank counts
    // the invocations of lower index in the lane mask of the digit.
    for (var chunk = 0u; chunk < TILE; chunk += WORKGROUP) {
        let k = begin + chunk + t;
        let valid = k < radix_count();
        var pair = vec2(0u);
        var digit = 0u;
        if (valid) {
            pair = sort_in[k];
            digit = (pair.x >> radix_shift()) & 255u;
            atomicOr(&digit_lanes[2u * digit + word], bit);
        }
        workgroupBarrier();
        var last = false;
        var total = 0u;
        if (valid) {
            let lanes = vec2(
                atomicLoad(&digit_lanes[2u * digit]),
                atomicLoad(&digit_lanes[2u * digit + 1u]));
            let below = select(vec2(bit - 1u, 0u), vec2(0xffffffffu, bit - 1u), word == 1u);
            let above = ~below & ~select(vec2(bit, 0u), vec2(0u, bit), word == 1u);
            let rank = countOneBits(lanes.x & below.x) + countOneBits(lanes.y & below.y);
            total = countOneBits(lanes.x) + countOneBits(lanes.y);
            last = ((lanes.x & above.x) | (lanes.y & above.y)) == 0u;
            sort_out[running[digit] + rank] = pair;
        }
        workgroupBarrier();
        if (last) {
            running[digit] += total;
            atomicStore(&digit_lanes[2u * digit], 0u);
            atomicStore(&digit_lanes[2u * digit + 1u], 0u);
        }
        workgroupBarrier();
    }
}
