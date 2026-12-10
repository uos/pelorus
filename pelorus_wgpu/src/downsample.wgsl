// Voxel downsampling of the preprocessing, the device version of
// cpu_downsample in pelorus_sync: the medoid of the points of each voxel, the
// point nearest their centroid, as the Metal backend computes it.
//
// A radix sort orders the points by voxel hash, each voxel sums its points in
// scan order. The CPU sums them in the order of their time and coordinates,
// so a voxel whose sum rounds differently can choose another medoid. Ties in
// distance break as on the CPU, by time, x, y, z and intensity. The voxels
// come out in the order of their signed hash.

const WORKGROUP: u32 = 64u;
// Pairs per workgroup of the radix sort and of the run search.
const TILE: u32 = 1024u;

struct Params {
    // Points the downsampling takes, every `point_skip`-th of the input.
    count: u32,
    tiles: u32,
    // Bit offset of the digit of this radix pass.
    shift: u32,
    point_skip: u32,
    // 1 / voxel edge, rounded to f32 as the CPU computes it.
    inverse_voxel: f32,
    // Always zero. See rounded().
    zero: u32,
    padding0: u32,
    padding1: u32,
}

@group(0) @binding(0) var<storage, read_write> input: array<f32>;
// (sort key, point) pairs in and out of a radix pass. The key is the voxel
// hash with the sign bit flipped, which orders the unsigned keys as the
// signed hashes.
@group(0) @binding(1) var<storage, read_write> sort_in: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> sort_out: array<vec2<u32>>;
// Digit counts of each tile, digit-major, then their exclusive prefix sums.
// The run search keeps the runs that start in each tile and their offsets.
@group(0) @binding(3) var<storage, read_write> histogram: array<u32>;
// Word 0 counts the voxels, then the sorted position of the first point of
// each voxel and one past the last point.
@group(0) @binding(4) var<storage, read_write> runs: array<u32>;
// The medoid of each voxel.
@group(0) @binding(5) var<storage, read_write> medoids: array<f32>;
@group(0) @binding(6) var<uniform> params: Params;

fn radix_count() -> u32 { return params.count; }
fn radix_tiles() -> u32 { return params.tiles; }
fn radix_shift() -> u32 { return params.shift; }

struct Point {
    x: f32,
    y: f32,
    z: f32,
    i: f32,
    t: f32,
}

fn load(selected: u32) -> Point {
    let at = POINT * selected * params.point_skip;
    return Point(input[at], input[at + 1u], input[at + 2u], input[at + 3u], input[at + 4u]);
}

// Rust's saturating float to i32 conversion.
fn to_i32(v: f32) -> i32 {
    if (is_nan(v)) { return 0; }
    if (v >= 2147483648.0) { return 2147483647; }
    if (v < -2147483648.0) { return -2147483647 - 1; }
    return i32(v);
}

fn voxel_hash(p: Point) -> u32 {
    let x = bitcast<u32>(to_i32(floor(rounded(p.x * params.inverse_voxel))));
    let y = bitcast<u32>(to_i32(floor(rounded(p.y * params.inverse_voxel))));
    let z = bitcast<u32>(to_i32(floor(rounded(p.z * params.inverse_voxel))));
    return x * 73856093u + y * 471943u + z * 83492791u;
}

// The pairs of the sort by voxel.
@compute @workgroup_size(64)
fn keys(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= params.count) { return; }
    zero = params.zero;
    sort_out[i] = vec2(voxel_hash(load(i)) ^ 0x80000000u, i);
}

fn starts_run(k: u32) -> bool {
    return k < params.count && (k == 0u || sort_in[k].x != sort_in[k - 1u].x);
}

var<workgroup> flags: array<u32, 64>;
var<workgroup> tile_runs: atomic<u32>;

// The runs that start in each tile.
@compute @workgroup_size(64)
fn run_counts(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    if (t == 0u) { atomicStore(&tile_runs, 0u); }
    workgroupBarrier();
    let begin = group.x * TILE;
    for (var k = begin + t; k < begin + TILE; k += WORKGROUP) {
        if (starts_run(k)) { atomicAdd(&tile_runs, 1u); }
    }
    workgroupBarrier();
    if (t == 0u) { histogram[group.x] = atomicLoad(&tile_runs); }
}

var<workgroup> tile_partial: array<u32, 64>;

// The exclusive prefix sums of the runs of the tiles, the voxel count and the
// end of the last run. One workgroup.
@compute @workgroup_size(64)
fn run_offsets(@builtin(local_invocation_index) t: u32) {
    let tiles = params.tiles;
    let per = (tiles + WORKGROUP - 1u) / WORKGROUP;
    let begin = min(t * per, tiles);
    let end = min(begin + per, tiles);
    var sum = 0u;
    for (var k = begin; k < end; k++) { sum += histogram[k]; }
    tile_partial[t] = sum;
    workgroupBarrier();
    if (t == 0u) {
        var run = 0u;
        for (var k = 0u; k < WORKGROUP; k++) {
            let value = tile_partial[k];
            tile_partial[k] = run;
            run += value;
        }
        runs[0] = run;
        runs[1u + run] = params.count;
    }
    workgroupBarrier();
    var run = tile_partial[t];
    for (var k = begin; k < end; k++) {
        let value = histogram[k];
        histogram[k] = run;
        run += value;
    }
}

// The sorted position of the first point of each run, runs in sorted order.
@compute @workgroup_size(64)
fn run_starts(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    var next = histogram[group.x];
    let begin = group.x * TILE;
    for (var chunk = 0u; chunk < TILE; chunk += WORKGROUP) {
        let k = begin + chunk + t;
        let start = starts_run(k);
        flags[t] = select(0u, 1u, start);
        workgroupBarrier();
        var rank = 0u;
        var total = 0u;
        for (var j = 0u; j < WORKGROUP; j++) {
            if (j < t) { rank += flags[j]; }
            total += flags[j];
        }
        if (start) { runs[1u + next + rank] = k; }
        next += total;
        workgroupBarrier();
    }
}

// Rust's medoid distance: separate f32 subtractions, squares and sums, left
// to right.
fn squared_distance(p: Point, c: vec3<f32>) -> f32 {
    let dx = p.x - c.x;
    let dy = p.y - c.y;
    let dz = p.z - c.z;
    return rounded(rounded(dx * dx) + rounded(dy * dy)) + rounded(dz * dz);
}

// find_medoid_in_slice orders by distance, then time, x, y, z and intensity.
fn less(dist: f32, p: Point, best_dist: f32, best: Point) -> bool {
    if (dist != best_dist) { return dist < best_dist; }
    if (p.t != best.t) { return p.t < best.t; }
    if (p.x != best.x) { return p.x < best.x; }
    if (p.y != best.y) { return p.y < best.y; }
    if (p.z != best.z) { return p.z < best.z; }
    return p.i < best.i;
}

// The sum of the sorted points start..end of a voxel, in scan order.
fn voxel_sum(start: u32, end: u32) -> vec3<f32> {
    var sum = vec3(0.0);
    for (var k = start; k < end; k++) {
        let p = load(sort_in[k].y);
        sum = vec3(rounded(sum.x + p.x), rounded(sum.y + p.y), rounded(sum.z + p.z));
    }
    return sum;
}

@compute @workgroup_size(64)
fn medoids_of_runs(@builtin(global_invocation_id) id: vec3<u32>) {
    let r = id.x;
    if (r >= runs[0]) { return; }
    zero = params.zero;
    let start = runs[1u + r];
    let end = runs[2u + r];
    var best = load(sort_in[start].y);
    if (end - start > 1u) {
        let sum = voxel_sum(start, end);
        let n = f32(end - start);
        let c = vec3(exact_div(sum.x, n), exact_div(sum.y, n), exact_div(sum.z, n));
        var best_dist = squared_distance(best, c);
        for (var k = start + 1u; k < end; k++) {
            let p = load(sort_in[k].y);
            let dist = squared_distance(p, c);
            if (less(dist, p, best_dist, best)) {
                best = p;
                best_dist = dist;
            }
        }
    }
    let at = POINT * r;
    medoids[at] = best.x;
    medoids[at + 1u] = best.y;
    medoids[at + 2u] = best.z;
    medoids[at + 3u] = best.i;
    medoids[at + 4u] = best.t;
}
