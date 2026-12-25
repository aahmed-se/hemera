// 16 x 16 output tiles. Inputs are FP32 bit patterns or two packed halves.
// Each additional triple is a broadcast axis (extent, A step, B step).
@group(0) @binding(0) var<storage, read> plan: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<u32>;
@group(0) @binding(2) var<storage, read> b: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_values: array<f32>;

var<workgroup> left: array<array<f32, 16>, 16>;
var<workgroup> right: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>,
        @builtin(local_invocation_id) tid: vec3<u32>) {
    let m = plan[0];
    let n = plan[1];
    let k = plan[2];
    let flags = plan[3];
    let packed = (flags & 4u) != 0u;
    let tile = wg.y * grid.x + wg.x;
    let nx = (n + 15u) / 16u;
    let ny = (m + 15u) / 16u;
    let batch = tile / (nx * ny);
    if (batch >= plan[4]) { return; }
    var rem = batch;
    var ax = 0u;
    var bx = 0u;
    for (var dim = 7u; dim < arrayLength(&plan); dim += 3u) {
        let idx = rem % plan[dim];
        rem /= plan[dim];
        ax += idx * plan[dim+1u];
        bx += idx * plan[dim+2u];
    }
    let i = (tile / nx % ny) * 16u + tid.y;
    let j = (tile % nx) * 16u + tid.x;
    var sum = 0.0;
    for (var start = 0u; start < k; start += 16u) {
        let u = start + tid.x;
        let v = start + tid.y;
        var x = 0.0;
        var y = 0.0;
        if (i < m && u < k) {
            let ai = ax * m * k + select(i*k + u, u*m + i, (flags & 1u) != 0u);
            if (packed) { x = unpack2x16float(a[ai / 2u])[ai % 2u]; }
            else { x = bitcast<f32>(a[ai]); }
        }
        if (j < n && v < k) {
            let bi = bx * k * n + select(v*n + j, j*k + v, (flags & 2u) != 0u);
            if (packed) { y = unpack2x16float(b[bi / 2u])[bi % 2u]; }
            else { y = bitcast<f32>(b[bi]); }
        }
        left[tid.y][tid.x] = x;
        right[tid.y][tid.x] = y;
        workgroupBarrier();
        for (var t = 0u; t < 16u; t++) {
            sum += left[tid.y][t] * right[t][tid.x];
        }
        workgroupBarrier();
    }
    if (i < m && j < n) {
        let pos = batch*m*n + i*n + j;
        let alpha = bitcast<f32>(plan[5]);
        let beta = bitcast<f32>(plan[6]);
        var value = alpha * sum;
        if (beta != 0.0) { value += beta * out_values[pos]; }
        out_values[pos] = value;
    }
}
