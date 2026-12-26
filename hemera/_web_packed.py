"""Blocked WebGPU products for frozen row-quantized projections."""


def projection(adjoint: bool) -> str:
    # The adjoint swaps only the logical weight coordinates. Neither a second
    # packed layout nor an expanded weight allocation is needed.
    return ("const DX = true;\n" if adjoint else "const DX = false;\n") + _SOURCE


_SOURCE = """
const NF4 = array<f32,16>(
    -1., -0.696192801, -0.525073051, -0.394917488,
    -0.284441382, -0.184773430, -0.091050036, 0.,
     0.079580300, 0.160930201, 0.246112302, 0.337915242,
     0.440709829, 0.562617004, 0.722956836, 1.);
var<workgroup> left_tile: array<f32,256>;
var<workgroup> right_tile: array<f32,256>;

fn weight(row: u32, col: u32, cols: u32) -> f32 {
    let block = u32(p.c);
    let index = row * cols + col;
    let gain = z[row * (1u + (cols - 1u) / block) + col / block];
    if (u32(p.b) == 0u) {
        let code = (y[index / 4u] >> ((index % 4u)*8u)) & 255u;
        return ((f32(code) - 127.0) / 127.0) * gain;
    }
    let code = (y[index / 8u] >> ((index % 8u)*4u)) & 15u;
    let level = select((f32(code)-7.0)/7.0, NF4[code], u32(p.b)==2u);
    return level * gain;
}

@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local: vec3<u32>) {
    let tile = group.y * (p.width/64u) + group.x;
    let across = (p.cols+15u)/16u;
    let r = (tile/across)*16u + local.y;
    let c = (tile%across)*16u + local.x;
    let src = u32(p.a);
    let slot = local.y*16u + local.x;
    var sum = 0.0;
    for (var start=0u; start<src; start+=16u) {
        let j = start + local.x;
        let k = start + local.y;
        left_tile[slot] = 0.0;
        right_tile[slot] = 0.0;
        if (r<p.rows && j<src) { left_tile[slot] = x[r*src+j]; }
        if (c<p.cols && k<src) {
            if (DX) { right_tile[slot] = weight(k,c,p.cols); }
            else { right_tile[slot] = weight(c,k,src); }
        }
        workgroupBarrier();
        for (var i=0u; i<16u; i++) {
            sum += left_tile[local.y*16u+i] * right_tile[i*16u+local.x];
        }
        workgroupBarrier();
    }
    if (r<p.rows && c<p.cols) { dst[r*p.cols+c]=sum; }
}
"""
