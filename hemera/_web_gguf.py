"""WGSL for packed GGML blocks. One workgroup reduces a full row dot product."""

from functools import lru_cache

from .gguf import _TYPES


def _level(kind, size):
    """Specialize the inner loop to a single GGML type at pipeline creation."""
    if kind == 8:
        return "return fp16(b)*signedByte(octet(b+2u+i));"
    if kind in (2, 3, 6, 7):
        code = f"var q=(octet(b+{size - 16}u+i%16u)>>((i/16u)*4u))&15u;"
        if kind in (6, 7):
            code += f"q+=16u*((octet(b+{size - 20}u+i/8u)>>(i%8u))&1u);"
        if kind in (3, 7):
            return code + "return fp16(b)*f32(q)+fp16(b+2u);"
        return code + f"return fp16(b)*(f32(q)-{16 if kind == 6 else 8}.0);"
    if kind in (12, 13):
        high = "q+=16u*((octet(b+16u+i%32u)>>g)&1u);" if kind == 13 else ""
        return f"""
        let g=i/32u;
        let s=octet(b+4u+g%4u);
        let m=octet(b+8u+g%4u);
        let extra=octet(b+8u+g);
        let scale=select(s&63u,(extra&15u)+16u*(s>>6u),g>=4u);
        let bias=select(m&63u,(extra>>4u)+16u*(m>>6u),g>=4u);
        let lo=octet(b+{size - 128}u+(g/2u)*32u+i%32u);
        var q=(lo>>((g%2u)*4u))&15u;
        {high}
        return fp16(b)*f32(scale)*f32(q)-fp16(b+2u)*f32(bias);
        """
    address = """
        let g=i/16u;
        let pos=b+(i/128u)*32u+i%32u;
        let shift=((i/32u)%4u)*2u;
    """
    if kind == 10:
        return (
            address
            + """
        let s=octet(b+g);
        let q=(octet(pos+16u)>>shift)&3u;
        return fp16(b+80u)*f32(s&15u)*f32(q)-fp16(b+82u)*f32(s>>4u);
        """
        )
    if kind == 11:
        return (
            address
            + """
        let ls=(octet(b+96u+g%8u)>>((g/8u)*4u))&15u;
        let hs=(octet(b+104u+g%4u)>>((g/4u)*2u))&3u;
        let lo=(octet(pos+32u)>>shift)&3u;
        let hi=(octet(b+i%32u)>>(i/32u))&1u;
        return fp16(b+108u)*(f32(ls+16u*hs)-32.0)*(f32(lo+4u*hi)-4.0);
        """
        )
    if kind == 14:
        return (
            address
            + """
        let lo=(octet(b+(i/128u)*64u+i%64u)>>(((i/64u)%2u)*4u))&15u;
        let hi=(octet(pos+128u)>>shift)&3u;
        return fp16(b+208u)*signedByte(octet(b+192u+g))*(f32(lo+16u*hi)-32.0);
        """
        )
    raise ValueError(f"Unsupported GGML projection type {kind}")


@lru_cache(maxsize=128)
def shader(kind, skip, rows, cols, gather, start_row=0, vocab=0, batch_tile=1):
    """With a vocabulary slice, use global token IDs and strided logit rows."""
    if vocab and not 0 <= start_row < start_row + rows <= vocab:
        raise ValueError("Invalid GGUF vocabulary slice")
    _, tile, size = _TYPES[kind]
    stride = ((skip + cols + tile - 1) // tile) * size
    # Block starts can fall in either half of a 32-bit word. Reading one
    # word at a time also works on devices without storage-buffer FP16.
    source = f"""
    @group(0) @binding(0) var<storage,read> x: array<{"u32" if gather else "f32"}>;
    @group(0) @binding(1) var<storage,read> codes: array<u32>;
    @group(0) @binding(2) var<storage,read_write> y: array<f32>;

    fn octet(p:u32)->u32 {{return (codes[p/4u]>>((p%4u)*8u))&255u;}}
    fn signedByte(v:u32)->f32 {{return f32(v)-select(0.0,256.0,v>=128u);}}
    fn fp16(p:u32)->f32 {{return unpack2x16float(codes[p/4u])[(p/2u)%2u];}}
    fn unpack(row:u32, col:u32)->f32 {{
        let index=col+{skip}u;
        let b=row*{stride}u+(index/{tile}u)*{size}u;
        let i=index%{tile}u;
        {_level(kind, size)}
    }}
    """
    if gather:
        # Resident plans bind their request header directly. Standalone
        # projections receive an unprefixed vector of local token IDs.
        lookup = f"y[j]=unpack(x[j/{cols}u],j%{cols}u);"
        if vocab:
            lookup = f"""
            let id=x[4u+j/{cols}u];
            if (id>={start_row}u && id<{start_row + rows}u) {{
                y[j]=unpack(id-{start_row}u,j%{cols}u);
            }}"""
        return (
            source
            + f"""
        @compute @workgroup_size(64)
        fn main(@builtin(workgroup_id) wg:vec3u,@builtin(num_workgroups) grid:vec3u,
                @builtin(local_invocation_index) lane:u32) {{
            let j=(wg.y*grid.x+wg.x)*64u+lane;
            if (j<arrayLength(&y)) {{{lookup}}}
        }}
        """
        )
    if batch_tile > 1:
        return source + _prefill(rows, cols, start_row, vocab or rows, batch_tile)
    return (
        source
        + f"""
    var<workgroup> partial:array<f32,32>;
    @compute @workgroup_size(32)
    fn main(@builtin(workgroup_id) wg:vec3u,@builtin(num_workgroups) grid:vec3u,
            @builtin(local_invocation_index) lane:u32) {{
        let idx=wg.y*grid.x+wg.x;
        let row=idx%{rows}u;
        let batch=idx/{rows}u;
        let start=batch*{cols}u;
        let outputIndex=batch*{vocab or rows}u+{start_row}u+row;
        var acc=0.0f;
        if (outputIndex<arrayLength(&y)) {{
            for (var j=lane;j<{cols}u;j+=32u) {{
                acc+=x[start+j]*unpack(row,j);
            }}
        }}
        partial[lane]=acc;
        for (var step=16u;step>0u;step=step/2u) {{
            workgroupBarrier();
            if (lane<step) {{partial[lane]+=partial[lane+step];}}
        }}
        if (lane==0u && outputIndex<arrayLength(&y)) {{ y[outputIndex]=partial[0]; }}
    }}
    """
    )


def _prefill(rows, cols, start_row, stride, batch_tile):
    """Unpack each code once for a vector of prompt rows, including a short tail."""
    if batch_tile not in (4, 8, 16):
        raise ValueError("Invalid projection tile")
    scratch, init, loop, reduce, emit = [], [], [], [], []
    for i in range(batch_tile // 4):
        scratch.append(f"var<workgroup> part{i}:array<vec4f,32>;")
        init.append(f"var acc{i}=vec4f(0.0);")
        inputs = []
        for lane in range(4):
            offset = 4 * i + lane
            inputs.append(f"x[min(first+{offset}u,n-1u)*{cols}u+j]")
            emit.append(f"""
            if (first+{offset}u<n) {{
                y[(first+{offset}u)*{stride}u+{start_row}u+row]=part{i}[0][{lane}];
            }}""")
        loop.append(f"acc{i}+=vec4f({','.join(inputs)})*weight;")
        reduce.append(f"part{i}[lane]+=part{i}[lane+step];")
    store = "".join(f"part{i}[lane]=acc{i};" for i in range(batch_tile // 4))
    return f"""
    {"".join(scratch)}
    @compute @workgroup_size(32)
    fn main(@builtin(workgroup_id) wg:vec3u,@builtin(num_workgroups) grid:vec3u,
            @builtin(local_invocation_index) lane:u32) {{
        let idx=wg.y*grid.x+wg.x;
        let row=idx%{rows}u;
        let first=(idx/{rows}u)*{batch_tile}u;
        let n=arrayLength(&y)/{stride}u;
        if (first>=n) {{return;}}
        {"".join(init)}
        for (var j=lane; j<{cols}u; j+=32u) {{
            let weight=unpack(row,j);
            {"".join(loop)}
        }}
        {store}
        for (var step=16u; step>0u; step=step/2u) {{
            workgroupBarrier();
            if (lane<step) {{ {"".join(reduce)} }}
        }}
        if (lane==0u) {{ {"".join(emit)} }}
    }}
    """


def packed_step(engine, proj, n, src, dst, gather=False, *, start_row=0, vocab=0):
    from ._web_decode import _pipeline

    tile = 1 if gather else next(t for t in (16, 8, 4, 1) if n >= t)
    source = shader(proj.kind - 100, proj.block, proj.rows, proj.cols, gather, start_row, vocab, tile)
    pipe = _pipeline(engine, source)
    bindings = (src, proj.weight._live(), dst)
    entries = [{"binding": i, "resource": {"buffer": b}} for i, b in enumerate(bindings)]
    # Scratch is shared by uneven partitions. Restrict the view so shader
    # bounds also reject surplus workgroups in the last dispatch row.
    if not gather:
        entries[0]["resource"]["size"] = n * proj.cols * 4
        entries[2]["resource"]["size"] = n * (vocab or proj.rows) * 4
    group = engine.device.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=entries)
    count = (n * proj.cols + 63) // 64 if gather else ((n + tile - 1) // tile) * proj.rows
    width = min(count, engine.limit)
    height = (count + width - 1) // width
    if height > engine.limit:
        raise ValueError("GGUF projection exceeds WebGPU dispatch limits")
    return pipe, group, width, height
