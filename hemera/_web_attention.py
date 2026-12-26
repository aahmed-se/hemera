"""Generate paged WebGPU attention with bounded online softmax scratch."""


from ._memory import head_words


def attention_kernel(cfg, half, decode=False, block=0, splits=1, bits=0, window=0):
    """Use lanes for history columns on short batches or query rows on prefill."""
    d = cfg.width
    dim = d // cfg.heads
    kv = dim * cfg.kv_heads
    group = cfg.heads // cfg.kv_heads

    def load(pool):
        if bits:
            lanes = 32 // bits
            words = head_words(dim, bits)
            offset = f"(p/{dim}u*{words}u)"
            group = f"(p%{dim}u/16u)" if bits == 4 else "0u"
            code = f"{pool}[{offset}+1u+{group}+p%{dim}u/{lanes}u]"
            shift = f"(p%{dim}u%{lanes}u*{bits}u)"
            return (
                f"((f32(({code}>>{shift})&{2**bits - 1}u)-{2 ** (bits - 1) - 1}.0f)"
                f"*bitcast<f32>({pool}[{offset}+3u*{group}]))"
            )
        if half:
            return f"unpack2x16float({pool}[p/2u])[p%2u]"
        return f"bitcast<f32>({pool}[p])"

    # A single causal sequence uses physical page numbers. Ragged requests
    # retain the union of old addresses and a separate mask for each query.
    if block:
        address = f"addr=m[first+col/{block}u]*{block}u+col%{block}u;"
        visible = "col<=old+row"
        if window:
            visible += f" && col+{window}u>old+row"
        stop = f"old+min(n,((tile/{cfg.kv_heads}u+1u)*32u+{group-1}u)/{group}u)"
    else:
        address = """
        if (col<old) { addr=m[first+col]; }
        else { addr=m[4u+2u*n+col-old]%dims.w; }
        """
        visible = "(m[first+old+row*((old+n+31u)/32u)+col/32u] & (1u<<(col%32u))) != 0u"
        stop = "old+n"
    if decode:
        store = f"for (var j=lane; j<{dim}u; j+=32u) {{ y[base+j]=acc[j/32u]/total; }}"
        if splits > 1:
            store = f"""
            let out=tile*{dim+2}u;
            if (lane==0u) {{ y[out]=peak; y[out+1u]=total; }}
            for (var j=lane; j<{dim}u; j+=32u) {{ y[out+2u+j]=acc[j/32u]; }}
            """
        # Score 32 positions in parallel for a slice of one query head,
        # then stream their values in order. Only one score tile is live.
        shared = """
        var<workgroup> scoreTile: array<f32,32>;
        var<workgroup> addresses: array<u32,32>;
        """
        return shared, f"""
        let head=tile/{splits}u;
        if (head>=dims.x*{cfg.heads}u) {{ return; }}
        let h=(head%{cfg.heads}u)/{group}u;
        let row=head/{cfg.heads}u;
        let base=head*{dim}u;
        let n=dims.x; let old=dims.y;
        let first=4u+3u*n+dims.z;
        let words=(old+n+31u)/32u;
        var acc:array<f32,{(dim+31)//32}>;
        var peak=-3.4028234e38f;
        var total=0.0f;
        let section=tile%{splits}u;
        let lo=words*section/{splits}u;
        let hi=words*(section+1u)/{splits}u;
        for (var word=lo; word<hi; word++) {{
            let col=word*32u+lane;
            var addr=dims.w;
            if (col<old+n && ({visible})) {{
                {address}
                var dotp=0.0f;
                for (var j=0u; j<{dim}u; j++) {{
                    let p=addr*{kv}u+h*{dim}u+j;
                    dotp+=q[base+j]*{load('keys')};
                }}
                scoreTile[lane]=dotp*{dim**-0.5};
            }}
            addresses[lane]=addr;
            workgroupBarrier();
            for (var c=0u; c<32u; c++) {{
                if (addresses[c]==dims.w) {{ continue; }}
                let score=scoreTile[c];
                let next=max(peak,score);
                let a=exp(peak-next);
                let b=exp(score-next);
                total=total*a+b;
                peak=next;
                for (var j=lane; j<{dim}u; j+=32u) {{
                    let p=addresses[c]*{kv}u+h*{dim}u+j;
                    acc[j/32u]=acc[j/32u]*a+b*{load('vals')};
                }}
            }}
            workgroupBarrier();
        }}
        {store}
        """
    shared = f"var<workgroup> key: array<f32,{dim}>; var<workgroup> val: array<f32,{dim}>;"
    body = f"""
    let h = tile % {cfg.kv_heads}u;
    let r = (tile / {cfg.kv_heads}u)*32u + lane;
    let row = r / {group}u;
    let base = row*{d}u + (h*{group}u+r%{group}u)*{dim}u;
    let n = dims.x; let old = dims.y;
    let first = 4u+3u*n+m[2];
    var acc: array<f32,{dim}>;
    var peak = -3.4028234e38f;
    var total = 0.0f;
    for (var col=0u; col<{stop}; col++) {{
        var addr: u32;
        {address}
        for (var j=lane; j<{dim}u; j+=32u) {{
            let p = addr*{kv}u + h*{dim}u+j;
            key[j] = {load('keys')};
            val[j] = {load('vals')};
        }}
        workgroupBarrier();
        if (row<n && ({visible})) {{
            var dotp = 0.0f;
            for (var j=0u; j<{dim}u; j++) {{ dotp += q[base+j]*key[j]; }}
            let score = dotp*{dim**-0.5};
            let next = max(peak,score);
            let a = exp(peak-next);
            let b = exp(score-next);
            total = total*a+b;
            peak = next;
            for (var j=0u; j<{dim}u; j++) {{ acc[j] = acc[j]*a + b*val[j]; }}
        }}
        workgroupBarrier();
    }}
    if (row<n) {{
        for (var j=0u; j<{dim}u; j++) {{ y[base+j] = acc[j]/total; }}
    }}
    """
    return shared, body


def merge_kernel(dim, splits):
    """Combine unnormalized values, denominators and maxima in a common scale."""
    return f"""
    let start=(i/{dim}u)*{splits*(dim+2)}u;
    var peak=-3.4028234e38f;
    var total=0.0f;
    var value=0.0f;
    for (var s=0u; s<{splits}u; s++) {{
        let index=start+s*{dim+2}u;
        let weight=a[index+1u];
        if (weight==0.0f) {{ continue; }}
        let next=max(peak,a[index]);
        let l=exp(peak-next);
        let r=exp(a[index]-next);
        value=value*l+a[index+2u+i%{dim}u]*r;
        total=total*l+weight*r;
        peak=next;
    }}
    y[i]=value/total;
    """
