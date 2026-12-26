"""Resident WebGPU decoder. A shape plan retains its pipelines, bindings and scratch."""
from array import array
from functools import lru_cache
from typing import Any

from ._gpu_pages import Projection
from ._memory import head_words
from ._web_attention import attention_kernel, merge_kernel
from ._web_gguf import packed_step
from .tensor import _LIMIT, _shape
from .webgpu import GPUTensor


@lru_cache(maxsize=128)
def _pipeline(engine, source):
    dev = engine.device
    module = dev.create_shader_module(code=source)
    return dev.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})


class WebPlan:
    emit = True

    def __init__(self, net, n, old, batch, greedy, compact=False, emit=True):
        self.compact = compact
        self.emit = emit
        self.engine = net.embedding._engine
        self.old = old
        self.capacity = net.capacity
        self.steps = []
        self.buffers = []
        bits = getattr(net, "bits", 0)
        dim = net.config.width // net.config.heads
        head_bytes = 4 * head_words(dim, bits) if bits else dim * (2 if net.half else 4)
        self.stride = net.config.kv_heads * head_bytes
        self.shards = getattr(net, "shards", ((net.config, net.layers),))
        self.pools = [
            (pool._live(), part.kv_heads * head_bytes)
            for part, layers in self.shards
            for layer in layers
            for pool in (layer.keys, layer.values)
        ]
        self.scratch = getattr(net, "scratch", None)
        self.leases = []
        with self.engine.lock:
            try:
                self._build(net, n, old, batch, greedy)
            except BaseException:
                self.close()
                raise

    def _build(self, net, n, old, batch, greedy, stage=None):
        cfg = net.config
        d, kv, hidden, vocab = cfg.width, net.kv, cfg.hidden, cfg.vocab_size
        dim = d // cfg.heads
        width = getattr(net, "model_width", d)
        eps = getattr(net, "eps", 1e-6)
        usage = self.engine.usage
        dev = self.engine.device

        def buf(size, extra=0):
            _shape((size,))
            pool = getattr(self, "scratch", None)
            key = (len(self.buffers), size, extra)
            if pool is not None and key in pool:
                b, refs = pool[key]
                net.scratch_hits += 1
            else:
                b = dev.create_buffer(
                    size=size * 4, usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST | extra
                )
                refs = 0
            if pool is not None:
                pool[key] = b, refs + 1
                self.leases.append(key)
            self.buffers.append(b)
            return b

        def op(count, body, *, shared="", final=False, group_size=32, **bindings):
            source = shared
            for i, (name, _) in enumerate(bindings.items()):
                access = "read_write" if name in ("y", "dst", "residual") else "read"
                kind = "u32" if name in ("m", "codes", "keys", "vals", "dst") else "f32"
                source += f"\n@group(0) @binding({i}) var<storage,{access}> {name}:array<{kind}>;"
            # Bind the first four header words as a uniform view so the same
            # shader can serve every batch length and history bucket.
            source += f"\n@group(0) @binding({len(bindings)}) var<uniform> dims:vec4u;"
            size = group_size if shared else 64
            source += f"""
            @compute @workgroup_size({size})
            fn main(@builtin(workgroup_id) wg:vec3u, @builtin(num_workgroups) grid:vec3u,
                    @builtin(local_invocation_index) lane:u32) {{
                let tile = wg.y*grid.x + wg.x;
                let i = tile*{size}u+lane;
            """
            if not shared:
                rows = "dims.z" if final else "dims.x"
                cols = count // (batch if final else n)
                source += f"if (i>={rows}*{cols}u) {{return;}}"
            pipe = _pipeline(self.engine, source + body + "}")
            entries = [{"binding": i, "resource": {"buffer": b}} for i,b in enumerate(bindings.values())]
            entries.append({"binding": len(bindings), "resource": {"buffer": self.header, "size": 16}})
            group = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=entries)
            tiles = (count+size-1)//size
            grid_width = min(tiles, self.engine.limit)
            height = (tiles+grid_width-1)//grid_width
            if height > self.engine.limit:
                raise ValueError("Decoder exceeds WebGPU dispatch limits")
            self.steps.append((pipe, group, grid_width, height))

        q = attn = k = v = gate = up = ff = x = None
        attention = stage is None or not stage.ffn
        block = net.layout[8] if stage is None and self.compact else 0
        metadata = (old+n+block-1)//block if block else old+n*((old+n+31)//32)
        header_size = 4 + 3*n + batch + metadata if attention else 4
        m = self.header = buf(header_size,usage.UNIFORM)
        # Keep at most 64 partial rows per query head. Short histories
        # avoid the merge dispatch entirely.
        splits = min(64, (old+63)//64, _LIMIT//(n*cfg.heads*(dim+2))) if n<=4 else 1
        self.splits = splits = max(1, splits)
        pieces = None
        if attention:
            if splits > 1:
                pieces = buf(n*cfg.heads*splits*(dim+2))
            self.staging = buf(min(net.layout[8],net.capacity)*self.stride//4)
            q, attn = buf(n*d), buf(n*d)
            k, v = buf(n*kv), buf(n*kv)
        if stage is None or stage.ffn:
            gate, up, ff = (buf(n*hidden) for _ in range(3))
        chunks = ()
        if stage is None:
            x, normed, tmp = (buf(n*width) for _ in range(3))
            chunks = getattr(net, "vocab", ((0, vocab, net.embedding, net.embedding),))
            for start, stop, embedding, _ in chunks:
                if isinstance(embedding, Projection):
                    self.steps.append(packed_step(
                        self.engine, embedding, n, m, x, True, start_row=start, vocab=vocab
                    ))
                else:
                    op(n*width, f"""
                        let token = m[4u+i/{width}u];
                        if (token>={start}u && token<{stop}u) {{
                            y[i]=w[(token-{start}u)*{width}u+i%{width}u];
                        }}
                    """, m=m, w=embedding._live(), y=x)
        else:
            normed = self.source = buf(n*width)
            tmp = buf(n*width)

        def norm(weight, *, add=True, final=False):
            # A lane owns the same columns in both loops. Fuse the residual
            # update into the RMS reduction without a second dispatch.
            source = "m[4u+3u*m[0]+tile]" if final else "tile"
            update = "residual[offset+j] += delta[offset+j];" if add else ""
            op((batch if final else n)*32, f"""
                if (tile >= {"dims.z" if final else "dims.x"}) {{ return; }}
                let offset = {source}*{width}u;
                var s = 0.0f;
                for (var j=lane; j<{width}u; j+=32u) {{
                    {update}
                    let v=residual[offset+j];
                    s += v*v;
                }}
                sums[lane]=s;
                for (var step=16u; step>0u; step=step/2u) {{
                    workgroupBarrier();
                    if (lane<step) {{ sums[lane]+=sums[lane+step]; }}
                }}
                workgroupBarrier();
                let scale = inverseSqrt(sums[0]/{width}.0+{eps}f);
                for (var j=lane; j<{width}u; j+=32u) {{
                    y[tile*{width}u+j]=residual[offset+j]*scale*w[j];
                }}
                """, shared="var<workgroup> sums:array<f32,32>;", residual=x, w=weight._live(), y=normed,
                **({"delta":tmp} if add else {}), **({"m":m} if final else {}))

        def linear(src, proj, dest):
            if proj.kind >= 100:
                self.steps.append(packed_step(self.engine, proj, n, src, dest))
                return
            rows, cols = proj.rows, proj.cols
            bindings: dict[str,Any] = {"w": proj.weight._live()}
            value = "let weight = w[p];"
            if proj.kind:
                bits = 8 if proj.kind == 1 else 4
                per = 32//bits
                z = (1<<(bits-1))-1
                groups = (cols+proj.block-1)//proj.block
                bindings = {"codes":proj.weight._live(), "scale":proj.scale._live()}
                # Unpack inside the dot product. No dense weight buffer is allocated.
                value = f"""
                let code = (codes[p/{per}u] >> ((p%{per}u)*{bits}u)) & {(1<<bits)-1}u;
                let weight = ((f32(code)-{z}.0)/{z}.0)*scale[col*{groups}u+j/{proj.block}u];
                """
            if n >= 16 and rows >= 16 and cols >= 16:
                # One 16x16 output tile. Each lane loads a weight once per
                # inner tile, including its optional per-group scale.
                across = (rows+15)//16
                tiles = across*((n+15)//16)
                op(tiles*256, f"""
                    let tx=lane%16u; let ty=lane/16u;
                    let row=(tile/{across}u)*16u+ty;
                    let start=(tile%{across}u)*16u;
                    var acc=0.0f;
                    for (var base=0u; base<{cols}u; base+=16u) {{
                        let j=base+tx;
                        let col=start+ty;
                        left[lane]=0.0f;
                        right[lane]=0.0f;
                        if (row<dims.x && j<{cols}u) {{ left[lane]=a[row*{cols}u+j]; }}
                        if (col<{rows}u && j<{cols}u) {{
                            let p=col*{cols}u+j;
                            {value}
                            right[lane]=weight;
                        }}
                        workgroupBarrier();
                        for (var t=0u; t<16u; t++) {{
                            acc+=left[ty*16u+t]*right[tx*16u+t];
                        }}
                        workgroupBarrier();
                    }}
                    if (row<dims.x && start+tx<{rows}u) {{
                        y[row*{rows}u+start+tx]=acc;
                    }}
                """, shared="""var<workgroup> left:array<f32,256>;
                               var<workgroup> right:array<f32,256>;""",
                   group_size=256, a=src, y=dest, **bindings)
                return
            op(n*rows, f"""
                let row=i/{rows}u; let col=i%{rows}u;
                var s=0.0f;
                for (var j=0u; j<{cols}u; j++) {{
                    let p = col*{cols}u+j;
                    {value}
                    s += a[row*{cols}u+j]*weight;
                }}
                y[i]=s;
                """, a=src, y=dest, **bindings)

        def rotate(src, width):
            op(n*width//2, f"""
                let j = i*2u;
                let angle = f32(m[4u+m[0]+j/{width}u])/pow({cfg.rope_base}.0,f32(j%{dim}u)/{dim}.0);
                let c=cos(angle); let s=sin(angle);
                let a=y[j]; let b=y[j+1u];
                y[j]=a*c-b*s; y[j+1u]=a*s+b*c;
                """, m=m, y=src)

        bits = getattr(net, "bits", 0)

        def scatter(src, pool, kv):
            if bits:
                # A single invocation owns one scale group. Independently
                # packed words never share lanes between tokens or heads.
                lanes = 32 // bits
                group = 16 if bits == 4 else dim
                groups = (dim + group - 1) // group
                words = (group + lanes - 1) // lanes
                zero = (1 << (bits - 1)) - 1
                heads = kv // dim
                op(
                    n * heads * groups,
                    f"""
                    let head=i/{groups}u;
                    let addr=m[4u+2u*m[0]+head/{heads}u];
                    if (addr>=dims.w) {{ return; }}
                    let first=(i%{groups}u)*{group}u;
                    let count=min({group}u,{dim}u-first);
                    let base=head*{dim}u+first;
                    let out=(addr*{heads}u+head%{heads}u)*{head_words(dim, bits)}u+(i%{groups}u)*{words + 1}u;
                    var peak=0.0f;
                    for (var j=0u; j<count; j++) {{
                        peak=max(peak,abs(a[base+j]));
                    }}
                    dst[out]=bitcast<u32>(peak/{zero}.0f);
                    let divisor=select(peak,1.0f,peak==0.0f);
                    for (var word=0u; word*{lanes}u<count; word++) {{
                        var packed=0u;
                        for (var j=0u; j<{lanes}u; j++) {{
                            let index=word*{lanes}u+j;
                            if (index>=count) {{ break; }}
                            let x=a[base+index]/divisor;
                            let mag=u32(abs(x)*{zero}.0f+0.5f);
                            let code=select({zero}u+mag,{zero}u-mag,x<0.0f);
                            packed |= code<<(j*{bits}u);
                        }}
                        dst[out+1u+word]=packed;
                    }}
                """,
                    m=m,
                    a=src,
                    dst=pool._live(),
                )
                return
            row_words = kv//2 if net.half else kv
            value = "pack2x16float(vec2f(a[2u*i],a[2u*i+1u]))" if net.half else "bitcast<u32>(a[i])"
            op(n*row_words, f"""
                let addr=m[4u+2u*m[0]+i/{row_words}u];
                if (addr<m[3]) {{ dst[addr*{row_words}u+i%{row_words}u]={value}; }}
                """, m=m, a=src, dst=pool._live())

        def head_norm(src, width, gain):
            op(n*(width//dim), f"""
                let offset = i*{dim}u;
                var s = 0.0f;
                for(var j=0u; j<{dim}u; j++) {{ s+=y[offset+j]*y[offset+j]; }}
                let factor=inverseSqrt(s/{dim}.0+{net.eps}f);
                for(var j=0u; j<{dim}u; j++) {{ y[offset+j]*=factor*w[j]; }}
            """,y=src,w=gain._live())

        def attend(projections, keys, values, gains, part, dest):
            d, kv = part.width, part.kv_heads * dim
            query,key,value,out = projections
            linear(normed,query,q)
            linear(normed,key,k)
            linear(normed,value,v)
            if gains:
                head_norm(q,d,gains[0])
                head_norm(k,kv,gains[1])
            rotate(q,d)
            rotate(k,kv)
            scatter(k,keys,kv)
            scatter(v,values,kv)
            decode = n <= 4
            shared, body = attention_kernel(
                part, net.half, decode, block, splits, bits, getattr(net, "window", 0)
            )
            groups = n * part.heads if decode else part.kv_heads*((n*(part.heads//part.kv_heads)+31)//32)
            op(groups*32*splits,body,shared=shared,m=m,q=q,keys=keys._live(),vals=values._live(),
               y=pieces if splits>1 else attn)
            if splits>1:
                op(n*d, merge_kernel(dim, splits), a=pieces, y=attn)
            linear(attn,out,dest)

        def feed(projections, dest):
            a,b,down = projections
            hidden = a.rows
            linear(normed,a,gate)
            linear(normed,b,up)
            op(n*hidden, "y[i]=a[i]/(1.0+exp(-a[i]))*b[i];", a=gate, b=up, y=ff)
            linear(ff,down,dest)

        if stage is not None:
            if stage.ffn:
                feed(stage.projections,tmp)
            else:
                attend(stage.projections,net.keys,net.values,stage.gains,cfg,tmp)
            self.output = GPUTensor._owned(self.engine,tmp,(n,net.model_width),False)
            return
        # Reduce branch outputs in partition order, then add the residual
        # exactly once at the next normalization. No host collectives here.
        partial = buf(n*width) if len(self.shards) > 1 else None
        for i, layer in enumerate(net.layers):
            for ffn in (False, True):
                norm(layer.ffn_norm if ffn else layer.attention_norm, add=ffn or i != 0)
                for j, (part, layers) in enumerate(self.shards):
                    local = layers[i]
                    dest = partial if j else tmp
                    if ffn:
                        feed((local.gate,local.up,local.down),dest)
                    else:
                        attend((local.q,local.k,local.v,local.out),local.keys,local.values,local.gains,part,dest)
                    if j:
                        op(n*width, "y[i]+=a[i];", y=tmp, a=partial)
        if not self.emit:
            # An intermediate prefill tile only populates KV pages.
            return
        norm(net.norm, final=True)
        logits = buf(batch*vocab)
        for start, stop, _, head in chunks:
            if isinstance(head, Projection):
                self.steps.append(packed_step(
                    self.engine, head, batch, normed, logits, start_row=start, vocab=vocab
                ))
            else:
                rows = stop-start
                op(batch*rows, f"""
                    let row=i/{rows}u; let col=i%{rows}u;
                    var s=0.0f;
                    for (var j=0u; j<{width}u; j++) {{
                        s += a[row*{width}u+j]*w[col*{width}u+j];
                    }}
                    y[row*{vocab}u+{start}u+col]=s;
                """, final=True, a=normed, w=head._live(), y=logits)
        result = logits
        if greedy:
            result = buf(batch)
            # Keep the first index on equal scores, even across vocabulary
            # chunks. A nonfinite score poisons the row before cache commit.
            op(batch*32, f"""
                if (tile>=dims.z) {{ return; }}
                var best={vocab}u;
                var peak=-3.4028234663852886e38f;
                var invalid=false;
                for (var j=lane; j<{vocab}u; j+=32u) {{
                    let score=a[tile*{vocab}u+j];
                    if ((bitcast<u32>(score)&0x7f800000u)==0x7f800000u) {{
                        invalid=true;
                    }}
                    if (best=={vocab}u || score>peak) {{ peak=score; best=j; }}
                }}
                scores[lane]=peak;
                ids[lane]=select(best,0xffffffffu,invalid);
                workgroupBarrier();
                if (lane==0u) {{
                    for (var j=1u; j<32u; j++) {{
                        if (ids[j]==0xffffffffu) {{ invalid=true; }}
                        if (ids[j] < {vocab}u && (scores[j]>peak || (scores[j]==peak && ids[j]<best))) {{
                            peak=scores[j]; best=ids[j];
                        }}
                    }}
                    y[tile]=select(f32(best),-1.0,invalid);
                }}
                """, shared="""var<workgroup> scores:array<f32,32>;
                    var<workgroup> ids:array<u32,32>;""", a=logits, y=result)
        self.output = GPUTensor._owned(self.engine, result, (batch, 1 if greedy else vocab), False)

    def run(self, plan, positions, writes, ends, history, visible):
        n = len(positions)
        writes = writes.copy()
        for span, end in zip(plan.spans, ends, strict=True):
            if span.readonly:
                writes[end] += span.pages[-1]*plan.block + span.start%plan.block
        if hasattr(self, "source"):
            ends = []
        elif plan.all_rows:
            # One compact causal span, with an output head at every query.
            ends = range(n)
        old = plan.spans[0].start if visible is None else self.old
        header = array("I", [n, old, len(ends), self.capacity])
        for values in (plan.tokens, positions, writes, ends, history):
            header.extend(int(x) for x in values)
        if visible is None:
            return self._dispatch(plan, header)
        header.extend([0]*(self.old-len(history)))
        stride = (self.old+n+31)//32
        for indices in visible:
            mask = [0]*stride
            for index in indices:
                col = index if index >= 0 else self.old-1-index
                mask[col//32] |= 1 << (col%32)
            header.extend(mask)
        return self._dispatch(plan,header)

    def _dispatch(self,plan,header):
        with self.engine.lock:
            dev = self.engine.device
            dev.queue.write_buffer(self.header, 0, memoryview(header).cast("B"))
            enc = dev.create_command_encoder()
            for src, dst, rows in plan.copies:
                for pool, stride in self.pools:
                    enc.copy_buffer_to_buffer(pool, src*stride, self.staging, 0, rows*stride)
                    enc.copy_buffer_to_buffer(self.staging, 0, pool, dst*stride, rows*stride)
            compute = enc.begin_compute_pass()
            for pipe, bindings, width, height in self.steps:
                compute.set_pipeline(pipe)
                compute.set_bind_group(0, bindings)
                compute.dispatch_workgroups(width, height, 1)
            compute.end()
            dev.queue.submit([enc.finish()])
            return (self.output.cpu() if self.emit else None), 1

    def close(self):
        with self.engine.lock:
            if hasattr(self, "output"):
                self.output.close()
            self.steps.clear()
            pool = getattr(self, "scratch", None)
            if pool is None:
                for b in self.buffers:
                    b.destroy()
            else:
                for key in self.leases:
                    b, refs = pool[key]
                    if refs == 1:
                        del pool[key]
                        b.destroy()
                    else:
                        pool[key] = b, refs - 1
                self.leases.clear()
            self.buffers.clear()
