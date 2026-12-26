"""Resident WebGPU decoder. A shape plan retains its pipelines, bindings and scratch."""
from array import array
from functools import lru_cache
from typing import Any

from .tensor import _shape
from .webgpu import GPUTensor


@lru_cache(maxsize=128)
def _pipeline(engine, source):
    dev = engine.device
    module = dev.create_shader_module(code=source)
    return dev.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})


def _attention(cfg, half):
    """A workgroup shares a KV head across 32 query rows and streams online softmax."""
    d = cfg.width
    dim = d // cfg.heads
    kv = dim * cfg.kv_heads
    group = cfg.heads // cfg.kv_heads
    def load(pool):
        if half:
            return f"unpack2x16float({pool}[p/2u])[p%2u]"
        return f"bitcast<f32>({pool}[p])"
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
    for (var col=0u; col<old+n; col++) {{
        var addr: u32;
        if (col < old) {{ addr = m[first+col]; }}
        else {{ addr = m[4u+2u*n+col-old] % m[3]; }}
        for (var j=lane; j<{dim}u; j+=32u) {{
            let p = addr*{kv}u + h*{dim}u+j;
            key[j] = {load('keys')};
            val[j] = {load('vals')};
        }}
        workgroupBarrier();
        if (row<n && (m[first+old+row*((old+n+31u)/32u)+col/32u] & (1u<<(col%32u))) != 0u) {{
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


class WebPlan:
    def __init__(self, net, n, old, batch, greedy):
        self.engine = net.embedding._engine
        self.old = old
        self.capacity = net.capacity
        self.steps = []
        self.buffers = []
        self.stride = net.kv * (2 if net.half else 4)
        self.pools = [p._live() for layer in net.layers for p in (layer.keys, layer.values)]
        with self.engine.lock:
            self._build(net, n, old, batch, greedy)

    def _build(self, net, n, old, batch, greedy, stage=None):
        cfg = net.config
        d, kv, hidden, vocab = cfg.width, net.kv, cfg.hidden, cfg.vocab_size
        dim = d // cfg.heads
        usage = self.engine.usage
        dev = self.engine.device

        def buf(size, extra=0):
            _shape((size,))
            b = dev.create_buffer(size=size*4, usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST | extra)
            self.buffers.append(b)
            return b

        def op(count, body, *, shared="", final=False, **bindings):
            source = shared
            for i, (name, _) in enumerate(bindings.items()):
                access = "read_write" if name in ("y", "dst") else "read"
                kind = "u32" if name in ("m", "codes", "keys", "vals", "dst") else "f32"
                source += f"\n@group(0) @binding({i}) var<storage,{access}> {name}:array<{kind}>;"
            # Bind the first four header words as a uniform view so the same
            # shader can serve every batch length and history bucket.
            source += f"\n@group(0) @binding({len(bindings)}) var<uniform> dims:vec4u;"
            size = 32 if shared else 64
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
            width = min(tiles, self.engine.limit)
            height = (tiles+width-1)//width
            if height > self.engine.limit:
                raise ValueError("Decoder exceeds WebGPU dispatch limits")
            self.steps.append((pipe, group, width, height))

        q = attn = k = v = gate = up = ff = x = table = None
        attention = stage is None or not stage.ffn
        header_size = 4 + 3*n + batch + old + n*((old+n+31)//32) if attention else 4
        m = self.header = buf(header_size,usage.UNIFORM)
        if attention:
            self.staging = buf(min(net.layout[8],net.capacity)*self.stride//4)
            q, attn = buf(n*d), buf(n*d)
            k, v = buf(n*kv), buf(n*kv)
        if stage is None or stage.ffn:
            gate, up, ff = (buf(n*hidden) for _ in range(3))
        if stage is None:
            x, normed, tmp = (buf(n*d) for _ in range(3))
            table = net.embedding._live()
            op(n*d, f"y[i]=w[m[4u+i/{d}u]*{d}u+i%{d}u];", m=m, w=table, y=x)
        else:
            normed = self.source = buf(n*net.model_width)
            tmp = buf(n*net.model_width)

        def norm(weight, final=False):
            source = "m[4u+3u*m[0]+i]" if final else "i"
            op(batch if final else n, f"""
                let offset = {source}*{d}u;
                var s = 0.0f;
                for (var j=0u; j<{d}u; j++) {{ s += a[offset+j]*a[offset+j]; }}
                let scale = inverseSqrt(s/{d}.0+1e-6f);
                for (var j=0u; j<{d}u; j++) {{ y[i*{d}u+j]=a[offset+j]*scale*w[j]; }}
                """, final=final, a=x, w=weight._live(), y=normed, **({"m":m} if final else {}))

        def linear(src, proj, dest):
            if proj and proj.kind >= 100:
                from ._web_gguf import packed_step
                self.steps.append(packed_step(self.engine, proj, n, src, dest))
                return
            rows, cols = (proj.rows, proj.cols) if proj else (vocab, d)
            bindings: dict[str,Any] = {"w": proj.weight._live() if proj else table}
            value = "let weight = w[p];"
            if proj and proj.kind:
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
            op((n if proj else batch)*rows, f"""
                let row=i/{rows}u; let col=i%{rows}u;
                var s=0.0f;
                for (var j=0u; j<{cols}u; j++) {{
                    let p = col*{cols}u+j;
                    {value}
                    s += a[row*{cols}u+j]*weight;
                }}
                y[i]=s;
                """, final=proj is None, a=src, y=dest, **bindings)

        def rotate(src, width):
            op(n*width//2, f"""
                let j = i*2u;
                let angle = f32(m[4u+m[0]+j/{width}u])/pow({cfg.rope_base}.0,f32(j%{dim}u)/{dim}.0);
                let c=cos(angle); let s=sin(angle);
                let a=y[j]; let b=y[j+1u];
                y[j]=a*c-b*s; y[j+1u]=a*s+b*c;
                """, m=m, y=src)

        def scatter(src, pool):
            width = kv//2 if net.half else kv
            value = "pack2x16float(vec2f(a[2u*i],a[2u*i+1u]))" if net.half else "bitcast<u32>(a[i])"
            op(n*width, f"""
                let addr=m[4u+2u*m[0]+i/{width}u];
                if (addr<m[3]) {{ dst[addr*{width}u+i%{width}u]={value}; }}
                """, m=m, a=src, dst=pool._live())

        def head_norm(src, width, gain):
            op(n*(width//dim), f"""
                let offset = i*{dim}u;
                var s = 0.0f;
                for(var j=0u; j<{dim}u; j++) {{ s+=y[offset+j]*y[offset+j]; }}
                let factor=inverseSqrt(s/{dim}.0+{net.eps}f);
                for(var j=0u; j<{dim}u; j++) {{ y[offset+j]*=factor*w[j]; }}
            """,y=src,w=gain._live())

        def attend(projections, keys, values, gains):
            query,key,value,out = projections
            linear(normed,query,q)
            linear(normed,key,k)
            linear(normed,value,v)
            if gains:
                head_norm(q,d,gains[0])
                head_norm(k,kv,gains[1])
            rotate(q,d)
            rotate(k,kv)
            scatter(k,keys)
            scatter(v,values)
            shared, body = _attention(cfg,net.half)
            groups = cfg.kv_heads*((n*(cfg.heads//cfg.kv_heads)+31)//32)
            op(groups*32,body,shared=shared,m=m,q=q,keys=keys._live(),vals=values._live(),y=attn)
            linear(attn,out,tmp)

        def feed(projections):
            a,b,down = projections
            linear(normed,a,gate)
            linear(normed,b,up)
            op(n*hidden, "y[i]=a[i]/(1.0+exp(-a[i]))*b[i];", a=gate, b=up, y=ff)
            linear(ff,down,tmp)

        if stage is not None:
            if stage.ffn:
                feed(stage.projections)
            else:
                attend(stage.projections,net.keys,net.values,stage.gains)
            self.output = GPUTensor._owned(self.engine,tmp,(n,net.model_width),False)
            return
        for layer in net.layers:
            norm(layer.attention_norm)
            attend((layer.q,layer.k,layer.v,layer.out),layer.keys,layer.values,())
            op(n*d, "y[i]+=a[i];", y=x, a=tmp)
            norm(layer.ffn_norm)
            feed((layer.gate,layer.up,layer.down))
            op(n*d, "y[i]+=a[i];", y=x, a=tmp)
        norm(net.norm, final=True)
        logits = buf(batch*vocab)
        linear(normed, None, logits)
        result = logits
        if greedy:
            result = buf(batch)
            op(batch, f"""
                var best=0u; var peak=-3.4028234e38f;
                for (var j=0u; j<{vocab}u; j++) {{
                    let score=a[i*{vocab}u+j];
                    if ((bitcast<u32>(score)&0x7f800000u)==0x7f800000u) {{ y[i]=-1.0; return; }}
                    if (score>peak) {{ peak=score; best=j; }}
                }}
                y[i]=f32(best);
                """, final=True, a=logits, y=result)
        self.output = GPUTensor._owned(self.engine, result, (batch, 1 if greedy else vocab), False)

    def run(self, plan, positions, writes, ends, history, visible):
        n = len(positions)
        writes = writes.copy()
        for span, end in zip(plan.spans, ends, strict=True):
            if span.readonly:
                writes[end] += span.pages[-1]*plan.block + span.start%plan.block
        if hasattr(self, "source"):
            ends = []
        header = array("I", [n, self.old, len(ends), self.capacity])
        for values in (plan.tokens, positions, writes, ends, history):
            header.extend(int(x) for x in values)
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
                for pool in self.pools:
                    enc.copy_buffer_to_buffer(pool, src*self.stride, self.staging, 0, rows*self.stride)
                    enc.copy_buffer_to_buffer(self.staging, 0, pool, dst*self.stride, rows*self.stride)
            compute = enc.begin_compute_pass()
            for pipe, bindings, width, height in self.steps:
                compute.set_pipeline(pipe)
                compute.set_bind_group(0, bindings)
                compute.dispatch_workgroups(width, height, 1)
            compute.end()
            dev.queue.submit([enc.finish()])
            return self.output.cpu(), 1

    def close(self):
        with self.engine.lock:
            self.output.close()
            self.steps.clear()
            for b in self.buffers:
                b.destroy()
            self.buffers.clear()
