"""Standalone launcher for the row-bound comparison. Select one allocated GPU
before running. One session per process. Kernel files are unchanged.
"""
import argparse, csv, hashlib, math, os, random, time
from pathlib import Path
from typing import NamedTuple
import torch
import triton
import fused, mask

ROOT = Path(__file__).resolve().parents[1] / "data"
BASE = ("direct", "projected", "d_mask", "p_mask")
NS = {"graph12":120}

class Shape(NamedTuple):
    b: int
    c: int
    k: int
    g: int

    @property
    def tag(self):
        return "c%d_k%d_g%d_b%d" % (self.c, self.k, self.g, self.b)

def actions(name):return BASE

def seed(*x):return int(hashlib.sha256('|'.join(map(str,('CN2',)+x)).encode()).hexdigest()[:8],16)

def orders(s,name,rep,mode):
    methods=actions(name)
    rng=random.Random(seed(name,rep,s.tag,mode,'positions'))
    x=list(methods);rng.shuffle(x)
    seq=[x[i:]+x[:i] for i in range(len(x))]
    seq+=[list(reversed(v)) for v in seq]
    rng.shuffle(seq)
    return seq

def inputs(shape, device, dtype, seed, weight_seed=None):
    b, c, k, g = shape
    rng = torch.Generator(device=device).manual_seed(seed if weight_seed is None else weight_seed)
    def draw(*dims):
        return torch.randn(*dims, generator=rng, device=device, dtype=torch.float32)
    w = (draw(c, c // g, k) / math.sqrt(k * (c // g))).to(dtype)
    rng.manual_seed(seed + 1)
    initial = draw(b, c, k-1).to(dtype)
    # Cycling 16 preallocated tokens keeps RNG and host transfers out of timing.
    tokens = tuple(draw(16, b, c).to(dtype).unbind(0))
    return tokens, initial, w

def reference(history, w, groups):
    # Independent tap-by-tap sum. history is a chronological list of [B,C].
    # Use the exact same quantized operands cast back to FP32 (FP64 in tests).
    precision = torch.float64 if w.dtype == torch.float64 else torch.float32
    batch, channels = history[-1].shape
    width = channels // groups
    filt = w.to(precision).view(groups, width, width, len(history))
    acc = torch.zeros((groups, batch, width), device=w.device, dtype=precision)
    for j, x in enumerate(history):
        xx = x.to(precision).view(batch, groups, width).transpose(0, 1)
        acc.add_(torch.matmul(xx, filt[..., j].transpose(1, 2)))
    return acc.transpose(0, 1).reshape(batch, channels)

def validate(s,w,tok,initial,ops):
    import math
    for op in ops.values():op.reset(initial)
    checks={m:dict(max_abs=0.,rel_l2=0.,rel_peak=0.) for m in ops}
    hist=list(initial.unbind(2))
    kept={}
    # Verify every input in the token cycle plus outstanding contributions.
    for step,x in enumerate(tok+(torch.zeros_like(tok[0]),)*(s.k-1)):
        hist.append(x)
        ref=reference(hist,w,s.g)
        hist.pop(0)
        for m,op in ops.items():
            y=op.step(x)
            if not y.is_contiguous() or y.shape!=x.shape or y.dtype!=x.dtype:raise ValueError((m,'layout'))
            if not step:kept[m]=(y,y.clone())
            diff=ref-y.to(ref.dtype)
            v=diff.abs().max()
            err=torch.stack([v,diff.norm()/ref.norm().clamp_min(1e-12),v/ref.abs().max().clamp_min(1e-12)]).tolist()
            lim=(.02,.03) if w.dtype==torch.bfloat16 else (1e-4,3e-4)
            if not all(map(math.isfinite,err)) or err[1]>lim[0] or err[2]>lim[1]:raise ArithmeticError((s,m,step,err))
            for key,val in zip(checks[m],err):checks[m][key]=max(checks[m][key],val)
    for m,op in ops.items():
        if not torch.equal(*kept[m]):raise ValueError('returned output mutated')
        if op.step(torch.zeros_like(tok[0])).count_nonzero().item()!=0:raise ValueError((m,'stale state'))
        if m=='blocks' and any(z[:,:,-op.h:].count_nonzero() for z in op.buf):raise ValueError('padding')
    return checks

def capture(op,tok,initial,n):
    def steps():return [op.step(x) for x in tok[:n]]
    op.reset(initial)
    ref=steps()+steps()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):steps()
    torch.cuda.current_stream().wait_stream(stream)
    op.reset(initial)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        out=steps()
    op.reset(initial)
    for j in range(2):
        graph.replay()
        for i,y in enumerate(out):
            if not torch.equal(y,ref[j*n+i]):raise ValueError('graph mismatch')
    return graph,out

def timed(mode,op,tok,initial,graph):
    stream=torch.cuda.current_stream()
    op.reset(initial)
    n=NS[mode]
    if graph:
        size=len(graph[1]); replay=graph[0].replay
        for _ in range(24//size):replay()
    else:
        for i in range(16):op.step(tok[i%16])
    op.reset(initial)
    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
    a.record();b.record();b.synchronize()
    t0=time.perf_counter_ns()
    a.record()
    if graph:
        for _ in range(n//size):replay()
    elif mode=='sync':
        for i in range(n):
            y=op.step(tok[i%16])
            stream.synchronize()
    else:
        for i in range(n):y=op.step(tok[i%16])
    b.record()
    b.synchronize()
    wall=(time.perf_counter_ns()-t0)/1000/n
    event=a.elapsed_time(b)*1000/n
    if not 0<event<math.inf or not 0<wall<math.inf:raise ValueError('clock')
    return event,wall

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("session",type=int,choices=range(1,6))
    ap.add_argument("--output", type=Path, required=True)
    args=ap.parse_args()
    rep=args.session
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select one available BF16 CUDA GPU")
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if hasattr(torch.backends.cuda.matmul,"allow_bf16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    print(torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,triton.__version__)
    with (ROOT/"probe_order.csv").open(newline="") as f:
        plan=[r for r in csv.DictReader(f) if int(r["session"])==rep]
    assert len(plan)==216
    with args.output.open("x",newline="") as output:
        wr=csv.writer(output)
        wr.writerow("panel session B C K H round position method event_us".split())
        for row in plan:
            b,c,k,h,sd,wd=map(int,(row[x] for x in ("B","C","K","H","input_seed","weight_seed")))
            s=Shape(b,c,k,c//h)
            tok,initial,w=inputs(s,"cuda",torch.bfloat16,sd,wd)
            methods=list(BASE)
            random.Random(seed("valid",rep,s.tag,"init")).shuffle(methods)
            ops={m:fused.make(s,w,m=="projected") for m in methods if m in BASE[:2]}
            ops.update({m:mask.Dynamic(s,w,m=="p_mask") for m in methods if m in BASE[2:]})
            validate(s,w,tok,initial,ops)
            graphs={m:capture(ops[m],tok,initial,12) for m in methods}
            for j,order in enumerate(orders(s,"valid",rep,"graph12")):
                for i,m in enumerate(order):
                    event,_=timed("graph12",ops[m],tok,initial,graphs[m])
                    wr.writerow(["row",rep,b,c,k,h,j,i,m,event])
            output.flush()
            del graphs,ops,w,tok,initial
if __name__=="__main__":main()
