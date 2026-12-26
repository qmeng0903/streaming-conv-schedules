"""Portable launcher for the 36 final shapes. Default: print the plan without using a GPU."""
import argparse
import csv
import hashlib
import random
from pathlib import Path
from typing import NamedTuple

BASE = ("direct", "projected", "d_late", "p_late", "d_w4", "p_w4")


class Shape(NamedTuple):
    b: int
    c: int
    k: int
    g: int

    @property
    def tag(self):
        return "c%d_k%d_g%d_b%d" % (self.c, self.k, self.g, self.b)


def seed(*parts):
    key = "|".join(map(str, ("CN3",) + parts)).encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def orders(s, rep, mode):
    rng = random.Random(seed("valid", rep, s.tag, mode, "positions"))
    x = list(BASE)
    rng.shuffle(x)
    seq = [x[i:] + x[:i] for i in range(len(x))]
    seq += [list(reversed(v)) for v in seq]
    rng.shuffle(seq)
    return seq


def plan(rep):
    batches = {3: (2, 15, 16, 17, 32, 33), 4: (1, 2, 4, 8, 9, 12, 15, 16, 17, 32, 33, 40)}
    shapes = [Shape(b, c, k, c // 64)
              for c in (1344, 2688) for k in (3, 4) for b in batches[k]]
    random.Random(seed("valid", rep, "order")).shuffle(shapes)
    for s in shapes:
        sd = seed("valid", rep, s.tag, "input")
        wd = seed("valid", rep, s._replace(b=0).tag, "weight")
        rng = random.Random(seed("valid", rep, s.tag, "init"))
        methods = list(BASE)
        modes = ["graph12", "sync"]
        rng.shuffle(methods)
        rng.shuffle(modes)
        yield s, sd, wd, methods, modes


def measure(rep, out):
    import torch
    import fused
    import mech
    import run_probe as helpers

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Make exactly one allocated BF16 CUDA device visible.")
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    helpers.NS.update(graph12=120, sync=24)
    with torch.inference_mode(), out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("session B C K H mode round position method event_us wall_us".split())
        for s, sd, wd, methods, modes in plan(rep):
            tok, initial, w = helpers.inputs(s, "cuda", torch.bfloat16, sd, wd)
            ops = {m: fused.make(s, w, m == "projected") for m in methods if m in BASE[:2]}
            ops.update({m: mech.make(s, w, m) for m in methods if m in BASE[2:]})
            helpers.validate(s, w, tok, initial, ops)
            graphs = {m: helpers.capture(ops[m], tok, initial, 12) for m in methods}
            for mode in modes:
                for j, order in enumerate(orders(s, rep, mode)):
                    for i, m in enumerate(order):
                        event, wall = helpers.timed(mode, ops[m], tok, initial,
                                                   graphs[m] if mode == "graph12" else None)
                        writer.writerow([rep, s.b, s.c, s.k, s.c // s.g, mode, j, i, m, event, wall])
            f.flush()
            del graphs, ops, tok, initial, w


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=int, choices=range(1, 6))
    p.add_argument("--output", type=Path, help="Enable GPU timing and create this new CSV.")
    args = p.parse_args()
    if args.output is None:
        print("B C K G input_seed weight_seed mode_order")
        for s, sd, wd, _, modes in plan(args.session):
            print(*s, sd, wd, *modes)
    else:
        measure(args.session, args.output)


if __name__ == "__main__":
    main()
