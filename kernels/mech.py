"""Matched interventions on the unmodified Cache68 fused kernels.

d and p denote direct history and projected state. Only the split intervention
changes the arithmetic order. Hardware counts below describe compiled kernels,
not dynamic instruction counts or achieved occupancy.
"""
import hashlib
import re

import torch

import fused

triton = fused.triton
NAMES = ('d_split', 'd_late', 'p_late', 'd_split_late',
         'd_t32', 'p_t32', 'd_w4', 'p_w4', 'd_t32w4', 'p_t32w4')


if triton is not None:
    import triton.language as tl

    @triton.jit
    def _independent_dot(a, w):
        # An opaque FP32 identity stops the TTIR dot+add combine from making
        # the previous tap's result an MMA accumulator again. The final
        # instruction schedule is compiler dependent. No memory round trip.
        z = tl.dot(a, w, out_dtype=tl.float32)
        return tl.inline_asm_elementwise(
            "mov.f32 $0, $1;", constraints="=f,f", args=[z],
            dtype=tl.float32, is_pure=True, pack=1)

    @triton.jit
    def _changed(X, W, S, Y, B: tl.constexpr, C: tl.constexpr,
                 K: tl.constexpr, H: tl.constexpr, PROJECTED: tl.constexpr,
                 TILE: tl.constexpr, SPLIT: tl.constexpr, LATE: tl.constexpr):
        g = tl.program_id(0)
        rows = tl.program_id(1) * TILE + tl.arange(0, TILE)
        cols = tl.arange(0, H)
        pos = rows[:, None] * C + g * H + cols[None, :]
        valid = rows[:, None] < B
        wpos = g * K * H * H + cols[:, None] * H + cols[None, :]
        x = tl.load(X + pos, mask=valid, other=0.0)
        updates = ()
        if PROJECTED:
            # p_late only. Keep all future contributions in registers
            # until every read of the previous projected state has finished.
            due = tl.load(S + pos, mask=valid, other=0.0).to(tl.float32)
            now = tl.load(W + wpos + (K - 1) * H * H)
            y = tl.dot(x, now, out_dtype=tl.float32) + due
            tl.store(Y + pos, y, mask=valid)
            for lag in tl.static_range(1, K):
                tap = tl.load(W + wpos + (K - 1 - lag) * H * H)
                value = tl.dot(x, tap, out_dtype=tl.float32)
                if lag < K - 1:
                    pending = tl.load(S + lag * B * C + pos,
                                      mask=valid, other=0.0)
                    value += pending.to(tl.float32)
                updates = updates + (value,)
        else:
            acc = tl.zeros((TILE, H), dtype=tl.float32)
            terms = ()
            for j in tl.static_range(0, K - 1):
                past = tl.load(S + j * B * C + pos, mask=valid, other=0.0)
                tap = tl.load(W + wpos + j * H * H)
                if SPLIT:
                    terms = terms + (_independent_dot(past, tap),)
                else:
                    acc = tl.dot(past, tap, acc, out_dtype=tl.float32)
                if j > 0:
                    if LATE:
                        updates = updates + (past,)
                    else:
                        tl.debug_barrier()
                        tl.store(S + (j - 1) * B * C + pos, past, mask=valid)
            now = tl.load(W + wpos + (K - 1) * H * H)
            if SPLIT:
                terms = terms + (_independent_dot(x, now),)
                y = terms[0]
                for j in tl.static_range(1, K):
                    y += terms[j]
            else:
                y = tl.dot(x, now, acc, out_dtype=tl.float32)
            tl.store(Y + pos, y, mask=valid)
            if LATE:
                updates = updates + (x,)
            else:
                tl.debug_barrier()
                tl.store(S + (K - 2) * B * C + pos, x, mask=valid)
        if LATE:
            # Each CTA exclusively owns its (group, batch tile) in every slot.
            # Keep a CTA barrier so reads may use a different layout from writes.
            tl.debug_barrier()
            for slot in tl.static_range(0, K - 1):
                tl.store(S + slot * B * C + pos, updates[slot], mask=valid)


class _Geometry(fused._Fused):
    def step(self, x):
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        fused._step[self.grid](x, self.w, self.state, y, self.b, self.c, self.k,
                               self.h, self.projected, self.tile, num_warps=self.warps)
        return y


class _Schedule(fused._Fused):
    def step(self, x):
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        _changed[self.grid](x, self.w, self.state, y, self.b, self.c, self.k,
                            self.h, self.projected, 16, self.split, self.late,
                            num_warps=self.warps)
        return y


def make(s, w, name):
    if name not in NAMES:
        raise ValueError(name)
    if triton is None:
        raise RuntimeError('The mechanism panel needs Triton.')
    schedule = 'late' in name or 'split' in name
    cls = _Schedule if schedule else _Geometry
    op = cls(s, w, name.startswith('p_'))
    op.tile = 32 if 't32' in name else 16
    op.grid = (s.g if hasattr(s, 'g') else s[3], triton.cdiv(op.b, op.tile))
    if 'w4' in name:
        op.warps = 4
    op.split = 'split' in name
    op.late = 'late' in name
    return op


def inspect_kernel(op, x, save_cubin=None):
    """Launch once outside timing, then reset before the scored sequence.

    Accepts fused.make(...) as well as mech.make(...). Stored FP32 output
    additions, register pressure and compiler-inserted barriers can all change
    together. PTX counts alone cannot isolate runtime stalls.
    """
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    tile = getattr(op, 'tile', 16)
    args = (x, op.w, op.state, y, op.b, op.c, op.k, op.h, op.projected, tile)
    if isinstance(op, _Schedule):
        kernel = _changed[op.grid](*args, op.split, op.late, num_warps=op.warps)
    else:
        kernel = fused._step[op.grid](*args, num_warps=op.warps)
    ptx = kernel.asm.get('ptx', '')
    if save_cubin is not None:save_cubin.write_bytes(kernel.asm['cubin'])
    if isinstance(ptx, bytes):
        ptx = ptx.decode('utf8', errors='replace')
    code = re.sub(r'//[^\n]*', '', ptx)
    def count(pattern):
        return len(re.findall(pattern, code))
    return dict(tile=tile, warps=op.warps, ctas=op.grid[0]*op.grid[1],
                n_regs=getattr(kernel, 'n_regs', None),
                n_spills=getattr(kernel, 'n_spills', None),
                shared_bytes=getattr(kernel.metadata, 'shared', None),
                ptx_mma=count(r'\b(?:mma\.sync|wgmma\.mma_async)\.'),
                ptx_bar=count(r'\b(?:bar|barrier)(?:\.cta)?\.sync\b'),
                ptx_ld_global=count(r'\bld\.global\b'),
                ptx_st_global=count(r'\bst\.global\b'),
                ptx_add_f32=count(r'\badd(?:\.[a-z0-9_]+)*\.f32\b'),
                ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest())
