"""Optional, matched single-launch Triton controls for the Cache68 experiment.

One CTA owns a disjoint (group, batch tile) for every state slot. Each path
uses K BF16 dot products with FP32 accumulation, the same packed weights and
one BF16 state allocation. Input/output are independent contiguous [B,C].
The step interface assumes a contiguous input on the weights' CUDA device.
"""
import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:
    triton = None


if triton is not None:
    @triton.jit
    def _step(X, W, S, Y, B: tl.constexpr, C: tl.constexpr,
              K: tl.constexpr, H: tl.constexpr, PROJECTED: tl.constexpr,
              TILE: tl.constexpr):
        g = tl.program_id(0)
        rows = tl.program_id(1) * TILE + tl.arange(0, TILE)
        cols = tl.arange(0, H)
        pos = rows[:, None] * C + g * H + cols[None, :]
        valid = rows[:, None] < B
        # [group, chronological tap, input channel, output channel]
        wpos = g * K * H * H + cols[:, None] * H + cols[None, :]
        x = tl.load(X + pos, mask=valid, other=0.0)
        if PROJECTED:
            # S[0] is due now. S[j] is due j steps from now.
            due = tl.load(S + pos, mask=valid, other=0.0).to(tl.float32)
            now = tl.load(W + wpos + (K - 1) * H * H)
            y = tl.dot(x, now, out_dtype=tl.float32) + due
            tl.store(Y + pos, y, mask=valid)
            for lag in tl.static_range(1, K):
                tap = tl.load(W + wpos + (K - 1 - lag) * H * H)
                next_value = tl.dot(x, tap, out_dtype=tl.float32)
                if lag < K - 1:
                    pending = tl.load(S + lag * B * C + pos,
                                      mask=valid, other=0.0)
                    next_value += pending.to(tl.float32)
                # Finish all reads of the consumed slot before overwriting it.
                tl.debug_barrier()
                tl.store(S + (lag - 1) * B * C + pos, next_value, mask=valid)
        else:
            # Raw history is stored in chronological order. Shift to lower
            # slots as they are consumed, then append today's input.
            acc = tl.zeros((TILE, H), dtype=tl.float32)
            for j in tl.static_range(0, K - 1):
                past = tl.load(S + j * B * C + pos, mask=valid, other=0.0)
                tap = tl.load(W + wpos + j * H * H)
                acc = tl.dot(past, tap, acc, out_dtype=tl.float32)
                if j > 0:
                    tl.debug_barrier()
                    tl.store(S + (j - 1) * B * C + pos, past, mask=valid)
            now = tl.load(W + wpos + (K - 1) * H * H)
            y = tl.dot(x, now, acc, out_dtype=tl.float32)
            tl.store(Y + pos, y, mask=valid)
            tl.debug_barrier()
            tl.store(S + (K - 2) * B * C + pos, x, mask=valid)


class _Fused:
    def __init__(self, shape, w, projected):
        b, c, k, g = shape
        h = c // g
        if (b < 1 or c != g * h or h not in (32, 64) or k not in (2, 3, 4)
                or tuple(w.shape) != (c, h, k) or w.dtype != torch.bfloat16
                or not w.is_cuda):
            raise ValueError('Expected Cache68 CUDA BF16 weights [C,H,K]')
        self.b, self.c, self.k, self.h = b, c, k, h
        self.projected = bool(projected)
        self.w = w.detach().reshape(g, h, h, k).permute(0, 3, 2, 1).contiguous()
        self.state = w.new_zeros((k - 1, b, c))
        self.state_bytes = self.state.numel() * self.state.element_size()
        self.packed_bytes = self.w.numel() * self.w.element_size()
        self.grid = (g, triton.cdiv(b, 16))
        self.warps = 1 if h == 32 else 2

    def reset(self, initial):
        if (tuple(initial.shape) != (self.b, self.c, self.k - 1)
                or initial.device != self.w.device or initial.dtype != self.w.dtype):
            raise ValueError('Expected chronological BF16 prefix [B,C,K-1]')
        if self.projected:
            self.state.zero_()
            for token in initial.unbind(-1):
                self.step(token.contiguous())
        else:
            self.state.copy_(initial.permute(2, 0, 1))

    def step(self, x):
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        _step[self.grid](x, self.w, self.state, y, self.b, self.c, self.k,
                         self.h, self.projected, 16, num_warps=self.warps)
        return y


def make(s, w, projected):
    if triton is None:
        raise RuntimeError('Optional fused controls require Triton.')
    return _Fused(s, w, projected)
