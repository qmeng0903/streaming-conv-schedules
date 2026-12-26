"""Single intervention: row predicate bound is runtime i32, all strides remain compile-time."""
import torch, fused, triton
import triton.language as tl
if triton is not None:
    @triton.jit(do_not_specialize=["limit"])
    def _dynamic(X, W, S, Y, limit, B: tl.constexpr, C: tl.constexpr,
              K: tl.constexpr, H: tl.constexpr, PROJECTED: tl.constexpr,
              TILE: tl.constexpr):
        g = tl.program_id(0)
        rows = tl.program_id(1) * TILE + tl.arange(0, TILE)
        cols = tl.arange(0, H)
        pos = rows[:, None] * C + g * H + cols[None, :]
        valid = rows[:, None] < limit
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


class Dynamic(fused._Fused):
    def step(self,x):
        y=torch.empty_like(x,memory_format=torch.contiguous_format)
        _dynamic[self.grid](x,self.w,self.state,y,self.b,self.b,self.c,self.k,
                            self.h,self.projected,16,num_warps=self.warps)
        return y
