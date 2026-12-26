"""Check Eqs. (1) and (2) on the pilot shapes using only CPU tensors.

This transparent implementation keeps the slots in due-time order. It is
written for validation and was never used for any timed panel.
"""
import argparse
import csv
import math
from pathlib import Path

import torch

SHAPES = Path(__file__).resolve().parents[1] / "data" / "pilot_shapes.csv"


class DueOrder:
    """Project all taps as one batched product and advance slots as a block."""

    def __init__(self, weights, batch, groups):
        channels, width, taps = weights.shape
        self.groups = groups
        self.width = width
        self.taps = taps
        # The raw filter has dimensions (group, output, input, chronological tap).
        # Reverse the taps so that the first output is due immediately.
        filters = weights.reshape(groups, width, width, taps)
        self.bank = filters.permute(0, 2, 3, 1).flip(2).reshape(groups, width, taps * width)
        self.due = weights.new_zeros((taps - 1, groups, batch, width))

    def advance(self, sample):
        x = sample.reshape(-1, self.groups, self.width).transpose(0, 1)
        block = torch.bmm(x, self.bank)
        products = block.unflatten(-1, (self.taps, self.width)).movedim(2, 0)
        # Lower slots move one step closer. The last slot has no older term.
        products[:-1].add_(self.due)
        self.due = products[1:].clone()
        return products[0]


def convolution(history, weights):
    """Independent FP32 sum over a chronological history of grouped inputs."""
    groups, width, _, taps = weights.shape
    output = history[0].new_zeros((groups, history[0].size(1), width))
    for lag in range(taps):
        output += torch.bmm(history[lag], weights[:, :, :, lag].transpose(1, 2))
    return output


def compare(actual, expected):
    delta = actual.float() - expected
    l2 = delta.norm().item() / max(expected.norm().item(), 1e-12)
    peak = delta.abs().amax().item() / max(expected.abs().amax().item(), 1e-12)
    if not (l2 <= 0.02 and peak <= 0.03):
        raise ArithmeticError(f"State check failed: relative L2={l2}, peak ratio={peak}")
    return l2


def check(row, session):
    batch, channels, taps, groups, width = [int(row[k]) for k in ("B", "C", "K", "G", "H")]
    if channels != groups * width or taps not in (2, 3, 4):
        raise ValueError("Invalid shape")
    rng = torch.Generator(device="cpu")

    def sample(*dims):
        return torch.randn(*dims, dtype=torch.float32, generator=rng, device="cpu")

    rng.manual_seed(int(row[f"weight_seed_{session}"]))
    raw = sample(channels, width, taps) / math.sqrt(taps * width)
    weights = raw.bfloat16()
    reference = weights.float().reshape(groups, width, width, taps)
    rng.manual_seed(int(row[f"input_seed_{session}"]) + 1)
    prefix = sample(batch, channels, taps - 1).bfloat16().movedim(-1, 0)
    inputs = sample(16, batch, channels).bfloat16()
    zeros = inputs.new_zeros((taps - 1, batch, channels))
    model = DueOrder(weights, batch, groups)

    def grouped(x):
        return x.float().reshape(batch, groups, width).transpose(0, 1)

    history = [grouped(x) for x in prefix]
    for previous in prefix:
        model.advance(previous)
    blank = grouped(zeros[0])

    def check_pending():
        # Under zero continuation each future output equals a stored slot.
        window = history + [blank] * (taps - 1)
        for index, slot in enumerate(model.due):
            compare(slot, convolution(window[index:index + taps], reference))

    check_pending()
    worst = 0.0
    for x in torch.cat((inputs, zeros)):
        target = convolution(history + [grouped(x)], reference)
        worst = max(worst, compare(model.advance(x), target))
        history = history[1:] + [grouped(x)]
        check_pending()
    if torch.count_nonzero(model.due).item() or torch.count_nonzero(model.advance(zeros[0])).item():
        raise ArithmeticError("The state failed to flush.")
    return len(inputs) + len(zeros), worst


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=int, choices=range(1, 6), help="Default: check all five seed sets.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with SHAPES.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 68 or len({tuple(row[c] for c in ("B", "C", "K", "H")) for row in rows}) != 68:
        raise ValueError("Expected 68 distinct pilot shapes")
    for session in ([args.session] if args.session else range(1, 6)):
        checks = [check(row, session) for row in rows]
        steps = sum(n for n, _ in checks)
        if steps != 1224:
            raise ValueError("Sequence length mismatch")
        print(f"Seed set {session}: {len(rows)} shapes, {steps} outputs, pending states and flush passed. "
              f"Maximum relative L2 for the CPU reference: {max(v for _, v in checks):.6%}")


if __name__ == "__main__":
    main()
