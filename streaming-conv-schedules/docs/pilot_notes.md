# Implementations and provenance

## Pilot and reference calculation

The schedule study compares the direct history D and the projected state P of a streaming grouped convolution. Equations (1) and (2) represent the same filter in exact arithmetic. Section II-A credits the earlier projection-caching study for the recurrence and identifies the adapted PyTorch pilot control. The narrow question here is how a schedule changes kernel rankings and the gains possible from switching.

The pilot measured two single-launch Triton implementations on matching inputs. The [data export](data.md) retains all 9,520 D/P pilot rounds. The separate PyTorch control from the pilot does not enter the selection rule, the timing tables, the figures or the switching bound. Its source and timings are excluded from this public release. No earlier benchmark measurements enter these files.

[check_state.py](../reference/check_state.py) is an independent CPU implementation for checking Eq. (2). It arranges slots by time to output and computes all taps with one batched product. It updates the block of pending contributions together. It is a numerical example, separate from the timed GPU kernels and the original circular pilot adapter.

Run this optional check from the repository root with a CPU build of PyTorch supporting BF16. The check was tested with PyTorch 2.8.0 on CPU.

```bash
python -B reference/check_state.py --session 1
python -B reference/check_state.py
```

The first command uses one set of seeds. The second runs all five. Each set covers 68 shapes and 1,224 outputs. The program replays the shared prefix, checks the outputs and pending slots against independent FP32 convolution on the same quantized operands and verifies that zero continuation empties the state. It checks 16 inputs followed by K − 1 zeros for each shape. The tolerances are 0.02 for relative L2 and 0.03 for peak absolute error divided by reference peak, with denominators floored at 1e−12. CPU and GPU generators can produce different values from the same seed. Only the archived GPU [error records](../data/numerical_errors.csv) support the paper's numerical maxima.

## Schedule key

The measured kernel files are [fused.py](../kernels/fused.py), [mech.py](../kernels/mech.py) and [mask.py](../kernels/mask.py). File digests in [settings.json](../data/settings.json) match the corresponding sources used in the study. The row ablation in Section IV-A alone takes a runtime limit. In Section IV-B all candidates and held-out runs use a compile-time bound.

| Methods | Entry point | Tile rows | Warps at H = 64 | State writes |
|---|---|---:|---:|---|
| direct, projected | fused._step | 16 | 2 | Original |
| d_t32, p_t32 | fused._step | 32 | 2 | Original |
| d_w4, p_w4 | fused._step | 16 | 4 | Original |
| d_t32w4, p_t32w4 | fused._step | 32 | 4 | Original |
| d_late, p_late | mech._changed | 16 | 2 | Deferred |
| d_mask, p_mask | mask._dynamic | 16 | 2 | Original |

At H = 32 the default warp count is one. The warp-count intervention sets four warps. The source contains independent-product variants that did not enter the five-schedule search. The selected pair was `d_w4` and `p_late` in every fold. The final six methods include the original pair, both four-warp variants and both deferred-write variants.

See [GPU experiments](gpu.md) for the grid, specialization flags, and the distinction between the recorded kernels and portable launchers.
