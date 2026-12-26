# GPU kernel rankings in streaming grouped convolution

Reproduction materials for **Why GPU Kernel Rankings Reverse in Streaming Grouped Convolution**.

A streaming convolution can keep past inputs (**D**, direct history) or contributions to future outputs (**P**, projected state). On one NVIDIA H800, both kernels became faster after tuning. Their ranking reversed on all 24 held-out four-tap shapes under CUDA graph replay, using the median paired gain across five sessions per shape.

![Graph replay results for twelve batch sizes. The original pair favors projected state and the tuned pair favors direct history.](docs/reversals.svg)

Positive values mean P is faster. Each marker pools ten comparisons across two channel counts. The 24-shape result is computed separately for each channel count. At 17 of the 24 shapes, the ranking reversed in **every** session.

## Reproduce the results

Download or clone the full repository. From its root, run the following command with **Python 3.10 or newer**. The analysis uses only the Python standard library and the included records. It runs offline on a CPU.

```bash
python -B verify.py
```

The last line should read `All archived-data checks passed.` The verifier checks the file manifest and kernel digests, checks launch plans, runs four analyses and regenerates the chart in memory. It leaves the data untouched.

| Question | Run from the repository root | Expected result |
|---|---|---|
| How do tile height and warp count interact? What happens on new shapes? | `python -B analysis/paper_results.py` | [Table I and values for Figs. 1–3](expected/paper_expected.txt) |
| Does the row mask reverse the ranking? How sensitive are the bounds to resampling? | `python -B analysis/analyze.py` | [Section IV-A and Table III](expected/expected.txt) |
| Which schedules were selected? What changes with session means? | `python -B analysis/latency_sensitivity.py` | [Tables II–III and sensitivity analysis](expected/latency_expected.txt) |
| Do launch seeds and method positions agree with the archive? | `python -B analysis/check_plans.py` | [Launch plan checks](expected/plan_expected.txt) |
| How large were the recorded errors? What clocks and activity were observed? | `python -B analysis/validation.py` | [Section II-B](expected/validation_expected.txt) |

## Reading the results

- **Row bound.** For the eight three-tap shapes where the rules differed, P won all 40 matched observations with a compile-time bound. D won all 40 with a runtime limit. Both schedule selection and the held-out tests used the compile-time bound.
- **Selection.** Across 36 held-out shapes and five sessions, the rule chose a fastest kernel in 172 of 180 graph-replay observations before tuning and 40 afterward, including ties. Its excess over the sum of paired minima rose from 0.017% to 9.52%.
- **Switching.** On the four held-out layers, the estimated saving from cost-free switching was zero after tuning under graph replay. Wider batch ranges can change the result. With synchronized wall timing and arithmetic means, one tuned layer gave a 2.28% bound. The two timing protocols measure different quantities.

See the [timing estimators](docs/latency_notes.md), [data dictionary](docs/data.md) and [numerical validation and monitoring](docs/validation_notes.md) for the precise scope of each comparison.

## Code and data

The [Triton kernels](kernels/) implement both representations for this study. The five experiment panels contribute 133,000 D/P timing rows. All inputs and weights were synthetic. All performance data here were collected for the schedule study. The projected-state recurrence follows the earlier work credited in Section II-A of the paper. The separate pilot control and earlier implementation are outside this public dataset. [Implementation notes](docs/pilot_notes.md) explain the boundary.

**Optional CPU check.** With PyTorch supporting CPU BF16, run `python -B reference/check_state.py --session 1`. Omit the flag to check all five seed sets. This independent example checks the recurrence against FP32 convolution. It produced none of the reported GPU timings or error statistics.

**Optional GPU runs.** See [GPU experiments](docs/gpu.md) for the recorded environment, exact specialization settings and launchers for the row-bound and final panels. The CPU workflow above does not launch GPU jobs.

To regenerate the preview in a new file, run `python -B analysis/plot_reversals.py --output preview.svg`. The chart uses the graph-replay records behind Fig. 2.

## Referencing this artifact

Use the paper title above and the repository URL with the exact release tag or commit you used. The results are operator-level measurements from a single GPU. They do not estimate an end-to-end model speedup.
