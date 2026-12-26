# Numerical validation and GPU monitoring

Run `python -B analysis/validation.py` with Python 3.10 or newer. The script reads the three validation and telemetry files in `data/` and checks the per-session monitoring summaries. Its output should match `expected/validation_expected.txt`. This reanalysis uses recorded errors and telemetry and requires only the Python standard library. It does not rerun the GPU experiment.

## Accuracy in Section II-B

Each row of `numerical_errors.csv` gives one shape in one session. The columns B, C, K and H denote batch size, channel count, tap count and channels per group. Session indices restart in each panel. The four evaluations cover 270 transfer shapes, 69 schedule shapes, 216 row-bound shapes and 36 final shapes, each in five sessions. The transfer subset comprises the three new channel counts 896, 1792 and 3584. The pilot and two additional diagnostic variants with independent products are outside the reported D/P error comparison.

The generator sampled the input history and 16 tokens from a standard normal distribution. It divided standard normal weights by the square root of KH, giving variance 1/(KH) before rounding. All draws used FP32 on the GPU and were cast to BF16. The weight generator used `weight_seed`, then the generator was reset with `input_seed + 1` for the history and tokens. D copied the K − 1 past inputs. Each P kernel replayed them chronologically from zero, rounding its state to BF16 on each write. The reference converted the same BF16 operands to FP32 and summed the tap products in chronological order. TF32 was disabled.

The validator processed 16 tokens followed by K − 1 zero inputs. At each step it compared the complete B-by-C output with the reference using

    norm(Y - Yref, 2) / max(norm(Yref, 2), 1e-12)

Here the norm is Euclidean over all entries. Each method column stores the maximum of these ratios across the sequence, as a fraction. Blank cells identify unmeasured variants. The script multiplies by 100 and takes the largest recorded error per form across the listed schedules in each case. The final medians summarize those case maxima. The two original kernels and their tuned counterparts have matching per-case maxima within each form. These data establish neither per-token error distributions nor end-to-end model accuracy.

## Operating conditions in Section II-B

The launcher waited for four consecutive idle checks spaced three seconds apart. Each required no visible compute process, at most 5% GPU utilization and at most 256 MiB of used GPU memory. The launcher applied no clock lock. A competing compute process detected during a run caused that attempt to be set aside and retried.

The 25 accepted sessions used the same physical H800. For each, the monitoring window begins at the recorded start of the first case and ends at the last case's end. It includes case setup, compilation and validation as well as timing. The transfer processes also ran 144 boundary and anchor cases per session, so their monitoring windows cover 414 cases each. The pilot monitoring covers the five graph-replay sessions. Startup and shutdown outside these windows, smoke tests and unrelated runs are excluded.

`gpu_telemetry.csv` lists every NVML sample in these windows. The elapsed time in microseconds is relative to the first case start. Graphics and memory clocks are the NVML clock domains 0 and 2. Domain 0 is the graphics clock, distinct from the SM domain 1. The launcher recorded compute process lists. The CSV retains only the benchmark-presence flag and count of other compute processes. The per-session metadata and summaries are in `gpu_telemetry_summary.csv`. The cases and span columns come from case boundaries. Gaps are differences between consecutive sample times within a session. The clocks describe sampled operating conditions. Polling at approximately 250 ms cannot exclude shorter clock changes or interference.
