# Sensitivity to the latency estimator

Run `python -B analysis/latency_sensitivity.py` with Python 3.10 or later. The script reads `data/latency_rounds.csv` and prints results to compare with `expected/latency_expected.txt`. It requires only the standard library. No GPU is used.

## What each row measures

The 101,880 rows are per-method, per-round observations from five accepted sessions per panel. Each entry gives microseconds per step. For `graph12` this is the CUDA event interval for ten replays of a 12-step graph divided by 120. For `sync` it is wall time for 24 calls with per-step synchronization divided by 24. Session numbers start at one and are local to a panel. Round and within-round position start at zero. C denotes channels, H channels per group, B batch size, and K taps.

| Panel | Timing | Shapes | Methods | Rounds | Records |
|---|---|---:|---:|---:|---:|
| diagnostic | graph12 | 69 | 10 | 12 | 41,400 |
| row | graph12 | 216 | 4 | 8 | 34,560 |
| final | graph12 | 36 | 6 | 12 | 12,960 |
| final | sync | 36 | 6 | 12 | 12,960 |

The diagnostic panel retains the five schedules for each form. Its original positions can have gaps because two independent-product controls were outside the schedule comparison. Every timing round for the included methods was retained. The independent resampling script reads the 54,120 graph observations for the row and final panels plus the four-tap, H = 64, C = 3584 diagnostic from this same file.

## From rounds to results

1. For each method, shape, session and timing protocol, summarize the rounds by their median (primary) or their arithmetic mean (sensitivity check). The primary measure describes typical round-average latency. Arithmetic means give long rounds their full weight. Neither calculation predicts elapsed time for a workload with an unknown batch mix.
2. In each four-tap, H = 64 diagnostic fold, omit one channel count and minimize the sum over 110 shape-session pairs in the other two counts for each form separately. Both estimators select `d_w4` (16 rows, four warps) and `p_late` (16 rows, two warps, deferred writes). The final analysis always uses those preselected schedules and the original `direct` and `projected` pair. Only `d_mask` and `p_mask` in the row experiment take a runtime row bound.
3. For each final four-tap shape, compare the signs of the five-session median of the paired gain 1 − P/D before and after tuning. Only the within-session statistic changes between analyses. Both give 24 out of 24 reversals under graph replay.
4. Table II counts each of the 180 final shape-session pairs once. For H = 64 the extended rule selects P at four taps or at three taps with B divisible by 16. The oracle minimizes cost within each pair. A hit includes ties. Excess is 100 × (sum of selected costs / sum of oracle costs − 1). The sums model one call per observation. They exclude dispatch and conversion.
5. For each layer and batch, average the five session summaries with equal weights. Apply (5) to the resulting P/D ratios. A bound is zero unless the ratios straddle one. Table III uses graph replay. For each empirical P95, enumerate the 3,125 ordered five-session draws with replacement, applying identical indices across kernels and batches. Recompute the bound and take the 2,969th sorted value. For the separate C = 3584 diagnostic labeled `reselect`, minimize the resampled mean over the five schedules per form and batch within each draw. These percentiles describe sensitivity to the recorded sessions.

## Interpretation

Under graph replay, the tuned rule incurs 9.524% excess with session medians and 9.530% with session means. Tuned D wins all 180 pairs with either statistic. All four tuned bounds remain zero across all session resamples.

With synchronized wall time, tuned D wins 180 pairs by medians and 177 by means. For K = 3 and C = 1344 the tuned bound rises from zero to 2.2751% with means. At B = 2 in session 4, one of twelve D rounds averaged 269.992 μs per step. The other eleven ranged from 28.137 to 28.969 μs. This yields a session median of 28.527 μs and mean of 48.653 μs. The data do not establish the cause of the long round. The script prints both methods’ twelve values in acquisition order.
