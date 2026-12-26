# Measurement files

All paths below are relative to [data/](../data/). Inputs, histories and weights were generated from synthetic distributions. The files contain measured timings, error statistics, sampling conditions and reproducible seed values. There are no input corpora or model checkpoints.

## Timings

| File | Panel | Shapes | Methods | Rounds | Timed steps per round | Rows across five sessions |
|---|---|---:|---:|---:|---:|---:|
| pilot_transfer_rounds.csv | pilot | 68 | 2 | 14 | 108 | 9,520 |
| pilot_transfer_rounds.csv | transfer | 270 | 2 | 8 | 120 | 21,600 |
| latency_rounds.csv | diagnostic | 69 | 10 | 12 | 120 | 41,400 |
| latency_rounds.csv | row | 216 | 4 | 8 | 120 | 34,560 |
| latency_rounds.csv | final, graph12 | 36 | 6 | 12 | 120 | 12,960 |
| latency_rounds.csv | final, sync | 36 | 6 | 12 | 24 | 12,960 |

Each row describes one method during one timing round. In the first five rows of this table the timing mode is `graph12`. A graph replay advances 12 steps. The last row uses a separate synchronized protocol. The files have disjoint panels. No extra export is needed for resampling.

| Field | Meaning |
|---|---|
| panel | Experiment group. The diagnostic panel is called schedule in the validation files. |
| mode | CUDA event interval for `graph12`, wall-clock interval with synchronization after each call for `sync`. |
| session | Independent process, indexed from 1 to 5 within a panel. |
| K, C, H, B | Taps, total channels, channels per group and batch size. The number of groups is G = C/H. |
| round, position | Zero-based round and method position. Original positions can have gaps where unrelated controls were omitted. |
| method | D and P are named `direct` and `projected`. See the [schedule key](pilot_notes.md) for variants. |
| step_us | Measured round time in microseconds divided by the number of timed steps. A single row averages multiple calls. |

The transfer panel uses C = 896, 1792 and 3584. The rule and pilot summaries use the D/P kernels only. The pilot's auxiliary PyTorch control and the two separate-product variants in the diagnostic runs are outside the comparison. All rounds for the included methods are retained, including the long synchronized round described in the [estimator notes](latency_notes.md).

## Validation and launch plans

| File | Contents |
|---|---|
| numerical_errors.csv | 2,955 shape-session records with maximum relative L2 error by method, in fractional units. Blank means the method was not tested for that case. |
| gpu_telemetry.csv | 3,476 polls, with relative sample times, GPU clocks, temperatures and process counts or flags. |
| gpu_telemetry_summary.csv | Per-session counts, sampling spans, clock ranges and operating conditions for 25 sessions. |
| pilot_shapes.csv | The 68 pilot shapes and five pairs of random seeds. |
| probe_order.csv | Shape order and random seeds for the 216 row-bound shapes in each of five sessions. |
| settings.json | Hardware family, recorded software versions, arithmetic settings, round lengths and SHA-256 digests for the three supplied Triton sources. |

The transfer monitoring windows include the 144 additional boundary and anchor cases in each original process. This explains why the monitoring summary lists 414 cases while 270 shapes enter the transfer comparison. Each timing and validation panel has its own session numbering. See [validation notes](validation_notes.md) for the reference calculation.
