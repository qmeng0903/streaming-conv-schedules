# Optional GPU experiments

All headline statistics can be recomputed with `python -B verify.py` on a CPU. The following commands are for new timings on an allocated GPU. They write new files and never replace the archived data.

## Environment and scope

The recorded environment used an NVIDIA H800, Python 3.12.3, PyTorch 2.12.1+cu130, CUDA 13.0 and Triton 3.7.1. Consult [settings.json](../data/settings.json) for the driver, precision controls and original source digests. Select one available NVIDIA GPU with native BF16 support and use an environment compatible with the GPU and its driver. Use the same physical card throughout. The launchers require exactly one visible device and use local device index 0.

The portable launchers cover the row-bound panel and the final panel. Other panels are supplied as archived observations for offline analysis. The launchers use the measured kernels. They omit site-specific allocation and monitoring, so check for competing activity separately. They have been checked for input and order consistency on CPU. The GPU timing paths of these portable launchers have not been re-benchmarked. Timing can vary with hardware, compiler version, load and clock behavior.

## Specialization and state

The grid is `(C // H, ceil(B / TILE))`. Each block owns one group and a tile of rows. B, C, K, H, PROJECTED and TILE are compile-time constants. In the deferred-write case, SPLIT is false and LATE is true. No custom alignment override, autotuning or explicit stage count is supplied.

The standard predicate in `fused._step` is `rows[:, None] < B`. The intervention in `mask._dynamic` uses `rows[:, None] < limit` with the same value passed as an integer under `@triton.jit(do_not_specialize=["limit"])`. The state stride still uses B × C. The number of valid rows stays the same.

Both kernels share weights and a chronological nonzero prefix. D copies it. P starts at zero and replays each input, rounding the updated slots to BF16 on every write. Validation and capture precede measurement. Warm-up uses 24 steps for graph replay and 16 for synchronized timing. State is restored before each measured round.

## Launch from the repository root

Print the first final-session plan without PyTorch, Triton or GPU access.

```bash
python -B kernels/run_final.py 1
```

For new measurements, run the following in a Linux shell after device allocation. Use a new output directory for each replication. Omit the launcher for any panel you do not need. Each invocation uses a fresh process. Existing output files are protected against overwriting.

```bash
unset CUDA_LAUNCH_BLOCKING TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results
for i in 1 2 3 4 5
do
    python -B kernels/run_probe.py "$i" --output "results/probe_$i.csv" || exit 1
    python -B kernels/run_final.py "$i" --output "results/final_$i.csv" || exit 1
done
python -B analysis/analyze.py results/probe_{1..5}.csv
```

The final command uses Bash brace expansion to read all five probe sessions. It prints the row-bound comparison only. The probe uses eight rounds per method and shape, with ten replays of a 12-step graph per round. The final panel uses 12 rounds per method and protocol. For new final-panel CSVs, select `event_us` for `graph12` and `wall_us` for `sync`. Each field is already divided by the number of timed steps. New final runs are separate from the archived analysis. See [timing estimators](latency_notes.md) for the downstream calculations.
