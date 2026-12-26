"""Recompute the numerical and monitoring summaries in Section II-B, Python 3.10+."""
from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "data"
CASES = dict(pilot=68, transfer=414, schedule=69, row=216, final=36)
PANELS = dict(transfer=270, schedule=69, row=216, final=36)
VARIANTS = {
    "transfer": (["direct"], ["projected"]),
    "schedule": (["direct", "d_w4", "d_late", "d_t32", "d_t32w4"],
                 ["projected", "p_w4", "p_late", "p_t32", "p_t32w4"]),
    "row": (["direct", "d_mask"], ["projected", "p_mask"]),
    "final": (["direct", "d_w4", "d_late"], ["projected", "p_w4", "p_late"]),
}


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def accuracy():
    """Keep a shape-session as a single observation even with multiple schedules."""
    seen = defaultdict(set)
    errors = defaultdict(list)
    for r in rows("numerical_errors.csv"):
        panel = r["panel"]
        key = panel, int(r["session"])
        shape = tuple(int(r[k]) for k in ("B", "C", "K", "H"))
        assert shape not in seen[key]
        seen[key].add(shape)
        if panel == "transfer":
            assert shape[1] in (896, 1792, 3584)
        direct, projected = VARIANTS[panel]
        measured = {k for k, v in list(r.items())[8:] if v}
        assert measured == set(direct + projected)
        vals = {name: 100 * float(r[name]) for name in measured}  # percent
        assert all(math.isfinite(v) and v >= 0 for v in vals.values())
        errors[panel].append((max(vals[m] for m in direct), max(vals[m] for m in projected)))
        if panel == "final":
            # The original and tuned per-case maxima agree at recorded precision.
            assert vals["direct"] == vals["d_w4"] == errors[panel][-1][0]
            assert vals["projected"] == vals["p_late"] == errors[panel][-1][1]

    assert set(seen) == {(p, s) for p in PANELS for s in range(1, 6)}
    print("Maximum per-step relative L2 error by form (%)")
    print("panel,shape_sessions,D_max,P_max")
    full = []
    for p, n in PANELS.items():
        assert len(seen[p, 1]) == n
        assert all(seen[p, s] == seen[p, 1] for s in range(2, 6))
        d, proj = zip(*errors[p])
        print(f"{p},{len(d)},{max(d):.6f},{max(proj):.6f}")
        full.extend(errors[p])
    d, proj = zip(*full)
    print(f"post-pilot,{len(d)},{max(d):.6f},{max(proj):.6f}")
    d, proj = zip(*errors["final"])
    print(f"Final median of case maxima (%): D={median(d):.6f}, P={median(proj):.6f}")
    print(f"Final cases with a larger maximum for P: {sum(x < y for x, y in errors['final'])}/{len(d)}")


def monitoring():
    polls = defaultdict(list)
    for r in rows("gpu_telemetry.csv"):
        key = r["panel"], int(r["session"])
        polls[key].append({k: int(v) for k, v in r.items() if k != "panel"})
    summary = {}
    for r in rows("gpu_telemetry_summary.csv"):
        key = r["panel"], int(r["session"])
        assert key not in summary
        summary[key] = r
    assert set(polls) == set(summary) == {(p, s) for p in CASES for s in range(1, 6)}
    all_gaps = []
    for key, run in polls.items():
        info = summary[key]
        assert int(info["cases"]) == CASES[key[0]]
        assert len(run) == int(info["samples"])
        assert all(r["sample"] == n for n, r in enumerate(run, 1))
        times = [r["elapsed_us"] for r in run]
        gaps = [b - a for a, b in zip(times, times[1:])]
        assert 0 <= times[0] < times[-1] <= int(info["span_us"]) and min(gaps) > 0
        assert f"{median(gaps)/1000:.3f}" == info["median_gap_ms"]
        all_gaps.extend(gaps)  # no interval crosses a session boundary
        for k in ("graphics", "memory"):
            clocks = [r[k + "_MHz"] for r in run]
            assert min(clocks) == int(info[k + "_min_MHz"])
            assert max(clocks) == int(info[k + "_max_MHz"])
        assert max(r["temp_C"] for r in run) == int(info["max_temp_C"])
        exceptions = sum((r["benchmark_present"], r["other_compute_count"]) != (1, 0)
                         for r in run)
        assert exceptions == int(info["polls_without_sole_benchmark"])

    print("\nNVML monitoring from first case start to last case end")
    print("panel,polls,graphics_min_MHz,graphics_max_MHz,memory_min_MHz,memory_max_MHz,max_temp_C,"
          "benchmark_missing,other_compute_detected")
    for group in (*CASES, "all"):
        data = [r for (p, _), run in polls.items() if group in (p, "all") for r in run]
        g = [r["graphics_MHz"] for r in data]
        m = [r["memory_MHz"] for r in data]
        t = max(r["temp_C"] for r in data)
        absent = sum(r["benchmark_present"] == 0 for r in data)
        other = sum(r["other_compute_count"] > 0 for r in data)
        print(f"{group},{len(g)},{min(g)},{max(g)},{min(m)},{max(m)},{t},{absent},{other}")
    print(f"Median within-session polling gap (ms): {median(all_gaps)/1000:.3f}")


if __name__ == "__main__":
    accuracy()
    monitoring()
