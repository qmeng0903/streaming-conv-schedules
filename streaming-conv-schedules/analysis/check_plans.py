"""Check archived launch positions and inputs without importing GPU libraries."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kernels"))
from run_final import orders, plan


def data(name):
    with (ROOT / "data" / name).open(newline="", encoding="ascii") as f:
        yield from csv.DictReader(f)


def shape(row):
    return tuple(int(row[key]) for key in ("session", "B", "C", "K", "H"))


def seeds(row):
    return int(row["input_seed"]), int(row["weight_seed"])


def main():
    final = {}
    expected_order = {}
    for session in range(1, 6):
        for s, sd, wd, methods, modes in plan(session):
            key = session, s.b, s.c, s.k, s.c // s.g
            final[key] = sd, wd
            for mode in modes:
                for rd, sequence in enumerate(orders(s, session, mode)):
                    for pos, method in enumerate(sequence):
                        expected_order[key, mode, rd, pos] = method
    if len(final) != 180 or len(expected_order) != 25920:
        raise ValueError("Bad final-panel plan")
    mode_order = {}
    for r in data("latency_rounds.csv"):
        if r["panel"] == "final":
            key = shape(r)
            mode_order.setdefault(key, {})[r["mode"]] = True
            item = (key, r["mode"], int(r["round"]), int(r["position"]))
            if expected_order.pop(item) != r["method"]:
                raise ValueError(f"Incorrect placement for {item}")
    if expected_order:
        raise ValueError("Incomplete final round export")
    for session in range(1, 6):
        for s, _, _, _, modes in plan(session):
            key = session, s.b, s.c, s.k, s.c // s.g
            if list(mode_order[key]) != modes:
                raise ValueError(f"Unexpected timing mode order at {key}")
    probe = {shape(r): seeds(r) for r in data("probe_order.csv")}
    if len(probe) != 1080:
        raise ValueError("Bad row-bound plan")
    for row in data("numerical_errors.csv"):
        if row["panel"] in ("row", "final"):
            cases = probe if row["panel"] == "row" else final
            if cases.pop(shape(row)) != seeds(row):
                raise ValueError("Seed discrepancy")
    if probe or final:
        raise ValueError("Missing case in numerical records")
    print("Checked 1,080 row-bound and 180 final seed pairs, plus 25,920 final placements.")


if __name__ == "__main__":
    main()
