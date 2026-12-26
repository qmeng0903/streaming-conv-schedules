"""Sensitivity to within-session latency estimates. Python 3.10+, standard library."""
import csv
import itertools
import math
from collections import defaultdict, namedtuple
from pathlib import Path
from statistics import fmean, median

ROOT = Path(__file__).resolve().parents[1] / "data"
CASE = namedtuple("Case", "k c h b session")
TRAIN_C = (1024, 1792, 3584)
TEST_C = (1344, 2688)
BATCHES = {3: (2, 15, 16, 17, 32, 33), 4: (1, 2, 4, 8, 9, 12, 15, 16, 17, 32, 33, 40)}
SESSIONS = range(1, 6)
D = ("direct", "d_late", "d_t32", "d_w4", "d_t32w4")
P = ("projected", "p_late", "p_t32", "p_w4", "p_t32w4")
# These two pairs were fixed before testing. The fold check never reads the final panel.
PAIRS = {"original": ("direct", "projected"), "tuned": ("d_w4", "p_late")}


def read():
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    with (ROOT / "latency_rounds.csv").open(encoding="ascii", newline="") as f:
        for r in csv.DictReader(f):
            case = CASE(*(int(r[x]) for x in ("K", "C", "H", "B", "session")))
            values = groups[r["panel"], r["mode"]][case][r["method"]]
            rd, t = int(r["round"]), float(r["step_us"])
            if rd in values or not (0 < t < math.inf):
                raise ValueError("Duplicate or invalid observation")
            values[rd] = t
    layouts = {
        ("diagnostic", "graph12"): (69, 12, D + P),
        ("row", "graph12"): (216, 8, ("direct", "projected", "d_mask", "p_mask")),
        ("final", "graph12"): (36, 12, D[:2] + P[:2] + ("d_w4", "p_w4")),
        ("final", "sync"): (36, 12, D[:2] + P[:2] + ("d_w4", "p_w4")),
    }
    if set(groups) != set(layouts):
        raise ValueError("Unexpected panels")
    for label, cases in groups.items():
        n, rounds, methods = layouts[label]
        if len(cases) != 5 * n or len({case[:-1] for case in cases}) != n:
            raise ValueError("Shape or session count mismatch")
        for case, m in cases.items():
            if case.session not in SESSIONS or set(m) != set(methods):
                raise ValueError("Missing session or method")
            if any(sorted(row) != list(range(rounds)) for row in m.values()):
                raise ValueError("Incomplete round data")
    return groups


def summarize(cases, statistic):
    return {key: {m: statistic(row.values()) for m, row in methods.items()}
            for key, methods in cases.items()}


def schedule_check(diagnostic):
    for held in TRAIN_C:
        train = [v for x, v in diagnostic.items()
                 if (x.k, x.h) == (4, 64) and x.c in TRAIN_C and x.c != held]
        if len(train) != 110:
            raise ValueError("Unexpected training fold size")
        def total(method):
            return math.fsum(v[method] for v in train)
        direct, projected = (min(group, key=total) for group in (D, P))
        print(f"fold held_C={held} training_pairs={len(train)} D={direct} P={projected}")


def row_check(panel):
    for h in (64, 32):
        rows = [v for x, v in panel.items() if (x.k, x.h) == (3, h)
                and x.c in (1152, 2304) and x.b in (16, 32, 48, 64)]
        static = sum(r["projected"] < r["direct"] for r in rows)
        dynamic = sum(r["p_mask"] < r["d_mask"] for r in rows)
        flips = sum(r["projected"] < r["direct"] and r["d_mask"] < r["p_mask"] for r in rows)
        print(f"row H={h} n={len(rows)} static_P_wins={static} runtime_P_wins={dynamic} P_to_D={flips}")


def reversals(rows):
    count = unanimous = 0
    for c, b in itertools.product(TEST_C, BATCHES[4]):
        cases = [rows[CASE(4, c, 64, b, s)] for s in SESSIONS]
        before = [1 - r["projected"] / r["direct"] for r in cases]
        after = [1 - r["p_late"] / r["d_w4"] for r in cases]
        # Only the within-session statistic changes in the sensitivity analysis.
        count += median(before) > 0 > median(after)
        unanimous += min(before) > 0 > max(after)
    print(f"four-tap P-to-D reversals by median paired gain={count}/24 every_session={unanimous}/24")


def table_ii(rows):
    print("policy,hits_of_180,strict_D_wins,selected_us,oracle_us,excess_pct")
    for label, d_only in (("original", False), ("tuned", False), ("tuned", True)):
        d, p = PAIRS[label]
        selected, oracle = [], []
        wins = 0
        for x, v in rows.items():
            pick_p = x.k == 4 or (x.k == 3 and x.b % 16 == 0)
            selected.append(v[p] if pick_p and not d_only else v[d])
            oracle.append(min(v[d], v[p]))
            wins += v[d] < v[p]
        hits = sum(a == b for a, b in zip(selected, oracle))
        total, best = math.fsum(selected), math.fsum(oracle)
        policy = label + ("_D_only" if d_only else "_rule")
        print(f"{policy},{hits},{wins},{total:.6f},{best:.6f},{100*(total/best - 1):.6f}")


def bounds(rows, k, c, label):
    # For each batch and form, build a vector of five session summaries per schedule.
    batches = sorted({x.b for x in rows if (x.k, x.c, x.h) == (k, c, 64)})
    groups = (D, P) if label == "reselect" else [(m,) for m in PAIRS[label]]
    def block(methods):
        return [[[rows[CASE(k, c, 64, b, s)][m] for s in SESSIONS]
                 for m in methods] for b in batches]
    direct, projected = map(block, groups)

    def estimate(ids):
        def best(block):
            return min(sum(column[i] for i in ids) / len(ids) for column in block)
        ratios = [best(p) / best(d) for d, p in zip(direct, projected)]
        lo, hi = min(ratios), max(ratios)
        return 100 * (1 - lo) * (hi - 1) / (hi - lo) if lo < 1 < hi else 0.0

    point = estimate(range(5))
    draws = sorted(estimate(ids) for ids in itertools.product(range(5), repeat=5))
    p95 = draws[math.ceil(0.95 * len(draws)) - 1]
    print(f"{k},{c},{label},{point:.6f},{p95:.6f},{sum(t > 0 for t in draws)}")


def main():
    raw = read()
    for statistic in (median, fmean):
        name = "median" if statistic is median else "arithmetic mean"
        if statistic is fmean:
            print()
        print(f"Within-session statistic: {name}")
        diag = summarize(raw["diagnostic", "graph12"], statistic)
        schedule_check(diag)
        row_check(summarize(raw["row", "graph12"], statistic))
        for mode in ("graph12", "sync"):
            print(f"final {mode}")
            rows = summarize(raw["final", mode], statistic)
            reversals(rows)
            table_ii(rows)
            print("K,C,pair,estimate_pct,p95_pct,positive_of_3125")
            for k, c, label in itertools.product((3, 4), TEST_C, PAIRS):
                bounds(rows, k, c, label)
        print("additional graph12 controls")
        print("K,C,pair,estimate_pct,p95_pct,positive_of_3125")
        for label in ("original", "tuned"):
            bounds(diag, 3, 1792, label)
        for label in ("tuned", "reselect"):
            bounds(diag, 4, 3584, label)
    print("\nFinal sync example: K=3 C=1344 H=64 B=2 session=4")
    for method in PAIRS["tuned"]:
        rounds = raw["final", "sync"][CASE(3, 1344, 64, 2, 4)][method]
        print(method, "rounds_us", " ".join(f"{rounds[i]:.6f}" for i in sorted(rounds)))
        print(f"median_us={median(rounds.values()):.6f} mean_us={fmean(rounds.values()):.6f}")


if __name__ == "__main__":
    main()
