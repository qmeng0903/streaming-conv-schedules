"""Recompute Table I, Figures 1-3 and the pilot and rule-transfer checks."""
from collections import defaultdict
import csv
from statistics import median, fmean
from latency_sensitivity import ROOT, CASE, D, P, PAIRS, SESSIONS, BATCHES, read, summarize


def early():
    raw = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    with (ROOT / "pilot_transfer_rounds.csv").open(encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            key = CASE(*(int(row[x]) for x in ("K", "C", "H", "B", "session")))
            records = raw[row["panel"]][key][row["method"]]
            rd = int(row["round"])
            if rd in records:
                raise ValueError("Repeated round")
            records[rd] = float(row["step_us"])
    print("Section IV-A. Initial rule: P for K=4, H=64")
    for panel, count, n in (("pilot", 68, 14), ("transfer", 270, 8)):
        if any(set(methods) != {"direct", "projected"} for methods in raw[panel].values()):
            raise ValueError("One D/P pair required in each case")
        if len(raw[panel]) != count * 5 or any(
                len(v) != n for case in raw[panel].values() for v in case.values()):
            raise ValueError("Incorrect panel dimensions")
        rows = summarize(raw[panel], median)
        by_shape = defaultdict(list)
        hits = 0
        for x, r in rows.items():
            d, p = r["direct"], r["projected"]
            hits += (p if x.k == 4 and x.h == 64 else d) <= min(d, p)
            by_shape[x[:-1]].append(1 - p / d)
        if any(len(v) != 5 for v in by_shape.values()):
            raise ValueError("Missing session")
        errors = []
        for (k, c, h, b), v in by_shape.items():
            gain = median(v)
            if (gain < 0 if k == 4 and h == 64 else gain > 0):
                errors.append((k, c, h, b, gain))
        pattern = sum(k == 3 and h == 64 and b % 16 == 0 and g > 0
                      for k, c, h, b, g in errors)
        print(f"{panel} hits={hits}/{len(rows)} misclassified_shapes={len(errors)}/{count} "
              f"three_tap_H64_B_multiple_of_16={pattern}")


def warps(r, form, tile):
    lo, hi = (0, 3) if tile == 16 else (2, 4)
    return r[form[lo]] - r[form[hi]]


def contrast(r):
    def gap(tile):
        return warps(r, D, tile) - warps(r, P, tile)
    return gap(16) - gap(32)


def schedules(diagnostic):
    rows = {x: r for x, r in diagnostic.items() if (x.k, x.h) == (4, 64)}
    print("Table I. D_gain_pct P_gain_pct P_wins")
    for i in (0, 3, 2, 4, 1):
        def gain(form):
            return median(100 * (1 - r[form[i]] / r[form[0]]) for r in rows.values())
        wins = sum(r[P[i]] < r[D[i]] for r in rows.values())
        print(f"{D[i]}/{P[i]} {gain(D):.6f} {gain(P):.6f} {wins}/{len(rows)}")
    print("Fig. 1. rows D_saved_us P_saved_us D_larger P_larger")
    for tile in (16, 32):
        d, p = [[warps(r, form, tile) for r in rows.values()] for form in (D, P)]
        print(f"{tile} {median(d):.6f} {median(p):.6f}",
              sum(a > b for a, b in zip(d, p)), sum(a < b for a, b in zip(d, p)))
    for k, h, limit in ((4, 64, 64), (4, 64, 16), (3, 64, 64), (4, 32, 64)):
        rec = {x: r for x, r in diagnostic.items() if (x.k, x.h) == (k, h) and x.b <= limit}
        j = [contrast(r) for r in rec.values()]
        per = [median(contrast(r) for x, r in rec.items() if x.session == s) for s in SESSIONS]
        print(f"K={k} H={h} B<={limit} J_positive={sum(v > 0 for v in j)}/{len(j)} "
              f"J_median_us={median(j):.6f} session_range={min(per):.6f}..{max(per):.6f} "
              f"original_P_wins={sum(r[P[0]] < r[D[0]] for r in rec.values())}")


def heldout(rows, mode):
    print(f"Fig. 2 and synchronized comparison. {mode}")
    if mode == "graph12":
        print("B original_min median max tuned_min median max (percent)")
    strong = 0
    for b in BATCHES[4]:
        if mode == "graph12":
            line = [str(b)]
            for d, p in PAIRS.values():
                gain = [100 * (1 - r[p] / r[d]) for x, r in rows.items()
                        if x.k == 4 and x.b == b]
                line.extend(f"{fn(gain):.6f}" for fn in (min, median, max))
            print(" ".join(line))
        for c in (1344, 2688):
            cases = [rows[CASE(4, c, 64, b, s)] for s in SESSIONS]
            strong += all(1 - r["projected"] / r["direct"] >= .05 and
                          1 - r["d_w4"] / r["p_late"] >= .05 for r in cases)
            if b == 8 and c == 1344:
                example = " ".join(f"{fmean(r[m] for r in cases):.6f}"
                                   for m in ("direct", "projected", "d_w4", "p_late"))
    print(f"both_winners_save_at_least_5pct_every_session={strong}/24")
    print("C=1344 B=8 original_D original_P tuned_D tuned_P (us)", example)


def mixtures(rows):
    def cost(b, m, c=1792, k=3):
        return fmean(rows[CASE(k, c, 64, b, s)][m] for s in SESSIONS)
    print("Fig. 3. K=3 C=1792 H=64")
    for label, (d, p) in PAIRS.items():
        d1, d2, p1, p2 = (cost(b, m) for m in (d, p) for b in (16, 40))
        def saving(t):
            fixed = min(t*d1 + (1-t)*d2, t*p1 + (1-t)*p2)
            free = t*min(d1, p1) + (1-t)*min(d2, p2)
            return (1 - free/fixed)*100
        print(f"{label} D16={d1:.6f} D40={d2:.6f} P16={p1:.6f} P40={p2:.6f} (us)")
        if label == "original":
            f = (p2-d2) / (d1-p1+p2-d2)
            print(f"balance_pct={100*f:.6f} gain_pct={saving(f):.6f} "
                  f"saved_us_at_38_62={38*(d1-p1):.6f} per_change_us={38*(d1-p1)/76:.6f}")
        print("gain_pct at 0%,10%,...,100%:", " ".join(f"{saving(i/10):.6f}" for i in range(11)))
    for b in (48, 64):
        cases = [rows[CASE(4, 3584, 64, b, s)] for s in SESSIONS]
        wins = sum(r["p_late"] < r["d_w4"] for r in cases)
        best_d, best_p = [min(cost(b, m, 3584, 4) for m in group) for group in (D, P)]
        print(f"C=3584 B={b} tuned_P_wins={wins}/5 best_P_over_best_D_pct={100*(best_p/best_d-1):.6f}")


if __name__ == "__main__":
    early()
    archive = read()
    diag = summarize(archive["diagnostic", "graph12"], median)
    schedules(diag)
    for how in ("graph12", "sync"):
        heldout(summarize(archive["final", how], median), how)
    mixtures(diag)
