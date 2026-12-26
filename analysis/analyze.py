"""Recalculate the row-bound comparison and whole-session resampling, Python 3.10+."""
import csv, itertools, math, statistics, sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1] / "data"
def read(paths, archived=False):
    obs=defaultdict(lambda:defaultdict(dict))
    for path in paths:
        with Path(path).open(newline="",encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if archived:
                    if r["mode"] != "graph12":
                        continue
                    if r["panel"] == "diagnostic" and (r["K"], r["C"], r["H"]) != ("4", "3584", "64"):
                        continue
                key=(r["panel"],)+tuple(int(r[k]) for k in ("K","C","H","B","session"))
                method,rd,t=r["method"],int(r["round"]),float(r["step_us" if archived else "event_us"])
                assert rd not in obs[key][method] and math.isfinite(t) and t>0
                obs[key][method][rd]=t
    data={}
    for key,methods in obs.items():
        for ds in methods.values():
            assert sorted(ds)==list(range(8 if key[0]=="row" else 12))
        data[key]={m:statistics.median(ds.values()) for m,ds in methods.items()}
    return data

def row_test(data):
    for h in [64,32]:
        rows=[v for (panel,k,c,width,b,i),v in data.items()
              if panel=="row" and (k,width)==(3,h) and c in [1152,2304] and b in [16,32,48,64]]
        assert len(rows) == 40, "Supply all five row-bound sessions"
        a=[100*(1-r["projected"]/r["direct"]) for r in rows]
        b=[100*(1-r["p_mask"]/r["d_mask"]) for r in rows]
        print(f"H={h} n={len(rows)} P wins (constant, runtime)={sum(x>0 for x in a)}, {sum(y>0 for y in b)}",
              f"P-to-D reversals={sum(x>0 and y<0 for x,y in zip(a,b))}",
              f"median P gains (%)={statistics.median(a):.6f}, {statistics.median(b):.6f}")

def estimate(d,p):
    ratios=[v/u for u,v in zip(d,p)]
    m,M=min(ratios),max(ratios)
    return 100*(1-m)*(M-1)/(M-m) if m<1<M else 0.0

def bootstrap(data,panel,k,c,policy):
    batches=sorted(set(b for a,t,v,h,b,i in data if (a,t,v,h)==(panel,k,c,64)))
    assert len(batches)==(11 if panel=="diagnostic" else 6 if k==3 else 12)
    d,p={"original":(["direct"],["projected"]),
         "tuned":(["d_w4"],["p_late"]),
         "reselect":(["direct","d_late","d_t32","d_w4","d_t32w4"],
                     ["projected","p_late","p_t32","p_w4","p_t32w4"])}[policy]
    def matrix(methods):
        return [[[data[(panel,k,c,64,b,s)][m] for s in range(1,6)] for m in methods] for b in batches]
    X,Y=matrix(d),matrix(p)
    def best(mats,ids):
        return [min(sum(col[i] for i in ids)/len(ids) for col in block) for block in mats]
    def evaluate(ids):
        return estimate(best(X,ids),best(Y,ids))
    values=sorted(evaluate(ids) for ids in itertools.product(range(5),repeat=5))
    return (evaluate(range(5)),values[math.ceil(0.95*len(values))-1],
            sum(v>0 for v in values),max(values))

def main():
    data = read(sys.argv[1:] or [ROOT / "latency_rounds.csv"], archived=not sys.argv[1:])
    if not sys.argv[1:]:
        assert sum(k[0]=="row" for k in data)==1080
        assert sum(k[0]=="final" for k in data)==180
        assert sum(k[0]=="diagnostic" for k in data)==55
    row_test(data)
    if sys.argv[1:]:
        return
    rows=[]
    for k,c in itertools.product((3,4),(1344,2688)):
        for policy in ("original","tuned"):
            rows.append(("final",k,c,policy,*bootstrap(data,"final",k,c,policy)))
    rows.append(("diagnostic",4,3584,"reselect",*bootstrap(data,"diagnostic",4,3584,"reselect")))
    print("panel,K,C,policy,estimate_pct,empirical_p95_pct,positive_of_3125,max_pct")
    for panel,k,c,policy,pt,q,n,x in rows:
        print(f"{panel},{k},{c},{policy},{pt:.6f},{q:.6f},{n},{x:.6f}")
if __name__=="__main__":main()
