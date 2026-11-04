# Usage: python confronta.py OLD.json NEW.json
# OLD/NEW come from estrai.py (numeric leaves of every result JSON) run on
# iterazioni/ (originals) and on iterazioni/51_solve_bug/ (rerun with the fix).
# Per iteration: how the MCC means move (new - old) and how the times scale.
import json, re, statistics as st, sys
from collections import defaultdict

old, new = (json.load(open(p)) for p in sys.argv[1:3])
mcc = defaultdict(list)
times = defaultdict(list)
for f, leaves in new.items():
    if f not in old:
        continue
    it = f.split("/")[0]
    for k, v in leaves.items():
        if k not in old[f]:
            continue
        o = old[f][k]
        last = k.lower().split("/")[-1]
        path = k.lower()
        if "mcc" in path and "std" not in path and ("mean" in path or last == "mcc"):
            mcc[it].append(v - o)
        elif re.search(r"time", last) and "std" not in path and o > 0.01 and v > 0:
            times[it].append(v / o)

print(f"{'iterazione':40} {'n':>6} {'media':>8} {'mediana':>8} {'meglio':>7} {'peggio':>7} {'max|d|':>7} {'tempo x':>8}")
for it in sorted(set(mcc) | set(times)):
    d = mcc.get(it, [])
    t = times.get(it, [])
    if d:
        better = sum(x > 0.005 for x in d)
        worse = sum(x < -0.005 for x in d)
        line = f"{len(d):6d} {st.mean(d):+8.4f} {st.median(d):+8.4f} {better:7d} {worse:7d} {max(map(abs, d)):7.3f}"
    else:
        line = f"{0:6d}" + " " * 45
    tt = f"{st.median(t):8.2f}" if t else "       -"
    print(f"{it:40} {line} {tt}")
