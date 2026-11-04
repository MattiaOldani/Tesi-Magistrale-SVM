# Usage: python estrai.py ROOT OUT.json
# For every result JSON in ROOT keeps only the MCC and time leaves (what
# confronta.py compares), to stay light on RAM (15 GB machine, files up to 1 GB).
# Lists of dicts are walked only in files under LIST_MAX bytes: each element is
# labelled by its identifying fields (strings, booleans, grid keys in ID_KEYS),
# so the same row matches between old and new results regardless of position.
import json, os, re, sys
root, out = sys.argv[1], sys.argv[2]
LIST_MAX = 30e6
ID_KEYS = {"K_fold", "k", "C", "lambda", "degree", "fold", "outer_fold", "outer_fold_index",
           "inner_fold", "r", "B", "patience", "tau", "threshold", "percentile", "n_features"}
MCC, TIME = re.compile("mcc", re.I), re.compile("time", re.I)

def label(x, i):
    if not isinstance(x, dict):
        return f"[{i}]"
    parts = [f"{k}={v}" for k, v in sorted(x.items())
             if isinstance(v, (str, bool)) or (k in ID_KEYS and isinstance(v, (int, float)))]
    return "[" + ",".join(parts) + "]" if parts else f"[{i}]"

def walk(x, p, acc, lists):
    if isinstance(x, dict):
        for k, v in x.items():
            walk(v, p + "/" + str(k), acc, lists)
    elif isinstance(x, list):
        if not lists or len(x) > 5000 or not any(isinstance(e, dict) for e in x):
            return
        seen = {}
        for i, e in enumerate(x):
            l = label(e, i)
            seen[l] = seen.get(l, 0) + 1
            walk(e, p + "/" + l + (f"#{seen[l]}" if seen[l] > 1 else ""), acc, lists)
    elif isinstance(x, (int, float)) and not isinstance(x, bool) and (MCC.search(p) or TIME.search(p.rsplit("/", 1)[-1])):
        acc[p] = x

res = {}
for d, _, fs in os.walk(root):
    if "/51_solve_bug" in d and not root.rstrip("/").endswith("51_solve_bug"):
        continue
    if "/_confronto" in d:
        continue
    for f in fs:
        if not f.endswith(".json"):
            continue
        path = os.path.join(d, f)
        try:
            with open(path) as fh:
                data = json.load(fh)
        except Exception:
            continue
        acc = {}
        walk(data, "", acc, os.path.getsize(path) < LIST_MAX)
        del data
        res[os.path.relpath(path, root)] = acc
json.dump(res, open(out, "w"))
print(len(res), sum(map(len, res.values())))
