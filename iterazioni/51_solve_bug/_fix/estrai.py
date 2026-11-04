# Usage: python estrai.py ROOT OUT.json  -> numeric leaves (not under lists) of every result JSON in ROOT
import json, os, sys
root, out = sys.argv[1], sys.argv[2]
res = {}
def walk(x, p, acc):
    if isinstance(x, dict):
        for k, v in x.items(): walk(v, p + "/" + str(k), acc)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        acc[p] = x
for d, _, fs in os.walk(root):
    if "/51_solve_bug" in d and not root.endswith("51_solve_bug"): continue
    for f in fs:
        if not f.endswith(".json"): continue
        path = os.path.join(d, f)
        try: data = json.load(open(path))
        except Exception: continue
        acc = {}
        walk(data, "", acc)
        res[os.path.relpath(path, root)] = acc
json.dump(res, open(out, "w"))
print(len(res))
