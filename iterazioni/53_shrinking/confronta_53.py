"""53 - base vs shrink, per dataset and mode: same selections? and the time
split (Gurobi, total) summed over every selection task.
Usage: from 53_shrinking/,  python3 confronta_53.py"""
import glob
import json
import os


def tasks(profile):
    for fold in profile["outer_folds"]:
        for v in fold.values():
            cells = v.values() if profile["mode"] == "fisso" else [v]
            for cell in cells:
                for row in cell["per_C"]:
                    yield row


for path in sorted(glob.glob("base/*/profilo_*.json")):
    other = path.replace("base/", "shrink/", 1)
    if not os.path.exists(other):
        continue
    b, s = json.load(open(path)), json.load(open(other))
    tb, ts = list(tasks(b)), list(tasks(s))
    same = sum(x.get("selected_names") == y.get("selected_names") for x, y in zip(tb, ts))
    def tot(rows, key):
        return sum((r.get("profilo") or {}).get(key, 0) or 0 for r in rows)
    def gur(rows):
        return sum((r.get("profilo") or {}).get("fasi", {}).get("gurobi", 0) for r in rows)
    sh = [(r.get("profilo") or {}).get("shrinking", {}) for r in ts]
    att = sum(x.get("somma_righe_attive", 0) for x in sh) / max(1, sum(x.get("somma_righe_totali", 0) for x in sh))
    print(f"{b['mode']:9} {b['dataset']:10} selezioni uguali {same}/{len(tb)} | gurobi {gur(tb):8.0f}s -> {gur(ts):8.0f}s "
          f"(x{gur(tb) / max(gur(ts), 1e-9):.2f}) | totale {tot(tb, 'totale'):8.0f}s -> {tot(ts, 'totale'):8.0f}s "
          f"(x{tot(tb, 'totale') / max(tot(ts, 'totale'), 1e-9):.2f}) | righe attive {att:.0%}")
