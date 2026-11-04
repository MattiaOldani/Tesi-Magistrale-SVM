# Improved-version numbers quoted in Chapter 5 (degree distribution, per-C
# times and failures, single selection at the chosen C), from a 45 folder.
import os, sys
from collections import Counter
import numpy as np
d45 = os.path.realpath(sys.argv[1]); sys.argv = sys.argv[:1]
sys.path.insert(0, d45); os.chdir(d45)
import plot_45_capitolo5 as p
for ds in p.DATASETS:
    nested = p.load_nested(ds)
    for v in p.VARIANTS:
        for key in ("base", "impr"):
            recs = nested[v][key]
            deg = Counter()
            for rec in recs:
                for n in rec["entry"].get("selected_names", []):
                    deg[p.degree_of(n)] += 1
            tot = sum(deg.values()) or 1
            per = {g: round(c / 5) for g, c in sorted(deg.items())}
            ge8 = sum(c for g, c in deg.items() if g >= 8) / tot
            tC = {}
            fl = {}
            for c in p.CS13:
                ent = [[e for e in rec["all"] if abs(e["C"] - c) / c < 1e-3] for rec in recs]
                ent = [e[0] for e in ent if e]
                if ent:
                    tC[f"{c:.3g}"] = round(np.mean([e["total_wall_time"] for e in ent]))
                    fl[f"{c:.3g}"] = sum(bool(e["failed"]) for e in ent)
            sel = np.mean([rec["entry"]["total_wall_time"] for rec in recs])
            print(f"{ds} {v} {key}: colonne/grado {per} | max per grado {max(per.values()) if per else 0} | gradi>=8 {ge8:.0%} | sel C scelto {sel:.0f}")
            print(f"     t per C {tC}\n     falliti {fl}")
