# Numbers quoted in the Chapter 5 baseline text, from a 45 folder (reuses
# plot_45_capitolo5.load_nested). Usage: python numeri_cap5.py DIR45
import os, sys
import numpy as np
d45 = os.path.realpath(sys.argv[1]); sys.argv = sys.argv[:1]
sys.path.insert(0, d45); os.chdir(d45)
import plot_45_capitolo5 as p
for ds in p.DATASETS:
    nested = p.load_nested(ds)
    for v in p.VARIANTS:
        base = nested[v]["base"]
        L = [rec["entry"]["layer_diagnostics"] for rec in base]
        g2 = [l["wall_time"] for ls in L for l in ls if l["degree"] == 2]
        last = [ls[-1] for ls in L]
        print(f"{ds} {v}: fase g2 {min(g2):.1f}-{max(g2):.1f}s | ultima fase t {min(l['wall_time'] for l in last):.0f}-{max(l['wall_time'] for l in last):.0f} med {np.median([l['wall_time'] for l in last]):.0f} cand {min(l['n_candidates'] for l in last)}-{max(l['n_candidates'] for l in last)} gradi {[l['degree'] for l in last]}")
        maxt = [max(l["wall_time"] for l in ls) for ls in L]
        print(f"   picco fase {min(maxt):.0f}-{max(maxt):.0f} al grado {[max(ls, key=lambda l: l['wall_time'])['degree'] for ls in L]}")
        times, fails = {}, {}
        for c in p.CS13:
            ent = [[e for e in rec["all"] if abs(e["C"] - c) / c < 1e-3] for rec in base]
            ent = [e[0] for e in ent if e]
            if ent:
                times[c] = np.mean([e["total_wall_time"] for e in ent]); fails[c] = sum(bool(e["failed"]) for e in ent)
        print("   t per C", {f"{c:.3g}": round(t) for c, t in times.items()}, "falliti", {f"{c:.3g}": f for c, f in fails.items()})
        nf = [sum(bool(e["failed"]) for e in rec["all"]) for rec in base]
        print(f"   C falliti per fold {nf} | fit finale {[round(rec['t_exec'] - 0, 0) for rec in base]}")
        print(f"   t selezione al C scelto {np.mean([rec['entry']['total_wall_time'] for rec in base]):.0f} | impr {np.mean([rec['entry']['total_wall_time'] for rec in nested[v]['impr']]):.0f}")
