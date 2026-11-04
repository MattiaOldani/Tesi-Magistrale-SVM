# Direct-protocol numbers of the Chapter 5 techniques (dMCC vs baseline,
# geometric speedup, paired points), from a 45 folder's sibling iterations.
import os, sys, json, collections
d45 = os.path.realpath(sys.argv[1]); sys.argv = sys.argv[:1]
sys.path.insert(0, d45); os.chdir(d45)
import plot_45_capitolo5 as p
g = p.load_direct()
for lever, grp in g.items():
    for key in sorted(grp, key=str):
        d, a, n = p.paired(grp[key])
        print(f"{lever:9} {str(key):40} dMCC {d:+.3f} acc {a:6.2f} n {n}/{len(grp[key])}")
# beam e PCA/agglomerazione con lo stesso accoppiamento
base = {}
for ds in p.DATASETS:
    for r in json.load(open(os.path.join(p.ITER, "37_kernel_variabile", ds, f"power_iteration_kernel_variabile_{ds}.json")))["svm_results"]:
        if not r["use_power_iteration"]:
            base[(ds, r["balanced"], r["K_fold"])] = r
for folder, fname in (("13_beam", "beam"), ("14_pca_agglomeration", "pca_agglomeration")):
    grp = collections.defaultdict(list)
    for ds in p.DATASETS:
        path = os.path.join(p.ITER, "35_sistemazione_tesi", folder, ds, f"{fname}_{ds}.json")
        if not os.path.exists(path):
            print("manca", path); continue
        dd = json.load(open(path)); rows = dd[list(dd)[0]]
        idk = [k for k in rows[0] if k not in ("K_fold", "balanced") and isinstance(rows[0][k], (str, int, float, bool)) and k in ("beam_width", "B", "n_components", "method", "reduction", "weighted", "k")]
        for r in rows:
            grp[tuple(r.get(k) for k in idk) + (ds, r["balanced"])].append((ds, r, base[(ds, r["balanced"], r["K_fold"])]))
            grp[tuple(r.get(k) for k in idk)].append((ds, r, base[(ds, r["balanced"], r["K_fold"])]))
    print(folder, "chiavi", idk)
    for key in sorted(grp, key=str):
        d, a, n = p.paired(grp[key])
        mcc = [r["mcc"][-1] for ds, r, b in grp[key] if p.ok(r)]
        print(f"{folder:9} {str(key):50} dMCC {d:+.3f} acc {a:6.2f} n {n} | MCC medio {sum(mcc)/max(len(mcc),1):.3f}")
