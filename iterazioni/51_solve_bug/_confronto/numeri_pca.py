# Chapter 5 pre-processing numbers: dMCC vs baseline per reduction mode and k.
import os, sys, json, collections
d45 = os.path.realpath(sys.argv[1]); sys.argv = sys.argv[:1]
sys.path.insert(0, d45); os.chdir(d45)
import plot_45_capitolo5 as p
base = {}
for ds in p.DATASETS:
    for r in json.load(open(os.path.join(p.ITER, "37_kernel_variabile", ds, f"power_iteration_kernel_variabile_{ds}.json")))["svm_results"]:
        if not r["use_power_iteration"]:
            base[(ds, r["balanced"], r["K_fold"])] = r
grp = collections.defaultdict(list)
for ds in p.DATASETS:
    dd = json.load(open(os.path.join(p.ITER, "35_sistemazione_tesi", "14_pca_agglomeration", ds, f"pca_agglomeration_{ds}.json")))
    for r in dd[list(dd)[0]]:
        grp[(r["reduction_mode"], r["reduction_k"])].append((ds, r, base[(ds, r["balanced"], r["K_fold"])]))
for key in sorted(grp):
    if key[1] >= 8:
        d, a, n = p.paired(grp[key])
        print(key, f"{d:+.3f} acc {a:.2f} n {n}")
