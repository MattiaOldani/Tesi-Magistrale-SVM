# Prints the Chapter 4 result tables (initial and improved version) from a 44
# folder, reusing plot_44_risultati.per_method. Usage: python tabelle_cap4.py DIR44
import json, os, sys
import numpy as np
d44 = sys.argv[1]
sys.path.insert(0, d44)
os.chdir(d44)
import plot_44_risultati as p

for name, variant, _ in p.DATASETS:
    d = p.load(name)
    for block in ("iniziale", "finale"):
        for g in p.DEGREES:
            fit = p.per_method(d[block]["outer_folds"], variant, g, "fit")
            ex = p.per_method(d[block]["outer_folds"], variant, g, "esecuzione")
            cells = [f["{}".format(variant)]["by_degree"] for f in d[block]["outer_folds"]]
            cells = [c[g] if g in c else c[str(g)] for c in cells]
            cols = np.mean([c["n_selected_features"] for c in cells])
            tout = sum(bool(r.get("timed_out")) for c in cells for r in c["svm_selection_grid"])
            ntot = sum(len(c["svm_selection_grid"]) for c in cells)
            ms = lambda v: f"{np.mean(v):.3f}±{np.std(v, ddof=1):.3f}"
            print(f"{name} {block} g{g}: SVM {ms(fit['SVM'][0])} KT {ms(ex['SVC_KT'][0])} L {ms(fit['SVC_L'][0])} A {ms(ex['SVC_A'][0])} "
                  f"col {cols:.0f} scad {tout}/{ntot} | fit SVM {np.mean(fit['SVM'][1]):.3g} L {np.mean(fit['SVC_L'][1]):.3g} "
                  f"| esec SVM {np.mean(ex['SVM'][1]):.3g} KT {np.mean(ex['SVC_KT'][1]):.3g} A {np.mean(ex['SVC_A'][1]):.3g}")
