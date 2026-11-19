"""58 - final comparison: the multiple-selection machines (57) against the
one-column machines, SVC_KT and the other classifiers, on the six datasets.

Sources (same outer folds everywhere):
  * fixed kernel, multiple selection: hybrid fix 0.25%, degrees 2-4,
    58/<n>/batch_hybrid_<n>.json;
  * variable kernel, multiple selection: hybrid fix 5%, patience 5,
    58/<n>/batch_variabile_hybrid_<n>.json.
  Both are the 57 machines rerun here on the engines aligned to 49
  (equivalenza_58.txt), the same code family as 53_shrinking/base.
  * K=1 machines, SVC_KT, SVC RBF, Random Forest, XGBoost: exactly the
    chapter 8 sources, through 55_capitoli_finali/capitoli_6_7.py
    (53_shrinking/base, 47 via tabella_47, 54).

Execution time = everything that produces the result: selection over the
13 C (from function entry, kernel build included) + final fit with its
feature build, as 53 profilo.totale. Only the server load differs between
runs.

Two Friedman/Nemenyi families (std ddof=1 everywhere):
  * per degree: blocks dataset x mode x degree x outer fold (N=180),
    methods fixed K=1, fixed multiple, SVC_KT;
  * per cell: blocks dataset x mode x outer fold (N=60), methods variable
    K=1, variable multiple, SVC RBF, Random Forest, XGBoost.
A missing JSON is reported and its dataset is left out of the tests.

Usage: python3 analisi_58.py   (from 58_confronto_finale; SVGs in the thesis img/)"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IT = os.path.join(HERE, "..")
D57 = os.path.join(IT, "57_selezione_multipla")  # only for analisi_57_batch
IMG = os.path.join(HERE, "..", "..", "img")  # thesis figures
sys.path.insert(0, os.path.join(IT, "55_capitoli_finali"))
sys.path.insert(0, D57)
import capitoli_6_7 as c67  # noqa: E402
from analisi_57_batch import friedman  # noqa: E402

DATASETS, VARIANTS, DEGREES = c67.DATASETS, c67.VARIANTS, c67.DEGREES
FIX_RULE, VAR_RULE, VAR_PATIENCE = "fix_0.0025", "fix_0.05", "5"
OTHERS = list(c67.OTHER_C)


def load(path):
    if not os.path.exists(path):
        print(f"  manca {os.path.relpath(path, IT)}")
        return None
    with open(path) as f:
        text = f.read()
    if "GurobiError" in text:  # e.g. 10032 WLS authorization in 57: tasks to purge and rerun
        print(f"  ATTENZIONE {os.path.relpath(path, IT)}: {text.count('GurobiError')} GurobiError")
    return json.loads(text)


def fix_values(cell):
    """(MCC, time, columns); a failed final fit counts MCC 0."""
    svm = cell["svm"]
    mcc = 0.0 if svm.get("failed") else svm["mcc_final"]
    return mcc, sum(r["total_wall_time"] for r in cell["svm_selection_grid"]) + svm["wall_time_full"], \
        svm["n_selected_features"]


def var_values(cell):
    """(MCC, time, columns); no final model counts MCC 0."""
    time_ = cell["selection_time_all_C"] + cell["final_time_full"]
    return (0.0, time_, 0) if cell["svm"] is None else (cell["svm"]["mcc"], time_, cell["n_selected"])


def per_fold(name):
    """{(variant, method[, degree]): [(mcc, time, columns) per outer fold]}, or None if a source is missing."""
    fm = load(os.path.join(HERE, name, f"batch_hybrid_{name}.json"))
    vm = load(os.path.join(HERE, name, f"batch_variabile_hybrid_{name}.json"))
    if fm is None or vm is None:
        return None
    fx, vr = c67.load(c67.BASE, "fisso", name), c67.load(c67.BASE, "variabile", name)
    kt = c67.t47.fixed_folds(name)
    with open(os.path.join(c67.D54, name, f"risultati_54_{name}.json")) as f:
        oth = json.load(f)
    out = {}
    for v in VARIANTS:
        for d in DEGREES:
            out[(v, "fisso K=1", d)] = [(c67.final_mcc(f[v][d]), c67.total_time(f[v][d]), f[v][d]["n_selected"])
                                        for f in fx["outer_folds"]]
            out[(v, "fisso multipla", d)] = [fix_values(f[v]["by_degree"][d][FIX_RULE]) for f in fm["outer_folds"]]
            kc = [f[v]["svc_kt_by_degree"][d] for f in kt]
            out[(v, "SVC_KT", d)] = [(k["final"]["mcc"], sum(fm_["total_wall_time"] for r in k["C_grid"]
                                                             for fm_ in r["fold_metrics"])
                                      + k["final"]["total_wall_time"], None) for k in kc]
        out[(v, "variabile K=1")] = [(c67.final_mcc(f[v]), c67.total_time(f[v]), f[v]["n_selected"])
                                     for f in vr["outer_folds"]]
        out[(v, "variabile multipla")] = [var_values(f[v]["by_rule"][VAR_RULE][VAR_PATIENCE])
                                          for f in vm["outer_folds"]]
        for k in OTHERS:
            out[(v, k)] = [(f[v][k]["final"]["metrics"]["mcc"], f[v][k]["tempo_totale"], None)
                           for f in oth["outer_folds"]]
    return out


def mean_std(values):
    return f"{np.mean(values):.3f}±{np.std(values, ddof=1):.3f}"


def table(data):
    print("\n== MCC (media±std sui 5 fold esterni), tempo medio per fold (s), colonne medie")
    for name, rows in data.items():
        for v in VARIANTS:
            print(f"\n{name} {v}")
            for key, vals in rows.items():
                if key[0] != v:
                    continue
                label = " ".join(key[1:])
                mcc, t, cols = zip(*vals)
                c = f"{np.mean(cols):8.1f}" if cols[0] is not None else ""
                print(f"  {label:22s} {mean_std(mcc)}  {np.mean(t):10.1f}s {c}")


FIXED = ["fisso K=1", "fisso multipla", "SVC_KT"]


def key(v, method, d):
    return (v, method, d) if method in FIXED else (v, method)


def head_to_head(data, a, b, degrees):
    """a vs b over dataset x mode (x degree) rows: wins on mean MCC, mean dMCC, median time ratio a/b."""
    dm, ratios = [], []
    for rows in data.values():
        for v in VARIANTS:
            for d in degrees:
                ra, rb = rows[key(v, a, d)], rows[key(v, b, d)]
                dm.append(np.mean([x[0] for x in ra]) - np.mean([x[0] for x in rb]))
                ratios.append(np.mean([x[1] for x in ra]) / np.mean([x[1] for x in rb]))
    print(f"  {a:18s} vs {b:18s}: MCC meglio in {sum(x > 0 for x in dm)}/{len(dm)}, dMCC medio {np.mean(dm):+.3f}, "
          f"tempo {a}/{b} mediano x{np.median(ratios):.2f}")


def summary(data):
    print("\n== Testa a testa (righe dataset x modalita' [x grado])")
    head_to_head(data, "fisso multipla", "fisso K=1", DEGREES)
    head_to_head(data, "fisso multipla", "SVC_KT", DEGREES)
    head_to_head(data, "fisso K=1", "SVC_KT", DEGREES)
    head_to_head(data, "variabile multipla", "variabile K=1", [None])
    for k in OTHERS:
        head_to_head(data, "variabile multipla", k, [None])

    fixed = FIXED
    mcc_b, time_b = [], []
    for rows in data.values():
        for v in VARIANTS:
            for d in DEGREES:
                for o in range(5):
                    mcc_b.append([rows[(v, m, d)][o][0] for m in fixed])
                    time_b.append([-rows[(v, m, d)][o][1] for m in fixed])
    friedman(mcc_b, fixed, "MCC, famiglia per grado")
    friedman(time_b, fixed, "tempo (rank 1 = piu' veloce), famiglia per grado")

    cell = ["variabile K=1", "variabile multipla"] + OTHERS
    mcc_b, time_b = [], []
    for rows in data.values():
        for v in VARIANTS:
            for o in range(5):
                mcc_b.append([rows[(v, m)][o][0] for m in cell])
                time_b.append([-rows[(v, m)][o][1] for m in cell])
    friedman(mcc_b, cell, "MCC, famiglia per cella")
    friedman(time_b, cell, "tempo (rank 1 = piu' veloce), famiglia per cella")


LABEL = {"fisso K=1": "SVM fisso", "fisso multipla": "SVM fisso multipla", "SVC_KT": "SVC_KT",
         "variabile K=1": "SVM variabile", "variabile multipla": "SVM variabile multipla",
         **c67.OTHER_LABEL}
STYLE = {  # color, marker (None: by degree), ours (filled), multiple selection (black edge)
    "fisso K=1": (c67.FIXED_C, None, True, False), "fisso multipla": (c67.FIXED_C, None, True, True),
    "SVC_KT": (c67.KT_C, None, False, False),
    "variabile K=1": (c67.VAR_C, "*", True, False), "variabile multipla": (c67.VAR_C, "*", True, True),
    **{k: (c67.OTHER_C[k], "^", False, False) for k in OTHERS},
}
DEG_MARK = dict(zip(DEGREES, ("o", "s", "D")))


def plots(data):
    """Pareto MCC vs time per (dataset, mode), one panel per SVG, same style as
    the chapter 8 figures (55 capitoli_6_7.plots): SVMs filled, the others
    hollow; the multiple-selection machines have a black edge. Written in the
    thesis img/ as 09_confronto_<dataset>_<mode>.svg."""
    for name, rows in data.items():
        for v in VARIANTS:
            fig, ax = plt.subplots(figsize=(5.4, 4.4))
            for key, vals in rows.items():
                if key[0] != v:
                    continue
                method, d = key[1], key[2] if len(key) == 3 else None
                if method == "SVC_RBF":  # 13-C grid; chapter 9 compares SVC_KT_RBF (C up to 1e5) in its own sections
                    continue
                col, mk, ours, multi = STYLE[method]
                mk = mk or DEG_MARK[d]
                mcc, t, _ = zip(*vals)
                ax.errorbar(np.mean(t), np.mean(mcc), yerr=np.std(mcc, ddof=1), fmt=mk, color=col,
                            markersize=9 if mk == "*" else 7, capsize=2, elinewidth=0.9, alpha=0.9,
                            markerfacecolor=col if ours else "white", markeredgewidth=1.4,
                            markeredgecolor="black" if multi else col,
                            label=f"{LABEL[method]} g{d}" if d else LABEL[method])
            ax.set_xscale("log")
            c67.style(ax)
            ax.set_title(f"{name} ({v})", fontsize=10.5)
            ax.set_xlabel("Tempo di esecuzione per fold (s)")
            ax.set_ylabel("MCC")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=7)
            fig.tight_layout()
            fig.savefig(os.path.join(IMG, f"09_confronto_{name}_{v}.svg"))
            plt.close(fig)
    print(f"\n  grafici in {os.path.relpath(IMG, HERE)}/")


def main():
    data = {}
    for name in DATASETS:
        rows = per_fold(name)
        if rows is None:
            print(f"{name}: escluso (sorgenti mancanti)")
            continue
        data[name] = rows
    if not data:
        return
    table(data)
    summary(data)
    plots(data)


if __name__ == "__main__":
    main()
