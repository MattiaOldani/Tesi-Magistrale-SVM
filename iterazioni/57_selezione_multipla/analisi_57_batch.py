"""57 step 2 - batch rules against K=1 (56/44 "finale"), SVM only.

Per dataset x variant x degree, mean over the 5 outer folds of:
- outer test MCC of the final fit at the chosen C,
- execution time (sum of the selection times over the C grid + final fit,
  same definition as plot_44_risultati.per_method "esecuzione"),
- selected columns.
Then Friedman + Nemenyi on the test MCC and on the execution time, blocks =
dataset x variant x degree x outer fold (std with ddof=1 everywhere).

Usage: python3 analisi_57_batch.py [barrier]  (from 57_selezione_multipla)
With "barrier" it reads batch_barrier_<name>.json instead of batch_<name>.json."""

import json
import os
import sys

import numpy as np
from scipy.stats import friedmanchisquare, rankdata

DATASETS = ["cancer", "ionosphere", "churn", "german", "sonar"]
REF = "../56_standard/44_kernel_fisso_iniziale_finale/{n}/kernel_fisso_{n}.json"
VARIANTS = ["normale", "sbilanciata"]
SUFFIX = "_" + sys.argv[1] if len(sys.argv) > 1 else ""
# Nemenyi q_alpha at 0.05 for k = 2..10 (Demsar 2006, table 5)
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def cell_values(cell):
    svm = cell["svm"]
    mcc = 0.0 if svm.get("failed") else svm["mcc_final"]
    time_ = sum(r["total_wall_time"] for r in cell["svm_selection_grid"]) + svm["total_wall_time"]
    return mcc, time_, svm["n_selected_features"]


def fmt(values):
    return f"{np.mean(values):.3f}±{np.std(values, ddof=1):.3f}" if len(values) > 1 else f"{values[0]:.3f}"


def friedman(blocks, methods, label):
    data = np.array(blocks)  # (block, method)
    stat, p = friedmanchisquare(*data.T)
    ranks = np.mean([rankdata(-row) for row in data], axis=0)  # rank 1 = highest
    k, n = len(methods), len(data)
    cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * n))
    print(f"\nFriedman {label}: stat {stat:.2f}  p {p:.2e}  N={n}  CD Nemenyi={cd:.3f}")
    for m, r in sorted(zip(methods, ranks), key=lambda x: x[1]):
        print(f"  {m:10s} rank medio {r:.3f}")


def main():
    methods = None
    mcc_blocks, time_blocks = [], []
    for name in DATASETS:
        path = f"{name}/batch{SUFFIX}_{name}.json"
        if not os.path.exists(path):
            print(f"{name}: missing")
            continue
        data = json.load(open(path))
        ref = json.load(open(REF.format(n=name)))["finale"]["outer_folds"]
        methods = ["K=1"] + data["rules"]
        for variant in VARIANTS:
            for degree in data["degrees"]:
                rows = {m: ([], [], []) for m in methods}
                rebuilds = timed_out = failed = 0
                for o, fold in enumerate(data["outer_folds"]):
                    ref_cell = ref[o][variant]["by_degree"][str(degree)]
                    values = {"K=1": cell_values(ref_cell)}
                    for rule, cell in fold[variant]["by_degree"][str(degree)].items():
                        values[rule] = cell_values(cell)
                        grid = cell["svm_selection_grid"]
                        rebuilds += sum(r.get("n_rebuilds", 0) for r in grid)
                        timed_out += sum(bool(r.get("timed_out")) for r in grid)
                        failed += sum(bool(r.get("failed")) for r in grid)
                    for m in methods:
                        for i in range(3):
                            rows[m][i].append(values[m][i])
                    mcc_blocks.append([values[m][0] for m in methods])
                    time_blocks.append([-values[m][1] for m in methods])  # rank 1 = fastest
                print(f"\n{name} {variant} grado {degree}  (regole batch: scadute {timed_out}, "
                      f"fallite {failed}, ricostruzioni {rebuilds})")
                base_time = np.mean(rows["K=1"][1])
                for m in methods:
                    mcc, t, cols = rows[m]
                    print(f"  {m:10s} MCC {fmt(mcc)}  tempo {np.mean(t):9.1f}s (x{base_time / np.mean(t):5.2f} vs K=1)"
                          f"  colonne {np.mean(cols):7.1f}")
    if methods and len(mcc_blocks) > 1:
        friedman(mcc_blocks, methods, "MCC test")
        friedman(time_blocks, methods, "tempo di esecuzione (rank 1 = piu' veloce)")


if __name__ == "__main__":
    main()
