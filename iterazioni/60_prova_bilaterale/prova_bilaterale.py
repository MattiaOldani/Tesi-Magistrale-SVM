"""Quick check: one-sided rule (only g<0 can enter, as in the thesis) against
two-sided rule (g of either sign can enter, w free).

Machine: 57 batch, K=1 (rule rel:1e-9), engine hybrid, mean_and_std lambda=3,
nested 5x5, 13 C, normal and balanced, C by highest inner MCC, final fit on
the outer train. Two-sided score: a candidate enters as phi_j or, equivalently
(w free), as -phi_j, whose fold gradients are -g. Its score is the better of
the two, min(mu + 3 sd, -mu + 3 sd) = -|mu| + 3 sd.

Local run: the folds can differ from the server ones (pandas sort), so compare
the two arms with each other, not with the thesis numbers.

Usage: python3 prova_bilaterale.py <dataset> <degree>   (from a folder holding <dataset>.csv)"""
import os
import sys
import time

os.environ.setdefault("ENGINE", "hybrid")
sys.path.insert(0, os.environ.get("D57", "/home/mattia/magistrale/Tesi-Magistrale/iterazioni/57_selezione_multipla"))
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
import svm_57_batch as b57  # noqa: E402

m44 = b57.m44
one_sided = m44.rule_score


def two_sided(fold_gradients, lambda_value):
    stacked = np.stack(fold_gradients, axis=0)
    return -np.abs(stacked.mean(axis=0)) + lambda_value * stacked.std(axis=0, ddof=1)


def task(two, *args):
    m44.rule_score = two_sided if two else one_sided  # per process (loky workers)
    try:
        return b57.run_svm_batch(*args)
    except Exception as e:
        return {"failed": True, "timed_out": False, "mcc": [], "error": repr(e), "total_wall_time": 0.0}


def main():
    name, degree = sys.argv[1], int(sys.argv[2])
    data = m44.load_dataset(name)
    cols = data.columns.values
    raw = data[cols[:-1]].to_numpy(dtype=float)
    labels = data[cols[-1]].to_numpy()
    spec = m44.build_kernel_spec(cols[:-1], degree)
    outer = list(m44.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), 5))
    inner = [list(m44.k_fold_splits(int(np.sum(labels[tr] == -1)), int(np.sum(labels[tr] == 1)), 5))
             for tr, _ in outer]
    budget = {**m44.TASK_TIME_BUDGET, "orange": 300}[name]
    rule = ("rel", 1e-9)
    keys = [(two, o, bal, C) for two in (False, True) for o in range(5) for bal in (False, True) for C in m44.Cs]
    t0 = time.time()
    rows = Parallel(n_jobs=int(os.environ.get("N_JOBS", "7")))(
        delayed(task)(two, raw[outer[o][0]], labels[outer[o][0]], spec["combo_indices"], spec["coeffs"],
                      inner[o], C, bal, rule, budget) for two, o, bal, C in keys)
    store = dict(zip(keys, rows))
    print(f"{name} grado {degree}: {len(keys)} selezioni in {time.time() - t0:.0f} s\n")
    print(f"{'modalita':<12}{'regola':<12}{'MCC est.':>16}{'colonne':>9}{'tempo sel.':>12}{'scadute':>9}{'w<0 su sel.':>13}")
    for bal in (False, True):
        for two in (False, True):
            mcc, ncol, tsel, nto, neg = [], [], [], 0, []
            for o, (tr, te) in enumerate(outer):
                grid = [dict(store[(two, o, bal, C)], C=C) for C in m44.Cs]
                nto += sum(bool(r.get("timed_out")) for r in grid)
                tsel += [sum(r["total_wall_time"] for r in grid)]
                win, _ = m44.choose_C_by_mcc(grid)
                sel = win.get("selected_idx", [])
                fin = m44.fit_final_svm(raw[tr], labels[tr], raw[te], labels[te], spec["combo_indices"][sel],
                                        spec["coeffs"][sel], win["C"], bal)
                mcc += [fin["mcc_final"]]
                ncol += [len(sel)]
                # sign of the final weights of the selected columns (after the n base features)
                if "weights" in fin:
                    w = np.asarray(fin["weights"])[-len(sel):] if sel else np.array([])
                    neg += [float(np.mean(w < 0)) if len(w) else 0.0]
            label = "bilaterale" if two else "unilaterale"
            negs = f"{np.mean(neg):.2f}" if neg else "-"
            print(f"{'sbil.' if bal else 'normale':<12}{label:<12}{np.mean(mcc):>8.3f} ± {np.std(mcc, ddof=1):.3f}"
                  f"{np.mean(ncol):>9.1f}{np.mean(tsel):>11.0f}s{nto:>6}/65{negs:>13}")
            print(f"{'':<24}MCC per fold: {' '.join(f'{x:.3f}' for x in mcc)}")


if __name__ == "__main__":
    main()
