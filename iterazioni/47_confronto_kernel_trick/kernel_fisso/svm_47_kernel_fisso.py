"""47 - kernel fisso su orange, per il confronto con il kernel trick (SVC_KT).

Contesto. La tabella SVM fissa / SVM variabile / SVC_KT ha bisogno del kernel
fisso su tutti e sei i dataset. La versione migliorata (mean_and_std
lambda=3, warm_primal) con la regola di scelta di C unica (MCC medio interno
massimo, dal 25 settembre 2026) e' nella 44 per cancer, churn, german,
ionosphere e sonar. Manca orange, per cui non esiste nemmeno SVC_KT.

Cosa fa: nested 5+5, gradi 2-4, 13 valori di C, normale e sbilanciata, con
le stesse funzioni di 35/05 (selezione della SVM), 35/02 (SVC_KT) e 44
(scelta di C, fit finale cold_barrier, coda con checkpoint). Le funzioni sono
importate dagli script originali, non copiate, per avere la stessa macchina.
SVC_L e SVC_A non sono calcolate: il confronto e' solo SVM contro SVC_KT.

Uso: dentro orange/,  python3 ../svm_47_kernel_fisso.py orange
Riprende dal checkpoint ckpt_orange.pkl. Output: kernel_fisso_orange.json,
con outer_folds nella stessa forma del blocco `finale` della 44.
Variabili d'ambiente: N_JOBS (default 64), SMOKE=1 (1 outer fold, grado 2,
2 valori di C, 2 job)."""

import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
for sub in ("35_sistemazione_tesi/02_primo_test_nested", "35_sistemazione_tesi/05_validazione_finale",
            "44_kernel_fisso_iniziale_finale"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import svm_02_primo_test_nested as m02  # noqa: E402
import svm_05_validazione_finale as m05  # noqa: E402
import svm_44_kernel_fisso as m44  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
N_JOBS = int(os.environ.get("N_JOBS", "2" if SMOKE else "64"))
m05.N_JOBS = N_JOBS

DEGREES = [2] if SMOKE else [2, 3, 4]
Cs = [0.1, 1.0] if SMOKE else m05.Cs
BALANCES = [False, True]
K_OUTER = 5
K_INNER = 5
TASK_TIME_BUDGET = 60 if SMOKE else 5 * 60  # come churn, dimensioni simili


def variant_of(balanced):
    return "sbilanciata" if balanced else "normale"


def svc_kt_task(train_raw, train_labels, test_raw, test_labels, degree, C, balanced):
    """Un punto (grado, C) di SVC_KT: MCC interno (35/02) e fit finale sul
    test esterno a questo C, per poter rifare la scelta offline."""
    row = m02._svc_kt_C_task(train_raw, train_labels, K_INNER, degree, balanced, C)
    row["final"] = m02.fit_evaluate_svc_kt(train_raw, train_labels, test_raw, test_labels, degree, C, balanced)
    return row


def grid_time(rows):
    """Somma dei fit interni di una griglia di C di SVC_KT (plot_44_risultati)."""
    return sum(fm["total_wall_time"] for row in rows for fm in row["fold_metrics"])


def summary_of(outer_folds):
    """MCC (media, std ddof=1), colonne e tempo di esecuzione per cella e
    grado. Tempo di esecuzione = ricerca di C su tutta la griglia piu' fit
    finale, come in plot_44_risultati.per_method."""
    out = {}
    for variant in ("normale", "sbilanciata"):
        out[variant] = {}
        for degree in DEGREES:
            svm_mcc, svm_time, cols, kt_mcc, kt_time = [], [], [], [], []
            for fold in outer_folds:
                cell = fold[variant]["by_degree"][str(degree)]
                svm = cell["svm"]
                svm_mcc += [0.0 if svm.get("failed") else svm["mcc_final"]]
                svm_time += [sum(r["total_wall_time"] for r in cell["svm_selection_grid"]) + svm["total_wall_time"]]
                cols += [cell["n_selected_features"]]
                kt = fold[variant]["svc_kt_by_degree"][str(degree)]
                kt_mcc += [kt["final"]["mcc"]]
                kt_time += [grid_time(kt["C_grid"]) + kt["final"]["total_wall_time"]]
            ddof = 1 if len(outer_folds) > 1 else 0
            out[variant][str(degree)] = {
                "svm_mcc": [float(np.mean(svm_mcc)), float(np.std(svm_mcc, ddof=ddof))],
                "svm_t_esecuzione": float(np.mean(svm_time)),
                "svm_colonne": [float(np.mean(cols)), float(np.std(cols, ddof=ddof))],
                "svc_kt_mcc": [float(np.mean(kt_mcc)), float(np.std(kt_mcc, ddof=ddof))],
                "svc_kt_t_esecuzione": float(np.mean(kt_time)),
            }
    return out


def main():
    name = sys.argv[-1]
    ckpt_path = f"ckpt_{name}.pkl"
    n_outer = 1 if SMOKE else K_OUTER

    dataset = m44.load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    outer_splits = list(m44.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), K_OUTER))

    kernel_specs = {degree: m05.build_kernel_spec(base_columns, degree) for degree in DEGREES}
    name_to_idx = {d: {n: i for i, n in enumerate(s["names"])} for d, s in kernel_specs.items()}
    for degree in DEGREES:
        print(f"  {name} grado {degree}: {len(kernel_specs[degree]['names'])} candidati", flush=True)

    store = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            store = pickle.load(f)
        print(f"=== {name}: resume dal checkpoint ({len(store)} risultati)", flush=True)

    def outer_data(i):
        train_idx, test_idx = outer_splits[i]
        return raw_features[train_idx], labels[train_idx], raw_features[test_idx], labels[test_idx]

    # coda 1: selezioni della SVM e griglia di SVC_KT
    queue1 = []
    for i in range(n_outer):
        train_raw, train_labels, test_raw, test_labels = outer_data(i)
        inner_splits = list(m44.k_fold_splits(
            int(np.sum(train_labels == -1)), int(np.sum(train_labels == 1)), K_INNER))
        for balanced in BALANCES:
            for degree in DEGREES:
                for C in Cs:
                    queue1 += [(("sel", i, variant_of(balanced), degree, C), m05.run_svm_tuned,
                                (train_raw, train_labels, kernel_specs[degree], inner_splits, C, balanced,
                                 TASK_TIME_BUDGET))]
                    queue1 += [(("kt", i, variant_of(balanced), degree, C), svc_kt_task,
                                (train_raw, train_labels, test_raw, test_labels, degree, C, balanced))]
    # selezioni di grado alto per prime: meno coda finale
    queue1.sort(key=lambda t: (t[0][0] != "sel", -t[0][3]))
    max_candidates = max(len(s["names"]) for s in kernel_specs.values())
    n_jobs1 = m05.safe_n_jobs(int(len(raw_features) * (K_OUTER - 1) / K_OUTER) * K_INNER, max_candidates)
    m44.run_queue(f"{name} coda 1 (selezioni + SVC_KT)", queue1, store, ckpt_path, n_jobs1)

    # coda 2: C della SVM con la regola unica, fit finale sul train esterno
    choice = {}
    queue2 = []
    for i in range(n_outer):
        train_raw, train_labels, test_raw, test_labels = outer_data(i)
        for balanced in BALANCES:
            variant = variant_of(balanced)
            for degree in DEGREES:
                grid = [store[("sel", i, variant, degree, C)] for C in Cs]
                row, level = m44.choose_C_by_mcc(grid)
                choice[(i, variant, degree)] = (grid, row, level)
                idx = np.asarray([name_to_idx[degree][n] for n in row.get("selected_names", [])], dtype=np.intp)
                spec = kernel_specs[degree]
                queue2 += [(("fin", i, variant, degree), m44.fit_final_svm,
                            (train_raw, train_labels, test_raw, test_labels, spec["combo_indices"][idx],
                             spec["coeffs"][idx], row["C"], balanced))]
    m44.run_queue(f"{name} coda 2 (fit finali SVM)", queue2, store, ckpt_path, N_JOBS)

    outer_folds = []
    for i in range(n_outer):
        fold = {}
        for balanced in BALANCES:
            variant = variant_of(balanced)
            by_degree, svc_kt = {}, {}
            for degree in DEGREES:
                grid, row, level = choice[(i, variant, degree)]
                names = row.get("selected_names", [])
                svm = dict(store[("fin", i, variant, degree)])
                svm.update({"n_selected_features": len(names), "selected_names": names, "chosen_C": row["C"]})
                by_degree[str(degree)] = {"svm_chosen_C": row["C"], "fallback_level": level,
                                          "n_selected_features": len(names), "svm_selection_grid": grid,
                                          "svm": svm, "rule": "mean_and_std_3", "engine": "warm_primal"}

                kt_grid = [store[("kt", i, variant, degree, C)] for C in Cs]
                best = max(kt_grid, key=lambda r: r["mcc_mean"])
                svc_kt[str(degree)] = {"C_grid": kt_grid, "chosen_C": best["C"], "final": best["final"]}
            fold[variant] = {"outer_test_size": len(outer_splits[i][1]), "svc_kt_by_degree": svc_kt,
                             "by_degree": by_degree}
        outer_folds += [fold]

    output = {
        "outer_folds": outer_folds,
        "summary": summary_of(outer_folds),
        "rule": "mean_and_std_3",
        "engine": "warm_primal",
        "c_selection": "MCC medio interno massimo, uguale per SVM e SVC_KT (a parita' il C piu' piccolo)",
        "degrees": DEGREES,
        "Cs": Cs,
        "task_time_budget_seconds": TASK_TIME_BUDGET,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "n_outer_completed": n_outer,
        "smoke": SMOKE,
        "complete": not SMOKE,
    }
    out_path = f"kernel_fisso_{name}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, default=m44.to_jsonable)
    print(f"{name}: scritto {out_path}", flush=True)
    print(json.dumps(output["summary"], indent=1), flush=True)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
