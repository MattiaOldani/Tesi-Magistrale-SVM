import json
import os
import pickle
import sys

import numpy as np

import kernel_fisso_primo_nested as m02
import kernel_fisso_validazione as m05
import kernel_fisso_iniziale_finale as m44

SMOKE = os.environ.get("SMOKE") == "1"
N_JOBS = int(os.environ.get("N_JOBS", "2" if SMOKE else "64"))
m05.N_JOBS = N_JOBS

DEGREES = [2] if SMOKE else [2, 3, 4]
Cs = [0.1, 1.0] if SMOKE else m05.Cs
BALANCES = [False, True]
K_OUTER = 5
K_INNER = 5
TASK_TIME_BUDGET = 60 if SMOKE else 5 * 60


def variant_of(balanced):
    return "sbilanciata" if balanced else "normale"


def svc_kt_task(train_raw, train_labels, test_raw, test_labels, degree, C, balanced):
    row = m02._svc_kt_C_task(train_raw, train_labels, K_INNER, degree, balanced, C)
    row["final"] = m02.fit_evaluate_svc_kt(train_raw, train_labels, test_raw, test_labels, degree, C, balanced)
    return row


def grid_time(rows):
    return sum(fm["total_wall_time"] for row in rows for fm in row["fold_metrics"])


def summary_of(outer_folds):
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
    queue1.sort(key=lambda t: (t[0][0] != "sel", -t[0][3]))
    max_candidates = max(len(s["names"]) for s in kernel_specs.values())
    n_jobs1 = m05.safe_n_jobs(int(len(raw_features) * (K_OUTER - 1) / K_OUTER) * K_INNER, max_candidates)
    m44.run_queue(f"{name} coda 1 (selezioni + SVC_KT)", queue1, store, ckpt_path, n_jobs1)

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
