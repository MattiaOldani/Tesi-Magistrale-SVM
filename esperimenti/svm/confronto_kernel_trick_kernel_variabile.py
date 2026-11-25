import json
import os
import pickle
import sys
import time

import numpy as np

import kernel_fisso_iniziale_finale as m44
import macchina_perfetta as m33
from regole_exhaustive import MeanAndStdGradientSR

SMOKE = os.environ.get("SMOKE") == "1"
N_JOBS = int(os.environ.get("N_JOBS", "2" if SMOKE else "48"))

Cs = [0.1, 1.0] if SMOKE else m33.Cs
BALANCES = [False, True]
K_OUTER = 5
K_INNER = 5
LAMBDA = 3
SCREENING_PERCENTILE = 0.9
FILTER_THRESHOLD = 0.2
PATIENCE = 55
MAX_DEGREE = 10**9
QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]


def variant_of(balanced):
    return "sbilanciata" if balanced else "normale"


def selection_task(base_columns, train_raw, train_labels, C, balanced, log_tag):
    rule = MeanAndStdGradientSR("mean_and_std")
    return m33.run_svm_selection_screening_filtro_stopping(
        base_columns, train_raw, train_labels, K_INNER, C, LAMBDA, balanced, rule,
        SCREENING_PERCENTILE, FILTER_THRESHOLD, PATIENCE, MAX_DEGREE, log_tag=log_tag,
    )


def usable(row):
    return (not row.get("failed") and not row.get("timed_out") and row.get("mcc")
            and len(row["selected_names"]) > 0)


def ranked(rows):
    return sorted((r for r in rows if usable(r)), key=lambda r: (-r["best_mcc_at_stop"], r["total_wall_time"]))


def ms(values):
    a = np.asarray(values, dtype=float)
    return [float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else float("nan")]


def main():
    name = sys.argv[-1]
    ckpt_path = f"ckpt_{name}.pkl"
    n_outer = 1 if SMOKE else K_OUTER

    dataset = m33.load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    outer_splits = list(m33.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), K_OUTER))

    store = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            store = pickle.load(f)
        print(f"=== {name}: resume dal checkpoint ({len(store)} risultati)", flush=True)

    def outer_data(i):
        train_idx, test_idx = outer_splits[i]
        return raw_features[train_idx], labels[train_idx], raw_features[test_idx], labels[test_idx]

    queue = []
    for i in range(n_outer):
        train_raw, train_labels, _, _ = outer_data(i)
        for balanced in BALANCES:
            for C in Cs:
                tag = f"{name} fold={i + 1} variant={variant_of(balanced)} C={C:.4g}"
                queue += [(("sel", i, variant_of(balanced), C), selection_task,
                           (base_columns, train_raw, train_labels, C, balanced, tag))]
    queue.sort(key=lambda t: t[0][3])
    m44.run_queue(f"{name} selezioni", queue, store, ckpt_path, N_JOBS)

    outer_folds = []
    for i in range(n_outer):
        train_raw, train_labels, test_raw, test_labels = outer_data(i)
        fold = {"outer_test_size": len(outer_splits[i][1])}
        for balanced in BALANCES:
            variant = variant_of(balanced)
            rows = [store[("sel", i, variant, C)] for C in Cs]
            chosen, final, n_tried = None, None, 0
            for row in ranked(rows):
                n_tried += 1
                start = time.time()
                final = m33.final_fit_and_evaluate_exhaustive(
                    base_columns, train_raw, train_labels, test_raw, test_labels,
                    row["selected_names"], row["C"], balanced)
                if final is not None:
                    final["refit_wall_time"] = time.time() - start
                    chosen = row
                    break
            if chosen is None:
                raise RuntimeError(f"{name} fold {i} {variant}: nessun C con fit finale riuscito")
            fold[variant] = {
                "chosen_C": chosen["C"],
                "n_C_provati_per_il_fit": n_tried,
                "n_C_falliti": sum(1 for r in rows if not usable(r)),
                "inner_mcc": chosen["best_mcc_at_stop"],
                "n_selected": len(chosen["selected_names"]),
                "max_degree": chosen["max_degree_reached"],
                "selection_time_sum_all_C": sum(r["total_wall_time"] for r in rows),
                "final": final,
                "per_C": rows,
            }
        outer_folds += [fold]

    summary = {}
    for variant in ("normale", "sbilanciata"):
        cells = [fold[variant] for fold in outer_folds]
        summary[variant] = {m: ms([c["final"][m] for c in cells]) for m in QUALITY_METRICS}
        summary[variant].update({
            "chosen_C": [c["chosen_C"] for c in cells],
            "n_colonne": ms([c["n_selected"] for c in cells]),
            "grado_max": ms([c["max_degree"] for c in cells]),
            "grado_max_per_fold": [c["max_degree"] for c in cells],
            "t_selezione_griglia": ms([c["selection_time_sum_all_C"] for c in cells]),
            "t_fit_finale": ms([c["final"]["total_wall_time"] for c in cells]),
            "t_esecuzione": ms([c["selection_time_sum_all_C"] + c["final"]["total_wall_time"] for c in cells]),
            "n_C_falliti_per_cella": [c["n_C_falliti"] for c in cells],
        })

    output = {
        "outer_folds": outer_folds,
        "summary": summary,
        "combo": f"scr{SCREENING_PERCENTILE}_filt{FILTER_THRESHOLD}_pat{PATIENCE}",
        "lambda": LAMBDA,
        "max_degree": MAX_DEGREE,
        "c_selection": "MCC interno (best_mcc_at_stop) massimo tra le esecuzioni riuscite, a parita' tempo minore",
        "Cs": Cs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "n_jobs": N_JOBS,
        "n_outer_completed": n_outer,
        "smoke": SMOKE,
        "complete": not SMOKE,
    }
    out_path = f"kernel_variabile_{name}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, default=m44.to_jsonable)
    print(f"{name}: scritto {out_path}", flush=True)
    print(json.dumps(summary, indent=1), flush=True)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
