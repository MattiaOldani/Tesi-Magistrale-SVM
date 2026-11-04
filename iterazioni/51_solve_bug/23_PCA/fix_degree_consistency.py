"""Correzione una-tantum: allinea a MAX_DEGREE=10 i fold che erano gia'
completi nel checkpoint quando MAX_DEGREE e' stato abbassato da 20 a 10
(vedi commento in svm_pca.py). Senza questa correzione, alcuni fold di un
outer-CV avrebbero usato un cap diverso da altri fold della stessa run,
rendendo la media sui fold non comparabile.

Per ogni combo (C x lambda, dentro pca_mode/pca_k/variante/fold) con
max_degree > 10, tronca selected_names e tutte le liste di
metrics_trajectory al round subito dopo l'ultima colonna di grado <= 10
(le metriche per quel round sono gia' state registrate live durante la
selezione, nessun ricalcolo Gurobi necessario per la parte "combo").
Poi rigioca choose_combo con le metriche corrette e, SOLO se il gruppo
contiene almeno un combo esposto, rifa' il fit finale vero (Gurobi) sul
test set esterno con final_fit_and_evaluate_pca, per garantire che "svm"
rifletta esattamente lo stesso identico procedimento usato per i fold
gia' nativamente a cap=10.

Uso: dentro churn/ o orange/, `python3 ../fix_degree_consistency.py <nome>`.
Scrive una copia di backup pca_<nome>.json.bak_prefix10 prima di
sovrascrivere.
"""
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svm_pca import (  # noqa: E402
    BASELINE_JSON,
    K_OUTER,
    MAX_DEGREE,
    build_new_algo_result,
    build_summary,
    choose_combo,
    column_degree,
    final_fit_and_evaluate_pca,
    k_fold_splits,
    load_dataset,
)


def truncate_combo(combo):
    """Tronca un combo esposto (max_degree > MAX_DEGREE) al round subito
    dopo l'ultima colonna di grado <= MAX_DEGREE. Ritorna un nuovo dict,
    non modifica l'originale."""
    names = combo["selected_names"]
    degrees = [column_degree(n) for n in names]
    cutoff = sum(1 for d in degrees if d <= MAX_DEGREE)

    traj = combo["metrics_trajectory"]
    new_traj = {metric: values[: cutoff + 1] for metric, values in traj.items()}

    new_combo = dict(combo)
    new_combo["selected_names"] = names[:cutoff]
    new_combo["n_selected"] = cutoff
    new_combo["max_degree"] = MAX_DEGREE if cutoff > 0 else 1
    new_combo["metrics_trajectory"] = new_traj
    new_combo["mcc"] = new_traj["mcc"][-1]
    new_combo["stopped_by_degree_cap"] = True
    new_combo["total_wall_time"] = float(sum(new_traj["wall_times"]))
    for diag_key in ("round_diagnostics", "column_scale_diagnostics", "layer_diagnostics"):
        new_combo[diag_key] = [
            d for d in combo[diag_key] if d["degree"] <= MAX_DEGREE
        ]
    return new_combo


def row_from_combo(combo):
    """Ricostruisce un dict compatibile con choose_combo/survives/
    total_distance (che leggono row[metric] direttamente) a partire da
    un'entry combo_summary (che tiene le liste sotto metrics_trajectory)."""
    row = {
        "C": combo["C"],
        "lambda": combo["lambda"],
        "failed": combo["failed"],
        "timed_out": combo["timed_out"],
        "total_wall_time": combo["total_wall_time"],
        "selected_names": combo["selected_names"],
        "pca_mode": combo["pca_mode"],
        "pca_k": combo["pca_k"],
        "pca_threshold_upper_bound_per_fold": combo["pca_threshold_upper_bound_per_fold"],
        "round_diagnostics": combo["round_diagnostics"],
        "column_scale_diagnostics": combo["column_scale_diagnostics"],
        "layer_diagnostics": combo["layer_diagnostics"],
    }
    # combo_summary() (richiamata dentro build_new_algo_result) rilegge
    # row[metric] per OGNI metrica sotto "gurobi_times" + COMMON_METRICS,
    # non solo QUALITY_METRICS - le ripropongo tutte cosi' com'erano gia'
    # in metrics_trajectory (gia' troncate se il combo era esposto).
    for metric, values in combo["metrics_trajectory"].items():
        row[metric] = values
    return row


def fix_dataset(name, fold_indices):
    path = f"pca_{name}.json"
    backup_path = f"{path}.bak_prefix10"
    if not os.path.exists(backup_path):
        shutil.copyfile(path, backup_path)
        print(f"backup salvato in {backup_path}")

    with open(path) as f:
        data = json.load(f)

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))

    with open(BASELINE_JSON[name]) as f:
        baseline_data = json.load(f)

    n_groups_touched = 0
    n_combos_truncated = 0
    n_refit = 0

    for i in fold_indices:
        fold = data["outer_folds"][i]
        outer_train_idx, outer_test_idx = outer_splits[i]
        train_raw = raw_features[outer_train_idx]
        train_labels = labels[outer_train_idx]
        test_raw = raw_features[outer_test_idx]
        test_labels = labels[outer_test_idx]
        baseline_fold = baseline_data["outer_folds"][i]

        for balanced, variant in ((False, "normale"), (True, "sbilanciata")):
            svc_by_C = {row["C"]: row for row in baseline_fold[variant]["svc_grid"]}
            for pca_mode, modes in fold[variant].items():
                for key, group in modes.items():
                    pca_k = group["pca_k"]
                    all_combos = group["all_combos"]
                    exposed = [c for c in all_combos if c["max_degree"] > MAX_DEGREE]
                    if not exposed:
                        continue
                    n_groups_touched += 1
                    n_combos_truncated += len(exposed)

                    new_combos = [
                        truncate_combo(c) if c["max_degree"] > MAX_DEGREE else c
                        for c in all_combos
                    ]
                    rows = [row_from_combo(c) for c in new_combos]
                    survivors, winner_row, fallback, degenerate = choose_combo(
                        rows, svc_by_C
                    )
                    winner_combo = next(
                        c for c in new_combos if c["C"] == winner_row["C"]
                    )

                    final_svm = final_fit_and_evaluate_pca(
                        train_raw, train_labels, test_raw, test_labels,
                        winner_combo["selected_names"], winner_combo["C"],
                        balanced, pca_mode, pca_k,
                    )
                    n_refit += 1

                    entry = build_new_algo_result(
                        rows, winner_row, survivors, fallback, degenerate,
                        final_svm, group["parallel_wall_time"],
                    )
                    entry["all_combos"] = new_combos
                    fold[variant][pca_mode][key] = entry

    pca_k_values = data["config"]["pca_k_values"]
    total_run_wall_time = data["summary"]["total_run_wall_time"]
    data["summary"] = build_summary(data["outer_folds"], pca_k_values)
    data["summary"]["total_run_wall_time"] = total_run_wall_time

    with open(path, "w") as f:
        json.dump(data, f)

    print(
        f"{name}: {n_groups_touched} gruppi toccati, {n_combos_truncated} combo"
        f" troncati, {n_refit} fit finali rifatti sui fold {fold_indices}"
    )


if __name__ == "__main__":
    dataset_name = sys.argv[-1]
    fold_indices = {"churn": [0, 1, 2], "orange": []}[dataset_name]
    if not fold_indices:
        print(f"{dataset_name}: nessun fold esposto a cap=20, niente da fare")
    else:
        fix_dataset(dataset_name, fold_indices)
