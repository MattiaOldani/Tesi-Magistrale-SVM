import json
import math
import os
import sys
import time

import gurobipy as gp
import numpy as np
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

import meta_exhaustive_motore_fit as iter13

N_JOBS = int(os.environ.get("N_JOBS", "32"))

ENGINES_GUROBI = {
    "cold_barrier": {"method": 2, "crossover": 0},
    "cold_barrier_numeric": {"method": 2, "crossover": 0, "numeric_focus": 3},
    "cold_barrier_crossover": {"method": 2, "crossover": 1},
    "cold_barrier_crossover_numeric": {"method": 2, "crossover": 1, "numeric_focus": 3},
    "cold_dual": {"method": 1},
    "cold_dual_numeric": {"method": 1, "numeric_focus": 3},
}
ENGINES = list(ENGINES_GUROBI.keys())


def evaluate(y_true, y_prediction):
    TP = int(np.sum((y_prediction == 1) & (y_true == 1)))
    FP = int(np.sum((y_prediction == 1) & (y_true == -1)))
    TN = int(np.sum((y_prediction == -1) & (y_true == -1)))
    FN = int(np.sum((y_prediction == -1) & (y_true == 1)))

    recall = TP / (TP + FN) if (TP + FN) else 0
    precision = TP / (TP + FP) if (TP + FP) else 0
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    fpr = FP / (FP + TN) if (FP + TN) else 1
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0
    denom = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    mcc = ((TP * TN) - (FP * FN)) / denom if denom else 0
    balanced_accuracy = (recall + (TN / (TN + FP) if (TN + FP) else 0)) / 2

    return recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc


def solve_gurobi(
    train_features, train_labels, c_vector, method, numeric_focus=None, crossover=None
):
    model = gp.Model()
    model.setParam("Threads", 1)
    model.setParam("OutputFlag", 0)
    model.setParam("Method", method)
    model.setParam("LogFile", os.devnull)
    if numeric_focus is not None:
        model.setParam("NumericFocus", numeric_focus)
    if crossover is not None:
        model.setParam("Crossover", crossover)

    n = train_features.shape[1]
    w = model.addVars(n, lb=-gp.GRB.INFINITY, name="w")
    b = model.addVar(lb=-gp.GRB.INFINITY, name="b")
    slack = model.addVars(train_features.shape[0], lb=0.0, name="slack")
    for t, (feature, label) in enumerate(zip(train_features, train_labels)):
        model.addConstr(
            label * (gp.quicksum(w[j] * feature[j] for j in range(n)) + b)
            >= 1 - slack[t]
        )
    model.setObjective(
        0.5 * gp.quicksum(wi * wi for wi in w.values())
        + gp.quicksum(
            float(c_vector[t]) * slack[t] for t in range(train_features.shape[0])
        ),
        gp.GRB.MINIMIZE,
    )

    wall_start = time.time()
    model.optimize()
    wall_time = time.time() - wall_start

    ok = model.Status == gp.GRB.OPTIMAL
    weights = np.array([w[j].X for j in range(n)]) if ok else None
    bias = b.X if ok else None
    return ok, weights, bias, wall_time, model.Status


def run_engine(
    tag,
    train_features,
    test_features,
    train_labels,
    test_labels,
    C,
    balanced,
    engine,
    per_row_C_fn,
):
    c_vector = per_row_C_fn(train_labels, C, balanced)
    ok, weights, bias, wall_time, status = solve_gurobi(
        train_features, train_labels, c_vector, **ENGINES_GUROBI[engine]
    )

    result = {
        "dataset": tag["dataset"],
        "fold_index": tag["fold_index"],
        "variant": tag["variant"],
        "algo": tag["algo"],
        "engine": engine,
        "C": C,
        "n_features": train_features.shape[1],
        "wall_time": wall_time,
        "status": status,
        "ok": ok,
    }
    if ok:
        predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
        recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(
            test_labels, predictions
        )
        result.update(
            recall=recall,
            precision=precision,
            accuracy=accuracy,
            FPR=fpr,
            f1=f1,
            balanced_accuracy=balanced_accuracy,
            mcc=mcc,
        )
    return result


def build_features_grade2(
    base_columns, train_raw, test_raw, selected_names, build_kernel_matrix_fn
):
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_scaled = scaler.transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    names, train_kernel = build_kernel_matrix_fn(base_columns, train_scaled)
    _, test_kernel = build_kernel_matrix_fn(base_columns, test_scaled)
    name_to_idx = {name: i for i, name in enumerate(names)}
    selected_idx = [name_to_idx[n] for n in selected_names]

    train_features = (
        np.hstack([train_scaled, train_kernel[:, selected_idx]])
        if selected_idx
        else train_scaled
    )
    test_features = (
        np.hstack([test_scaled, test_kernel[:, selected_idx]])
        if selected_idx
        else test_scaled
    )
    return train_features, test_features


def build_features_exhaustive(
    base_columns, train_raw, test_raw, selected_names_ordered
):
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_base = scaler.transform(train_raw)
    test_base = scaler.transform(test_raw)

    train_features = train_base.copy()
    test_features = test_base.copy()

    train_by_degree = {
        1: {name: train_base[:, i] for i, name in enumerate(base_columns)}
    }
    test_by_degree = {1: {name: test_base[:, i] for i, name in enumerate(base_columns)}}

    for name in selected_names_ordered:
        d = iter13.column_degree(name)
        if d == 2:
            base_names = list(train_by_degree[1].keys())
            train_vals = np.column_stack([train_by_degree[1][n] for n in base_names])
            test_vals = np.column_stack([test_by_degree[1][n] for n in base_names])
            names_pool, train_pool = iter13.build_kernel_matrix(base_names, train_vals)
            _, test_pool = iter13.build_kernel_matrix(base_names, test_vals)
        else:
            base_names = list(train_by_degree[1].keys())
            prev_names = list(train_by_degree[d - 1].keys())
            train_base_vals = np.column_stack(
                [train_by_degree[1][n] for n in base_names]
            )
            train_prev_vals = np.column_stack(
                [train_by_degree[d - 1][n] for n in prev_names]
            )
            test_base_vals = np.column_stack([test_by_degree[1][n] for n in base_names])
            test_prev_vals = np.column_stack(
                [test_by_degree[d - 1][n] for n in prev_names]
            )
            names_pool, train_pool = iter13.build_cross_kernel_matrix(
                base_names, train_base_vals, prev_names, train_prev_vals
            )
            _, test_pool = iter13.build_cross_kernel_matrix(
                base_names, test_base_vals, prev_names, test_prev_vals
            )

        idx = names_pool.index(name)
        train_col = train_pool[:, idx]
        test_col = test_pool[:, idx]

        column_scaler = StandardScaler()
        column_scaler.fit(train_col.reshape(-1, 1))
        train_col_scaled = column_scaler.transform(train_col.reshape(-1, 1)).flatten()
        test_col_scaled = column_scaler.transform(test_col.reshape(-1, 1)).flatten()

        train_by_degree.setdefault(d, {})[name] = train_col_scaled
        test_by_degree.setdefault(d, {})[name] = test_col_scaled

        train_features = np.hstack([train_features, train_col_scaled[:, None]])
        test_features = np.hstack([test_features, test_col_scaled[:, None]])

    return train_features, test_features


def save_checkpoint(results):
    with open("risultati_motore_migliorati.json", "w") as f:
        json.dump(
            {
                "config": {"engines": ENGINES, "gurobi_time_limit": None},
                "results": results,
            },
            f,
        )


def main():
    print(
        "Carico i target gia' pronti da 13/orange (nessuna ricostruzione necessaria)...",
        flush=True,
    )
    with open("INSERISCI_PERCORSO_RISULTATI/orange/final_orange.json") as f:
        final_orange = json.load(f)

    dataset = iter13.load_dataset("orange")
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(iter13.k_fold_splits(n_negative, n_positive, iter13.K_OUTER))

    targets = []
    for fold_index, fold in enumerate(final_orange["outer_folds"]):
        outer_train_idx, outer_test_idx = outer_splits[fold_index]
        train_raw = raw_features[outer_train_idx]
        test_raw = raw_features[outer_test_idx]
        train_labels = labels[outer_train_idx]
        test_labels = labels[outer_test_idx]

        for variant_key, balanced in (("normale", False), ("sbilanciata", True)):
            for algo in ("classic", "meta_exhaustive"):
                winner = fold[variant_key][algo]["winner_full"]
                selected_names = winner["selected_names"]
                C = winner["C"]

                if algo == "classic":
                    train_features, test_features = build_features_grade2(
                        base_columns,
                        train_raw,
                        test_raw,
                        selected_names,
                        iter13.build_kernel_matrix,
                    )
                else:
                    train_features, test_features = build_features_exhaustive(
                        base_columns, train_raw, test_raw, selected_names
                    )

                targets += [
                    {
                        "tag": {
                            "dataset": "orange",
                            "fold_index": fold_index,
                            "variant": variant_key,
                            "algo": algo,
                        },
                        "train_features": train_features,
                        "test_features": test_features,
                        "train_labels": train_labels,
                        "test_labels": test_labels,
                        "C": C,
                        "balanced": balanced,
                        "per_row_C_fn": iter13.per_row_C,
                    }
                ]
    print(f"{len(targets)} target caricati.", flush=True)
    print(
        f"Coda unica: {len(targets)} target x {len(ENGINES)} motori = {len(targets) * len(ENGINES)} solve...",
        flush=True,
    )

    engine_jobs = [
        delayed(run_engine)(
            t["tag"],
            t["train_features"],
            t["test_features"],
            t["train_labels"],
            t["test_labels"],
            t["C"],
            t["balanced"],
            engine,
            t["per_row_C_fn"],
        )
        for t in targets
        for engine in ENGINES
    ]

    results = []
    for row in Parallel(n_jobs=N_JOBS, verbose=10, return_as="generator_unordered")(
        engine_jobs
    ):
        results.append(row)
        save_checkpoint(results)

    save_checkpoint(results)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
