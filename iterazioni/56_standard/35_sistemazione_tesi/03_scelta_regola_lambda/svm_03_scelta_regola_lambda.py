"""Sotto-iterazione 35/03: confronto di TUTTE le regole di selezione
storiche (le stesse 11 di iterazioni/03_confronto_SVM_regole_SVC +
04_confronto_SVM_motore_SVC, rules.py copiato identico), non solo
mean_and_std - la scelta della REGOLA (quale tipo) e del suo iperparametro
(lambda, solo per mean_and_std) nello stesso giro.

Rispetto al blocco storico (03/04), tre differenze esplicite:
- lambda per mean_and_std ristretto a {0,1,2,3} (interi) - il 4 punto
  finale di 07_stima_del_lambda, senza lo 0.5 del grigio iniziale di
  03/04, ormai superato.
- C=1 esplicito e balanced/sbilanciata aggiunta come asse (03/04 storiche
  non avevano affatto la variante bilanciata - C=1 implicito e uniforme
  per ogni riga, mai pesato per classe). Qui si usa per_row_C con C=1 fisso,
  pesato per classe quando balanced=True - stessa formula del resto del
  progetto dalla 06 in poi.
- K esteso a 2..10 (03/04 storiche partivano da K=3) - il "solo la passata"
  richiesta include anche K=2.

Motore: cold_barrier (Method=2, Crossover=0, ricostruito da zero ogni
colonna) - "il motore vecchio", lo stesso di 03_confronto_SVM_regole_SVC
e identico all'engine cold_barrier di 04_confronto_SVM_motore_SVC. Il
confronto tra motori e' la 35/04 successiva, qui il motore e' un fisso
(non un asse).

Nessuna nested: singola passata K-fold per ogni K, come le iterazioni
storiche - non outer/inner.

Kernel: quadratico (grado 2) storico, colonne i<=j su feature base,
scala sqrt(2) sui termini incrociati - stessa build_kernel_matrix di
03/04, non la generalizzazione multi-grado di 35/02 (qui il grado non e'
in discussione)."""

import json
import math
import os
import sys
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rules import (
    BetterMinimizeNegativeFeaturesSR,
    MaxAcrossFoldsSR,
    MaximizeMetricSR,
    MeanAndStdGradientSR,
    MedianGradientSR,
    MinAcrossFoldsSR,
    MinimizeMetricSR,
    MinimizeNegativeFeaturesSR,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_JOBS = int(os.environ.get("N_JOBS", "32"))  # server condiviso, non la riserva dedicata di 35/02 - vedi memoria server-32-core-condiviso

SOLVE_TIME_LIMIT = 15
SVC_MAX_ITER = 1_000_000

C_FIXED = 1.0
K_VALUES = list(range(2, 11))  # 2..10
BALANCES = [False, True]
LAMBDAS = [0, 1, 2, 3]
ENGINE_NAME = "cold_barrier"

TASK_TIME_BUDGET = {
    "cancer": 5 * 60,
    "churn": 5 * 60,
    "german": 15 * 60,
    "ionosphere": 5 * 60,
    "sonar": 15 * 60,
}

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
COMMON_METRICS = ["wall_times", "objectives"] + QUALITY_METRICS


def load_dataset(name):
    dataset = pd.read_csv(f"{name}.csv")
    dataset = dataset.sample(frac=1, random_state=25).reset_index(drop=True)
    dataset.sort_values(by=dataset.columns.values[-1], inplace=True)

    columns = dataset.columns.values
    labels = dataset[columns[-1]].to_numpy()
    labels = np.where(labels == labels.min(), -1, 1)
    dataset[columns[-1]] = labels

    return dataset


def class_weights(labels):
    n = len(labels)
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == -1))
    return {1: n / (2 * n_pos), -1: n / (2 * n_neg)}


def per_row_C(train_labels, C, balanced):
    if not balanced:
        return np.full(len(train_labels), float(C))
    weights = class_weights(train_labels)
    return np.array([C * weights[label] for label in train_labels])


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
    balanced_accuracy = (recall + (1 - fpr)) / 2

    mcc_denominator = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    mcc = (TP * TN - FP * FN) / mcc_denominator if mcc_denominator else 0

    return recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc


def metrics_dict(recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc):
    return {
        "recall": recall, "precision": precision, "accuracy": accuracy, "FPR": fpr,
        "f1": f1, "balanced_accuracy": balanced_accuracy, "mcc": mcc,
    }


def k_fold_splits(n_negative, n_positive, k):
    negative_idx = np.array_split(np.arange(n_negative), k)
    positive_idx = np.array_split(np.arange(n_negative, n_negative + n_positive), k)

    for i in range(k):
        test_idx = np.concatenate([negative_idx[i], positive_idx[i]])
        train_idx = np.concatenate(
            [negative_idx[t] for t in range(k) if t != i]
            + [positive_idx[t] for t in range(k) if t != i]
        )
        yield train_idx, test_idx


def build_kernel_matrix(base_columns, base_features):
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def solve_cold_barrier(train_features, train_labels, c_vector):
    model = gp.Model("SVM_regole")
    model.setParam("Threads", 1)
    model.setParam("OutputFlag", 0)
    model.setParam("Method", 2)
    model.setParam("Crossover", 0)
    model.setParam("TimeLimit", SOLVE_TIME_LIMIT)
    model.setParam("LogFile", os.devnull)

    n_rows, n = train_features.shape
    vars_all = model.addMVar(n + 1, lb=-gp.GRB.INFINITY, name="wb")
    w = vars_all[:n]
    slack = model.addMVar(n_rows, lb=0.0, name="slack")

    coeff_matrix = train_labels[:, None] * np.hstack([train_features, np.ones((n_rows, 1))])
    constr = model.addConstr(coeff_matrix @ vars_all >= 1 - slack, name="hyperplane")
    model.setObjective(0.5 * (w @ w) + c_vector @ slack, gp.GRB.MINIMIZE)
    model.optimize()

    if model.Status != gp.GRB.OPTIMAL:
        return None, None, None, model.Runtime, None

    weights = vars_all.X[:n]
    bias = vars_all.X[n]
    dual_multiplier = constr.Pi
    return weights, bias, model.ObjVal, model.Runtime, dual_multiplier


def run_svm(task):
    full_start = time.time()  # 56: tempo completo, dall'ingresso (pool e primo solve compresi)
    name = task["name"]
    k = task["k"]
    rule = task["rule"]
    lambda_value = task.get("lambda")
    C = task["C"]
    balanced = task["balanced"]
    time_budget = task["time_budget"]

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    n_features = len(base_columns)

    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(k_fold_splits(n_negative, n_positive, k))

    kernel_names = None
    scaled_base_by_fold = []
    kernel_matrix_by_fold = []
    c_vector_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled = scaler.transform(raw_base_features)
        scaled_base_by_fold += [scaled]
        names, matrix = build_kernel_matrix(base_columns, scaled)
        kernel_names = names
        kernel_matrix_by_fold += [matrix]
        c_vector_by_fold += [per_row_C(labels[train_idx], C, balanced)]

    n_candidates = len(kernel_names)
    selected = [0] * n_candidates

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {
        "K_fold": k, "engine": ENGINE_NAME, "rule": rule.get_description(),
        "lambda": lambda_value, "C": C, "balanced": balanced,
        "feature_initial_number": n_features, "kernel_dimension": n_candidates,
        "dataset_dimension": len(dataset),
    }
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]

    added = 0
    failed = False
    timed_out = False
    wall_start = time.time()

    while sum(selected) <= len(selected):
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        fold_gradients = [None] * k
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(splits):
            train_features = current_features_by_fold[fold_i][train_idx]
            train_labels = labels[train_idx]
            test_features = current_features_by_fold[fold_i][test_idx]
            test_labels = labels[test_idx]

            fold_wall_start = time.time()
            weights, bias, objective, gtime, dual = solve_cold_barrier(
                train_features, train_labels, c_vector_by_fold[fold_i]
            )
            fold_wall = time.time() - fold_wall_start
            if weights is None:
                iteration_failed = True
                break

            predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
            recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(
                test_labels, predictions
            )

            iter_metrics["gurobi_times"] += [gtime]
            iter_metrics["wall_times"] += [fold_wall]
            iter_metrics["objectives"] += [objective]
            iter_metrics["recall"] += [recall]
            iter_metrics["precision"] += [precision]
            iter_metrics["accuracy"] += [accuracy]
            iter_metrics["FPR"] += [fpr]
            iter_metrics["f1"] += [f1]
            iter_metrics["balanced_accuracy"] += [balanced_accuracy]
            iter_metrics["mcc"] += [mcc]

            gradient = -(train_labels * dual) @ kernel_matrix_by_fold[fold_i][train_idx, :]
            fold_gradients[fold_i] = gradient.tolist()

        if iteration_failed:
            failed = True
            break

        for metric in metrics:
            data[metric] += [sum(iter_metrics[metric]) / k]

        gradient = rule.get_best_gradient({
            "gradient": fold_gradients, "lambda": lambda_value,
            "recall": iter_metrics["recall"], "precision": iter_metrics["precision"],
            "accuracy": iter_metrics["accuracy"], "FPR": iter_metrics["FPR"],
            "f1": iter_metrics["f1"], "objectives": iter_metrics["objectives"],
            "mcc": iter_metrics["mcc"], "balanced_accuracy": iter_metrics["balanced_accuracy"],
        })

        min_value = min(gradient)
        if min_value >= 0:
            break

        index = gradient.index(min_value)
        while selected[index] == 1 and min_value < 0:
            gradient[index] = 0
            min_value = min(gradient)
            index = gradient.index(min_value)

        if min_value >= 0:
            break

        selected[index] = 1
        added += 1

        for fold_i in range(k):
            new_column = kernel_matrix_by_fold[fold_i][:, index]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )

    data["total_wall_time"] = time.time() - full_start
    data["new_feature_number"] = added
    data["final_feature_number"] = n_features + added
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = [kernel_names[i] for i in range(n_candidates) if selected[i]]

    return data


def run_svc_kt_reference(task):
    name = task["name"]
    k = task["k"]
    C = task["C"]
    balanced = task["balanced"]

    def quadratic_kernel(X, Y):
        return (X @ Y.T) ** 2

    dataset = load_dataset(name)
    columns = dataset.columns.values
    labels = dataset[columns[-1]].to_numpy()
    features = dataset[columns[:-1]].to_numpy(dtype=float)

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    per_fold = {m: [] for m in QUALITY_METRICS + ["converged"]}
    wall_start = time.time()
    for train_idx, test_idx in k_fold_splits(n_negative, n_positive, k):
        train_features = features[train_idx]
        train_labels = labels[train_idx]
        test_features = features[test_idx]
        test_labels = labels[test_idx]

        scaler = StandardScaler()
        train_features = scaler.fit_transform(train_features)
        test_features = scaler.transform(test_features)

        class_weight = class_weights(train_labels) if balanced else None
        model = SVC(kernel=quadratic_kernel, C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)
        model.fit(train_features, train_labels)
        predictions = model.predict(test_features)

        recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)
        result = metrics_dict(recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc)
        for metric in QUALITY_METRICS:
            per_fold[metric] += [result[metric]]
        per_fold["converged"] += [model.fit_status_ == 0]
    wall_time = time.time() - wall_start

    data = {"K_fold": k, "C": C, "balanced": balanced, "total_wall_time": wall_time}
    for metric in QUALITY_METRICS:
        data[metric] = sum(per_fold[metric]) / k
    data["converged"] = sum(per_fold["converged"]) / k

    return data


def build_rule_configs():
    single_rules = [
        BetterMinimizeNegativeFeaturesSR("minimize_negatives_better"),
        MedianGradientSR("median"),
        MinimizeNegativeFeaturesSR("minimize_negatives"),
        MaximizeMetricSR("maximize_recall", metric="recall"),
        MaximizeMetricSR("maximize_accuracy", metric="accuracy"),
        MaximizeMetricSR("maximize_precision", metric="precision"),
        MaximizeMetricSR("maximize_f1", metric="f1"),
        MaximizeMetricSR("maximize_mcc", metric="mcc"),
        MaximizeMetricSR("maximize_baccuracy", metric="balanced_accuracy"),
        MinimizeMetricSR("minimize_FPR", metric="FPR"),
        MinimizeMetricSR("minimize_objective", metric="objectives"),
        MinAcrossFoldsSR("min_across_folds"),
        MaxAcrossFoldsSR("max_across_folds"),
    ]
    configs = [{"rule": rule, "lambda": None} for rule in single_rules]
    configs += [
        {"rule": MeanAndStdGradientSR("mean_and_std"), "lambda": lambda_value}
        for lambda_value in LAMBDAS
    ]
    return configs


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]
    rule_configs = build_rule_configs()

    print(f"{name}: {len(rule_configs)} configurazioni di regola (11 fisse + mean_and_std "
          f"a lambda={LAMBDAS}), motore={ENGINE_NAME}, C={C_FIXED}, K={K_VALUES}, "
          f"balanced={BALANCES}, budget {time_budget/60:.0f} min/task", flush=True)

    svm_tasks = [
        {
            "name": name, "k": k, "rule": cfg["rule"], "lambda": cfg["lambda"],
            "C": C_FIXED, "balanced": balanced, "time_budget": time_budget,
        }
        for k in K_VALUES
        for balanced in BALANCES
        for cfg in rule_configs
    ]
    svc_tasks = [
        {"name": name, "k": k, "C": C_FIXED, "balanced": balanced}
        for k in K_VALUES
        for balanced in BALANCES
    ]

    print(f"{name}: {len(svm_tasks)} task SVM, {len(svc_tasks)} task SVC_KT", flush=True)

    svm_results = Parallel(n_jobs=N_JOBS, verbose=10)(
        delayed(run_svm)(task) for task in svm_tasks
    )
    svc_results = Parallel(n_jobs=N_JOBS, verbose=10)(
        delayed(run_svc_kt_reference)(task) for task in svc_tasks
    )

    results = {
        "svm": svm_results, "svc": svc_results, "C": C_FIXED, "engine": ENGINE_NAME,
        "lambdas": LAMBDAS, "k_values": K_VALUES, "balances": BALANCES,
    }

    with open(f"scelta_regola_lambda_{name}.json", "w") as f:
        json.dump(results, f)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
