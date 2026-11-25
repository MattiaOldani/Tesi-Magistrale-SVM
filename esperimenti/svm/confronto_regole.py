import json
import math
import os
import sys
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from regole_confronto import BetterMinimizeNegativeFeaturesSR, MaxAcrossFoldsSR, MaximizeMetricSR, MeanAndStdGradientSR, MedianGradientSR, MinAcrossFoldsSR, MinimizeMetricSR, MinimizeNegativeFeaturesSR
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


SOLVE_TIME_LIMIT = 15


def load_dataset(name):
    dataset = pd.read_csv(f"INSERISCI_PERCORSO_DATASET/{name}/{name}.csv")
    dataset = dataset.sample(frac=1, random_state=25).reset_index(drop=True)
    dataset.sort_values(by=dataset.columns.values[-1], inplace=True)

    columns = dataset.columns.values
    labels = dataset[columns[-1]].to_numpy()
    labels = np.where(labels == labels.min(), -1, 1)
    dataset[columns[-1]] = labels

    return dataset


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

    return recall, precision, accuracy, fpr, f1


def build_kernel_matrix(base_columns, base_features):
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def solve_primal(train_features, train_labels):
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

    coeff_matrix = train_labels[:, None] * np.hstack(
        [train_features, np.ones((n_rows, 1))]
    )
    constr = model.addConstr(coeff_matrix @ vars_all >= 1 - slack, name="hyperplane")

    model.setObjective(0.5 * (w @ w) + slack.sum(), gp.GRB.MINIMIZE)

    model.optimize()

    if model.Status != gp.GRB.OPTIMAL:
        return None, None, None, model.Runtime, None

    weights = vars_all.X[:n]
    bias = vars_all.X[n]
    dual_multiplier = constr.Pi

    return weights, bias, model.ObjVal, model.Runtime, dual_multiplier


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


def run_svm(configuration):
    name = configuration["name"]
    k = configuration["k"]
    rule = configuration["rule"]
    lambda_value = configuration.get("lambda")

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
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled = scaler.transform(raw_base_features)
        scaled_base_by_fold += [scaled]
        names, matrix = build_kernel_matrix(base_columns, scaled)
        kernel_names = names
        kernel_matrix_by_fold += [matrix]

    n_candidates = len(kernel_names)
    selected = [0] * n_candidates

    metrics = ["objectives", "gurobi_times", "recall", "precision", "accuracy", "FPR", "f1"]
    data = {
        "K_fold": k,
        "rule": rule.get_description(),
        "lambda": lambda_value,
        "feature_initial_number": n_features,
        "kernel_dimension": n_candidates,
        "dataset_dimension": len(dataset),
    }
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]

    added = 0
    failed = False
    wall_start = time.time()
    while sum(selected) <= len(selected):
        fold_gradients = [None] * k
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(splits):
            train_features = current_features_by_fold[fold_i][train_idx]
            train_labels = labels[train_idx]
            test_features = current_features_by_fold[fold_i][test_idx]
            test_labels = labels[test_idx]

            weights, bias, objective, gurobi_time, dual = solve_primal(
                train_features, train_labels
            )
            if weights is None:
                iteration_failed = True
                break

            predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
            recall, precision, accuracy, fpr, f1 = evaluate(test_labels, predictions)

            iter_metrics["objectives"] += [objective]
            iter_metrics["gurobi_times"] += [gurobi_time]
            iter_metrics["recall"] += [recall]
            iter_metrics["precision"] += [precision]
            iter_metrics["accuracy"] += [accuracy]
            iter_metrics["FPR"] += [fpr]
            iter_metrics["f1"] += [f1]

            gradient = (
                -(train_labels * dual) @ kernel_matrix_by_fold[fold_i][train_idx, :]
            )
            fold_gradients[fold_i] = gradient.tolist()

        if iteration_failed:
            failed = True
            break

        for metric in metrics:
            data[metric] += [sum(iter_metrics[metric]) / k]

        gradient = rule.get_best_gradient(
            {
                "gradient": fold_gradients,
                "lambda": lambda_value,
                "recall": iter_metrics["recall"],
                "precision": iter_metrics["precision"],
                "accuracy": iter_metrics["accuracy"],
                "FPR": iter_metrics["FPR"],
                "f1": iter_metrics["f1"],
                "objectives": iter_metrics["objectives"],
            }
        )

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
    wall_time = time.time() - wall_start

    data["total_wall_time"] = wall_time
    data["new_feature_number"] = added
    data["final_feature_number"] = n_features + added
    data["failed"] = failed
    data["failed_at_added"] = added if failed else None

    return data


def run_svc(configuration):
    name = configuration["name"]
    k = configuration["k"]

    def quadratic_kernel(X, Y):
        return (X @ Y.T) ** 2

    dataset = load_dataset(name)
    columns = dataset.columns.values
    labels = dataset[columns[-1]].to_numpy()
    features = dataset[columns[:-1]].to_numpy(dtype=float)

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    data = {
        "K_fold": k,
        "recall": [],
        "precision": [],
        "accuracy": [],
        "FPR": [],
        "f1": [],
        "converged": [],
    }

    wall_start = time.time()
    for train_idx, test_idx in k_fold_splits(n_negative, n_positive, k):
        train_features = features[train_idx]
        train_labels = labels[train_idx]
        test_features = features[test_idx]
        test_labels = labels[test_idx]

        scaler = StandardScaler()
        train_features = scaler.fit_transform(train_features)
        test_features = scaler.transform(test_features)

        model = SVC(kernel=quadratic_kernel, C=1.0, max_iter=200_000_000)
        model.fit(train_features, train_labels)
        predictions = model.predict(test_features)

        recall, precision, accuracy, fpr, f1 = evaluate(test_labels, predictions)

        data["recall"] += [recall]
        data["precision"] += [precision]
        data["accuracy"] += [accuracy]
        data["FPR"] += [fpr]
        data["f1"] += [f1]
        data["converged"] += [model.fit_status_ == 0]
    wall_time = time.time() - wall_start

    data["total_wall_time"] = wall_time
    for metric in ("recall", "precision", "accuracy", "FPR", "f1"):
        data[metric] = sum(data[metric]) / k

    return data


def main():
    name = sys.argv[-1]
    ks = list(range(3, 11))

    rules = [
        BetterMinimizeNegativeFeaturesSR("minimize_negatives_better"),
        MedianGradientSR("median"),
        MinimizeNegativeFeaturesSR("minimize_negatives"),
        MaximizeMetricSR("maximize_recall", metric="recall"),
        MaximizeMetricSR("maximize_accuracy", metric="accuracy"),
        MaximizeMetricSR("maximize_precision", metric="precision"),
        MaximizeMetricSR("maximize_f1", metric="f1"),
        MinimizeMetricSR("minimize_FPR", metric="FPR"),
        MinimizeMetricSR("minimize_objective", metric="objectives"),
        MinAcrossFoldsSR("min_across_folds"),
        MaxAcrossFoldsSR("max_across_folds"),
    ]

    svm_tasks = []
    for k in ks:
        for rule in rules:
            svm_tasks += [{"name": name, "k": k, "rule": rule}]
        for lambda_value in [0, 0.5, 1, 2]:
            svm_tasks += [
                {
                    "name": name,
                    "k": k,
                    "rule": MeanAndStdGradientSR("mean_and_std"),
                    "lambda": lambda_value,
                }
            ]

    svm_results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_svm)(task) for task in svm_tasks
    )
    svc_results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_svc)({"name": name, "k": k}) for k in ks
    )

    results = {"svm": svm_results, "svc": svc_results}

    with open(f"confronto_regole_{name}.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
