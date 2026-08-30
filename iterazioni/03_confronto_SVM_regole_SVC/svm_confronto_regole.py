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

# Third iteration: same K-fold as 02_confronto_SVM_K_SVC, but now the K
# folds are coupled again - each iteration, every fold's gradient is
# combined by a SelectionRule (rules.py) into a single gradient, and ONE
# shared column is picked and added for all folds. In the second iteration
# folds ran fully independent (pure K-fold CV, just to check for unlucky
# splits); here the whole point is comparing which combination rule steers
# the incremental selection best.


def load_dataset(name):
    dataset = pd.read_csv(f"{name}.csv")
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


def solve_primal(train_features, train_labels):
    model = gp.Model("SVM_regole")
    model.setParam("Threads", 1)
    model.setParam("OutputFlag", 0)
    model.setParam("Method", 2)
    model.setParam("Crossover", 0)
    model.setParam("LogFile", os.devnull)

    w = model.addVars(train_features.shape[1], lb=-gp.GRB.INFINITY, name="w")
    b = model.addVar(name="b")
    slack = model.addVars(train_features.shape[0], lb=0.0, name="slack")

    constrs = []
    for t, (feature, label) in enumerate(zip(train_features, train_labels)):
        constrs += [
            model.addConstr(
                label * (gp.quicksum(w[j] * feature[j] for j in range(len(w))) + b)
                >= 1 - slack[t],
                name=f"hyperplane_{t}",
            )
        ]

    model.setObjective(
        0.5 * gp.quicksum(wi * wi for wi in w.values()) + slack.sum(),
        gp.GRB.MINIMIZE,
    )

    model.optimize()

    weights = [w[j].X for j in range(len(w))]
    bias = b.X
    dual_multiplier = [constr.Pi for constr in constrs]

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
    n_features = len(columns) - 1

    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    kernel_names = []
    kernel_columns = {}
    for i in range(n_features):
        for j in range(i, n_features):
            m = 1 if i == j else math.sqrt(2)
            kname = f"{columns[i].strip()}#{columns[j].strip()}"
            kernel_names += [kname]
            kernel_columns[kname] = (
                m * dataset[columns[i]].to_numpy() * dataset[columns[j]].to_numpy()
            )

    selected = [0 for _ in range(len(kernel_names))]
    splits = list(k_fold_splits(n_negative, n_positive, k))

    data = {
        "K_fold": k,
        "rule": rule.get_description(),
        "lambda": lambda_value,
        "feature_initial_number": n_features,
        "kernel_dimension": len(kernel_names),
        "dataset_dimension": len(dataset),
        "objectives": [],
        "gurobi_times": [],
        "recall": [],
        "precision": [],
        "accuracy": [],
        "FPR": [],
        "f1": [],
    }

    added = 0
    wall_start = time.time()
    while sum(selected) <= len(selected):
        columns = dataset.columns.values
        features = dataset[columns[:-1]].to_numpy(dtype=float)
        labels = dataset[columns[-1]].to_numpy()

        fold_objectives = []
        fold_times = []
        fold_recall = []
        fold_precision = []
        fold_accuracy = []
        fold_fpr = []
        fold_f1 = []
        fold_gradients = []

        for train_idx, test_idx in splits:
            train_features = features[train_idx]
            train_labels = labels[train_idx]
            test_features = features[test_idx]
            test_labels = labels[test_idx]

            weights, bias, objective, gurobi_time, dual_multiplier = solve_primal(
                train_features, train_labels
            )

            predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
            recall, precision, accuracy, fpr, f1 = evaluate(test_labels, predictions)

            fold_objectives += [objective]
            fold_times += [gurobi_time]
            fold_recall += [recall]
            fold_precision += [precision]
            fold_accuracy += [accuracy]
            fold_fpr += [fpr]
            fold_f1 += [f1]

            gradient = [
                -sum(
                    train_labels[t]
                    * dual_multiplier[t]
                    * kernel_columns[kname][train_idx[t]]
                    for t in range(len(train_idx))
                )
                for kname in kernel_names
            ]
            fold_gradients += [gradient]

        data["objectives"] += [sum(fold_objectives) / k]
        data["gurobi_times"] += [sum(fold_times) / k]
        data["recall"] += [sum(fold_recall) / k]
        data["precision"] += [sum(fold_precision) / k]
        data["accuracy"] += [sum(fold_accuracy) / k]
        data["FPR"] += [sum(fold_fpr) / k]
        data["f1"] += [sum(fold_f1) / k]

        gradient = rule.get_best_gradient(
            {
                "gradient": fold_gradients,
                "lambda": lambda_value,
                "recall": fold_recall,
                "precision": fold_precision,
                "accuracy": fold_accuracy,
                "FPR": fold_fpr,
                "f1": fold_f1,
                "objectives": fold_objectives,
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
        kname = kernel_names[index]
        dataset.insert(0, kname, kernel_columns[kname])
        dataset = dataset.copy()
    wall_time = time.time() - wall_start

    data["total_wall_time"] = wall_time
    data["new_feature_number"] = added
    data["final_feature_number"] = n_features + added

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
