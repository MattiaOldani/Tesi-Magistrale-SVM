import json
import math
import os
import sys
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Second iteration: same greedy incremental SVM as
# 01_confronto_SVM_SVC_iniziale (no selection rule, always take the single
# most-negative-gradient candidate) - now evaluated with K-fold instead of
# one fixed split. Each fold runs the greedy algorithm fully independently
# (its own gradient, its own feature order, its own stopping point): K-fold
# here is pure evaluation-robustness practice, standard for SVM in ML, not
# a mechanism that improves selection quality or execution time. Folds are
# NOT coupled together (no gradient averaging across folds) - that kind of
# cross-fold selection logic is a "rule" and belongs to the next iteration.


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
    model = gp.Model("SVM_K_fold")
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


def run_svm_fold(name, train_idx, test_idx):
    """Exactly the 01_confronto_SVM_SVC_iniziale greedy algorithm, just on
    this fold's split instead of the fixed 1/3 split. Fully independent of
    every other fold."""
    dataset = load_dataset(name)
    columns = dataset.columns.values
    n_features = len(columns) - 1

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
    test_labels = dataset[columns[-1]].to_numpy()[test_idx]

    trajectory = {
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
        cur_columns = dataset.columns.values
        features = dataset[cur_columns[:-1]].to_numpy(dtype=float)
        labels = dataset[cur_columns[-1]].to_numpy()

        train_features = features[train_idx]
        train_labels = labels[train_idx]
        test_features = features[test_idx]

        weights, bias, objective, gurobi_time, dual_multiplier = solve_primal(
            train_features, train_labels
        )

        predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
        recall, precision, accuracy, fpr, f1 = evaluate(test_labels, predictions)

        trajectory["objectives"] += [objective]
        trajectory["gurobi_times"] += [gurobi_time]
        trajectory["recall"] += [recall]
        trajectory["precision"] += [precision]
        trajectory["accuracy"] += [accuracy]
        trajectory["FPR"] += [fpr]
        trajectory["f1"] += [f1]

        gradient = [
            -sum(
                train_labels[t] * dual_multiplier[t] * kernel_columns[kname][train_idx[t]]
                for t in range(len(train_idx))
            )
            for kname in kernel_names
        ]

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

    trajectory["wall_time"] = wall_time
    trajectory["new_feature_number"] = added
    trajectory["feature_initial_number"] = n_features
    trajectory["kernel_dimension"] = len(kernel_names)
    return trajectory


def package_svm(k, dataset_dimension, trajectories):
    """Keep every fold's own full-length trajectory, un-truncated - a fold
    that stops early (converges sooner) is exactly as informative as one
    that keeps going, so nothing is cut to the shortest/"worst case" fold.
    Plotting shows all K branches, not a single averaged curve."""
    return {
        "K_fold": k,
        "feature_initial_number": trajectories[0]["feature_initial_number"],
        "kernel_dimension": trajectories[0]["kernel_dimension"],
        "dataset_dimension": dataset_dimension,
        # Sum of each fold's own wall time: the real cost of K-fold CV is
        # K independent trainings, even though we run them in parallel for
        # our own convenience below.
        "total_wall_time": sum(t["wall_time"] for t in trajectories),
        "folds": trajectories,
    }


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

    dataset = load_dataset(name)
    columns = dataset.columns.values
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    dataset_dimension = len(dataset)

    # Flat batch of every (k, fold) pair across all K values at once - keeps
    # the parallelism to one level (no nested Parallel) while still using
    # every core across the whole K sweep, not just within one k.
    fold_tasks = [
        (k, train_idx, test_idx)
        for k in ks
        for train_idx, test_idx in k_fold_splits(n_negative, n_positive, k)
    ]

    fold_results = Parallel(n_jobs=8, verbose=10)(
        delayed(run_svm_fold)(name, train_idx, test_idx)
        for _, train_idx, test_idx in fold_tasks
    )

    svm_results = [
        package_svm(
            k,
            dataset_dimension,
            [
                fold_results[i]
                for i, (kk, _, _) in enumerate(fold_tasks)
                if kk == k
            ],
        )
        for k in ks
    ]

    svc_results = Parallel(n_jobs=8, verbose=10)(
        delayed(run_svc)({"name": name, "k": k}) for k in ks
    )

    results = {"svm": svm_results, "svc": svc_results}

    with open(f"confronto_k_fold_{name}.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
