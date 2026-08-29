import json
import math
import os
import sys
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def load_dataset(name):
    """Same shuffle/sort/label-encoding convention as report/quarto_report
    onward: fixed random_state for reproducibility, labels sorted so
    negatives come first (needed by the negative-count train/test split
    below)."""
    dataset = pd.read_csv(f"{name}.csv")
    dataset = dataset.sample(frac=1, random_state=25).reset_index(drop=True)
    dataset.sort_values(by=dataset.columns.values[-1], inplace=True)

    columns = dataset.columns.values
    labels = dataset[columns[-1]].to_numpy()
    labels = np.where(labels == labels.min(), -1, 1)
    dataset[columns[-1]] = labels

    return dataset


def train_test_split(n_negative, n_positive, test_fraction=1 / 3):
    """No K-fold here (that's the next iteration) - single fixed split,
    same 1/3 held-out convention as the very first incremental SVM draft
    (report/primo_report/SVM_con_scelta.py)."""
    test_negative = int(n_negative * test_fraction)
    test_positive = int(n_positive * test_fraction)

    test_idx = list(range(test_negative)) + list(
        range(n_negative, n_negative + test_positive)
    )
    train_idx = list(range(test_negative, n_negative)) + list(
        range(n_negative + test_positive, n_negative + n_positive)
    )

    return train_idx, test_idx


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
    model = gp.Model("SVM_plain")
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


def run_svm(dataset, test_idx, train_idx, test_labels):
    """Incremental primal SVM, no K-fold, no SelectionRule: at each
    iteration take the single most-negative-gradient candidate column
    directly, matching report/primo_report/SVM_con_scelta.py's baseline
    algorithm rather than the later rules.py abstraction."""
    columns = dataset.columns.values
    n_features = len(columns) - 1

    kernel_names = []
    kernel_columns = {}
    for i in range(n_features):
        for j in range(i, n_features):
            m = 1 if i == j else math.sqrt(2)
            name = f"{columns[i].strip()}#{columns[j].strip()}"
            kernel_names += [name]
            kernel_columns[name] = (
                m * dataset[columns[i]].to_numpy() * dataset[columns[j]].to_numpy()
            )

    selected = [0 for _ in range(len(kernel_names))]

    data = {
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

        train_features = features[train_idx]
        train_labels = labels[train_idx]
        test_features = features[test_idx]

        weights, bias, objective, gurobi_time, dual_multiplier = solve_primal(
            train_features, train_labels
        )

        predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
        recall, precision, accuracy, fpr, f1 = evaluate(test_labels, predictions)

        data["objectives"] += [objective]
        data["gurobi_times"] += [gurobi_time]
        data["recall"] += [recall]
        data["precision"] += [precision]
        data["accuracy"] += [accuracy]
        data["FPR"] += [fpr]
        data["f1"] += [f1]

        # Gradient of every kernel candidate w.r.t. the current dual solution
        gradient = [
            -sum(
                train_labels[t] * dual_multiplier[t] * kernel_columns[name][train_idx[t]]
                for t in range(len(train_idx))
            )
            for name in kernel_names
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
        name = kernel_names[index]
        dataset.insert(0, name, kernel_columns[name])
        dataset = dataset.copy()
    wall_time = time.time() - wall_start

    data["total_wall_time"] = wall_time
    data["new_feature_number"] = added
    data["final_feature_number"] = n_features + added

    return data


def run_svc(train_features, train_labels, test_features, test_labels):
    """Same quadratic kernel trick as report/quinto_report/SVM_confronto_cg_d.py
    (the SVC KT baseline the whole thesis is trying to catch up to), fit
    once on the same fixed split used for the incremental SVM above."""

    def quadratic_kernel(X, Y):
        return (X @ Y.T) ** 2

    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)

    wall_start = time.time()
    model = SVC(kernel=quadratic_kernel, C=1.0, max_iter=200_000_000)
    model.fit(train_features, train_labels)
    wall_time = time.time() - wall_start

    predictions = model.predict(test_features)
    recall, precision, accuracy, fpr, f1 = evaluate(test_labels, predictions)

    return {
        "recall": recall,
        "precision": precision,
        "accuracy": accuracy,
        "FPR": fpr,
        "f1": f1,
        "wall_time": wall_time,
        "converged": model.fit_status_ == 0,
    }


def main():
    name = sys.argv[-1]
    dataset = load_dataset(name)

    columns = dataset.columns.values
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    train_idx, test_idx = train_test_split(n_negative, n_positive)
    test_labels = labels[test_idx]

    svm_data = run_svm(dataset.copy(), test_idx, train_idx, test_labels)

    raw_features = dataset[columns[:-1]].to_numpy(dtype=float)
    svc_data = run_svc(
        raw_features[train_idx],
        labels[train_idx],
        raw_features[test_idx],
        test_labels,
    )

    results = {"svm": svm_data, "svc": svc_data}

    with open(f"confronto_iniziale_{name}.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
