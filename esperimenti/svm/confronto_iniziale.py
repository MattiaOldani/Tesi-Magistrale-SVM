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


def train_test_split(n_negative, n_positive, test_fraction=1 / 3):
    test_negative = int(n_negative * test_fraction)
    test_positive = int(n_positive * test_fraction)

    test_idx = list(range(test_negative)) + list(
        range(n_negative, n_negative + test_positive)
    )
    train_idx = list(range(test_negative, n_negative)) + list(
        range(n_negative + test_positive, n_negative + n_positive)
    )

    return np.array(train_idx), np.array(test_idx)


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
    model = gp.Model("SVM_plain")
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


def run_svm(base_columns, base_features, labels, train_idx, test_idx):
    n_features = len(base_columns)
    kernel_names, kernel_matrix = build_kernel_matrix(base_columns, base_features)
    n_candidates = len(kernel_names)
    selected = [0] * n_candidates

    test_labels = labels[test_idx]

    data = {
        "feature_initial_number": n_features,
        "kernel_dimension": n_candidates,
        "dataset_dimension": len(base_features),
        "objectives": [],
        "gurobi_times": [],
        "recall": [],
        "precision": [],
        "accuracy": [],
        "FPR": [],
        "f1": [],
    }

    current_features = base_features.copy()
    added = 0
    failed = False
    wall_start = time.time()
    while sum(selected) <= len(selected):
        train_features = current_features[train_idx]
        train_labels = labels[train_idx]
        test_features = current_features[test_idx]

        weights, bias, objective, gurobi_time, dual = solve_primal(
            train_features, train_labels
        )
        if weights is None:
            failed = True
            break

        predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
        recall, precision, accuracy, fpr, f1 = evaluate(test_labels, predictions)

        data["objectives"] += [objective]
        data["gurobi_times"] += [gurobi_time]
        data["recall"] += [recall]
        data["precision"] += [precision]
        data["accuracy"] += [accuracy]
        data["FPR"] += [fpr]
        data["f1"] += [f1]

        gradient = (-(train_labels * dual) @ kernel_matrix[train_idx, :]).tolist()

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
        current_features = np.hstack(
            [current_features, kernel_matrix[:, index][:, None]]
        )
    wall_time = time.time() - wall_start

    data["total_wall_time"] = wall_time
    data["new_feature_number"] = added
    data["final_feature_number"] = n_features + added
    data["failed"] = failed
    data["failed_at_added"] = added if failed else None

    return data


def run_svc(train_features, train_labels, test_features, test_labels):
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
    base_columns = columns[:-1]
    labels = dataset[columns[-1]].to_numpy()
    base_features = dataset[base_columns].to_numpy(dtype=float)

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    train_idx, test_idx = train_test_split(n_negative, n_positive)
    test_labels = labels[test_idx]

    svm_data = run_svm(base_columns, base_features, labels, train_idx, test_idx)

    svc_data = run_svc(
        base_features[train_idx],
        labels[train_idx],
        base_features[test_idx],
        test_labels,
    )

    results = {"svm": svm_data, "svc": svc_data}

    with open(f"confronto_iniziale_{name}.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
