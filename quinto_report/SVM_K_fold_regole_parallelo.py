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
    MaximizeMetricSR,
    MeanAndStdGradientSR,
    MedianGradientSR,
    MinimizeMetricSR,
    MinimizeNegativeFeaturesSR,
    SelectionRule,
)
from sklearn.preprocessing import StandardScaler


def build_kernel(base_columns, base_features, add_initial):
    kernel = []
    for i in range(len(base_columns)):
        if add_initial:
            kernel_name = base_columns[i]
            kernel += [
                (kernel_name, [base_features[t][i] for t in range(len(base_features))])
            ]

        for j in range(i, len(base_columns)):
            m = 1 if i == j else math.sqrt(2)

            kernel_name = f"{base_columns[i].strip()}#{base_columns[j].strip()}"
            kernel += [
                (
                    kernel_name,
                    [
                        m * base_features[t][i] * base_features[t][j]
                        for t in range(len(base_features))
                    ],
                )
            ]

    return kernel


def run_experiment(configuration):
    # Setup
    name = sys.argv[-1]
    dataset = pd.read_csv(f"{name}.csv")

    dataset = dataset.sample(frac=1, random_state=25).reset_index(drop=True)
    dataset.sort_values(by=dataset.columns.values[-1], inplace=True)

    columns = dataset.columns.values
    base_columns = columns[:-1]

    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    labels = np.where(labels == labels.min(), -1, 1)

    add_initial = configuration.get("add_initial", False)
    k = configuration["k"]
    rule = configuration["rule"]
    is_total = configuration["is_total"]
    lambda_value = configuration.get("lambda", None)

    # Fold membership: same partition logic as the k-fold splits below
    # (by count of negative labels, on the label-sorted dataset).
    n_negative = int(-sum(x for x in labels if x == -1))
    neg_chunks = np.array_split(np.arange(n_negative), k)
    pos_chunks = np.array_split(np.arange(n_negative, len(labels)), k)
    fold_of_row = np.empty(len(labels), dtype=int)
    for t in range(k):
        fold_of_row[neg_chunks[t]] = t
        fold_of_row[pos_chunks[t]] = t

    # Fit-train-only scaling: one scaler per fold, fit on that fold's train
    # rows only, applied to the whole column (train and test alike). The
    # quadratic candidate pool is built from these scaled base features, not
    # from raw ones, so every candidate/base feature that reaches Gurobi is
    # on a comparable scale.
    scaled_base_by_fold = []
    for i in range(k):
        train_mask = fold_of_row != i
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_mask])
        scaled_base_by_fold += [scaler.transform(raw_base_features)]

    kernel_by_fold = [
        build_kernel(base_columns, scaled_base_by_fold[i], add_initial)
        for i in range(k)
    ]

    data = {
        "K_fold": k,
        "lambda": lambda_value,
        "rule": rule.get_description(),
        "is_total": is_total,
        "add_initial": add_initial,
        "feature_initial_number": raw_base_features.shape[1] - 1,
        "kernel_dimension": len(kernel_by_fold[0]),
        "dataset_dimension": raw_base_features.shape[0],
        "execution_times": [],
        "barrier_number": [],
        "objectives": [],
        "recall": [],
        "precision": [],
        "accuracy": [],
        "FPR": [],
        "f1": [],
        "weights": [],
    }

    def ML_things(model, to_test: list[tuple]):
        weights = [var.X for var in model.getVars() if var.VarName.startswith("w")]
        b = next(var.X for var in model.getVars() if var.VarName.startswith("b"))

        TP, FP, TN, FN = 0, 0, 0, 0

        for x, label in to_test:
            culo = sum(x[i] * weights[i] for i in range(len(x))) + b
            results = 1 if culo >= 0 else -1
            match [results, label]:
                case [1, 1]:
                    TP += 1
                case [1, -1]:
                    FP += 1
                case [-1, 1]:
                    FN += 1
                case [-1, -1]:
                    TN += 1

        try:
            recall = TP / (TP + FN)
        except ZeroDivisionError:
            recall = 0
        try:
            precision = TP / (TP + FP)
        except ZeroDivisionError:
            precision = 0
        accuracy = (TP + TN) / (TP + TN + FP + FN)
        try:
            false_positive_rate = FP / (FP + TN)
        except ZeroDivisionError:
            false_positive_rate = 1
        try:
            f1 = (2 * precision * recall) / (precision + recall)
        except ZeroDivisionError:
            f1 = 0

        return recall, precision, accuracy, false_positive_rate, f1

    def optimize(
        datasets, labels, selected, k, skip, rule, data, kernel_by_fold, fold_of_row
    ):
        database = {
            "execution_times": [],
            "barrier_number": [],
            "objectives": [],
            "recall": [],
            "precision": [],
            "accuracy": [],
            "FPR": [],
            "f1": [],
            "gradient": [],
            "weights": [],
            "lambda": data.get("lambda", None),
        }

        for i in range(k):
            df = datasets[i]
            train_row_indices = np.where(fold_of_row != i)[0]
            test_row_indices = np.where(fold_of_row == i)[0]

            train_features = df.iloc[train_row_indices].to_numpy(dtype=float).tolist()
            train_labels = labels[train_row_indices].tolist()

            to_test = list(
                zip(
                    df.iloc[test_row_indices].to_numpy(dtype=float).tolist(),
                    labels[test_row_indices].tolist(),
                )
            )

            # Model
            model = gp.Model("SVM_K_fold_con_regole_parallelo")
            model.setParam("Threads", 1)
            model.setParam("OutputFlag", 0)
            model.setParam("Method", 2)
            model.setParam("Crossover", 0)
            model.setParam("LogFile", os.devnull)

            # Variables
            w = model.addVars(len(train_features[0]), lb=-gp.GRB.INFINITY, name="w")
            b = model.addVar(name="b")
            slack = model.addVars(len(train_features), lb=0.0, name="slack")

            # Constraint
            for t, (feature, label) in enumerate(zip(train_features, train_labels)):
                model.addConstr(
                    label * (gp.quicksum(w[j] * feature[j] for j in range(len(w))) + b)
                    >= 1 - slack[t],
                    name=f"hyperplane_{t}",
                )

            # Objective
            model.setObjective(
                0.5 * gp.quicksum(wi * wi for wi in w.values()) + slack.sum(),
                gp.GRB.MINIMIZE,
            )

            # Solve and save
            model.optimize()

            database["weights"] += [
                [var.X for var in model.getVars() if var.VarName.startswith("w")]
            ]

            database["execution_times"] += [model.Runtime]
            database["barrier_number"] += [model.BarIterCount]
            database["objectives"] += [model.ObjVal]

            recall, precision, accuracy, false_positive_rate, f1 = ML_things(
                model,
                to_test,  # type: ignore
            )

            database["recall"] += [recall]
            database["precision"] += [precision]
            database["accuracy"] += [accuracy]
            database["FPR"] += [false_positive_rate]
            database["f1"] += [f1]

            if not skip:
                # Dual multiplier
                dual_multiplier = [
                    model.getConstrByName(f"hyperplane_{t}").Pi  # type: ignore
                    for t in range(len(train_features))
                ]

                # Gradient (this fold's own scaled candidate pool)
                kernel = kernel_by_fold[i]
                gradient = [
                    -sum(
                        train_labels[t]
                        * dual_multiplier[t]
                        * kernel[c][1][int(train_row_indices[t])]
                        for t in range(len(train_features))
                    )
                    for c in range(len(kernel))
                ]

                database["gradient"] += [gradient]

        data["weights"] += [
            [
                sum(w[t] for w in database["weights"]) / k
                for t in range(len(database["weights"][0]))
            ]
        ]

        data["objectives"] += [sum(database["objectives"]) / k]
        data["execution_times"] += [sum(database["execution_times"]) / k]
        data["barrier_number"] += [sum(database["barrier_number"]) / k]
        data["recall"] += [sum(database["recall"]) / k]
        data["precision"] += [sum(database["precision"]) / k]
        data["accuracy"] += [sum(database["accuracy"]) / k]
        data["FPR"] += [sum(database["FPR"]) / k]
        data["f1"] += [sum(database["f1"]) / k]

        if skip:
            return True, -1

        gradient = rule.get_best_gradient(database)
        if min(gradient) >= 0:
            return True, -1

        # Choose best
        min_value = min(gradient)
        index = gradient.index(min_value)
        while selected[index] == 1 and min_value < 0:
            gradient[index] = 0
            min_value = min(gradient)
            index = gradient.index(min_value)

        if min_value >= 0:
            return True, -1

        selected[index] = 1
        return False, index

    # Execution
    if is_total:
        datasets = [
            pd.DataFrame({name: values for name, values in kernel_by_fold[i]})
            for i in range(k)
        ]

        start = time.time()
        optimize(
            datasets, labels, None, k, True, None, data, kernel_by_fold, fold_of_row
        )
        end = time.time()

        data["total_execution_time"] = end - start
        return data

    added = 0
    selected = [0 for _ in range(len(kernel_by_fold[0]))]
    datasets = [
        pd.DataFrame(scaled_base_by_fold[i], columns=base_columns) for i in range(k)
    ]

    start = time.time()
    while sum(selected) <= len(selected):
        is_optimal, index = optimize(
            datasets,
            labels,
            selected,
            k,
            is_total,
            rule,
            data,
            kernel_by_fold,
            fold_of_row,
        )

        if is_optimal:
            break

        added += 1
        col_name = kernel_by_fold[0][index][0]
        for i in range(k):
            datasets[i] = datasets[i].copy()
            datasets[i].insert(0, col_name, kernel_by_fold[i][index][1])

    end = time.time()

    data["total_execution_time"] = end - start
    data["new_feature_number"] = added
    data["final_feature_number"] = data["feature_initial_number"] + added
    data["selected"] = [i + 1 for i in range(len(selected)) if selected[i] == 1]

    return data


def main() -> None:
    tasks = []
    for k in range(10, 2, -1):
        tasks += [
            {
                "rule": BetterMinimizeNegativeFeaturesSR("minimize_negatives_better"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MedianGradientSR("median"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MinimizeNegativeFeaturesSR("minimize_negatives"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MaximizeMetricSR("maximize_recall", metric="recall"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MaximizeMetricSR("maximize_accuracy", metric="accuracy"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MaximizeMetricSR("maximize_precision", metric="precision"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MaximizeMetricSR("maximize_f1", metric="f1"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MinimizeMetricSR("minimize_FPR", metric="FPR"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MinimizeMetricSR("minimize_objective", metric="objectives"),
                "k": k,
                "is_total": False,
            },
        ]

        for lambda_value in [0, 0.5, 1, 2]:
            tasks += [
                {
                    "rule": MeanAndStdGradientSR("mean_and_std"),
                    "k": k,
                    "lambda": lambda_value,
                    "is_total": False,
                },
            ]

        tasks += [
            {
                "rule": SelectionRule("no_rule"),
                "k": k,
                "is_total": True,
            },
            {
                "rule": SelectionRule("no_rule"),
                "k": k,
                "is_total": True,
                "add_initial": True,
            },
        ]

    data = Parallel(n_jobs=32, verbose=10)(
        delayed(run_experiment)(task) for task in tasks
    )

    name = sys.argv[-1]
    with open(f"{name}.json", "w") as f:
        json.dump(data, f)


if __name__ == "__main__":
    main()
