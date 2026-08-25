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

# from scipy.io import arff


def run_experiment(configuration):
    # Setup
    # name = "wdbc.arff"
    name = "cancer.csv"

    # data, _ = arff.loadarff(name)
    # dataset = pd.DataFrame(data)
    dataset = pd.read_csv(name)

    columns = dataset.columns.values
    labels = dataset[columns[-1]].values

    # lower = labels.min()
    # upper = labels.max()
    # half = (upper - lower) / 2

    # labels = list(map(lambda x: -1 if x <= lower + half else 1, labels))
    # labels = list(map(lambda x: -1 if x == b"1" else 1, labels))
    # dataset.loc[:, columns[-1]] = labels

    dataset = dataset.sample(frac=1, random_state=25).reset_index(drop=True)
    dataset.sort_values(by=dataset.columns.values[-1], inplace=True)

    features = list(dataset[columns[:-1]].itertuples(index=False))
    labels = dataset[columns[-1]].values

    add_initial = configuration.get("add_initial", False)

    kernel = []
    for i in range(len(features[0])):
        if add_initial:
            kernel_name = columns[i]
            kernel += [(kernel_name, dataset[kernel_name].to_list().copy())]

        for j in range(i, len(features[0])):
            m = 1 if i == j else math.sqrt(2)

            kernel_name = f"{columns[i].strip()}#{columns[j].strip()}"
            kernel += [
                (
                    kernel_name,
                    [m * features[t][i] * features[t][j] for t in range(len(features))],
                )
            ]

    k = configuration["k"]
    rule = configuration["rule"]
    is_total = configuration["is_total"]
    lambda_value = configuration.get("lambda", None)

    data = {
        "K_fold": k,
        "lambda": lambda_value,
        "rule": rule.get_description(),
        "is_total": is_total,
        "add_initial": add_initial,
        "feature_initial_number": len(features[0]) - 1,
        "kernel_dimension": len(kernel),
        "dataset_dimension": len(features),
        "execution_times": [],
        # "iterations_number": [],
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

    def optimize(features, labels, selected, k, skip, rule, data, kernel):
        # Training & test
        n_negative = -sum(filter(lambda x: x == -1, labels))

        negatives = list(np.array_split(features[:n_negative], k))
        positives = list(np.array_split(features[n_negative:], k))

        for i in range(k):
            cn = negatives[i]
            cn = [(cn[t], -1) for t in range(len(cn))]
            negatives[i] = cn  # type: ignore

            cp = positives[i]
            cp = [(cp[t], 1) for t in range(len(cp))]
            positives[i] = cp  # type: ignore

        database = {
            "execution_times": [],
            # "iterations_number": [],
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
            to_test = negatives[i] + positives[i]
            to_test = [(test[0][1:], test[1]) for test in to_test]

            nn, pp = [], []
            for t in range(k):
                if t == i:
                    continue

                nn += negatives[t]
                pp += positives[t]

            training = nn + pp
            gradient_index = [t[0][0] for t in training]
            training = [(t[0][1:], t[1]) for t in training]

            train_features = [x[0] for x in training]
            train_labels = [x[1] for x in training]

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
                0.5 * gp.quicksum(wi * wi for wi in w) + slack.sum(),
                gp.GRB.MINIMIZE,
            )

            # Solve and save
            model.optimize()

            database["weights"] += [
                [var.X for var in model.getVars() if var.VarName.startswith("w")]
            ]

            database["execution_times"] += [model.Runtime]
            # database["iterations_number"] += [model.IterCount]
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
                    model.getConstrByName(f"hyperplane_{i}").Pi  # type: ignore
                    for i in range(len(train_features))
                ]

                # Gradient
                gradient = [
                    -sum(
                        train_labels[i]
                        * dual_multiplier[i]
                        * kernel[t][1][int(gradient_index[i])]
                        for i in range(len(train_features))
                    )
                    for t in range(len(kernel))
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
        # data["iterations_number"] += [sum(database["iterations_number"]) / k]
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
        kernel = {kk[0]: kk[1] for kk in kernel}

        df_kernel = pd.DataFrame(kernel)
        df_kernel[dataset.columns.values[-1]] = labels

        columns = df_kernel.columns.values
        features = list(df_kernel[columns[:-1]].itertuples())
        labels = df_kernel[columns[-1]].values

        start = time.time()
        optimize(features, labels, None, k, is_total, None, data, None)
        end = time.time()

        data["total_execution_time"] = end - start
        return data

    added = 0
    selected = [0 for _ in range(len(kernel))]

    start = time.time()
    while sum(selected) <= len(selected):
        columns = dataset.columns.values
        features = list(dataset[columns[:-1]].itertuples())
        labels = dataset[columns[-1]].values

        is_optimal, index = optimize(
            features, labels, selected, k, is_total, rule, data, kernel
        )

        if is_optimal:
            break

        added += 1
        dataset.insert(0, kernel[index][0], kernel[index][1])
        dataset = dataset.copy()

    end = time.time()

    data["total_execution_time"] = end - start
    data["new_feature_number"] = added
    data["final_feature_number"] = data["feature_initial_number"] + added
    data["selected"] = [i + 1 for i in range(len(selected)) if selected[i] == 1]

    return data


def main() -> None:
    tasks = []
    for k in range(3, 11):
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
