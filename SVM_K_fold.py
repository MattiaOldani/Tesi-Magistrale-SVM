import gurobipy as gp
import json
import math
import numpy as np
import pandas as pd
import time


def optimize(features, labels, selected, k, skip, ce):
    # Globals
    global kernel
    global execution_times
    global iterations_number
    global objectives
    global kappa
    global incremental_recall
    global incremental_precision
    global incremental_accuracy
    global incremental_false_positive_rate
    global incremental_f1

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

    database = dict()
    for i in range(k):
        to_test = negatives[i] + positives[i]

        training = (
            negatives[:i] + negatives[i + 1 :] + positives[:i] + positives[i + 1 :]
        )

        features = [couple[0] for x in training for couple in x]
        labels = [couple[1] for x in training for couple in x]

        # Model
        model = gp.Model("SVM_k_fold_kernel")
        model.setParam("OutputFlag", 1)

        # Variables
        w = model.addVars(len(features[0]), lb=-gp.GRB.INFINITY, name="w")
        b = model.addVar(name="b")
        slack = model.addVars(len(features), lb=0.0, name="slack")

        # Constraint
        for i, (feature, label) in enumerate(zip(features, labels)):
            model.addConstr(
                label * (gp.quicksum(w[i] * feature[i] for i in range(len(w))) + b)
                >= 1 - slack[i],
                name=f"hyperplane_{i}",
            )

        # Objective
        model.setObjective(
            0.5 * gp.quicksum(wi * wi for wi in w) + slack.sum(),
            gp.GRB.MINIMIZE,
        )

        # Solve and print
        model.optimize()

        database["weight"] = database.get("weight", []) + [
            [var.X for var in model.getVars() if var.VarName.startswith("w")]
        ]

        database["execution_time"] = database.get("execution_time", []) + [
            model.Runtime
        ]
        database["iterations_number"] = database.get("iterations_number", []) + [
            model.IterCount
        ]
        database["objectives"] = database.get("objectives", []) + [model.ObjVal]
        database["kappa"] = database.get("kappa", []) + [model.Kappa]

        recall, precision, accuracy, false_positive_rate, f1 = ML_things(model, to_test)  # type: ignore

        database["recall"] = database.get("recall", []) + [recall]
        database["precision"] = database.get("precision", []) + [precision]
        database["accuracy"] = database.get("accuracy", []) + [accuracy]
        database["false_positive_rate"] = database.get("false_positive_rate", []) + [
            false_positive_rate
        ]
        database["f1"] = database.get("f1", []) + [f1]

        # Dual multiplier
        dual_multiplier = [
            model.getConstrByName(f"hyperplane_{i}").Pi  # type: ignore
            for i in range(len(features))
        ]

        # Gradient
        gradient = [
            -sum(
                labels[i] * dual_multiplier[i] * kernel[t] for i in range(len(features))
            )
            for t in range(len(kernel))
        ]

        database["gradient"] = database.get("gradient", []) + [gradient]

    if skip:
        ce["total_SVM_objective"] = database["objectives"]
        ce["total_SVM_weight"] = [
            sum(w[i] for w in database["weight"]) / k
            for i in range(len(database["weight"][0]))
        ]
        ce["total_SVM_recall"] = database["recall"]
        ce["total_SVM_precision"] = database["precision"]
        ce["total_SVM_accuracy"] = database["accuracy"]
        ce["total_SVM_false_positive_rate"] = database["false_positive_rate"]
        ce["total_SVM_f1"] = database["f1"]

        return True, -1

    ce["incremental_SVM_weight"] = [
        sum(w[i] for w in database["weight"]) / k
        for i in range(len(database["weight"][0]))
    ]

    execution_times += [sum(database["execution_time"]) / k]
    iterations_number += [sum(database["iterations_number"]) / k]
    objectives += [sum(database["objectives"]) / k]
    kappa += [sum(database["kappa"]) / k]

    incremental_recall += [sum(database["recall"]) / k]
    incremental_precision += [sum(database["precision"]) / k]
    incremental_accuracy += [sum(database["accuracy"]) / k]
    incremental_false_positive_rate += [sum(database["false_positive_rate"]) / k]
    incremental_f1 += [sum(database["f1"]) / k]

    gradient = database["gradient"]
    gradient = [sum(g[i] for g in gradient) / k for i in range(len(gradient[0]))]

    # Optimal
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


def ML_things(model, to_test: list[tuple]):
    weights = [var.X for var in model.getVars() if var.VarName.startswith("w")]
    b = [var.X for var in model.getVars() if var.VarName.startswith("b")][0]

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


name = "churn.csv"
dataset = pd.read_csv(name)

columns = dataset.columns.values
features = dataset[columns[:-1]].values
labels = dataset[columns[-1]].values

lower = labels.min()
upper = labels.max()
half = (upper - lower) / 2

labels = list(map(lambda x: -1 if x <= lower + half else 1, labels))
dataset.loc[:, columns[-1]] = labels

dataset = dataset.sample(frac=1, random_state=25).reset_index(drop=True)
dataset.sort_values(by=dataset.columns.values[-1], inplace=True)

# Kernel
kernel = []
kernel_names = []
kernel_dataset = {}
for i in range(features.shape[1]):
    for j in range(i, features.shape[1]):
        m = 1 if i == j else math.sqrt(2)

        kernel += [
            -sum(m * features[t][i] * features[t][j] for t in range(features.shape[0]))
        ]
        kernel_names += [f"{columns[i].strip()}#{columns[j].strip()}"]
        kernel_dataset[kernel_names[-1]] = [
            features[t][i] * features[t][j] for t in range(features.shape[0])
        ]

# Brute force execution
data = {
    "dataset_name": name,
    "feature_initial_number": features.shape[1],
    "kernel_dimension": len(kernel),
    "dataset_dimension": features.shape[0],
}

for k in range(3, 11):
    execution_times = []
    iterations_number = []
    objectives = []
    kappa = []

    incremental_recall = []
    incremental_precision = []
    incremental_accuracy = []
    incremental_false_positive_rate = []
    incremental_f1 = []

    selected = [0 for _ in range(len(kernel))]

    added = 0
    optimal = []

    d_copy = dataset.copy()

    current_execution = {}

    start = time.time()
    while sum(selected) <= len(selected):
        columns = dataset.columns.values
        features = dataset[columns[:-1]].values
        labels = dataset[columns[-1]].values

        is_optimal, index = optimize(
            features, labels, selected, k, False, current_execution
        )
        optimal += [objectives[-1]]

        if is_optimal:
            break

        added += 1
        dataset.insert(0, kernel_names[index], kernel_dataset[kernel_names[index]])
        dataset = dataset.copy()

    dataset = d_copy

    end = time.time()
    current_execution["incremental_SVM_execution_time"] = end - start

    current_execution["new_feature_number"] = added
    current_execution["final_feature_number"] = data["feature_initial_number"] + added

    current_execution["execution_times"] = execution_times
    current_execution["iterations_number"] = iterations_number
    current_execution["objectives"] = objectives
    current_execution["kappa"] = kappa

    current_execution["incremental_SVM_objective"] = objectives[-1]

    current_execution["incremental_SVM_recall"] = incremental_recall
    current_execution["incremental_SVM_precision"] = incremental_precision
    current_execution["incremental_SVM_accuracy"] = incremental_accuracy
    current_execution["incremental_SVM_false_positive_rate"] = (
        incremental_false_positive_rate
    )
    current_execution["incremental_SVM_f1"] = incremental_f1

    data[f"incremental_execution_with_{k}_fold"] = current_execution

df_kernel = pd.DataFrame(kernel_dataset)
df_kernel = df_kernel.sample(frac=1, random_state=25).reset_index(drop=True)
df_kernel.sort_values(by=df_kernel.columns.values[-1], inplace=True)
for k in range(3, 11):
    d_copy = df_kernel.copy()
    current_execution = {}

    start = time.time()
    optimize(df_kernel[kernel_names].values, labels, None, k, True, current_execution)
    end = time.time()

    current_execution["total_SVM_execution_time"] = end - start
    data[f"total_execution_with_{k}_fold"] = current_execution

with open("better_results.json", "w") as f:
    json.dump(data, f)
