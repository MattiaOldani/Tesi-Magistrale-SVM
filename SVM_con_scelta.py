import gurobipy as gp
import json
import math
import os
import pandas as pd
import time


def optimize(features, labels, selected, skip):
    # Globals
    global data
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
    n_positive = sum(filter(lambda x: x == 1, labels))

    roba = list(zip(features, labels))

    negatives = roba[:n_negative]
    positives = roba[n_negative:]

    test_negative = n_negative // 3
    test_positive = n_positive // 3

    to_test = negatives[:test_negative] + positives[:test_positive]

    features = [x[0] for x in negatives[test_negative:]] + [
        x[0] for x in positives[test_positive:]
    ]
    labels = [x[1] for x in negatives[test_negative:]] + [
        x[1] for x in positives[test_positive:]
    ]

    # Model
    model = gp.Model("SVM_soft_con_kernel")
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

    if skip:
        data["total_SVM_objective"] = model.ObjVal
        data["total_SVM_weight"] = [
            var.X for var in model.getVars() if var.VarName.startswith("w")
        ]

        recall, precision, accuracy, false_positive_rate, f1 = ML_things(model, to_test)
        data["total_SVM_recall"] = recall
        data["total_SVM_precision"] = precision
        data["total_SVM_accuracy"] = accuracy
        data["total_SVM_false_positive_rate"] = false_positive_rate
        data["total_SVM_f1"] = f1

        return True, -1

    data["incremental_SVM_weight"] = [
        var.X for var in model.getVars() if var.VarName.startswith("w")
    ]
    execution_times += [model.Runtime]
    iterations_number += [model.IterCount]
    objectives += [model.ObjVal]
    kappa += [model.Kappa]

    recall, precision, accuracy, false_positive_rate, f1 = ML_things(model, to_test)

    incremental_recall += [recall]
    incremental_precision += [precision]
    incremental_accuracy += [accuracy]
    incremental_false_positive_rate += [false_positive_rate]
    incremental_f1 += [f1]

    # Dual multiplier
    dual_multiplier = [
        model.getConstrByName(f"hyperplane_{i}").Pi  # type: ignore
        for i in range(len(features))
    ]

    # Gradient
    gradient = [
        -sum(labels[i] * dual_multiplier[i] * kernel[t] for i in range(len(features)))
        for t in range(len(kernel))
    ]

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
        results = 1 if sum(x[i] * weights[i] for i in range(len(x))) + b >= 0 else -1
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


results = []

dataset_names = [file for file in os.listdir() if os.path.isfile(file)]
for name in dataset_names:
    # Data
    if name.endswith("csv"):
        with open(name, "r") as f:
            first_line = f.readline()
        if "," in first_line:
            delimiter = ","
        elif ";" in first_line:
            delimiter = ";"
        else:
            print("DELIMITER NON RICONOSCIUTO")
            exit(1)

        dataset = pd.read_csv(name, delimiter=delimiter)
    elif name.endswith("xls"):
        dataset = pd.read_excel(name, 1)
    else:
        continue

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
                -sum(
                    m * features[t][i] * features[t][j]
                    for t in range(features.shape[0])
                )
            ]
            kernel_names += [f"{columns[i].strip()}#{columns[j].strip()}"]
            kernel_dataset[kernel_names[-1]] = [
                features[t][i] * features[t][j] for t in range(features.shape[0])
            ]

    selected = [0 for _ in range(len(kernel))]

    # Brute force execution
    data = {
        "dataset_name": name,
        "feature_initial_number": features.shape[1],
        "kernel_dimension": len(kernel),
        "dataset_dimension": features.shape[0],
    }

    execution_times = []
    iterations_number = []
    objectives = []
    kappa = []

    incremental_recall = []
    incremental_precision = []
    incremental_accuracy = []
    incremental_false_positive_rate = []
    incremental_f1 = []

    added = 0
    optimal = []

    start = time.time()
    while sum(selected) <= len(selected):
        columns = dataset.columns.values
        features = dataset[columns[:-1]].values
        labels = dataset[columns[-1]].values

        is_optimal, index = optimize(features, labels, selected, False)
        optimal += [objectives[-1]]

        if is_optimal:
            break

        added += 1
        dataset.insert(0, kernel_names[index], kernel_dataset[kernel_names[index]])
        dataset = dataset.copy()

    end = time.time()
    data["incremental_SVM_execution_time"] = end - start

    data["new_feature_number"] = added
    data["final_feature_number"] = data["feature_initial_number"] + added

    data["execution_times"] = execution_times
    data["iterations_number"] = iterations_number
    data["objectives"] = objectives
    data["kappa"] = kappa

    data["incremental_SVM_objective"] = objectives[-1]

    data["incremental_SVM_recall"] = incremental_recall
    data["incremental_SVM_precision"] = incremental_precision
    data["incremental_SVM_accuracy"] = incremental_accuracy
    data["incremental_SVM_false_positive_rate"] = incremental_false_positive_rate
    data["incremental_SVM_f1"] = incremental_f1

    df_kernel = pd.DataFrame(kernel_dataset)
    df_kernel = df_kernel.sample(frac=1, random_state=25).reset_index(drop=True)
    df_kernel.sort_values(by=df_kernel.columns.values[-1], inplace=True)

    start = time.time()
    optimize(df_kernel[kernel_names].values, labels, None, True)
    end = time.time()

    data["total_SVM_execution_time"] = end - start

    incremental_weight = data["incremental_SVM_weight"]
    total_weight = data["total_SVM_weight"]

    iw = []
    tw = []
    difference = 0

    incremental_columns = list(dataset.columns.values)
    for i, c in enumerate(df_kernel.columns.values):
        if c in incremental_columns:
            index = incremental_columns.index(c)
            iw += [incremental_weight[index]]
            tw += [total_weight[i]]
            difference += abs(iw[-1] - tw[-1])

    data["incremental_SVM_weight"] = iw
    data["total_SVM_weight"] = tw
    data["weight_absolute_difference"] = difference

    results += [data]

with open("results.json", "w") as f:
    json.dump(results, f)
