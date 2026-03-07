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

    # Model
    model = gp.Model("SVM_soft_con_kernel")
    model.setParam("OutputFlag", 1)

    # Variables
    w = model.addVars(features.shape[1], lb=-gp.GRB.INFINITY, name="w")
    b = model.addVar(name="b")
    slack = model.addVars(features.shape[0], lb=0.0, name="slack")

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
        return True, -1

    data["incremental_SVM_weight"] = [
        var.X for var in model.getVars() if var.VarName.startswith("w")
    ]
    execution_times += [model.Runtime]
    iterations_number += [model.IterCount]
    objectives += [model.ObjVal]
    kappa += [model.Kappa]

    # Dual multiplier
    dual_multiplier = [
        model.getConstrByName(f"hyperplane_{i}").Pi  # type: ignore
        for i in range(len(features))
    ]

    # Gradient
    gradient = [
        -sum(
            labels[i] * dual_multiplier[i] * kernel[t] for i in range(features.shape[0])
        )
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

    start = time.time()
    df_kernel = pd.DataFrame(kernel_dataset)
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
