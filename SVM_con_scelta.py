import gurobipy as gp
import pandas as pd


def optimize(features, labels, kernel, selected):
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
        return True, -1, model.ObjVal

    # Choose best
    min_value = min(gradient)
    index = gradient.index(min_value)
    while selected[index] == 1 and min_value < 0:
        gradient[index] = 0
        min_value = min(gradient)
        index = gradient.index(min_value)

    if min_value >= 0:
        return True, -1, model.ObjVal

    selected[index] = 1
    return False, index, model.ObjVal


# Data
dataset = pd.read_csv("red.csv", delimiter=";")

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
for i in range(features.shape[1]):
    for j in range(i, features.shape[1]):
        kernel += [
            -sum(features[t][i] * features[t][j] for t in range(features.shape[0]))
        ]
        kernel_names += [f"{columns[i]}#{columns[j]}"]

selected = [0 for _ in range(len(kernel))]

# Brute force execution
added = 0
optimal = []
while sum(selected) < len(selected):
    columns = dataset.columns.values
    features = dataset[columns[:-1]].values
    labels = dataset[columns[-1]].values

    is_optimal, index, result = optimize(features, labels, kernel, selected)
    optimal += [result]

    if is_optimal:
        break

    added += 1
    dataset.insert(0, kernel_names[index], kernel[index])

print(f"\n{'#' * 50}")
print(f"Added {added}/{len(kernel)} new columns")
print(f"Started with {optimal[0]}")
print(f"Ended with {optimal[-1]}")
print(f"Full objective values: {optimal}")
