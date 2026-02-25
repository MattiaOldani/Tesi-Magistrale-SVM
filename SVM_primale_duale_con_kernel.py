import gurobipy as gp
import pandas as pd

from sklearn.preprocessing import PolynomialFeatures


# Data
dataset = pd.read_csv("features.csv")

features = dataset[[f"f{str(n).zfill(2)}" for n in range(1, 11)]].values
labels = dataset["label"].values

kernel = PolynomialFeatures(degree=(2, 2), include_bias=False)
kernel_data = kernel.fit_transform(features)

features = pd.DataFrame(kernel_data, columns=kernel.get_feature_names_out())
features = features.values

C = 1

# Model
model = gp.Model("check_primale_duale")
model.setParam("OutputFlag", 1)

# Variables
w = model.addVars(features.shape[1], lb=-gp.GRB.INFINITY, name="w")
b = model.addVar(name="b")
slack = model.addVars(features.shape[0], lb=0.0, name="slack")

# Constraint
for i, (feature, label) in enumerate(zip(features, labels)):
    model.addConstr(
        label * (gp.quicksum(w[i] * float(feature[i]) for i in range(len(w))) + b)
        >= 1 - slack[i],
        name=f"hyperplane_{str(i).zfill(2)}",
    )

# Objective
model.setObjective(
    0.5 * gp.quicksum(wi * wi for wi in w) + C * slack.sum(),
    gp.GRB.MINIMIZE,
)

# Solve and print
model.optimize()

for var in model.getVars():
    print(f"{var.VarName} = {var.X}")

# Retrieve weight values from dual
dual_multiplier = [
    model.getConstrByName(f"hyperplane_{str(i).zfill(2)}").Pi  # type: ignore
    for i in range(len(features))
]

for multiplier in dual_multiplier:
    print(multiplier)
