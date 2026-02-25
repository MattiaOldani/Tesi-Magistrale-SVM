import gurobipy as gp
import pandas as pd


# Data
dataset = pd.read_csv("features.csv")

features = dataset[[f"f{str(n).zfill(2)}" for n in range(1, 11)]].values
labels = dataset["label"].values

C = 1

# Model
model = gp.Model("SVM_soft")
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
        name="hyperplane",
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

print("Obj =", model.ObjVal)
