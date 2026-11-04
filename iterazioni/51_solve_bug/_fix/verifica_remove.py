"""Check of the model.remove patch in sitecustomize.py: warm model with Method=0,
add 6 columns, remove 2, add 2 more; the objective must match a model built
from scratch with the surviving columns. Run with _fix/ on PYTHONPATH."""

import gurobipy as gp
import numpy as np

assert getattr(gp, "_fix_objective_51", False), "sitecustomize not loaded"

rng = np.random.default_rng(0)
n, C = 300, 1.0
X = rng.normal(size=(n, 10))
y = np.where(X[:, 0] + 0.5 * rng.normal(size=n) > 0, 1.0, -1.0)
cols = {f"c{j}": rng.normal(size=n) * X[:, j % 10] for j in range(8)}


def build(names, method):
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.Method = method
    w = {j: m.addVar(lb=-gp.GRB.INFINITY) for j in names}
    b = m.addVar(lb=-gp.GRB.INFINITY)
    s = m.addVars(n, lb=0.0)
    cons = [m.addConstr(y[t] * (gp.quicksum(w[j] * cols[j][t] for j in names) + b) >= 1 - s[t]) for t in range(n)]
    m.setObjective(0.5 * gp.quicksum(v * v for v in w.values()) + C * s.sum(), gp.GRB.MINIMIZE)
    m.optimize()
    return m, w, cons


m, w, cons = build(["c0", "c1"], 0)
for j in ["c2", "c3", "c4", "c5", "c6", "c7"]:
    if j == "c6":
        for r in ["c1", "c4"]:
            m.remove(w.pop(r))
            m.optimize()
    v = m.addVar(lb=-gp.GRB.INFINITY)
    m.setObjective(m.getObjective() + 0.5 * v * v, gp.GRB.MINIMIZE)
    for t, c in enumerate(cons):
        m.chgCoeff(c, v, y[t] * cols[j][t])
    w[j] = v
    m.optimize()

cold, _, _ = build(list(w), 2)
print(f"warm {m.ObjVal:.10f}  cold {cold.ObjVal:.10f}  diff {abs(m.ObjVal - cold.ObjVal):.2e}")
assert abs(m.ObjVal - cold.ObjVal) < 1e-6
print("OK")
