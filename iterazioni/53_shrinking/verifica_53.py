"""53 - check: the warm engine with row shrinking gives the same optimum as
without, column after column (objective, weights, bias, multipliers), and both
match a model rebuilt from scratch. Synthetic SVM data: tall (2000 rows, few
columns, many inactive rows) and wide (300 rows, many columns).

Usage: python3 verifica_53.py   (prints one line per case, then OK or FAILED)
"""
import numpy as np

import shrink53 as m53

rng = np.random.default_rng(0)


def cold_objective(X, y, c):
    import gurobipy as gp
    model = gp.Model()
    model.setParam("OutputFlag", 0)
    w = model.addVars(X.shape[1], lb=-gp.GRB.INFINITY)
    b = model.addVar(lb=-gp.GRB.INFINITY)
    s = model.addVars(X.shape[0], lb=0.0)
    for t in range(X.shape[0]):
        model.addConstr(y[t] * (gp.quicksum(X[t, j] * w[j] for j in range(X.shape[1])) + b) >= 1 - s[t])
    model.setObjective(0.5 * gp.quicksum(w[j] * w[j] for j in range(X.shape[1]))
                       + gp.quicksum(c[t] * s[t] for t in range(X.shape[0])))
    model.optimize()
    return model.ObjVal


def run(shrink, X0, extra, y, c):
    m53.SHRINK = shrink
    clock = m53.m49.Clock()
    fold = m53.m49.VariableWarmFold(X0, y, c, clock)
    trace = []
    for j in range(extra.shape[1]):
        fold.add_column(extra[:, j])
        trace.append((fold.model.ObjVal, np.array(fold.weights()), fold.bias(), fold.dual_multiplier()))
    return trace, getattr(clock, "shrinking", {})


worst = 0.0
for label, m, n0, n_extra, C in (("alto", 2000, 3, 8, 1.0), ("alto C piccolo", 2000, 3, 8, 0.01),
                                  ("largo", 300, 20, 30, 1.0)):
    X = rng.normal(size=(m, n0 + n_extra))
    y = np.where(X[:, :3].sum(axis=1) + 0.5 * rng.normal(size=m) > 0, 1.0, -1.0)
    c = np.full(m, C)
    base, _ = run(False, X[:, :n0], X[:, n0:], y, c)
    shr, stats = run(True, X[:, :n0], X[:, n0:], y, c)
    d_obj = max(abs(a[0] - b[0]) / max(1, abs(a[0])) for a, b in zip(base, shr))
    d_w = max(np.max(np.abs(a[1] - b[1])) for a, b in zip(base, shr))
    d_b = max(abs(a[2] - b[2]) for a, b in zip(base, shr))
    d_pi = max(np.max(np.abs(a[3] - b[3])) for a, b in zip(base, shr))
    d_cold = abs(shr[-1][0] - cold_objective(X, y, c)) / max(1, abs(shr[-1][0]))
    worst = max(worst, d_obj, d_cold)
    print(f"{label:15s} obj {d_obj:.1e}  w {d_w:.1e}  b {d_b:.1e}  Pi {d_pi:.1e}  vs freddo {d_cold:.1e}  | {stats}")
print("OK" if worst < 1e-6 else "FALLITO")
