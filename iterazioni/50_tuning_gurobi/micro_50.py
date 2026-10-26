"""Micro-test della 50 (fase 0): costo di un warm solve dopo add_column su un
QP SVM sintetico (righe e colonne dense gaussiane, C=1), per capire da cosa
dipende il costo per solve visto su sonar/ionosphere/german ai gradi 3-4
(2-3 pivot ma 60-650 ms). Stampa ms medi per solve, pivot medi e obiettivo
finale (uguale fra configurazioni = stessa soluzione).
Uso: python3 micro_50.py  (leggero, un thread)"""

import gurobipy as gp
import numpy as np


def run(n_rows, n_cols, params, adds, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_rows, n_cols))
    y = np.where(rng.random(n_rows) < .5, -1, 1)
    env = gp.Env(params={"OutputFlag": 0})
    m = gp.Model(env=env)
    m.Params.Threads = 1
    m.Params.Method = 0
    for k, v in params.items():
        m.setParam(k, v)
    w = list(m.addVars(n_cols, lb=-gp.GRB.INFINITY).values())
    b = m.addVar(lb=-gp.GRB.INFINITY)
    s = m.addVars(n_rows, lb=0.0)
    cons = [m.addConstr(y[t] * (gp.LinExpr(X[t].tolist(), w) + b) >= 1 - s[t]) for t in range(n_rows)]
    m.setObjective(0.5 * gp.quicksum(v * v for v in w) + gp.quicksum(s.values()), gp.GRB.MINIMIZE)
    m.optimize()
    rts, its = [], []
    for _ in range(adds):
        v = m.addVar(lb=-gp.GRB.INFINITY, column=gp.Column((y * rng.standard_normal(n_rows)).tolist(), cons))
        m.setObjective(m.getObjective() + 0.5 * v * v, gp.GRB.MINIMIZE)
        m.optimize()
        rts += [m.Runtime]
        its += [m.IterCount]
    return 1e3 * np.mean(rts), np.mean(its), m.ObjVal


def table(shapes, configs, adds):
    for n_rows, n_cols in shapes:
        for p in configs:
            ms, it, obj = run(n_rows, n_cols, p, adds)
            print(f"{n_rows}x{n_cols:5d} {str(p):34s} ms/solve={ms:7.1f} pivot={it:6.1f} obj={obj:.6f}", flush=True)


if __name__ == "__main__":
    print("--- parametri che riguardano warm start e presolve")
    table([(131, 1200), (640, 450)],
          [{}, {"Presolve": 0}, {"LPWarmStart": 2}, {"Method": 1}, {"Presolve": 0, "Method": 1}], adds=15)
    print("--- scala con le colonne (131 righe, come sonar), barrier senza crossover, pricing, scaling")
    table([(131, c) for c in (300, 600, 1200, 2400)],
          [{}, {"Method": 2, "Crossover": 0}, {"SimplexPricing": 0}, {"ScaleFlag": 0}], adds=8)
