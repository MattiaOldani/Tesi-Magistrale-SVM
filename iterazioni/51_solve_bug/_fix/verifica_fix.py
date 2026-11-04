# verifica: WarmFold di 35/05 e 33 con il fix, obiettivo warm vs ricostruito da zero
import os, sys
import numpy as np, gurobipy as gp
assert getattr(gp, "_fix_objective_51", False), "fix non caricato"
IT = "/home/oldani/tesi/51_solve_bug"
for p in ("35_sistemazione_tesi/05_validazione_finale", "33_macchina_perfetta"):
    sys.path.insert(0, os.path.join(IT, p))
import svm_05_validazione_finale as m05
import svm_macchina_perfetta as m33
rng = np.random.default_rng(0)
n_rows, n0 = 300, 10
X = rng.standard_normal((n_rows, n0)); y = np.where(X[:, 0] + X[:, 1] ** 2 + 0.5 * rng.standard_normal(n_rows) > 1, 1, -1)
c = np.full(n_rows, 1.0)
cols = [rng.standard_normal(n_rows) for _ in range(30)]
def cold(F):
    m = gp.Model(); m.Params.OutputFlag = 0
    w = m.addMVar(F.shape[1], lb=-gp.GRB.INFINITY); b = m.addMVar(1, lb=-gp.GRB.INFINITY); s = m.addMVar(n_rows)
    m.addConstr((y[:, None] * F) @ w + y[:, None] @ b + s >= 1); m.setObjective(0.5 * (w @ w) + c @ s); m.optimize(); return m.ObjVal
for name, cls in (("35/05", m05.WarmFold), ("33", m33.WarmFold)):
    f = cls(X, y, c); worst = 0.0
    for k, col in enumerate(cols):
        f.add_column(col)
        if k in (0, 9, 19, 29):
            ref = cold(np.hstack([X] + [cc[:, None] for cc in cols[:k + 1]]))
            worst = max(worst, abs(f.model.ObjVal - ref) / ref)
    print(f"{name}: max diff rel warm vs da zero su 30 colonne = {worst:.1e}")
