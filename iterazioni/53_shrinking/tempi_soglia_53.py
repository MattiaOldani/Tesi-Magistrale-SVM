"""53 - quick timing of the warm engine with and without shrinking on a tall
synthetic problem (5000 rows, 3 base columns, 40 added), for three drop
thresholds: a row leaves the model when its margin is above 1 + delta."""
import time
import numpy as np
import shrink53 as m53

rng = np.random.default_rng(1)
m, n0, n_extra = 5000, 3, 40
X = rng.normal(size=(m, n0 + n_extra))
y = np.where(X[:, :3].sum(axis=1) + 0.5 * rng.normal(size=m) > 0, 1.0, -1.0)
for C in (1.0, 0.01):
    c = np.full(m, C)
    for shrink, delta, wb in ((False, 0, True), (True, 1e-6, False), (True, 1e-6, True), (True, 0.1, True), (True, 0.5, True)):
        m53.SHRINK, m53.DROP_TOL, m53.WARM_BASIS = shrink, delta, wb
        clock = m53.m49.Clock()
        t = time.perf_counter()
        fold = m53.m49.VariableWarmFold(X[:, :n0], y, c, clock)
        for j in range(n_extra):
            fold.add_column(X[:, n0 + j])
        s = getattr(clock, "shrinking", {})
        att = s.get("somma_righe_attive", 0) / max(1, s.get("somma_righe_totali", 1))
        print(f"C={C:<5} shrink={shrink!s:5} delta={delta:<6} base={wb!s:5} tempo {time.perf_counter() - t:6.2f}s  gurobi {clock.gurobi_runtime:6.2f}s  "
              f"obj {fold.model.ObjVal:.6f}  righe attive {att:.0%}  rientrate {s.get('rientrate', 0)}  solve extra {s.get('solve_extra', 0)}", flush=True)
