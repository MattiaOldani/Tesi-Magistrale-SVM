import os
import sys
import time

import gurobipy as gp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

import macchine_ottimizzate as m49

SHRINK = os.environ.get("SHRINK") == "1"
DROP_TOL = 0.5
ADD_TOL = 1e-6
WARM_BASIS = os.environ.get("WARM_BASIS", "1") == "1"

m49.m47.SCREENING_PERCENTILE = 0.8
m49.m47.FILTER_THRESHOLD = 0.2
m49.m47.PATIENCE = 34

perf = time.perf_counter


class ShrinkingWarmFold:
    def __init__(self, train_features, train_labels, c_vector, clock):
        self.clock = clock
        start = perf()
        self.train_labels = np.asarray(train_labels, dtype=float)
        self.X = np.array(train_features, dtype=float)
        self.c_vector = np.asarray(c_vector, dtype=float)
        m = self.X.shape[0]

        self.model = gp.Model("SVM_warm")
        self.model.setParam("Threads", 1)
        self.model.setParam("OutputFlag", 0)
        self.model.setParam("Method", 0)
        if self.TIME_LIMIT is not None:
            self.model.setParam("TimeLimit", self.TIME_LIMIT)
        self.model.setParam("LogFile", os.devnull)

        n = self.X.shape[1]
        self.w = list(self.model.addVars(n, lb=-gp.GRB.INFINITY, name="w").values())
        self.b = self.model.addVar(lb=-gp.GRB.INFINITY, name="b")
        self.slack = [None] * m
        self.constrs = [None] * m
        for t in range(m):
            self._add_row(t)
        self._set_objective()
        self.stats = clock.__dict__.setdefault(
            "shrinking", {"rimosse": 0, "rientrate": 0, "solve_extra": 0, "somma_righe_attive": 0,
                          "somma_righe_totali": 0, "n_solve_contati": 0})
        self._solve(clock.lap("modello", start))


    def _add_row(self, t):
        self.slack[t] = self.model.addVar(lb=0.0, name=f"slack[{t}]")
        coeffs = self.train_labels[t] * self.X[t]
        nz = np.flatnonzero(coeffs)
        expr = gp.LinExpr(coeffs[nz].tolist(), [self.w[j] for j in nz])
        self.constrs[t] = self.model.addConstr(
            expr + self.train_labels[t] * self.b >= 1 - self.slack[t], name=f"hyperplane_{t}")

    def _remove_row(self, t):
        self.model.remove(self.constrs[t])
        self.model.remove(self.slack[t])
        self.constrs[t] = None
        self.slack[t] = None

    def _set_objective(self):
        active = [t for t in range(len(self.constrs)) if self.constrs[t] is not None]
        self.model.setObjective(
            0.5 * gp.quicksum(wi * wi for wi in self.w)
            + gp.LinExpr(self.c_vector[active].tolist(), [self.slack[t] for t in active]),
            gp.GRB.MINIMIZE,
        )

    def _margins(self):
        w = np.array(self.model.getAttr("X", self.w))
        return self.train_labels * (self.X @ w + self.b.X)


    def _solve(self, start):
        wall_start = time.time()
        runtime = 0.0
        while True:
            self.model.optimize()
            runtime += self.model.Runtime
            self.clock.n_solve += 1
            if not SHRINK or self.model.Status != gp.GRB.OPTIMAL:
                break
            removed = np.array([c is None for c in self.constrs])
            if not removed.any():
                break
            margins = self._margins()
            back = np.flatnonzero(removed & (margins < 1 - ADD_TOL))
            if back.size == 0:
                break
            basis = self._read_basis()
            for t in back:
                self._add_row(t)
            self._set_objective()
            self._new_w = []
            self._restore_basis(basis)
            self.stats["rientrate"] += int(back.size)
            self.stats["solve_extra"] += 1
        self.last_wall_time = time.time() - wall_start
        self.round_runtime = runtime
        self.clock.gurobi_runtime += runtime
        self.clock.lap("gurobi", start)
        self.stats["somma_righe_attive"] += sum(c is not None for c in self.constrs)
        self.stats["somma_righe_totali"] += len(self.constrs)
        self.stats["n_solve_contati"] += 1

    def _shrink(self):
        if not SHRINK or self.model.Status != gp.GRB.OPTIMAL:
            return
        margins = self._margins()
        active = np.array([c is not None for c in self.constrs])
        pi = np.zeros(len(self.constrs))
        idx = np.flatnonzero(active)
        pi[idx] = self.model.getAttr("Pi", [self.constrs[t] for t in idx])
        drop = np.flatnonzero(active & (margins > 1 + DROP_TOL) & (np.abs(pi) <= 1e-12))
        for t in drop:
            self._remove_row(t)
        self.stats["rimosse"] += int(drop.size)


    def _read_basis(self):
        if not (SHRINK and self.model.Status == gp.GRB.OPTIMAL):
            return None
        vars_ = self.w + [self.b] + [s for s in self.slack if s is not None]
        cons = [c for c in self.constrs if c is not None]
        return (dict(zip(map(id, vars_), self.model.getAttr("VBasis", vars_))),
                dict(zip(map(id, cons), self.model.getAttr("CBasis", cons))))

    def _restore_basis(self, basis):
        if basis is None or not WARM_BASIS:
            return
        vb, cb = basis
        vars_ = self.w + [self.b] + [s for s in self.slack if s is not None]
        cons = [c for c in self.constrs if c is not None]
        self.model.update()
        self.model.setAttr("VBasis", vars_, [vb.get(id(v), -3 if any(v is x for x in self._new_w) else -1) for v in vars_])
        self.model.setAttr("CBasis", cons, [cb.get(id(c), 0) for c in cons])

    def add_column(self, values):
        start = perf()
        basis = self._read_basis()
        self._shrink()
        values = np.asarray(values, dtype=float)
        coeffs = self.train_labels * values
        rows = [t for t in np.flatnonzero(coeffs) if self.constrs[t] is not None]
        new_w = self.model.addVar(
            lb=-gp.GRB.INFINITY, name=f"w{len(self.w)}",
            column=gp.Column(coeffs[rows].tolist(), [self.constrs[t] for t in rows]),
        )
        self.w = self.w + [new_w]
        self._new_w = [new_w]
        self.X = np.column_stack([self.X, values])
        self._set_objective()
        self._restore_basis(basis)
        self._solve(self.clock.lap("modello", start))

    def dual_multiplier(self):
        pi = np.zeros(len(self.constrs))
        idx = [t for t, c in enumerate(self.constrs) if c is not None]
        pi[idx] = self.model.getAttr("Pi", [self.constrs[t] for t in idx])
        return pi

    def ok(self):
        return self.model.Status == gp.GRB.OPTIMAL

    def bias(self):
        return self.b.X


for _name in ("__init__", "_read_basis", "_restore_basis", "_add_row", "_remove_row", "_set_objective", "_margins", "_solve", "_shrink",
              "add_column", "dual_multiplier", "ok", "bias"):
    setattr(m49.ProfiledWarmFold, _name, getattr(ShrinkingWarmFold, _name))
for _cls in (m49.FixedWarmFold, m49.VariableWarmFold):
    for _name in ("ok", "bias"):
        setattr(_cls, _name, getattr(ShrinkingWarmFold, _name))

_report = m49.Clock.report


def _report_with_shrinking(self, total):
    out = _report(self, total)
    out["shrinking"] = dict(getattr(self, "shrinking", {}), attivo=SHRINK)
    return out


m49.Clock.report = _report_with_shrinking


_run_svm_tuned_profiled = m49.run_svm_tuned_profiled
_selection_task_variable = m49.selection_task_variable


def run_svm_tuned_profiled(*args, **kwargs):
    return _run_svm_tuned_profiled(*args, **kwargs)


def selection_task_variable(*args, **kwargs):
    return _selection_task_variable(*args, **kwargs)
