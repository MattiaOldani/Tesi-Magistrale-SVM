"""53 - Row shrinking in the warm_primal engine (exact): the patch module.

Imported by svm_53.py and, through the task wrappers at the bottom, by every
joblib worker: the workers unpickle the wrappers by reference to this module,
so importing it applies the patch to svm_49 in the worker too (a patch made
only in the main process would not reach them).

Same machines and protocol as 49 (clean fixed and variable kernel, nested
5+5, 13 values of C, profiling by phase), with two changes:

* SHRINK=1 turns on row shrinking in the warm engine. A row whose margin is
  strictly above 1 has a zero multiplier and does not shape the optimum, so it
  is removed from the QP (constraint and slack). After every solve the removed
  rows are checked in numpy: those that now violate the margin go back into the
  model and the QP is solved again, until none is violated. Since the removed
  rows satisfy their constraint with a zero multiplier, the reduced optimum
  satisfies the KKT conditions of the full problem: same optimum, and the
  multipliers of the removed rows (0) enter the gradient as before. SHRINK=0 is
  the same engine without shrinking: the baseline of the comparison.
* The objective is always rebuilt from Python (0.5 |w|^2 + sum c_t s_t over the
  rows in the model) and never read back with getObjective(): this is the fix
  of the 51_solve_bug bug written in the code, no sitecustomize needed.

The variable kernel uses the combination chosen on 4/11/2026, screening 0.8,
filter 0.2, patience 34.

The two arms run side by side (execute.sh), each in its own folder
(base/<dataset>, shrink/<dataset>), so their times are measured under the same
server load.

Run through svm_53.py: inside <arm>/<dataset>/,  SHRINK=0|1 python3 ../../svm_53.py <fisso|variabile> <dataset>
Output: profilo_<mode>_<dataset>.json, as in 49, with the shrinking counters in
each profile ("shrinking").
"""

import os
import sys
import time

import gurobipy as gp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "49_ottimizzazioni"))

import svm_49 as m49  # noqa: E402

SHRINK = os.environ.get("SHRINK") == "1"
DROP_TOL = 0.5  # a row leaves the model if its margin is above 1 + DROP_TOL and its multiplier is 0 (0.5: almost no re-entries, tempi_soglia_53.py)
ADD_TOL = 1e-6   # a removed row comes back if its margin is below 1 - ADD_TOL
WARM_BASIS = os.environ.get("WARM_BASIS", "1") == "1"  # put the basis back by hand after rows change

m49.m47.SCREENING_PERCENTILE = 0.8
m49.m47.FILTER_THRESHOLD = 0.2
m49.m47.PATIENCE = 34

perf = time.perf_counter


class ShrinkingWarmFold:
    """Replaces the methods of m49.ProfiledWarmFold (FixedWarmFold and
    VariableWarmFold inherit them). Public interface unchanged: ok(),
    weights(), bias(), dual_multiplier(), add_column(), model, last_wall_time."""

    def __init__(self, train_features, train_labels, c_vector, clock):
        self.clock = clock
        start = perf()
        self.train_labels = np.asarray(train_labels, dtype=float)
        self.X = np.array(train_features, dtype=float)  # every train row, every column in the model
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

    # -- model pieces ------------------------------------------------------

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

    # -- solve with re-entry of violated rows --------------------------------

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
        """Removes the rows that are strictly inactive at the current optimum.
        Called before the model changes (add_column): after a remove Gurobi no
        longer exposes the solution, which the caller has already read."""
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

    # -- public interface ----------------------------------------------------

    def _read_basis(self):
        """Current basis by object, so it can be put back after rows leave or
        come back: a remove makes Gurobi drop the warm start (as in 52)."""
        if not (SHRINK and self.model.Status == gp.GRB.OPTIMAL):
            return None
        vars_ = self.w + [self.b] + [s for s in self.slack if s is not None]
        cons = [c for c in self.constrs if c is not None]
        # keyed by id(): Gurobi objects compare as constraints, not as values
        return (dict(zip(map(id, vars_), self.model.getAttr("VBasis", vars_))),
                dict(zip(map(id, cons), self.model.getAttr("CBasis", cons))))

    def _restore_basis(self, basis):
        """Puts the saved basis back: kept objects keep their status, a new
        column is nonbasic (superbasic at 0), a row back in the model has a
        basic constraint and its slack at the bound, so the basis stays square."""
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
    for _name in ("ok", "bias"):  # the 35/05 and 33 versions sit earlier in the MRO
        setattr(_cls, _name, getattr(ShrinkingWarmFold, _name))

_report = m49.Clock.report


def _report_with_shrinking(self, total):
    out = _report(self, total)
    out["shrinking"] = dict(getattr(self, "shrinking", {}), attivo=SHRINK)
    return out


m49.Clock.report = _report_with_shrinking


# -- task wrappers: pickled by reference to this module, so the joblib workers
# import it (and the patch above) before running the task.
_run_svm_tuned_profiled = m49.run_svm_tuned_profiled
_selection_task_variable = m49.selection_task_variable


def run_svm_tuned_profiled(*args, **kwargs):
    return _run_svm_tuned_profiled(*args, **kwargs)


def selection_task_variable(*args, **kwargs):
    return _selection_task_variable(*args, **kwargs)
