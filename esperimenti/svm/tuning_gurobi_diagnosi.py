import os
import sys
import time

import gurobipy as gp
import numpy as np

import macchine_ottimizzate as m49

FIELDS = ["fold", "warm", "n_cols", "n_rows", "iters", "bar_iters", "runtime", "wall", "work", "status",
          "n_inactive", "n_bounded", "n_strict"]
PI_RTOL = 1e-6
SLACK_TOL = 1e-6

_orig_init = m49.ProfiledWarmFold.__init__


def _init(self, train_features, train_labels, c_vector, clock):
    self._c = np.asarray(c_vector, dtype=float)
    self._fold_id = getattr(clock, "n_folds", 0)
    clock.n_folds = self._fold_id + 1
    self._pi = None
    self._warm = False
    _orig_init(self, train_features, train_labels, c_vector, clock)
    self._warm = True


def _optimize(self, start):
    wall_start = time.time()
    self.model.optimize()
    self.last_wall_time = time.time() - wall_start
    self.clock.lap("gurobi", start)
    model = self.model
    self.clock.gurobi_runtime += model.Runtime
    self.clock.n_solve += 1

    t = m49.perf()
    n_inactive = n_bounded = n_strict = -1
    self._pi = None
    if model.Status == gp.GRB.OPTIMAL:
        self._pi = np.array(model.getAttr("Pi", self.constrs))
        n_inactive = int(np.sum(self._pi <= PI_RTOL * self._c))
        n_bounded = int(np.sum(self._pi >= (1 - PI_RTOL) * self._c))
        n_strict = int(np.sum(np.array(model.getAttr("Slack", self.constrs)) < -SLACK_TOL))
    try:
        work = model.Work
    except (AttributeError, gp.GurobiError):
        work = float("nan")
    if not hasattr(self.clock, "solves"):
        self.clock.solves = []
    self.clock.solves += [(
        self._fold_id, int(self._warm), len(self.w), len(self.constrs),
        int(model.IterCount), int(model.BarIterCount), model.Runtime, self.last_wall_time, work,
        model.Status, n_inactive, n_bounded, n_strict,
    )]
    self.clock.lap("diagnosi", t)


def _dual_multiplier(self):
    return self._pi


_orig_report = m49.Clock.report


def _report(self, total):
    out = _orig_report(self, total)
    if getattr(self, "solves", None):
        out["solves"] = {f: np.array(col) for f, col in zip(FIELDS, zip(*self.solves))}
    return out


m49.ProfiledWarmFold.__init__ = _init
m49.ProfiledWarmFold._optimize = _optimize
m49.Clock.report = _report
m49.FixedWarmFold.dual_multiplier = _dual_multiplier
m49.VariableWarmFold.dual_multiplier = _dual_multiplier


def run_svm_tuned(*args):
    return _orig_run_svm_tuned(*args)


def selection_task_variable(*args):
    return _orig_selection_task_variable(*args)


_orig_run_svm_tuned = m49.run_svm_tuned_profiled
_orig_selection_task_variable = m49.selection_task_variable
m49.run_svm_tuned_profiled = run_svm_tuned
m49.selection_task_variable = selection_task_variable
