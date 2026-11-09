"""Fix of the warm_primal bug (iteration 51_solve_bug).

With Method=0 (primal simplex on the QP), after optimize() Gurobi 13's
model.getObjective() returns the quadratic coefficients doubled (1.0 instead
of 0.5). Every WarmFold.add_column does
    model.setObjective(model.getObjective() + 0.5 * new_w * new_w)
so from the first added column on, the selection QP became roughly
|w|^2 + C*sum(s) instead of 0.5|w|^2 + C*sum(s).

Fix: setObjective keeps a Python-side copy of the expression it receives,
and getObjective returns that copy. That is exactly the objective the script
set, so it no longer depends on what Gurobi rereads from the model. Scripts
in the affected iterations never change the objective any other way (no
Obj attribute, no addVar(obj=...)).

This is loaded automatically as `sitecustomize` when this folder is on
PYTHONPATH (see run_iterazione.sh): every Python process picks it up,
including joblib workers, which inherit the environment."""

import weakref

import gurobipy as gp

_objectives = weakref.WeakKeyDictionary()
_orig_set = gp.Model.setObjective
_orig_get = gp.Model.getObjective


def _set_objective(self, expr, sense=None):
    _objectives[self] = expr
    if sense is None:
        return _orig_set(self, expr)
    return _orig_set(self, expr, sense)


def _get_objective(self):
    expr = _objectives.get(self)
    return _orig_get(self) if expr is None else expr


# Iterations 24 and 30 remove columns with model.remove(var) and then add new
# ones. The cached expression would still reference the removed Var and
# setObjective fails with "Variable not in model": drop its terms from the
# cache, exactly as Gurobi drops them from the model.
_orig_remove = gp.Model.remove


def _without(expr, gone):
    if isinstance(expr, gp.QuadExpr):
        out = _without(expr.getLinExpr(), gone)
        for i in range(expr.size()):
            v1, v2 = expr.getVar1(i), expr.getVar2(i)
            if not any(v1.sameAs(g) or v2.sameAs(g) for g in gone):
                out += expr.getCoeff(i) * v1 * v2
        return out
    out = gp.LinExpr(expr.getConstant())
    for i in range(expr.size()):
        v = expr.getVar(i)
        if not any(v.sameAs(g) for g in gone):
            out += expr.getCoeff(i) * v
    return out


def _remove(self, items):
    expr = _objectives.get(self)
    gone = [x for x in (items if isinstance(items, (list, tuple)) else [items]) if isinstance(x, gp.Var)]
    if expr is not None and gone:
        _objectives[self] = _without(expr, gone)
    return _orig_remove(self, items)


gp.Model.setObjective = _set_objective
gp.Model.getObjective = _get_objective
gp.Model.remove = _remove
gp._fix_objective_51 = True
