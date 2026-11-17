"""57 - multiple column selection, step 2: the full SVM machine with batch rules.

Same machine and protocol as the final fixed-kernel version (56/44 "finale":
mean_and_std lambda=3, warm_primal, nested 5+5, degrees 2/3/4, 13 C values,
normal and balanced, C chosen by the highest mean inner MCC, final fit on the
outer train, evaluated on the outer test). The only change: each round adds
the K most negative candidates instead of only the argmin.

Rules (chosen from the profiling of step 1, see analisi_57_profiling.out):
- relative: K = ceil(p * n_neg), p in {5%, 15%, 25%}
- fixed:    K = min(ceil(x * pool), n_neg), x in {0.1%, 0.25%, 0.3%, 0.5%}
  (0.25% added on 16/11/2026, hybrid only: a "round" alternative to 0.3%)
n_neg = candidates with a negative score in that round, pool = all kernel
columns of that degree. The stop is unchanged: no negative score left.

The K=1 baseline is NOT rerun: it is the "finale" block of
56_standard/44_kernel_fisso_iniziale_finale (same splits, rule, budgets, C
choice). No SVC baselines in this step.

Warm solve failures: after a big batch the warm primal simplex sometimes
returns a status that cannot be right for this QP (UNBOUNDED, seen on churn
in step 1). When a fold ends with a status other than OPTIMAL or TIME_LIMIT,
its model is rebuilt from scratch on the current columns and solved again;
the number of rebuilds is saved. If the rebuilt model fails too, the run is
marked failed.

Engine (env ENGINE): "warm" (default) is warm_primal as above. "barrier"
keeps the same persistent model per fold but solves every round with
Method=2, Crossover=0 (interior point, no basis): no warm start, so a big
batch cannot leave a broken basis behind. Duals come from the interior
solution. Outputs get the "_barrier" suffix.

"hybrid" is warm_primal until a fold ends with a status other than OPTIMAL
or TIME_LIMIT (the broken-basis case above): that fold then switches, for the
rest of the run, to Method=2, Crossover=0 on the same model (no rebuild) and
is solved again; the switches are saved as n_switches. If the barrier solve
fails too, the run is marked failed.

"hybrid2" (offline calibration on the warm/barrier runs, 15/11/2026): all
5 folds start warm and switch TOGETHER, for the rest of the run, as soon as
one fold breaks (status not OPTIMAL/TIME_LIMIT) or one warm round (not the
initial cold solve) costs more than PIVOT_THRESHOLD simplex iterations per
model row. Broken folds are solved again on barrier; healthy ones only change
method for the next round. switch_round and switch_reason are saved.

Env DEGREES (e.g. "2 3") overrides the degrees (sonar degree 4 is skipped
from the hybrid run on: too slow under every engine).

KERNEL=rbf (59b, added 17/11/2026; default "polynomial" = everything above,
unchanged): truncated series of the Gaussian kernel, gamma = g/p. A "degree"
D in DEGREES is the truncation: the pool holds the monomials of every degree
2..D with coefficient sqrt((2 gamma)^d / prod c_i!), all times the row factor
exp(-gamma ||x||^2); the model starts from the degree-0 column (the row factor
itself) and the base features times sqrt(2 gamma) and the row factor. g in
GAMMAS (default "0.01 0.1 1") is chosen with C (highest inner MCC on the
g x C grid, m44.choose_C_by_mcc), so the execution time sums the whole grid.
C_TOP=5 extends the C grid to 1e5 (17 values, the first 13 are m44.Cs);
EXTRA is appended to the output names; K=1 is the rule "rel:1e-9".

Usage: cd <dataset> && python3 ../svm_57_batch.py <dataset>
Resumes from ckpt_batch[_barrier]_<dataset>.pkl. Env: N_JOBS (default 20),
ENGINE (warm|barrier|hybrid|hybrid2), DEGREES, RULES (e.g. "fix:0.0025"), SMOKE=1 (1 outer fold, degrees 2-3, 2 C values),
KERNEL, GAMMAS, C_TOP, CS (C grid override, smoke checks only), EXTRA."""

import json
import math
import os
import pickle
import sys
import time
from collections import Counter

import gurobipy as gp
import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "../56_standard/44_kernel_fisso_iniziale_finale"))
import svm_44_kernel_fisso as m44  # noqa: E402
from svm_57_profiling import BatchWarmFold  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
N_JOBS = int(os.environ.get("N_JOBS", "2" if SMOKE else "20"))
RULE_LAMBDA = 3


def parse_rules(default):
    """Env RULES (e.g. "fix:0.0025") overrides the rule list: 58 runs only the chosen rule."""
    spec = os.environ.get("RULES")
    return [(kind, float(x)) for kind, x in (r.split(":") for r in spec.split())] if spec else default


RULES = parse_rules([("rel", 0.05), ("rel", 0.15), ("rel", 0.25), ("fix", 0.001), ("fix", 0.0025), ("fix", 0.003),
                     ("fix", 0.005)])
DEGREES = [int(d) for d in os.environ["DEGREES"].split()] if os.environ.get("DEGREES") \
    else [2, 3] if SMOKE else [2, 3, 4]
C_TOP = int(os.environ.get("C_TOP", "3"))  # 3 = m44.Cs
CS = [float(c) for c in os.environ["CS"].split()] if "CS" in os.environ else [0.1, 1.0] if SMOKE \
    else [10.0 ** (e / 2) for e in range(-6, 2 * C_TOP + 1)]
KERNEL = os.environ.get("KERNEL", "polynomial")
assert KERNEL in ("polynomial", "rbf"), KERNEL
GAMMAS = [float(g) for g in os.environ.get("GAMMAS", "0.01 0.1 1").split()] if KERNEL == "rbf" else [None]
N_OUTER = 1 if SMOKE else m44.K_OUTER
CHECKPOINT_EVERY = 25
ENGINE = os.environ.get("ENGINE", "warm")
SUFFIX = ("" if ENGINE == "warm" else f"_{ENGINE}") + ("_rbf" if KERNEL == "rbf" else "") + os.environ.get("EXTRA", "")
PIVOT_THRESHOLD = 3  # hybrid2: simplex iterations per row in one round (T=3 best offline)


class BarrierFold(BatchWarmFold):
    """Same model as WarmFold, built with Method=2, Crossover=0 before the
    first solve (WarmFold hardcodes Method=0 and solves in __init__)."""

    def __init__(self, train_features, train_labels, c_vector):
        self.c_vector = [float(c) for c in c_vector]
        self.train_labels = train_labels
        self.model = gp.Model("SVM_barrier")
        for param, value in (("Threads", 1), ("OutputFlag", 0), ("Method", 2), ("Crossover", 0),
                             ("TimeLimit", m44.SOLVE_TIME_LIMIT), ("LogFile", os.devnull)):
            self.model.setParam(param, value)
        n = train_features.shape[1]
        self.w = list(self.model.addVars(n, lb=-gp.GRB.INFINITY, name="w").values())
        self.b = self.model.addVar(lb=-gp.GRB.INFINITY, name="b")
        self.slack = self.model.addVars(train_features.shape[0], lb=0.0, name="slack")
        self.constrs = [
            self.model.addConstr(label * (gp.quicksum(self.w[j] * feature[j] for j in range(n)) + self.b)
                                 >= 1 - self.slack[t], name=f"hyperplane_{t}")
            for t, (feature, label) in enumerate(zip(train_features, train_labels))
        ]
        self.model.setObjective(0.5 * gp.quicksum(wi * wi for wi in self.w)
                                + gp.quicksum(c * self.slack[t] for t, c in enumerate(self.c_vector)),
                                gp.GRB.MINIMIZE)
        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start


Fold = BarrierFold if ENGINE == "barrier" else BatchWarmFold


def use_barrier(fold):
    """Interior point from the next solve on (hybrid2, healthy folds)."""
    fold.model.setParam("Method", 2)
    fold.model.setParam("Crossover", 0)


def switch_to_barrier(fold):
    """Hybrid engine: same model, interior point from now on, solved again."""
    fold.model.setParam("Method", 2)
    fold.model.setParam("Crossover", 0)
    fold.model.reset()
    wall_start = time.time()
    fold.model.optimize()
    fold.last_wall_time = time.time() - wall_start


def rule_key(rule):
    return f"{rule[0]}_{rule[1]:g}"


def batch_size(rule, n_neg, pool):
    kind, value = rule
    if kind == "rel":
        return math.ceil(value * n_neg)
    return min(math.ceil(value * pool), n_neg)


def row_factor(scaled, gamma):
    return np.exp(-gamma * np.sum(scaled ** 2, axis=1))


def rbf_spec(base_columns, max_degree):
    """Mixed pool of the truncated RBF: monomials of degrees 2..max_degree,
    combo_indices padded to max_degree with the index p of a column of ones
    (see pool_columns), so m44.build_kernel_matrix builds every degree."""
    p = len(base_columns)
    combos, names, degree, denom = [], [], [], []
    for d in range(2, max_degree + 1):
        spec = m44.build_kernel_spec(base_columns, d)
        combos += [list(c) + [p] * (max_degree - d) for c in spec["combo_indices"]]
        names += spec["names"]
        degree += [d] * len(spec["names"])
        denom += [math.prod(math.factorial(c) for c in Counter(c).values()) for c in spec["combo_indices"].tolist()]
    return {"combo_indices": np.array(combos, dtype=np.intp), "names": names,
            "degree": np.array(degree), "denom": np.array(denom, dtype=float)}


def rbf_coeffs(spec, g, p):
    return np.sqrt((2 * g / p) ** spec["degree"] / spec["denom"])


def initial_features(scaled, g):
    """Model columns before any selection: the base features, or degrees 0 and 1 of the RBF series."""
    if KERNEL == "polynomial":
        return scaled.copy()
    gamma = g / scaled.shape[1]
    row = row_factor(scaled, gamma)[:, None]
    return np.hstack([row, math.sqrt(2 * gamma) * row * scaled])


def pool_columns(scaled, combo, coeffs, g):
    """Columns of the monomials combo (rows of scaled): polynomial as 44, or RBF (ones column + row factor)."""
    if KERNEL == "polynomial":
        return m44.build_kernel_matrix(scaled, combo, coeffs)
    extended = np.hstack([scaled, np.ones((scaled.shape[0], 1))])
    return m44.build_kernel_matrix(extended, combo, coeffs) * row_factor(scaled, g / scaled.shape[1])[:, None]


def fit_final_rbf(train_raw, train_labels, test_raw, test_labels, sel_combo, sel_coeffs, C, balanced, g):
    """m44.fit_final_svm with the RBF columns."""
    scaler = m44.StandardScaler().fit(train_raw)
    feats = []
    for x in (scaler.transform(train_raw), scaler.transform(test_raw)):
        cols = [initial_features(x, g)] + ([pool_columns(x, sel_combo, sel_coeffs, g)] if len(sel_combo) else [])
        feats += [np.hstack(cols)]
    wall = time.time()
    weights, bias, objective, gtime, _ = m44.solve_primal(feats[0], train_labels, m44.per_row_C(train_labels, C, balanced))
    wall = time.time() - wall
    if weights is None:
        final = {"failed": True, "total_wall_time": wall, "gurobi_time": gtime}
        for metric in m44.QUALITY_METRICS:
            final[f"{metric}_final"] = m44.worst_case(metric)
        return final
    metrics = m44.metrics_dict(*m44.evaluate(test_labels, np.where(feats[1] @ weights + bias >= 0, 1, -1)))
    final = {"failed": False, "total_wall_time": wall, "gurobi_time": gtime, "objective": objective}
    for metric in m44.QUALITY_METRICS:
        final[f"{metric}_final"] = metrics[metric]
    return final


def run_svm_batch(train_raw, train_labels, combo, coeffs, inner_splits, C, balanced, rule, time_budget, g=None):
    full_start = time.time()
    k = len(inner_splits)
    scaled_by_fold, kernel_by_fold, c_by_fold = [], [], []
    for train_idx, _ in inner_splits:
        scaled = m44.StandardScaler().fit(train_raw[train_idx]).transform(train_raw)
        scaled_by_fold += [scaled]
        kernel_by_fold += [pool_columns(scaled[train_idx], combo, coeffs, g)]  # train rows only, as 49
        c_by_fold += [m44.per_row_C(train_labels[train_idx], C, balanced)]

    pool = combo.shape[0]
    selected = np.zeros(pool, dtype=bool)
    order = []
    current = [initial_features(scaled_by_fold[i], g) for i in range(k)]
    folds = [
        Fold(current[i][train_idx], train_labels[train_idx], c_by_fold[i])
        for i, (train_idx, _) in enumerate(inner_splits)
    ]

    data = {"C": C, "gamma": g, "rule": rule_key(rule), "mcc": [], "n_negative": [], "batch_sizes": [],
            "simplex_iterations": [], "n_rebuilds": 0, "n_switches": 0, "engine": ENGINE}
    switched = [False] * k
    failed = timed_out = False
    round_idx = 0
    while True:
        if ENGINE == "hybrid2" and not switched[0]:
            ok_status = (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT)
            broken = [f.model.Status not in ok_status for f in folds]
            slow = round_idx > 0 and any(f.model.IterCount > PIVOT_THRESHOLD * len(f.constrs) for f in folds)
            if any(broken) or slow:
                switched = [True] * k
                data["n_switches"] = k
                data["switch_round"] = round_idx
                data["switch_reason"] = "error" if any(broken) else "pivots"
                for f, is_broken in zip(folds, broken):
                    switch_to_barrier(f) if is_broken else use_barrier(f)
        for i, (train_idx, _) in enumerate(inner_splits):
            status = folds[i].model.Status
            if status not in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT) and ENGINE == "hybrid":
                if not switched[i]:  # a second failure, already on barrier, ends the run below
                    switched[i] = True
                    data["n_switches"] += 1
                    switch_to_barrier(folds[i])
            elif status not in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT) and ENGINE in ("warm", "barrier"):
                data["n_rebuilds"] += 1
                folds[i] = Fold(current[i][train_idx], train_labels[train_idx], c_by_fold[i])
        if not all(f.ok() for f in folds):
            timed_out = any(f.model.Status == gp.GRB.TIME_LIMIT for f in folds)
            failed = not timed_out
            break

        fold_gradients, mccs = [], []
        for i, (train_idx, test_idx) in enumerate(inner_splits):
            f = folds[i]
            pred = np.where(current[i][test_idx] @ f.weights() + f.bias() >= 0, 1, -1)
            mccs += [m44.evaluate(train_labels[test_idx], pred)[-1]]
            fold_gradients += [-(train_labels[train_idx] * f.dual_multiplier()) @ kernel_by_fold[i]]
        data["mcc"] += [float(np.mean(mccs))]
        data["simplex_iterations"] += [sum(float(f.model.IterCount) for f in folds)]  # 0 with barrier
        data.setdefault("barrier_iterations", []).append(sum(int(f.model.BarIterCount) for f in folds))

        score = m44.rule_score(fold_gradients, RULE_LAMBDA)
        score[selected] = np.inf
        negative = np.flatnonzero(score < 0)
        data["n_negative"] += [int(len(negative))]
        if len(negative) == 0:
            break
        elapsed = time.time() - full_start
        if elapsed > time_budget:
            timed_out = True
            break

        size = batch_size(rule, len(negative), pool)
        chosen = negative[np.argsort(score[negative], kind="stable")[:size]]
        data["batch_sizes"] += [int(size)]
        selected[chosen] = True
        order += chosen.tolist()
        for i, (train_idx, _) in enumerate(inner_splits):
            new_cols = pool_columns(scaled_by_fold[i], combo[chosen], coeffs[chosen], g)  # all rows
            current[i] = np.hstack([current[i], new_cols])
            folds[i].model.setParam("TimeLimit", max(1.0, time_budget - elapsed))
            folds[i].add_columns(new_cols[train_idx])
        round_idx += 1

    data["total_wall_time"] = time.time() - full_start
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["new_feature_number"] = len(order)
    data["selected_idx"] = order
    return data


def tagged(key, fn, args):
    try:
        return key, fn(*args)
    except Exception as error:  # a crash of one task must not lose the others
        return key, {"C": key[-1], "error": repr(error), "failed": True, "timed_out": False, "mcc": [],
                     "total_wall_time": 0.0}


def main():
    name = sys.argv[-1]
    time_budget = 60 if SMOKE else {**m44.TASK_TIME_BUDGET, "orange": 5 * 60}[name]  # orange as 47/49
    dataset = m44.load_dataset(name)
    columns = dataset.columns.values
    raw = dataset[columns[:-1]].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    specs = {d: (m44.build_kernel_spec if KERNEL == "polynomial" else rbf_spec)(columns[:-1], d) for d in DEGREES}
    p = len(columns) - 1
    outer = list(m44.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), m44.K_OUTER))[:N_OUTER]

    inner_by_outer = []
    for tr, _ in outer:
        tl = labels[tr]
        inner_by_outer += [list(m44.k_fold_splits(int(np.sum(tl == -1)), int(np.sum(tl == 1)), m44.K_INNER))]

    # heaviest degree first: better packing of the parallel queue
    def task_key(o, d, b, rule, g, C):  # polynomial keeps the 57 key (old checkpoints stay valid)
        return (o, d, b, rule, C) if g is None else (o, d, b, rule, g, C)

    keys = [task_key(o, d, b, rule, g, C) for d in sorted(DEGREES, reverse=True) for o in range(len(outer))
            for b in m44.BALANCES for rule in RULES for g in GAMMAS for C in CS]

    ckpt = f"ckpt_batch{SUFFIX}_{name}.pkl"
    store = pickle.load(open(ckpt, "rb")) if os.path.exists(ckpt) else {}
    todo = [key for key in keys if key not in store]
    print(f"{name}: {len(keys)} task, {len(todo)} da fare, N_JOBS={N_JOBS}, engine {ENGINE}, kernel {KERNEL}, "
          f"g {GAMMAS}, {len(CS)} C, budget {time_budget}s", flush=True)

    def coeffs_of(d, g):
        return specs[d]["coeffs"] if g is None else rbf_coeffs(specs[d], g, p)

    def args(key):
        o, d, b, rule, C = key[:4] + key[-1:]
        g = key[4] if len(key) == 6 else None
        tr = outer[o][0]
        return (raw[tr], labels[tr], specs[d]["combo_indices"], coeffs_of(d, g), inner_by_outer[o], C, b, rule,
                time_budget, g)

    done = 0
    for key, row in Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
        delayed(tagged)(key, run_svm_batch, args(key)) for key in todo
    ):
        store[key] = row
        done += 1
        if done % CHECKPOINT_EVERY == 0 or done == len(todo):
            pickle.dump(store, open(ckpt + ".tmp", "wb"))
            os.replace(ckpt + ".tmp", ckpt)
            print(f"  {done}/{len(todo)} task ({time.strftime('%H:%M:%S')})", flush=True)

    outer_results = []
    for o, (tr, te) in enumerate(outer):
        fold = {}
        for b in m44.BALANCES:
            by_degree = {}
            for d in DEGREES:
                spec = specs[d]
                by_rule = {}
                for rule in RULES:
                    grid = [dict(store[task_key(o, d, b, rule, g, C)], gamma=g) for g in GAMMAS for C in CS]
                    winner, fallback = m44.choose_C_by_mcc(grid)
                    sel = winner.get("selected_idx", [])
                    g = winner["gamma"]
                    t0 = time.time()
                    if KERNEL == "polynomial":
                        final = m44.fit_final_svm(raw[tr], labels[tr], raw[te], labels[te],
                                                  spec["combo_indices"][sel], spec["coeffs"][sel], winner["C"], b)
                    else:
                        final = fit_final_rbf(raw[tr], labels[tr], raw[te], labels[te], spec["combo_indices"][sel],
                                              coeffs_of(d, g)[sel], winner["C"], b, g)
                    final["wall_time_full"] = time.time() - t0  # with the feature build, as 53 profilo.totale
                    final["chosen_C"] = winner["C"]
                    final["chosen_gamma"] = g
                    final["n_selected_features"] = len(sel)
                    final["selected_names"] = [spec["names"][i] for i in sel]
                    by_rule[rule_key(rule)] = {"svm_selection_grid": grid, "fallback_level": fallback, "svm": final}
                by_degree[d] = by_rule
            fold["sbilanciata" if b else "normale"] = {"outer_test_size": len(te), "by_degree": by_degree}
        outer_results += [fold]

    with open(f"batch{SUFFIX}_{name}.json", "w") as f:
        json.dump({"engine": ENGINE, "kernel": KERNEL, "gammas": GAMMAS, "rules": [rule_key(r) for r in RULES], "rule_lambda": RULE_LAMBDA, "degrees": DEGREES,
                   "Cs": CS, "task_time_budget_seconds": time_budget, "smoke": SMOKE,
                   "outer_folds": outer_results}, f)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
