"""57 - multiple column selection on the VARIABLE kernel, step 2: batch rules.

Same machine as the thesis variable kernel (56/45 svm_macchina_perfetta,
combination of the chapter: correlation screening 0.8, weight filter 0.2,
mean_and_std lambda=3, nested 5+5, 13 C, normal and balanced, no degree cap)
with two changes chosen after the profiling (svm_57_profiling_variabile.py):
- every round adds the K most negative candidates of the phase, with
  rel p: K = ceil(p * N), N = negatives of the round;
  fix x: K = min(ceil(x * P), N), P = pool of the phase after screening;
- patience 3 and 5 rounds without inner-MCC improvement (counted over the
  whole run, rollback to the best round, as in 56/45) instead of 34.

The patience is a pure cut of the inner-MCC trajectory: the run with
patience 3 is exactly the prefix of the run with patience 5. So one run per
(outer fold, mode, rule, C) goes on until patience 5 and records where
patience 3 would have stopped (rounds, columns, best round, elapsed time);
both are then chosen and fitted separately. A failure after the patience-3
stop only fails patience 5.

Order inside a round (as 56/45): inner MCC of the current model, scores; no
negative score ends the phase (not counted by the patience); otherwise the
patience is updated with that MCC and, if it is not exhausted, the batch is
added. Phase end: weight filter on the columns of the phase (soft exclude),
the survivors generate the next phase.

Engines (env ENGINE):
- warm: warm_primal with batch add; a fold with status other than OPTIMAL
  is rebuilt from scratch (simplex); still failing, the run fails.
- barrier: every solve with Method=2, Crossover=0; failing folds are rebuilt.
- hybrid: warm_primal until a fold fails, then THAT fold only goes on with
  Method=2, Crossover=0 on the same model (solved again); the other folds stay
  warm. Failing again on barrier, the run fails.

REMOVAL=1 (step 3, physical removal, "fine_fase"): at the end of every
phase the columns of the phase that the weight filter discards (mean |w|
below FILTER * max of the phase) are removed from the Gurobi model of every
fold and from the feature matrices, and the folds are solved again (with
the hybrid engine a failing fold switches to barrier as usual). The
survivors are never removed later. The rollback works by name: the best
round keeps the list of columns alive in the model at that round. Without
removal that list is exactly the prefix of the selection order, as before.
Outputs get the "_rimozione" suffix.

C choice per (outer fold, mode, rule, patience): highest inner MCC (best
round) among the usable runs (not failed, not timed out, at least one
column), ties by selection time; if the final fit fails, next C. Final fit:
mv.final_fit_and_evaluate_exhaustive (barrier + crossover, as 56/45).

KERNEL (59, added 17/11/2026; default "standard" = everything above, unchanged):
- standard: chapter 5 columns, i.e. products "base x survivor" times sqrt(2),
  each column standardized on the inner train before entering the model;
- exact: exact monomials of the standardized base features, canonical names
  (sorted multiset, so x1*(x2x3) and x2*(x1x3) are one column), coefficient
  sqrt(d!/prod c_i!) of the polynomial kernel, no column standardization;
- rbf: as exact, with the truncated series of the Gaussian kernel,
  gamma = g/p: model starts from the degree-0 column exp(-gamma||x||^2) and
  the base features times sqrt(2 gamma) exp(-gamma||x||^2); a degree-d
  monomial has coefficient sqrt((2 gamma)^d / prod c_i!) times the same row
  factor. g in GAMMAS (default "0.01 0.1 1") is chosen jointly with C (highest
  inner MCC over the g x C grid), and the execution time sums the selections
  over the whole grid.
K=1 is the rule "rel:1e-9" (ceil of a tiny fraction of the negatives = 1).

Usage: cd <dataset> && python3 ../svm_57_batch_variabile.py <dataset>
Env: ENGINE, RULES (e.g. "fix:0.05", see svm_57_batch.parse_rules), REMOVAL=1, N_JOBS (default 20), TASK_TIME_BUDGET (default 3600 s, safety
only), SMOKE=1 (1 outer fold, C in {0.1, 1}, budget 300 s), KERNEL, GAMMAS, PATIENCES (default "3 5"),
SUFFIX (appended to the output names), CS (C grid override, for smoke checks), C_TOP
(59: 5 extends the C grid to 1e5, 17 values; the first 13 are mv.Cs).
Output: batch_variabile_<engine>[_rimozione][_<kernel>]<suffix>_<dataset>.json, checkpoint ckpt_*.pkl."""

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
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "../56_standard/45_c_simmetrica_rifit"))
import svm_macchina_perfetta as mv  # noqa: E402
from svm_57_batch import BarrierFold, batch_size, parse_rules, rule_key, switch_to_barrier  # noqa: E402
from svm_57_profiling import BatchWarmFold  # noqa: E402
from svm_57_profiling_variabile import build_pool  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
ENGINE = os.environ.get("ENGINE", "warm")
assert ENGINE in ("warm", "barrier", "hybrid"), ENGINE
REMOVAL = os.environ.get("REMOVAL") == "1"
KERNEL = os.environ.get("KERNEL", "standard")
assert KERNEL in ("standard", "exact", "rbf"), KERNEL
GAMMAS = [float(g) for g in os.environ.get("GAMMAS", "0.01 0.1 1").split()] if KERNEL == "rbf" else [None]
TAG = (f"{ENGINE}_rimozione" if REMOVAL else ENGINE) + ("" if KERNEL == "standard" else f"_{KERNEL}") \
    + os.environ.get("SUFFIX", "")
N_JOBS = int(os.environ.get("N_JOBS", "2" if SMOKE else "20"))
TIME_BUDGET = float(os.environ.get("TASK_TIME_BUDGET", "300" if SMOKE else "3600"))
SCREENING = 0.8
FILTER = 0.2
RULE_LAMBDA = 3
RULES = parse_rules([("rel", 0.25), ("rel", 0.5), ("fix", 0.025), ("fix", 0.05)])
PATIENCES = [int(p) for p in os.environ.get("PATIENCES", "3 5").split()]
C_TOP = int(os.environ.get("C_TOP", "3"))  # grid 1e-3 ... 10^C_TOP in half decades; 3 = mv.Cs (13 values)
CS = [float(c) for c in os.environ["CS"].split()] if "CS" in os.environ else [0.1, 1.0] if SMOKE \
    else [10.0 ** (e / 2) for e in range(-6, 2 * C_TOP + 1)]  # CS: smoke checks only
N_OUTER = 1 if SMOKE else mv.K_OUTER
CHECKPOINT_EVERY = 10
VARIANTS = {False: "normale", True: "sbilanciata"}


def remove_columns(fold, idx):
    """Physical removal of the model columns idx (indices into fold.w)."""
    gone = set(idx)
    fold.model.remove([fold.w[j] for j in idx])
    fold.w = [w for j, w in enumerate(fold.w) if j not in gone]
    wall = time.time()
    fold.model.optimize()
    fold.last_wall_time = time.time() - wall


def row_factor(base, gamma):
    return np.exp(-gamma * np.sum(base ** 2, axis=1))


def initial_features(base, g):
    """Columns in the model before any selection: the base features (standard,
    exact), or degree 0 and degree 1 of the RBF series (rbf)."""
    if KERNEL != "rbf":
        return base.copy()
    gamma = g / base.shape[1]
    row = row_factor(base, gamma)[:, None]
    return np.hstack([row, math.sqrt(2 * gamma) * row * base])


def monomial_columns(base, combos, g):
    """Columns of the monomials combos (tuples of base indices, same degree d)
    on the standardized base: exact or RBF coefficient (see the docstring)."""
    d = len(combos[0])
    denom = np.array([math.prod(math.factorial(c) for c in Counter(m).values()) for m in combos], dtype=float)
    index = np.array(combos)
    values = base[:, index[:, 0]].copy()
    for t in range(1, d):  # one factor at a time: memory n x len(combos), not x d
        values *= base[:, index[:, t]]
    if KERNEL == "exact":
        return values * np.sqrt(math.factorial(d) / denom)
    gamma = g / base.shape[1]
    return values * np.sqrt((2 * gamma) ** d / denom) * row_factor(base, gamma)[:, None]


def monomial_name(base_names, combo):
    return "#".join(base_names[j].strip() for j in combo)


def exact_pool(degree, n_base, base_by_fold, prev_combos, g):
    """Phase pool of the exact/rbf kernels: every survivor of the previous
    phase (all base features at degree 2) times every base feature, as a
    canonical monomial without duplicates."""
    prev = prev_combos if degree > 2 else [(j,) for j in range(n_base)]
    combos = sorted({tuple(sorted(m + (j,))) for m in prev for j in range(n_base)})
    return combos, [monomial_columns(b, combos, g) for b in base_by_fold]


def run_batch(base_names, raw, labels, C, balanced, rule, g=None):
    start = time.time()
    k = mv.K_INNER
    splits = list(mv.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), k))
    base_by_fold = [StandardScaler().fit(raw[tr]).transform(raw) for tr, _ in splits]
    current = [initial_features(b, g) for b in base_by_fold]
    c_by_fold = [mv.per_row_C(labels[tr], C, balanced) for tr, _ in splits]
    Fold = BarrierFold if ENGINE == "barrier" else BatchWarmFold
    folds = [Fold(current[i][tr], labels[tr], c_by_fold[i]) for i, (tr, _) in enumerate(splits)]

    order, alive, phases = [], [], []  # alive: selected columns still in the model, in order
    status, n_rebuilds, n_switches = "converged", 0, 0
    on_barrier = [ENGINE == "barrier"] * k
    best_mcc, best_names, stale = -1.0, [], 0
    stops = {}  # patience -> state at its stop
    degree, prev_names, prev_by_fold = 2, None, None
    prev_combos, combo_of = None, {}  # exact/rbf only

    while True:
        if KERNEL == "standard":
            names, pool_by_fold = build_pool(degree, list(base_names), base_by_fold, prev_names, prev_by_fold, k)
        else:
            combos, pool_by_fold = exact_pool(degree, len(base_names), base_by_fold, prev_combos, g)
            names = [monomial_name(base_names, m) for m in combos]
            combo_of.update(zip(names, combos))
        n_before = len(names)
        keep = mv.screen_pool(SCREENING, pool_by_fold, splits, labels, k)
        names = [names[j] for j in keep]
        pool_by_fold = [m[:, keep] for m in pool_by_fold]
        chosen = set(order)
        cand = [j for j, nm in enumerate(names) if nm not in chosen]
        # as 49: train rows and finiteness once per phase (the pool does not change inside the phase)
        pool_tr = [pool_by_fold[i][tr] for i, (tr, _) in enumerate(splits)]
        finite = np.ones(len(cand), dtype=bool)
        for m in pool_by_fold:
            finite &= np.isfinite(m[:, cand]).all(axis=0)
        cand = [j for j, ok in zip(cand, finite) if ok]
        rounds, layer = [], []  # layer: (name, column index in the model)

        while True:
            for i, (tr, _) in enumerate(splits):
                if folds[i].model.Status in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT):
                    continue
                if ENGINE == "hybrid":
                    if not on_barrier[i]:  # a second failure, already on barrier, ends the run below
                        on_barrier[i] = True
                        n_switches += 1
                        switch_to_barrier(folds[i])
                else:
                    n_rebuilds += 1
                    folds[i] = Fold(current[i][tr], labels[tr], c_by_fold[i])
            if not all(f.ok() for f in folds):
                status = "timed_out" if any(f.model.Status == gp.GRB.TIME_LIMIT for f in folds) else "failed"
                break
            if not cand:
                break

            grads, mccs = [], []
            for i, (tr, te) in enumerate(splits):
                f = folds[i]
                pred = np.where(current[i][te] @ f.weights() + f.bias() >= 0, 1, -1)
                mccs += [mv.evaluate(labels[te], pred)[-1]]
                grads += [-(labels[tr] * f.dual_multiplier()) @ pool_tr[i][:, cand]]
            stacked = np.stack(grads)
            score = stacked.mean(axis=0) + RULE_LAMBDA * stacked.std(axis=0, ddof=1)
            negative = np.flatnonzero(score < 0)
            mcc = float(np.mean(mccs))
            rounds += [{"n_candidates": len(cand), "n_negative": int(len(negative)), "mcc": mcc,
                        "pivots_per_row": [float(f.model.IterCount) / len(f.constrs) for f in folds],
                        "on_barrier": sum(on_barrier), "solve_wall_times": [f.last_wall_time for f in folds]}]
            if len(negative) == 0:
                break

            if mcc > best_mcc:
                best_mcc, best_names, stale = mcc, list(alive), 0
            else:
                stale += 1
            for p in PATIENCES:
                if stale >= p and p not in stops:
                    stops[p] = {"best_mcc": best_mcc, "best_names": best_names, "n_added": len(order),
                                "elapsed": time.time() - start, "max_degree_at_stop": degree}
            if len(stops) == len(PATIENCES):
                status = "patience"
                break
            elapsed = time.time() - start
            if elapsed > TIME_BUDGET:
                status = "timed_out"
                break

            size = batch_size(rule, len(negative), len(names))
            picked = [cand[j] for j in negative[np.argsort(score[negative], kind="stable")[:size]]]
            rounds[-1]["batch_size"] = len(picked)
            first = current[0].shape[1]
            for i, (tr, _) in enumerate(splits):
                if KERNEL == "standard":
                    cols = np.column_stack([mv.scale_column(pool_by_fold[i][:, j], tr) for j in picked])
                else:  # exact/rbf: the monomial column as it is
                    cols = pool_by_fold[i][:, picked]
                current[i] = np.hstack([current[i], cols])
                folds[i].model.setParam("TimeLimit", max(1.0, TIME_BUDGET - elapsed))
                folds[i].add_columns(cols[tr])
            layer += [(names[j], first + t) for t, j in enumerate(picked)]
            order += [names[j] for j in picked]
            alive += [names[j] for j in picked]
            gone = set(picked)
            cand = [j for j in cand if j not in gone]

        survivors = []
        if status == "converged" and layer and all(f.ok() for f in folds):
            weights = [f.weights() for f in folds]
            scores = [float(np.mean([abs(w[idx]) for w in weights])) for _, idx in layer]
            top = max(scores)
            survivors = [(nm, idx) for (nm, idx), s in zip(layer, scores) if top > 0 and s >= FILTER * top]
        phases += [{"degree": degree, "n_pool_before_screening": n_before, "n_pool_after_screening": len(names),
                    "n_selected": len(layer), "n_survivors": len(survivors), "rounds": rounds}]
        if status != "converged" or not layer or not survivors:
            break
        prev_names = [nm for nm, _ in survivors]
        prev_combos = [combo_of[nm] for nm in prev_names] if KERNEL != "standard" else None
        prev_by_fold = [current[i][:, [idx for _, idx in survivors]] for i in range(k)]
        if REMOVAL:
            kept = set(prev_names)
            drop = [idx for nm, idx in layer if nm not in kept]
            if drop:
                n_base = current[0].shape[1] - len(alive)
                for i in range(k):
                    current[i] = np.delete(current[i], drop, axis=1)
                    remove_columns(folds[i], drop)
                dropped = {alive[idx - n_base] for idx in drop}
                alive = [nm for nm in alive if nm not in dropped]
            phases[-1]["n_removed"] = len(drop)
        degree += 1

    total = time.time() - start
    by_patience = {}
    for p in PATIENCES:
        if p in stops:  # stopped by this patience: success even if the run broke later
            s = stops[p]
            by_patience[p] = {"status": "patience", "selection_wall_time": s["elapsed"], "inner_mcc": s["best_mcc"],
                              "n_added_before_rollback": s["n_added"], "selected_names": s["best_names"]}
        else:
            ok = status == "converged"
            by_patience[p] = {"status": status, "selection_wall_time": total,
                              "inner_mcc": best_mcc if ok else None, "n_added_before_rollback": len(order),
                              "selected_names": best_names if ok else list(alive)}
        names_p = by_patience[p]["selected_names"]
        by_patience[p]["max_degree"] = max((mv.column_degree(n) for n in names_p), default=1)
    return {"C": C, "gamma": g, "balanced": balanced, "rule": rule_key(rule), "engine": ENGINE, "removal": REMOVAL,
            "kernel": KERNEL, "status": status,
            "n_rebuilds": n_rebuilds, "n_switches": n_switches, "total_wall_time": total,
            "by_patience": by_patience, "phases": phases}


def tagged(key, args):
    try:
        return key, run_batch(*args)
    except Exception as error:  # one crash must not lose the other tasks
        fail = {"status": "failed", "selection_wall_time": 0.0, "inner_mcc": None, "selected_names": []}
        return key, {"C": key[-1], "status": "failed", "error": repr(error), "phases": [],
                     "by_patience": {p: dict(fail) for p in PATIENCES}}


def final_fit_exact(base_names, train_raw, train_labels, test_raw, test_labels, names, C, balanced, g):
    """Final fit of the exact/rbf kernels, as mv.final_fit_and_evaluate_exhaustive
    (barrier + crossover, cold) with the columns rebuilt by name."""
    index = {n.strip(): j for j, n in enumerate(base_names)}
    scaler = StandardScaler().fit(train_raw)
    features = []
    for x in (scaler.transform(train_raw), scaler.transform(test_raw)):
        cols = [initial_features(x, g)]
        cols += [monomial_columns(x, [tuple(index[t] for t in n.split("#"))], g) for n in names]
        features += [np.hstack(cols)]
    train_f, test_f = features
    if not (np.isfinite(train_f).all() and np.isfinite(test_f).all()):
        return None
    wall = time.time()
    model = mv.ColdBarrierCrossoverFit(train_f, train_labels, mv.per_row_C(train_labels, C, balanced))
    wall = time.time() - wall
    if not model.ok():
        return None
    pred = np.where(test_f @ np.array(model.weights()) + model.bias() >= 0, 1, -1)
    keys = ("recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc")
    return {**dict(zip(keys, mv.evaluate(test_labels, pred))), "total_wall_time": wall, "n_features": train_f.shape[1]}


def task_key(o, b, rule, g, C):
    """Standard/exact keep the 57 key (old checkpoints stay valid); rbf adds g."""
    return (o, b, rule, C) if g is None else (o, b, rule, g, C)


def usable(entry):
    return entry["status"] in ("patience", "converged") and entry["inner_mcc"] is not None \
        and len(entry["selected_names"]) > 0


def main():
    name = sys.argv[-1]
    dataset = mv.load_dataset(name)
    columns = dataset.columns.values
    raw = dataset[columns[:-1]].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    outer = list(mv.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), mv.K_OUTER))[:N_OUTER]
    keys = [task_key(o, b, rule, g, C) for o in range(len(outer)) for b in mv.BALANCES for rule in RULES
            for g in GAMMAS for C in CS]

    ckpt = f"ckpt_batch_variabile_{TAG}_{name}.pkl"
    store = pickle.load(open(ckpt, "rb")) if os.path.exists(ckpt) else {}
    todo = [key for key in keys if key not in store]
    print(f"{name}: {len(keys)} task, {len(todo)} da fare, N_JOBS={N_JOBS}, engine {ENGINE}, "
          f"rimozione {REMOVAL}, kernel {KERNEL}, g {GAMMAS}, patience {PATIENCES}, budget {TIME_BUDGET:g}s", flush=True)

    def args(key):
        tr = outer[key[0]][0]
        return (columns[:-1], raw[tr], labels[tr], key[-1], key[1], key[2], key[3] if len(key) == 5 else None)

    done = 0
    for key, row in Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
        delayed(tagged)(key, args(key)) for key in todo
    ):
        store[key] = row
        done += 1
        if done % CHECKPOINT_EVERY == 0 or done == len(todo):
            pickle.dump(store, open(ckpt + ".tmp", "wb"))
            os.replace(ckpt + ".tmp", ckpt)
            print(f"  {done}/{len(todo)} task ({time.strftime('%H:%M:%S')})", flush=True)

    def final_task(o, b, rule, p):
        tr, te = outer[o]
        grid = [dict(store[task_key(o, b, rule, g, C)]["by_patience"][p], C=C, gamma=g) for g in GAMMAS for C in CS]
        ranked = sorted((e for e in grid if usable(e)), key=lambda e: (-e["inner_mcc"], e["selection_wall_time"]))
        final, chosen, fallback = None, None, 0
        t0 = time.time()
        for rank, e in enumerate(ranked):
            if KERNEL == "standard":
                final = mv.final_fit_and_evaluate_exhaustive(columns[:-1], raw[tr], labels[tr], raw[te], labels[te],
                                                             e["selected_names"], e["C"], b)
            else:
                final = final_fit_exact(columns[:-1], raw[tr], labels[tr], raw[te], labels[te],
                                        e["selected_names"], e["C"], b, e["gamma"])
            if final is not None:
                chosen, fallback = e, rank
                break
        cell = {"svm": final, "final_time_full": time.time() - t0, "chosen_C": None if chosen is None else chosen["C"],
                "chosen_gamma": None if chosen is None else chosen["gamma"], "fallback_level": fallback,
                "n_selected": None if chosen is None else len(chosen["selected_names"]),
                "max_degree": None if chosen is None else chosen["max_degree"],
                "selection_time_all_C": float(sum(e["selection_wall_time"] for e in grid)),
                "n_C_usable": len(ranked), "grid": grid}
        return (o, b, rule, p), cell

    cells = dict(Parallel(n_jobs=N_JOBS)(
        delayed(final_task)(o, b, rule, p) for o in range(len(outer)) for b in mv.BALANCES
        for rule in RULES for p in PATIENCES))

    outer_results = []
    for o, (_, te) in enumerate(outer):
        fold = {}
        for b in mv.BALANCES:
            fold[VARIANTS[b]] = {"outer_test_size": len(te), "by_rule": {
                rule_key(rule): {str(p): cells[(o, b, rule, p)] for p in PATIENCES} for rule in RULES}}
        outer_results += [fold]
    runs = [dict(store[key], outer_fold=key[0]) for key in keys]
    with open(f"batch_variabile_{TAG}_{name}.json", "w") as f:
        json.dump({"engine": ENGINE, "removal": REMOVAL, "kernel": KERNEL, "gammas": GAMMAS, "rules": [rule_key(r) for r in RULES], "patiences": PATIENCES,
                   "screening": SCREENING, "filter": FILTER, "rule_lambda": RULE_LAMBDA, "Cs": CS,
                   "task_time_budget_seconds": TIME_BUDGET, "smoke": SMOKE,
                   "outer_folds": outer_results, "runs": runs}, f)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
