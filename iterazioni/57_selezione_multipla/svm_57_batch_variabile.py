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

Usage: cd <dataset> && python3 ../svm_57_batch_variabile.py <dataset>
Env: ENGINE, REMOVAL=1, N_JOBS (default 20), TASK_TIME_BUDGET (default 3600 s, safety
only), SMOKE=1 (1 outer fold, C in {0.1, 1}, budget 300 s).
Output: batch_variabile_<engine>[_rimozione]_<dataset>.json, checkpoint ckpt_*.pkl."""

import json
import math
import os
import pickle
import sys
import time

import gurobipy as gp
import numpy as np
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "../56_standard/45_c_simmetrica_rifit"))
import svm_macchina_perfetta as mv  # noqa: E402
from svm_57_batch import BarrierFold, batch_size, rule_key, switch_to_barrier  # noqa: E402
from svm_57_profiling import BatchWarmFold  # noqa: E402
from svm_57_profiling_variabile import build_pool  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
ENGINE = os.environ.get("ENGINE", "warm")
assert ENGINE in ("warm", "barrier", "hybrid"), ENGINE
REMOVAL = os.environ.get("REMOVAL") == "1"
TAG = f"{ENGINE}_rimozione" if REMOVAL else ENGINE
N_JOBS = int(os.environ.get("N_JOBS", "2" if SMOKE else "20"))
TIME_BUDGET = float(os.environ.get("TASK_TIME_BUDGET", "300" if SMOKE else "3600"))
SCREENING = 0.8
FILTER = 0.2
RULE_LAMBDA = 3
RULES = [("rel", 0.25), ("rel", 0.5), ("fix", 0.025), ("fix", 0.05)]
PATIENCES = [3, 5]
CS = [0.1, 1.0] if SMOKE else mv.Cs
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


def run_batch(base_names, raw, labels, C, balanced, rule):
    start = time.time()
    k = mv.K_INNER
    splits = list(mv.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), k))
    base_by_fold = [StandardScaler().fit(raw[tr]).transform(raw) for tr, _ in splits]
    current = [b.copy() for b in base_by_fold]
    c_by_fold = [mv.per_row_C(labels[tr], C, balanced) for tr, _ in splits]
    Fold = BarrierFold if ENGINE == "barrier" else BatchWarmFold
    folds = [Fold(current[i][tr], labels[tr], c_by_fold[i]) for i, (tr, _) in enumerate(splits)]

    order, alive, phases = [], [], []  # alive: selected columns still in the model, in order
    status, n_rebuilds, n_switches = "converged", 0, 0
    on_barrier = [ENGINE == "barrier"] * k
    best_mcc, best_names, stale = -1.0, [], 0
    stops = {}  # patience -> state at its stop
    degree, prev_names, prev_by_fold = 2, None, None

    while True:
        names, pool_by_fold = build_pool(degree, list(base_names), base_by_fold, prev_names, prev_by_fold, k)
        n_before = len(names)
        keep = mv.screen_pool(SCREENING, pool_by_fold, splits, labels, k)
        names = [names[j] for j in keep]
        pool_by_fold = [m[:, keep] for m in pool_by_fold]
        chosen = set(order)
        cand = [j for j, nm in enumerate(names) if nm not in chosen]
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
            finite = np.ones(len(cand), dtype=bool)
            for m in pool_by_fold:
                finite &= np.isfinite(m[:, cand]).all(axis=0)
            cand = [j for j, ok in zip(cand, finite) if ok]
            if not cand:
                break

            grads, mccs = [], []
            for i, (tr, te) in enumerate(splits):
                f = folds[i]
                pred = np.where(current[i][te] @ f.weights() + f.bias() >= 0, 1, -1)
                mccs += [mv.evaluate(labels[te], pred)[-1]]
                grads += [-(labels[tr] * f.dual_multiplier()) @ pool_by_fold[i][tr][:, cand]]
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
                cols = np.column_stack([mv.scale_column(pool_by_fold[i][:, j], tr) for j in picked])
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
    return {"C": C, "balanced": balanced, "rule": rule_key(rule), "engine": ENGINE, "removal": REMOVAL,
            "status": status,
            "n_rebuilds": n_rebuilds, "n_switches": n_switches, "total_wall_time": total,
            "by_patience": by_patience, "phases": phases}


def tagged(key, args):
    try:
        return key, run_batch(*args)
    except Exception as error:  # one crash must not lose the other tasks
        fail = {"status": "failed", "selection_wall_time": 0.0, "inner_mcc": None, "selected_names": []}
        return key, {"C": key[-1], "status": "failed", "error": repr(error), "phases": [],
                     "by_patience": {p: dict(fail) for p in PATIENCES}}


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
    keys = [(o, b, rule, C) for o in range(len(outer)) for b in mv.BALANCES for rule in RULES for C in CS]

    ckpt = f"ckpt_batch_variabile_{TAG}_{name}.pkl"
    store = pickle.load(open(ckpt, "rb")) if os.path.exists(ckpt) else {}
    todo = [key for key in keys if key not in store]
    print(f"{name}: {len(keys)} task, {len(todo)} da fare, N_JOBS={N_JOBS}, engine {ENGINE}, "
          f"rimozione {REMOVAL}, budget {TIME_BUDGET:g}s", flush=True)

    def args(key):
        tr = outer[key[0]][0]
        return (columns[:-1], raw[tr], labels[tr], key[3], key[1], key[2])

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
        grid = [dict(store[(o, b, rule, C)]["by_patience"][p], C=C) for C in CS]
        ranked = sorted((e for e in grid if usable(e)), key=lambda e: (-e["inner_mcc"], e["selection_wall_time"]))
        final, chosen, fallback = None, None, 0
        for rank, e in enumerate(ranked):
            final = mv.final_fit_and_evaluate_exhaustive(columns[:-1], raw[tr], labels[tr], raw[te], labels[te],
                                                         e["selected_names"], e["C"], b)
            if final is not None:
                chosen, fallback = e, rank
                break
        cell = {"svm": final, "chosen_C": None if chosen is None else chosen["C"], "fallback_level": fallback,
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
        json.dump({"engine": ENGINE, "removal": REMOVAL, "rules": [rule_key(r) for r in RULES], "patiences": PATIENCES,
                   "screening": SCREENING, "filter": FILTER, "rule_lambda": RULE_LAMBDA, "Cs": CS,
                   "task_time_budget_seconds": TIME_BUDGET, "smoke": SMOKE,
                   "outer_folds": outer_results, "runs": runs}, f)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
