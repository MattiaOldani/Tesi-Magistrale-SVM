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
import macchina_perfetta as mv
from multipla import BarrierFold, batch_size, parse_rules, rule_key, switch_to_barrier
from multipla_profiling import BatchWarmFold
from multipla_profiling_variabile import build_pool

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
C_TOP = int(os.environ.get("C_TOP", "3"))
CS = [float(c) for c in os.environ["CS"].split()] if "CS" in os.environ else [0.1, 1.0] if SMOKE \
    else [10.0 ** (e / 2) for e in range(-6, 2 * C_TOP + 1)]
N_OUTER = 1 if SMOKE else mv.K_OUTER
CHECKPOINT_EVERY = 10
VARIANTS = {False: "normale", True: "sbilanciata"}


def remove_columns(fold, idx):
    gone = set(idx)
    fold.model.remove([fold.w[j] for j in idx])
    fold.w = [w for j, w in enumerate(fold.w) if j not in gone]
    wall = time.time()
    fold.model.optimize()
    fold.last_wall_time = time.time() - wall


def row_factor(base, gamma):
    return np.exp(-gamma * np.sum(base ** 2, axis=1))


def initial_features(base, g):
    if KERNEL != "rbf":
        return base.copy()
    gamma = g / base.shape[1]
    row = row_factor(base, gamma)[:, None]
    return np.hstack([row, math.sqrt(2 * gamma) * row * base])


def monomial_columns(base, combos, g):
    d = len(combos[0])
    denom = np.array([math.prod(math.factorial(c) for c in Counter(m).values()) for m in combos], dtype=float)
    index = np.array(combos)
    values = base[:, index[:, 0]].copy()
    for t in range(1, d):
        values *= base[:, index[:, t]]
    if KERNEL == "exact":
        return values * np.sqrt(math.factorial(d) / denom)
    gamma = g / base.shape[1]
    return values * np.sqrt((2 * gamma) ** d / denom) * row_factor(base, gamma)[:, None]


def monomial_name(base_names, combo):
    return "#".join(base_names[j].strip() for j in combo)


def exact_pool(degree, n_base, base_by_fold, prev_combos, g):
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

    order, alive, phases = [], [], []
    status, n_rebuilds, n_switches = "converged", 0, 0
    on_barrier = [ENGINE == "barrier"] * k
    best_mcc, best_names, stale = -1.0, [], 0
    stops = {}
    degree, prev_names, prev_by_fold = 2, None, None
    prev_combos, combo_of = None, {}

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
        pool_tr = [pool_by_fold[i][tr] for i, (tr, _) in enumerate(splits)]
        finite = np.ones(len(cand), dtype=bool)
        for m in pool_by_fold:
            finite &= np.isfinite(m[:, cand]).all(axis=0)
        cand = [j for j, ok in zip(cand, finite) if ok]
        rounds, layer = [], []

        while True:
            for i, (tr, _) in enumerate(splits):
                if folds[i].model.Status in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT):
                    continue
                if ENGINE == "hybrid":
                    if not on_barrier[i]:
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
                else:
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
        if p in stops:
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
    except Exception as error:
        fail = {"status": "failed", "selection_wall_time": 0.0, "inner_mcc": None, "selected_names": []}
        return key, {"C": key[-1], "status": "failed", "error": repr(error), "phases": [],
                     "by_patience": {p: dict(fail) for p in PATIENCES}}


def final_fit_exact(base_names, train_raw, train_labels, test_raw, test_labels, names, C, balanced, g):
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
