"""57 - multiple column selection on the VARIABLE kernel, step 1: profiling.

Same machine as the thesis variable kernel (56/45 svm_macchina_perfetta, the
combination used in the chapter: correlation screening 0.8, weight filter
0.2, mean_and_std lambda=3, warm_primal, nested 5+5, 13 C, normal and
balanced), with two changes asked for by the user:
- every round adds ALL the candidates with a negative score (no eps), not
  only the argmin;
- no degree cap; a phase ends when no negative score is left, the run ends
  when a phase adds nothing or no column survives the filter.

A smoke test without patience never stopped (churn went past degree 40: each
new phase always has a few negative columns and the filter keeps them), so a
loose SAFETY patience of PATIENCE rounds without inner-MCC improvement (counted
over the whole run, as in 56/45) stops the run. The patience is a pure cut of
the inner-MCC trajectory: any smaller patience (the 1-5 rounds to be tested)
is simulated exactly offline from these logs.

Per round it logs the pool, the negatives, the inner MCC and the warm
simplex iterations per row of every fold (to check the hybrid2 threshold
T=3 calibrated on the fixed kernel). Per phase: pool before/after screening,
columns added, filter survivors.

Solve failures (UNBOUNDED: in the smoke test it came back even after a cold
simplex rebuild, so it is not only a broken warm basis): the fold switches,
for the rest of the run, to barrier without crossover on the same model and
is solved again, as the hybrid engine of step 2. Switches and the failing
statuses are saved.
TASK_TIME_BUDGET (default 900 s) only keeps the profiling in human time.

Usage: cd <dataset> && python3 ../svm_57_profiling_variabile.py <dataset>
Env: N_JOBS (default 20), TASK_TIME_BUDGET, SMOKE=1 (1 outer fold, C in
{0.1, 1}, budget 120 s). Resumes from ckpt_profiling_variabile_<dataset>.pkl."""

import json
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
from svm_57_profiling import BatchWarmFold  # noqa: E402

SMOKE = os.environ.get("SMOKE") == "1"
N_JOBS = int(os.environ.get("N_JOBS", "2" if SMOKE else "20"))
TIME_BUDGET = float(os.environ.get("TASK_TIME_BUDGET", "120" if SMOKE else "900"))
SCREENING = 0.8
FILTER = 0.2
RULE_LAMBDA = 3
CS = [0.1, 1.0] if SMOKE else mv.Cs
N_OUTER = 1 if SMOKE else mv.K_OUTER
CHECKPOINT_EVERY = 10
PATIENCE = 10  # safety only, see the docstring
OK_STATUS = (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT)


def build_pool(degree, base_names, base_by_fold, prev_names, prev_by_fold, k):
    if degree == 2:
        built = [mv.build_kernel_matrix(base_names, base_by_fold[i]) for i in range(k)]
    else:
        built = [mv.build_cross_kernel_matrix(base_names, base_by_fold[i], prev_names, prev_by_fold[i])
                 for i in range(k)]
    return built[0][0], [m for _, m in built]


def run_profile(base_names, raw, labels, C, balanced):
    start = time.time()
    k = mv.K_INNER
    splits = list(mv.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), k))
    base_by_fold = [StandardScaler().fit(raw[tr]).transform(raw) for tr, _ in splits]
    current = [b.copy() for b in base_by_fold]
    c_by_fold = [mv.per_row_C(labels[tr], C, balanced) for tr, _ in splits]

    folds = [BatchWarmFold(current[i][tr], labels[tr], c_by_fold[i]) for i, (tr, _) in enumerate(splits)]
    selected = set()
    phases = []
    status, n_rebuilds, rebuild_statuses = "converged", 0, []
    best_mcc, stale = -1.0, 0
    on_barrier = [False] * k
    degree, prev_names, prev_by_fold = 2, None, None

    while True:
        names, pool_by_fold = build_pool(degree, list(base_names), base_by_fold, prev_names, prev_by_fold, k)
        n_before = len(names)
        keep = mv.screen_pool(SCREENING, pool_by_fold, splits, labels, k)
        names = [names[j] for j in keep]
        pool_by_fold = [m[:, keep] for m in pool_by_fold]
        cand = [j for j, nm in enumerate(names) if nm not in selected]
        rounds, layer = [], []  # layer: (name, column index in the model)

        while True:
            for i in range(k):
                if folds[i].model.Status not in OK_STATUS and not on_barrier[i]:
                    n_rebuilds += 1
                    rebuild_statuses += [int(folds[i].model.Status)]
                    on_barrier[i] = True
                    m = folds[i].model
                    m.setParam("Method", 2)
                    m.setParam("Crossover", 0)
                    m.reset()
                    wall = time.time()
                    m.optimize()
                    folds[i].last_wall_time = time.time() - wall
            if not all(f.ok() for f in folds):
                status = "timed_out" if any(f.model.Status == gp.GRB.TIME_LIMIT for f in folds) else "failed"
                rebuild_statuses += [int(f.model.Status) for f in folds if not f.ok()]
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
            negative = [cand[j] for j in np.flatnonzero(score < 0)]
            rounds += [{
                "n_candidates": len(cand), "n_negative": len(negative), "mcc": float(np.mean(mccs)),
                "pivots_per_row": [float(f.model.IterCount) / len(f.constrs) for f in folds],
                "on_barrier": sum(on_barrier),
                "solve_wall_times": [f.last_wall_time for f in folds],
            }]
            if not negative:
                break
            if rounds[-1]["mcc"] > best_mcc:
                best_mcc, stale = rounds[-1]["mcc"], 0
            else:
                stale += 1
            if stale >= PATIENCE:
                status = "patience"
                break
            elapsed = time.time() - start
            if elapsed > TIME_BUDGET:
                status = "timed_out"
                break

            first = current[0].shape[1]
            for i, (tr, _) in enumerate(splits):
                cols = np.column_stack([mv.scale_column(pool_by_fold[i][:, j], tr) for j in negative])
                current[i] = np.hstack([current[i], cols])
                folds[i].model.setParam("TimeLimit", max(1.0, TIME_BUDGET - elapsed))
                folds[i].add_columns(cols[tr])
            layer += [(names[j], first + t) for t, j in enumerate(negative)]
            selected.update(names[j] for j in negative)
            gone = set(negative)
            cand = [j for j in cand if j not in gone]

        survivors = []
        if status in ("converged", "patience") and layer and all(f.ok() for f in folds):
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
        degree += 1

    return {"C": C, "balanced": balanced, "status": status, "n_switches": n_rebuilds,
            "switch_statuses": rebuild_statuses,
            "n_selected_final": len(selected), "max_degree": phases[-1]["degree"],
            "total_wall_time": time.time() - start, "phases": phases}


def tagged(key, args):
    try:
        return key, run_profile(*args)
    except Exception as error:  # one crash must not lose the other tasks
        return key, {"C": key[-1], "balanced": key[1], "status": "failed", "error": repr(error), "phases": []}


def main():
    name = sys.argv[-1]
    dataset = mv.load_dataset(name)
    columns = dataset.columns.values
    raw = dataset[columns[:-1]].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    outer = list(mv.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), mv.K_OUTER))[:N_OUTER]
    keys = [(o, b, C) for o in range(len(outer)) for b in mv.BALANCES for C in CS]

    ckpt = f"ckpt_profiling_variabile_{name}.pkl"
    store = pickle.load(open(ckpt, "rb")) if os.path.exists(ckpt) else {}
    todo = [key for key in keys if key not in store]
    print(f"{name}: {len(keys)} task, {len(todo)} da fare, N_JOBS={N_JOBS}, budget {TIME_BUDGET:g}s", flush=True)

    def args(key):
        tr = outer[key[0]][0]
        return (columns[:-1], raw[tr], labels[tr], key[2], key[1])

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

    runs = [dict(store[key], outer_fold=key[0]) for key in keys]
    with open(f"profiling_variabile_{name}.json", "w") as f:
        json.dump({"screening": SCREENING, "safety_patience": PATIENCE, "filter": FILTER, "rule_lambda": RULE_LAMBDA,
                   "task_time_budget_seconds": TIME_BUDGET, "smoke": SMOKE, "runs": runs}, f)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
