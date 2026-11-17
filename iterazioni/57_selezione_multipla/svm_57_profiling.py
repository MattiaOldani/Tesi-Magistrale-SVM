"""57 - multiple column selection, step 1: profiling on the fixed kernel.

Same machine as 56_standard/35/05 (mean_and_std lambda=3, warm_primal, inner
5-fold shared selection, same outer folds, degrees 2/3/4, C grid, normal and
balanced), with one change: at every round it adds ALL the candidates whose
rule score is negative, instead of only the argmin. Stops when no score is
negative (same criterion as K=1).

Purpose: count how many columns would be added round by round, to choose the
thresholds (fraction of negatives / fixed fraction of the pool) of the next
step. No final fit and no SVC baselines: only the selection loop is profiled.

Everything is reused from 35/05 except the warm model, which needs a batch
add. The objective is rebuilt from the Python side at every batch, so the
getObjective bug of 51 (Method=0 doubles Q) cannot occur and no sitecustomize
is needed.

Usage: cd <dataset> && python3 ../svm_57_profiling.py <dataset>"""

import json
import os
import sys
import time

import gurobipy as gp
import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "../56_standard/35_sistemazione_tesi/05_validazione_finale"))
import svm_05_validazione_finale as m05  # noqa: E402

N_JOBS = int(os.environ.get("N_JOBS", "20"))


class BatchWarmFold(m05.WarmFold):
    """WarmFold of 35/05 with a batch add: all the new columns enter as
    variables of the existing constraints, then a single warm optimize.
    The old optimum stays feasible (new w = 0), so the basis stays valid."""

    def __init__(self, train_features, train_labels, c_vector):
        self.c_vector = [float(c) for c in c_vector]
        super().__init__(train_features, train_labels, c_vector)

    def add_columns(self, matrix):
        for j in range(matrix.shape[1]):
            coeffs = self.train_labels * matrix[:, j]
            nonzero = np.flatnonzero(coeffs)  # as 49: no explicit zero coefficients
            self.w += [self.model.addVar(lb=-gp.GRB.INFINITY, column=gp.Column(
                coeffs[nonzero].tolist(), [self.constrs[t] for t in nonzero]))]
        self.model.setObjective(
            0.5 * gp.quicksum(wi * wi for wi in self.w)
            + gp.quicksum(c * s for c, s in zip(self.c_vector, self.slack.values())),
            gp.GRB.MINIMIZE,
        )
        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start

    # 49 optimizations (58, 16/11/2026): one getAttr instead of one .X/.Pi per variable/constraint
    def weights(self):
        return np.array(self.model.getAttr("X", self.w))

    def dual_multiplier(self):
        return np.array(self.model.getAttr("Pi", self.constrs))


def run_profile(train_raw, train_labels, kernel_spec, inner_splits, C, balanced, time_budget):
    full_start = time.time()
    k = len(inner_splits)
    scaled_by_fold, kernel_by_fold, c_by_fold = [], [], []
    for train_idx, _ in inner_splits:
        scaler = m05.StandardScaler().fit(train_raw[train_idx])
        scaled = scaler.transform(train_raw)
        scaled_by_fold += [scaled]
        kernel_by_fold += [m05.build_kernel_matrix(scaled, kernel_spec)]
        c_by_fold += [m05.per_row_C(train_labels[train_idx], C, balanced)]

    n_candidates = len(kernel_spec["names"])
    selected = np.zeros(n_candidates, dtype=bool)
    folds = [
        BatchWarmFold(scaled_by_fold[i][train_idx], train_labels[train_idx], c_by_fold[i])
        for i, (train_idx, _) in enumerate(inner_splits)
    ]
    current = [scaled_by_fold[i].copy() for i in range(k)]

    rounds = []
    status = "converged"
    while True:
        if not all(f.ok() for f in folds):
            hit_limit = any(f.model.Status == gp.GRB.TIME_LIMIT for f in folds)
            status = "timed_out" if hit_limit else "failed"
            break

        fold_gradients, mccs = [], []
        for i, (train_idx, test_idx) in enumerate(inner_splits):
            f = folds[i]
            weights, bias = f.weights(), f.bias()
            pred = np.where(current[i][test_idx] @ weights + bias >= 0, 1, -1)
            mccs += [m05.evaluate(train_labels[test_idx], pred)[-1]]
            dual = f.dual_multiplier()
            fold_gradients += [-(train_labels[train_idx] * dual) @ kernel_by_fold[i][train_idx, :]]

        score = m05.rule_score(fold_gradients, m05.RULE_LAMBDA)
        score[selected] = np.inf
        negative = np.flatnonzero(score < 0)

        rounds += [{
            "n_selected_before": int(selected.sum()),
            "n_negative": int(len(negative)),
            "n_remaining": int(n_candidates - selected.sum()),
            "mcc": float(np.mean(mccs)),
            "solve_wall_times": [f.last_wall_time for f in folds],
            "simplex_iterations": [float(f.model.IterCount) for f in folds],
        }]

        if len(negative) == 0:
            break
        elapsed = time.time() - full_start
        if elapsed > time_budget:
            status = "timed_out"
            break

        selected[negative] = True
        for i, (train_idx, _) in enumerate(inner_splits):
            new_cols = kernel_by_fold[i][:, negative]
            current[i] = np.hstack([current[i], new_cols])
            # ponytail: no per-solve cap besides the remaining task budget
            folds[i].model.setParam("TimeLimit", max(1.0, time_budget - elapsed))
            folds[i].add_columns(new_cols[train_idx])

    return {
        "C": C,
        "balanced": balanced,
        "status": status,
        "n_candidates": n_candidates,
        "n_selected_final": int(selected.sum()),
        "total_wall_time": time.time() - full_start,
        "rounds": rounds,
    }


def main():
    name = sys.argv[-1]
    time_budget = m05.TASK_TIME_BUDGET[name]
    dataset = m05.load_dataset(name)
    columns = dataset.columns.values
    raw = dataset[columns[:-1]].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    specs = {d: m05.build_kernel_spec(columns[:-1], d) for d in m05.DEGREES}

    outer = list(m05.k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), m05.K_OUTER))
    tasks = []
    for o, (tr, _) in enumerate(outer):
        tl = labels[tr]
        inner = list(m05.k_fold_splits(int(np.sum(tl == -1)), int(np.sum(tl == 1)), m05.K_INNER))
        for degree in m05.DEGREES:
            for balanced in m05.BALANCES:
                for C in m05.Cs:
                    tasks += [(o, degree, raw[tr], tl, inner, C, balanced)]

    print(f"{name}: {len(tasks)} task, N_JOBS={N_JOBS}, budget {time_budget}s", flush=True)
    results = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(run_profile)(tr_raw, tl, specs[degree], inner, C, balanced, time_budget)
        for o, degree, tr_raw, tl, inner, C, balanced in tasks
    )
    for (o, degree, *_), r in zip(tasks, results):
        r["outer_fold"] = o
        r["degree"] = degree

    with open(f"profiling_{name}.json", "w") as f:
        json.dump({"rule_lambda": m05.RULE_LAMBDA, "runs": results}, f)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
