import json
import os
import sys
import time

import gurobipy as gp
import numpy as np
from joblib import Parallel, delayed

import kernel_fisso_validazione as m05

N_JOBS = int(os.environ.get("N_JOBS", "20"))


class BatchWarmFold(m05.WarmFold):
    def __init__(self, train_features, train_labels, c_vector):
        self.c_vector = [float(c) for c in c_vector]
        super().__init__(train_features, train_labels, c_vector)

    def add_columns(self, matrix):
        for j in range(matrix.shape[1]):
            coeffs = self.train_labels * matrix[:, j]
            nonzero = np.flatnonzero(coeffs)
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
