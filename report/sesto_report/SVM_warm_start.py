import json
import math
import os
import sys
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rules import (
    BetterMinimizeNegativeFeaturesSR,
    MaximizeMetricSR,
    MeanAndStdGradientSR,
    MedianGradientSR,
    MinimizeMetricSR,
    MinimizeNegativeFeaturesSR,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_kernel(base_columns, base_features):
    kernel = []
    for i in range(len(base_columns)):
        for j in range(i, len(base_columns)):
            m = 1 if i == j else math.sqrt(2)

            kernel_name = f"{base_columns[i].strip()}#{base_columns[j].strip()}"
            kernel += [
                (
                    kernel_name,
                    [
                        m * base_features[t][i] * base_features[t][j]
                        for t in range(len(base_features))
                    ],
                )
            ]

    return kernel


def evaluate(weights, b, to_test):
    TP, FP, TN, FN = 0, 0, 0, 0

    for x, label in to_test:
        decision = sum(x[i] * weights[i] for i in range(len(x))) + b
        prediction = 1 if decision >= 0 else -1
        match [prediction, label]:
            case [1, 1]:
                TP += 1
            case [1, -1]:
                FP += 1
            case [-1, 1]:
                FN += 1
            case [-1, -1]:
                TN += 1

    recall = TP / (TP + FN) if (TP + FN) else 0
    precision = TP / (TP + FP) if (TP + FP) else 0
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    fpr = FP / (FP + TN) if (FP + TN) else 1
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0

    return recall, precision, accuracy, fpr, f1


def solve_cold(train_features, train_labels, method):
    """Rebuild the QP from scratch every call. method=2 (barrier, no
    crossover) matches quinto_report/SVM_K_fold_regole_parallelo.py.
    method=0 (primal simplex) is the same algorithm WarmFold uses, but cold
    - isolates warm-start effect from algorithm choice."""
    model = gp.Model()
    model.setParam("Threads", 1)
    model.setParam("OutputFlag", 0)
    model.setParam("Method", method)
    if method == 2:
        model.setParam("Crossover", 0)
    model.setParam("LogFile", os.devnull)

    n = len(train_features[0])
    w = model.addVars(n, lb=-gp.GRB.INFINITY, name="w")
    b = model.addVar(name="b")
    slack = model.addVars(len(train_features), lb=0.0, name="slack")

    constrs = []
    for t, (feature, label) in enumerate(zip(train_features, train_labels)):
        c = model.addConstr(
            label * (gp.quicksum(w[j] * feature[j] for j in range(n)) + b)
            >= 1 - slack[t],
            name=f"hyperplane_{t}",
        )
        constrs += [c]

    model.setObjective(
        0.5 * gp.quicksum(wi * wi for wi in w.values()) + slack.sum(), gp.GRB.MINIMIZE
    )
    model.optimize()

    weights = [w[j].X for j in range(n)]
    return model, weights, b.X, constrs


def solve_svc(train_features, train_labels):
    """Dual solve (sklearn SVC, kernel='linear', C=1.0), exact same explicit
    feature columns as solve_cold/WarmFold - no kernel trick. Same
    methodology as quinto_report/SVM_confronto_solver.py, run here per
    iteration instead of once on the full feature set."""
    train_X = np.array(train_features)
    train_y = np.array(train_labels)

    wall_start = time.time()
    model = SVC(kernel="linear", C=1.0, max_iter=200_000_000)
    model.fit(train_X, train_y)
    wall_time = time.time() - wall_start

    w = model.coef_[0]
    b = model.intercept_[0]
    margin = train_y * (train_X @ w + b)
    slack = np.clip(1 - margin, a_min=0, a_max=None)
    objective = 0.5 * float(np.sum(w**2)) + float(np.sum(slack))

    return w.tolist(), float(b), objective, wall_time


class WarmFold:
    """Persistent Gurobi model for one fold. A new candidate column is added
    as one extra variable via chgCoeff on the existing constraints, instead
    of rebuilding the model - the old basis stays primal-feasible (a new
    variable can always sit at 0), so re-optimizing after add_column() is a
    genuine warm start. This only works with a simplex method: Gurobi's
    barrier algorithm (used by solve_cold) has no warm-start support, which
    is why this class forces Method=0 (primal simplex) instead of matching
    solve_cold's Method=2."""

    def __init__(self, train_features, train_labels):
        self.train_labels = train_labels

        self.model = gp.Model()
        self.model.setParam("Threads", 1)
        self.model.setParam("OutputFlag", 0)
        self.model.setParam("Method", 0)
        self.model.setParam("LogFile", os.devnull)

        n = len(train_features[0])
        self.w = list(self.model.addVars(n, lb=-gp.GRB.INFINITY, name="w").values())
        self.b = self.model.addVar(name="b")
        self.slack = self.model.addVars(len(train_features), lb=0.0, name="slack")

        self.constrs = []
        for t, (feature, label) in enumerate(zip(train_features, train_labels)):
            c = self.model.addConstr(
                label * (gp.quicksum(self.w[j] * feature[j] for j in range(n)) + self.b)
                >= 1 - self.slack[t],
                name=f"hyperplane_{t}",
            )
            self.constrs += [c]

        self.model.setObjective(
            0.5 * gp.quicksum(wi * wi for wi in self.w) + self.slack.sum(),
            gp.GRB.MINIMIZE,
        )

        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start

    def add_column(self, values):
        """values: the new candidate column, one entry per training row, in
        the same order as self.constrs (and as self.train_labels). Solves
        here (not a separate re-optimize later) is the actual warm-started
        solve that this class exists to measure.

        self.w must be PREPENDED (not appended) here: run_experiment builds
        the matching test vectors from datasets[i], which inserts each new
        column at position 0 (datasets[i].insert(0, col_name, values)).
        evaluate() zips weights against features positionally - appending
        here would silently misalign weight i with feature i after the
        first added column, corrupting every warm metric while leaving the
        Gurobi objective (order-independent) untouched."""
        new_w = self.model.addVar(lb=-gp.GRB.INFINITY, name=f"w{len(self.w)}")
        self.model.setObjective(
            self.model.getObjective() + 0.5 * new_w * new_w, gp.GRB.MINIMIZE
        )
        for t, constr in enumerate(self.constrs):
            self.model.chgCoeff(constr, new_w, self.train_labels[t] * values[t])
        self.w = [new_w] + self.w

        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start

    def weights(self):
        return [wi.X for wi in self.w]


def run_experiment(configuration):
    name = sys.argv[-1]
    dataset = pd.read_csv(f"{name}.csv")

    dataset = dataset.sample(frac=1, random_state=25).reset_index(drop=True)
    dataset.sort_values(by=dataset.columns.values[-1], inplace=True)

    columns = dataset.columns.values
    base_columns = columns[:-1]

    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    labels = np.where(labels == labels.min(), -1, 1)

    k = configuration["k"]
    rule = configuration["rule"]
    lambda_value = configuration.get("lambda", None)

    # Fold membership: same partition logic as quinto_report (by count of
    # negative labels, on the label-sorted dataset).
    n_negative = int(-sum(x for x in labels if x == -1))
    neg_chunks = np.array_split(np.arange(n_negative), k)
    pos_chunks = np.array_split(np.arange(n_negative, len(labels)), k)
    fold_of_row = np.empty(len(labels), dtype=int)
    for t in range(k):
        fold_of_row[neg_chunks[t]] = t
        fold_of_row[pos_chunks[t]] = t

    scaled_base_by_fold = []
    for i in range(k):
        train_mask = fold_of_row != i
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_mask])
        scaled_base_by_fold += [scaler.transform(raw_base_features)]

    kernel_by_fold = [
        build_kernel(base_columns, scaled_base_by_fold[i]) for i in range(k)
    ]

    train_row_indices_by_fold = [np.where(fold_of_row != i)[0] for i in range(k)]
    test_row_indices_by_fold = [np.where(fold_of_row == i)[0] for i in range(k)]

    data = {
        "K_fold": k,
        "lambda": lambda_value,
        "rule": rule.get_description(),
        "feature_initial_number": raw_base_features.shape[1],
        "kernel_dimension": len(kernel_by_fold[0]),
        "dataset_dimension": raw_base_features.shape[0],
    }

    common_metrics = [
        "wall_times",
        "objectives",
        "recall",
        "precision",
        "accuracy",
        "FPR",
        "f1",
    ]
    variant_metrics = {
        "cold": ["gurobi_times"] + common_metrics,
        "cold_simplex": ["gurobi_times"] + common_metrics,
        "warm": ["gurobi_times"] + common_metrics,
        # svc: dual solve outside gurobi, no comparable gurobi_times
        "svc": common_metrics,
    }
    for variant, metrics in variant_metrics.items():
        data[variant] = {metric: [] for metric in metrics}

    datasets = [
        pd.DataFrame(scaled_base_by_fold[i], columns=base_columns) for i in range(k)
    ]

    warm_folds = []
    for i in range(k):
        train_features = (
            datasets[i]
            .iloc[train_row_indices_by_fold[i]]
            .to_numpy(dtype=float)
            .tolist()
        )
        train_labels = labels[train_row_indices_by_fold[i]].tolist()
        warm_folds += [WarmFold(train_features, train_labels)]

    selected = [0 for _ in range(len(kernel_by_fold[0]))]
    added = 0

    while sum(selected) <= len(selected):
        step_gradient = [None] * k

        for i in range(k):
            train_row_indices = train_row_indices_by_fold[i]
            test_row_indices = test_row_indices_by_fold[i]
            train_features = (
                datasets[i].iloc[train_row_indices].to_numpy(dtype=float).tolist()
            )
            train_labels = labels[train_row_indices].tolist()
            to_test = list(
                zip(
                    datasets[i].iloc[test_row_indices].to_numpy(dtype=float).tolist(),
                    labels[test_row_indices].tolist(),
                )
            )

            # Cold (barrier): full rebuild, drives feature selection (ground
            # truth, same solve as quinto_report/SVM_K_fold_regole_parallelo.py).
            wall_start = time.time()
            cold_model, cold_weights, cold_b, cold_constrs = solve_cold(
                train_features, train_labels, method=2
            )
            cold_wall = time.time() - wall_start

            recall, precision, accuracy, fpr, f1 = evaluate(
                cold_weights, cold_b, to_test
            )
            data["cold"]["gurobi_times"] += [cold_model.Runtime]
            data["cold"]["wall_times"] += [cold_wall]
            data["cold"]["objectives"] += [cold_model.ObjVal]
            data["cold"]["recall"] += [recall]
            data["cold"]["precision"] += [precision]
            data["cold"]["accuracy"] += [accuracy]
            data["cold"]["FPR"] += [fpr]
            data["cold"]["f1"] += [f1]

            # Cold (simplex): same subproblem, no selection role - only
            # isolates method choice (simplex vs barrier) from warm-start.
            wall_start = time.time()
            simplex_model, simplex_weights, simplex_b, _ = solve_cold(
                train_features, train_labels, method=0
            )
            simplex_wall = time.time() - wall_start

            recall, precision, accuracy, fpr, f1 = evaluate(
                simplex_weights, simplex_b, to_test
            )
            data["cold_simplex"]["gurobi_times"] += [simplex_model.Runtime]
            data["cold_simplex"]["wall_times"] += [simplex_wall]
            data["cold_simplex"]["objectives"] += [simplex_model.ObjVal]
            data["cold_simplex"]["recall"] += [recall]
            data["cold_simplex"]["precision"] += [precision]
            data["cold_simplex"]["accuracy"] += [accuracy]
            data["cold_simplex"]["FPR"] += [fpr]
            data["cold_simplex"]["f1"] += [f1]

            dual_multiplier = [c.Pi for c in cold_constrs]
            kernel = kernel_by_fold[i]
            step_gradient[i] = [
                -sum(
                    train_labels[t]
                    * dual_multiplier[t]
                    * kernel[c][1][int(train_row_indices[t])]
                    for t in range(len(train_features))
                )
                for c in range(len(kernel))
            ]

            # Warm: identical subproblem (warm_folds[i] already carries the
            # same column set as datasets[i] at this point). Already solved
            # either by WarmFold.__init__ (iteration 0) or by the previous
            # iteration's add_column() call - that solve is the one being
            # timed, no re-optimize here.
            warm_weights = warm_folds[i].weights()
            warm_b = warm_folds[i].b.X
            recall, precision, accuracy, fpr, f1 = evaluate(
                warm_weights, warm_b, to_test
            )
            data["warm"]["gurobi_times"] += [warm_folds[i].model.Runtime]
            data["warm"]["wall_times"] += [warm_folds[i].last_wall_time]
            data["warm"]["objectives"] += [warm_folds[i].model.ObjVal]
            data["warm"]["recall"] += [recall]
            data["warm"]["precision"] += [precision]
            data["warm"]["accuracy"] += [accuracy]
            data["warm"]["FPR"] += [fpr]
            data["warm"]["f1"] += [f1]

            # SVC: same explicit feature columns as cold/warm, dual solve,
            # baseline this whole comparison exists to beat (iteration 1's
            # winner on the same solver-comparison metrics).
            svc_weights, svc_b, svc_objective, svc_wall = solve_svc(
                train_features, train_labels
            )
            recall, precision, accuracy, fpr, f1 = evaluate(
                svc_weights, svc_b, to_test
            )
            data["svc"]["wall_times"] += [svc_wall]
            data["svc"]["objectives"] += [svc_objective]
            data["svc"]["recall"] += [recall]
            data["svc"]["precision"] += [precision]
            data["svc"]["accuracy"] += [accuracy]
            data["svc"]["FPR"] += [fpr]
            data["svc"]["f1"] += [f1]

        for variant, metrics in variant_metrics.items():
            for metric in metrics:
                last_k = data[variant][metric][-k:]
                data[variant].setdefault(f"{metric}_by_iteration", [])
                data[variant][f"{metric}_by_iteration"] += [sum(last_k) / k]

        # Per-fold metric values for this iteration (same k-length slices
        # used for *_by_iteration above), needed by MinimizeMetricSR /
        # MaximizeMetricSR - they pick which fold's gradient to use based on
        # that fold's "cold" (ground-truth) metric this iteration.
        gradient = rule.get_best_gradient(
            {
                "gradient": step_gradient,
                "lambda": lambda_value,
                "recall": data["cold"]["recall"][-k:],
                "precision": data["cold"]["precision"][-k:],
                "accuracy": data["cold"]["accuracy"][-k:],
                "FPR": data["cold"]["FPR"][-k:],
                "f1": data["cold"]["f1"][-k:],
                "objectives": data["cold"]["objectives"][-k:],
            }
        )
        if min(gradient) >= 0:
            break

        min_value = min(gradient)
        index = gradient.index(min_value)
        while selected[index] == 1 and min_value < 0:
            gradient[index] = 0
            min_value = min(gradient)
            index = gradient.index(min_value)

        if min_value >= 0:
            break

        selected[index] = 1
        added += 1

        for i in range(k):
            col_name, values = kernel_by_fold[i][index]
            datasets[i] = datasets[i].copy()
            datasets[i].insert(0, col_name, values)

            train_row_indices = train_row_indices_by_fold[i]
            train_values = [values[int(t)] for t in train_row_indices]
            warm_folds[i].add_column(train_values)

    data["new_feature_number"] = added
    data["final_feature_number"] = data["feature_initial_number"] + added
    data["selected"] = [i + 1 for i in range(len(selected)) if selected[i] == 1]

    return data


def main() -> None:
    tasks = []
    for k in range(10, 2, -1):
        tasks += [
            {
                "rule": BetterMinimizeNegativeFeaturesSR("minimize_negatives_better"),
                "k": k,
            },
            {"rule": MedianGradientSR("median"), "k": k},
            {"rule": MinimizeNegativeFeaturesSR("minimize_negatives"), "k": k},
            {"rule": MaximizeMetricSR("maximize_recall", metric="recall"), "k": k},
            {"rule": MaximizeMetricSR("maximize_accuracy", metric="accuracy"), "k": k},
            {
                "rule": MaximizeMetricSR("maximize_precision", metric="precision"),
                "k": k,
            },
            {"rule": MaximizeMetricSR("maximize_f1", metric="f1"), "k": k},
            {"rule": MinimizeMetricSR("minimize_FPR", metric="FPR"), "k": k},
            {
                "rule": MinimizeMetricSR("minimize_objective", metric="objectives"),
                "k": k,
            },
        ]

        for lambda_value in [0, 0.5, 1, 2]:
            tasks += [
                {
                    "rule": MeanAndStdGradientSR("mean_and_std"),
                    "k": k,
                    "lambda": lambda_value,
                },
            ]

    results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_experiment)(task) for task in tasks
    )

    name = sys.argv[-1]
    with open(f"warm_start_{name}.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
