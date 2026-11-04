import json
import math
import os
import signal
import sys
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rules import (
    BetterMinimizeNegativeFeaturesSR,
    MaxAcrossFoldsSR,
    MaximizeMetricSR,
    MeanAndStdGradientSR,
    MedianGradientSR,
    MinAcrossFoldsSR,
    MinimizeMetricSR,
    MinimizeNegativeFeaturesSR,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Fourth iteration: same K-fold + rule-driven incremental selection as
# 03_confronto_SVM_regole_SVC, but for a fixed (k, rule) SIX independent
# runs happen, one per engine - each run solves the subproblem with ONLY
# that engine, gets ITS OWN dual multipliers, builds ITS OWN gradient, and
# picks ITS OWN sequence of columns. Engines never mix within a run and
# never share a "ground truth" selection - every engine plays the
# ground-truth role for its own run. This answers "how much faster is
# engine X, given X is the one steering selection".
#
# Base features are standardized (StandardScaler, fit on each fold's train
# rows only - no leakage) before the kernel expansion is built. 03 ran raw
# features; barrier (Method=2) tolerated that, but Method=0/1 (simplex)
# went NUMERIC-unstable and svc_linear took seconds per solve once a
# couple of kernel columns with values in the thousands were added.
# Standardizing fixes both - a deliberate methodology change for this
# iteration, not a bug.
#
# 03/quinto/sesto_report's earlier iterations only had to get SELECTION
# right (which feature to add next); time was never a constraint there.
# This iteration's whole point is time, so - unlike those - the hot path
# below is written for speed, not just correctness:
#   - the candidate gradient (previously a pure-Python double loop over
#     every candidate x every training row) is now one matrix-vector
#     product per fold (build_kernel_matrix + a single @ per iteration).
#     Measured as the actual bottleneck: ~30s of wall time per run, of
#     which the Gurobi/SVC solves were only tens of milliseconds - almost
#     all of it was this loop and the pandas churn below.
#   - the per-fold feature matrix is a plain growing numpy array (append
#     the one new column each iteration), not a pandas DataFrame rebuilt
#     with .copy()/.insert() every CG iteration.
# Gurobi model construction itself (solve_cold/WarmFold) was NOT
# vectorized via gurobipy's MVar/MLinExpr - it was never the measured
# bottleneck (tens of ms per solve even with the plain per-row loop), so
# touching it would add risk for no measured benefit.
#
# The seven engines (ENGINES below):
#   cold_barrier            Method=2, Crossover=0  (= 03's engine)
#   cold_barrier_crossover  Method=2, Crossover=1  (barrier, crossover forced on)
#   cold_primal             Method=0                (primal simplex, rebuilt every call)
#   cold_primal_numeric     Method=0, NumericFocus=3 (same, extra numerical care)
#   warm_primal              Method=0, warm-started (persistent WarmFold, chgCoeff per new column)
#   cold_dual                Method=1                (dual simplex, rebuilt every call)
#   svc_linear                sklearn SVC(kernel="linear"), same explicit feature columns, no kernel trick
#
# cold_primal (plain primal simplex, no crossover, no numeric care) can hit
# a non-OPTIMAL status once enough candidate columns are added - the
# problem's conditioning worsens as columns accumulate. This is not treated
# as a crash: run_svm stops that run's CG loop early, keeps every complete
# iteration collected so far, and marks the result data["failed"] = True /
# data["failed_at_added"] = <count>. cold_primal_numeric exists specifically
# to measure whether NumericFocus=3 buys back that robustness (at some
# extra per-solve cost) - the two are meant to be compared directly.
#
# SVC_KT (run_svc below) is unchanged from 03: full quadratic-kernel SVC on
# the whole (already-scaled) feature set, no incremental selection, no CG
# loop - the fixed target all seven engines above are compared against, run
# once per k independently of the engine runs.

SOLVE_TIME_LIMIT = 15  # secondi, per singolo solve (non per l'intero task)
SVC_MAX_ITER = 1_000_000

# Tetto sull'intero task, per dataset - calcolato una tantum dal massimo
# total_wall_time di cold_barrier @10-fold in iterazione 3 (stesso motore,
# stesse regole, K-fold - il riferimento storico da battere in tempo),
# arrotondato al multiplo di 5 minuti superiore. Valori fissi qui (non
# ricalcolati a runtime) per non dipendere dal JSON di iterazione 3 durante
# l'esecuzione di questa.
TASK_TIME_BUDGET = {
    "cancer": 5 * 60,
    "churn": 5 * 60,
    "german": 15 * 60,
    "ionosphere": 5 * 60,
    "sonar": 15 * 60,
}

COMMON_METRICS = [
    "wall_times",
    "objectives",
    "recall",
    "precision",
    "accuracy",
    "FPR",
    "f1",
]

ENGINES = {
    "cold_barrier": {
        "kind": "cold",
        "method": 2,
        "crossover": 0,
        "numeric_focus": None,
    },
    "cold_barrier_crossover": {
        "kind": "cold",
        "method": 2,
        "crossover": 1,
        "numeric_focus": None,
    },
    "cold_primal": {
        "kind": "cold",
        "method": 0,
        "crossover": None,
        "numeric_focus": None,
    },
    "cold_primal_numeric": {
        "kind": "cold",
        "method": 0,
        "crossover": None,
        "numeric_focus": 3,
    },
    "cold_dual": {
        "kind": "cold",
        "method": 1,
        "crossover": None,
        "numeric_focus": None,
    },
    "warm_primal": {"kind": "warm"},
    "svc_linear": {"kind": "svc"},
}


def load_dataset(name):
    dataset = pd.read_csv(f"{name}.csv")
    dataset = dataset.sample(frac=1, random_state=25).reset_index(drop=True)
    dataset.sort_values(by=dataset.columns.values[-1], inplace=True)

    columns = dataset.columns.values
    labels = dataset[columns[-1]].to_numpy()
    labels = np.where(labels == labels.min(), -1, 1)
    dataset[columns[-1]] = labels

    return dataset


def evaluate(y_true, y_prediction):
    TP = int(np.sum((y_prediction == 1) & (y_true == 1)))
    FP = int(np.sum((y_prediction == 1) & (y_true == -1)))
    TN = int(np.sum((y_prediction == -1) & (y_true == -1)))
    FN = int(np.sum((y_prediction == -1) & (y_true == 1)))

    recall = TP / (TP + FN) if (TP + FN) else 0
    precision = TP / (TP + FP) if (TP + FP) else 0
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    fpr = FP / (FP + TN) if (FP + TN) else 1
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0

    return recall, precision, accuracy, fpr, f1


def record(
    bucket, weights, bias, objective, gurobi_time, wall_time, test_features, test_labels
):
    if "gurobi_times" in bucket:
        bucket["gurobi_times"] += [gurobi_time]
    bucket["wall_times"] += [wall_time]

    predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
    recall, precision, accuracy, fpr, f1 = evaluate(test_labels, predictions)

    bucket["objectives"] += [objective]
    bucket["recall"] += [recall]
    bucket["precision"] += [precision]
    bucket["accuracy"] += [accuracy]
    bucket["FPR"] += [fpr]
    bucket["f1"] += [f1]


def solve_cold(
    train_features, train_labels, method, crossover=None, numeric_focus=None
):
    """Rebuilt from scratch every call - for the 5 "cold" engines this
    happens once per fold PER CG ITERATION, with n (current feature count)
    growing every time. addVars + a per-row quicksum loop built the model
    in pure Python, O(n_rows * n) per call and O(n_rows * n_final^2)
    cumulated over a whole run - never bounded by SOLVE_TIME_LIMIT (that
    only wraps optimize(), not construction). Measured: with n_final~300
    this loop alone summed to ~30s per fold, invisible in early smoke
    tests where n_final was only ~25-30. Replaced with a single addMVar +
    matrix constraint (bias folded in as an extra all-ones column of A) -
    same ~14x cumulated speedup already seen in the gradient/kernel-matrix
    vectorization, construction is no longer the bottleneck."""
    model = gp.Model("SVM_motore")
    model.setParam("Threads", 1)
    model.setParam("OutputFlag", 0)
    model.setParam("Method", method)
    if crossover is not None:
        model.setParam("Crossover", crossover)
    if numeric_focus is not None:
        model.setParam("NumericFocus", numeric_focus)
    model.setParam("TimeLimit", SOLVE_TIME_LIMIT)
    model.setParam("LogFile", os.devnull)

    n_rows, n = train_features.shape
    vars_all = model.addMVar(n + 1, lb=-gp.GRB.INFINITY, name="wb")
    w = vars_all[:n]
    slack = model.addMVar(n_rows, lb=0.0, name="slack")

    # bias's coefficient in the constraint is label_t (same as w_j's
    # coefficient is label_t * feature_tj) - folded in as an extra
    # all-ones column of the base feature matrix, so vars_all[n] is b.
    coeff_matrix = train_labels[:, None] * np.hstack(
        [train_features, np.ones((n_rows, 1))]
    )
    constr = model.addConstr(coeff_matrix @ vars_all >= 1 - slack, name="hyperplane")

    model.setObjective(0.5 * (w @ w) + slack.sum(), gp.GRB.MINIMIZE)

    model.optimize()

    if model.Status != gp.GRB.OPTIMAL:
        return None, None, None, model.Runtime, None

    weights = vars_all.X[:n].tolist()
    bias = vars_all.X[n]
    dual_multiplier = constr.Pi

    return weights, bias, model.ObjVal, model.Runtime, dual_multiplier


def _alarm_handler(signum, frame):
    raise TimeoutError


def solve_svc_linear(train_features, train_labels):
    """Dual solve (sklearn SVC, kernel='linear', C=1.0), same explicit
    feature columns as the Gurobi engines - no kernel trick. Not to be
    confused with SVC_KT (run_svc below), which uses the actual quadratic
    kernel on the un-selected base features.

    Also returns the per-training-row dual multiplier (alpha_t) so this
    engine can drive its own gradient/selection exactly like the Gurobi
    engines do via constr.Pi - dual_coef_ is y_i * alpha_i for support
    vectors (0 elsewhere), so alpha_i = dual_coef_i * y_i (y_i = +-1).
    C=1.0 matches the slack coefficient of 1 in the Gurobi formulation, so
    alpha_t lands in the same [0, 1] range as the Gurobi Pi values.

    Two independent guards against a run-away fit, as more explicit
    columns get added the problem tends toward near-separable with a
    razor-thin margin - the case libsvm's SMO is notoriously slow on:
      - max_iter caps the ITERATION count, but that alone doesn't bound
        wall-clock time (each iteration can itself get more expensive as
        the feature count grows), so it's not a real guarantee.
      - SIGALRM (Unix only, main thread of the joblib/loky worker process
        - safe here) bounds wall-clock time directly, same SOLVE_TIME_LIMIT
        used for every Gurobi solve, so a single sub-solve can't run away
        no matter what libsvm is doing internally.
    Either one hitting is treated the same as a non-OPTIMAL Gurobi status:
    return the None sentinel instead of a possibly-garbage solution."""
    wall_start = time.time()
    model = SVC(kernel="linear", C=1.0, max_iter=SVC_MAX_ITER)

    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(SOLVE_TIME_LIMIT)
    try:
        model.fit(train_features, train_labels)
    except TimeoutError:
        return None, None, None, time.time() - wall_start, None
    finally:
        signal.alarm(0)

    wall_time = time.time() - wall_start

    if model.n_iter_[0] >= SVC_MAX_ITER:
        return None, None, None, wall_time, None

    w = model.coef_[0]
    b = model.intercept_[0]
    margin = train_labels * (train_features @ w + b)
    slack = np.clip(1 - margin, a_min=0, a_max=None)
    objective = 0.5 * float(np.sum(w**2)) + float(np.sum(slack))

    alpha = np.zeros(len(train_labels))
    alpha[model.support_] = model.dual_coef_[0] * train_labels[model.support_]

    return w.tolist(), float(b), objective, wall_time, alpha


class WarmFold:
    """Persistent Gurobi model for one fold, Method=0 (primal simplex) only
    - Gurobi's barrier algorithm has no warm-start support. A new candidate
    column is added as one extra variable via chgCoeff on the existing
    constraints instead of rebuilding the model, so the old basis stays
    primal-feasible and re-optimizing after add_column() is a genuine warm
    start. self.w is APPENDED on add_column, matching run_svm's
    current_features_by_fold (new columns are appended, not prepended) -
    the two must stay in the same column order for the weight vector to
    line up with the feature matrix."""

    def __init__(self, train_features, train_labels):
        self.train_labels = train_labels

        self.model = gp.Model("SVM_warm")
        self.model.setParam("Threads", 1)
        self.model.setParam("OutputFlag", 0)
        self.model.setParam("Method", 0)
        self.model.setParam("TimeLimit", SOLVE_TIME_LIMIT)
        self.model.setParam("LogFile", os.devnull)

        n = train_features.shape[1]
        self.w = list(self.model.addVars(n, lb=-gp.GRB.INFINITY, name="w").values())
        self.b = self.model.addVar(lb=-gp.GRB.INFINITY, name="b")
        self.slack = self.model.addVars(train_features.shape[0], lb=0.0, name="slack")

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
        new_w = self.model.addVar(lb=-gp.GRB.INFINITY, name=f"w{len(self.w)}")
        self.model.setObjective(
            self.model.getObjective() + 0.5 * new_w * new_w, gp.GRB.MINIMIZE
        )
        for t, constr in enumerate(self.constrs):
            self.model.chgCoeff(constr, new_w, self.train_labels[t] * values[t])
        self.w = self.w + [new_w]

        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start

    def ok(self):
        return self.model.Status == gp.GRB.OPTIMAL

    def weights(self):
        return [wi.X for wi in self.w]

    def bias(self):
        return self.b.X

    def dual_multiplier(self):
        return np.array([c.Pi for c in self.constrs])


def k_fold_splits(n_negative, n_positive, k):
    negative_idx = np.array_split(np.arange(n_negative), k)
    positive_idx = np.array_split(np.arange(n_negative, n_negative + n_positive), k)

    for i in range(k):
        test_idx = np.concatenate([negative_idx[i], positive_idx[i]])
        train_idx = np.concatenate(
            [negative_idx[t] for t in range(k) if t != i]
            + [positive_idx[t] for t in range(k) if t != i]
        )
        yield train_idx, test_idx


def build_kernel_matrix(base_columns, base_features):
    """base_features: (n_rows, n_base) array, already scaled for the fold
    it belongs to. Returns (names, matrix) where matrix is (n_rows,
    n_candidates), columns in a fixed i<=j order over base_columns - same
    order for every fold, so a candidate's index means the same feature
    pair in every fold even though its values differ fold to fold.
    Vectorized (np.triu_indices + broadcasting) instead of a Python double
    loop building one array per candidate - this dataset's candidate pool
    can be in the thousands, so building it column-by-column in Python
    was measurable; a single elementwise multiply is not."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def run_svm(configuration):
    name = configuration["name"]
    k = configuration["k"]
    rule = configuration["rule"]
    lambda_value = configuration.get("lambda")
    engine = configuration["engine"]
    spec = ENGINES[engine]

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    n_features = len(base_columns)

    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(k_fold_splits(n_negative, n_positive, k))

    # Standardize per fold (scaler fit on that fold's train rows only - no
    # leakage), then build that fold's full candidate kernel matrix once.
    kernel_names = None
    scaled_base_by_fold = []
    kernel_matrix_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled = scaler.transform(raw_base_features)
        scaled_base_by_fold += [scaled]
        names, matrix = build_kernel_matrix(base_columns, scaled)
        kernel_names = names
        kernel_matrix_by_fold += [matrix]

    n_candidates = len(kernel_names)  # type: ignore
    selected = [0 for _ in range(n_candidates)]

    metrics = (["gurobi_times"] if spec["kind"] != "svc" else []) + COMMON_METRICS
    data = {
        "K_fold": k,
        "engine": engine,
        "rule": rule.get_description(),
        "lambda": lambda_value,
        "feature_initial_number": n_features,
        "kernel_dimension": n_candidates,
        "dataset_dimension": len(dataset),
    }
    for metric in metrics:
        data[metric] = []

    # Growing per-fold feature matrix - a plain numpy array with the
    # selected candidate appended each CG iteration (O(n_rows) per
    # append), not a pandas DataFrame rebuilt with .copy()/.insert() every
    # iteration.
    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]

    warm_folds = None
    if spec["kind"] == "warm":
        warm_folds = []
        for i in range(k):
            train_idx, _ = splits[i]
            warm_folds += [
                WarmFold(current_features_by_fold[i][train_idx], labels[train_idx])
            ]

    added = 0
    failed = False
    timed_out = False
    wall_start = time.time()

    while sum(selected) <= len(selected):
        if time.time() - wall_start > TASK_TIME_BUDGET[name]:
            timed_out = True
            break

        fold_gradients = [None] * k
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(splits):
            train_features = current_features_by_fold[fold_i][train_idx]
            train_labels = labels[train_idx]
            test_features = current_features_by_fold[fold_i][test_idx]
            test_labels = labels[test_idx]

            if spec["kind"] == "cold":
                wall_start_i = time.time()
                weights, bias, objective, gtime, dual = solve_cold(
                    train_features,
                    train_labels,
                    spec["method"],
                    spec["crossover"],
                    spec["numeric_focus"],
                )
                wall = time.time() - wall_start_i
                if weights is None:
                    iteration_failed = True
                    break
            elif spec["kind"] == "warm":
                warm_fold = warm_folds[fold_i]  # type: ignore
                if not warm_fold.ok():
                    iteration_failed = True
                    break
                weights = warm_fold.weights()
                bias = warm_fold.bias()
                objective = warm_fold.model.ObjVal
                gtime = warm_fold.model.Runtime
                wall = warm_fold.last_wall_time
                dual = warm_fold.dual_multiplier()
            else:  # svc
                weights, bias, objective, wall, dual = solve_svc_linear(
                    train_features, train_labels
                )
                if weights is None:
                    iteration_failed = True
                    break
                gtime = None

            record(
                iter_metrics,
                weights,
                bias,
                objective,
                gtime,
                wall,
                test_features,
                test_labels,
            )

            # Vectorized gradient: one matrix-vector product per fold
            # instead of a candidates x train_rows Python double loop.
            gradient = (
                -(train_labels * dual) @ kernel_matrix_by_fold[fold_i][train_idx, :]
            )
            fold_gradients[fold_i] = gradient.tolist()

        if iteration_failed:
            failed = True
            break

        for metric in metrics:
            data[metric] += [sum(iter_metrics[metric]) / k]

        gradient = rule.get_best_gradient(
            {
                "gradient": fold_gradients,
                "lambda": lambda_value,
                "recall": iter_metrics["recall"],
                "precision": iter_metrics["precision"],
                "accuracy": iter_metrics["accuracy"],
                "FPR": iter_metrics["FPR"],
                "f1": iter_metrics["f1"],
                "objectives": iter_metrics["objectives"],
            }
        )

        min_value = min(gradient)
        if min_value >= 0:
            break

        index = gradient.index(min_value)
        while selected[index] == 1 and min_value < 0:
            gradient[index] = 0
            min_value = min(gradient)
            index = gradient.index(min_value)

        if min_value >= 0:
            break

        selected[index] = 1
        added += 1

        for fold_i in range(k):
            new_column = kernel_matrix_by_fold[fold_i][:, index]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )

            if spec["kind"] == "warm":
                train_idx, _ = splits[fold_i]
                warm_folds[fold_i].add_column(new_column[train_idx])  # type: ignore
    wall_time = time.time() - wall_start

    data["total_wall_time"] = wall_time
    data["new_feature_number"] = added
    data["final_feature_number"] = n_features + added
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["failed_at_added"] = added if (failed or timed_out) else None
    data["selected"] = [i + 1 for i in range(len(selected)) if selected[i] == 1]
    data["selected_names"] = [
        kernel_names[i]  # type: ignore
        for i in range(len(selected))
        if selected[i] == 1  # type: ignore
    ]

    return data


def run_svc(configuration):
    """SVC_KT: full quadratic-kernel SVC, no incremental selection. Fixed
    baseline all seven run_svm engines above are compared against - unchanged
    from 03_confronto_SVM_regole_SVC (already standardized per fold)."""
    name = configuration["name"]
    k = configuration["k"]

    def quadratic_kernel(X, Y):
        return (X @ Y.T) ** 2

    dataset = load_dataset(name)
    columns = dataset.columns.values
    labels = dataset[columns[-1]].to_numpy()
    features = dataset[columns[:-1]].to_numpy(dtype=float)

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    data = {
        "K_fold": k,
        "recall": [],
        "precision": [],
        "accuracy": [],
        "FPR": [],
        "f1": [],
        "converged": [],
    }

    wall_start = time.time()
    for train_idx, test_idx in k_fold_splits(n_negative, n_positive, k):
        train_features = features[train_idx]
        train_labels = labels[train_idx]
        test_features = features[test_idx]
        test_labels = labels[test_idx]

        scaler = StandardScaler()
        train_features = scaler.fit_transform(train_features)
        test_features = scaler.transform(test_features)

        model = SVC(kernel=quadratic_kernel, C=1.0, max_iter=SVC_MAX_ITER)
        model.fit(train_features, train_labels)
        predictions = model.predict(test_features)

        recall, precision, accuracy, fpr, f1 = evaluate(test_labels, predictions)

        data["recall"] += [recall]
        data["precision"] += [precision]
        data["accuracy"] += [accuracy]
        data["FPR"] += [fpr]
        data["f1"] += [f1]
        data["converged"] += [model.fit_status_ == 0]
    wall_time = time.time() - wall_start

    data["total_wall_time"] = wall_time
    for metric in ("recall", "precision", "accuracy", "FPR", "f1"):
        data[metric] = sum(data[metric]) / k

    return data


def main():
    name = sys.argv[-1]
    ks = list(range(10, 2, -1))

    print("time_budget per dataset (minuti):", flush=True)
    for dataset_name, budget in TASK_TIME_BUDGET.items():
        marker = " <-- questo run" if dataset_name == name else ""
        print(f"  {dataset_name}: {budget / 60:.0f} min{marker}", flush=True)

    rules = [
        BetterMinimizeNegativeFeaturesSR("minimize_negatives_better"),
        MedianGradientSR("median"),
        MinimizeNegativeFeaturesSR("minimize_negatives"),
        MaximizeMetricSR("maximize_recall", metric="recall"),
        MaximizeMetricSR("maximize_accuracy", metric="accuracy"),
        MaximizeMetricSR("maximize_precision", metric="precision"),
        MaximizeMetricSR("maximize_f1", metric="f1"),
        MinimizeMetricSR("minimize_FPR", metric="FPR"),
        MinimizeMetricSR("minimize_objective", metric="objectives"),
        MinAcrossFoldsSR("min_across_folds"),
        MaxAcrossFoldsSR("max_across_folds"),
    ]

    svm_tasks = []
    for k in ks:
        for rule in rules:
            for engine in ENGINES:
                svm_tasks += [{"name": name, "k": k, "rule": rule, "engine": engine}]
        for lambda_value in [0, 0.5, 1, 2]:
            for engine in ENGINES:
                svm_tasks += [
                    {
                        "name": name,
                        "k": k,
                        "rule": MeanAndStdGradientSR("mean_and_std"),
                        "lambda": lambda_value,
                        "engine": engine,
                    }
                ]

    svm_results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_svm)(task) for task in svm_tasks
    )
    svc_results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_svc)({"name": name, "k": k}) for k in ks
    )

    results = {"svm": svm_results, "svc": svc_results}

    with open(f"confronto_motore_{name}.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
