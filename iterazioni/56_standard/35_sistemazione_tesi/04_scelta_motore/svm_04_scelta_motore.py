"""Sotto-iterazione 35/04: confronto dei 7 motori storici (identici a
iterazioni/04_confronto_SVM_motore_SVC/svm_confronto_motore.py - ENGINES,
solve_cold, WarmFold, solve_svc_linear copiati fedelmente), a regola/lambda
ormai fissi (mean_and_std, lambda=3 - la scelta di 35/03).

Stesse tre differenze rispetto al blocco storico gia' spiegate in 35/03:
C=1 esplicito con balanced/sbilanciata aggiunta come asse (04 storica non
la aveva affatto), K esteso a 2..10 (04 storica partiva da K=3, in ordine
10..2 - qui l'ordine non conta, stesso insieme). Nessuna nested - singola
passata K-fold per K, come l'iterazione storica.

I 7 motori (identici alla 04 storica):
  cold_barrier            Method=2, Crossover=0
  cold_barrier_crossover  Method=2, Crossover=1
  cold_primal             Method=0
  cold_primal_numeric     Method=0, NumericFocus=3
  cold_dual               Method=1
  warm_primal             Method=0, warm-started (WarmFold, chgCoeff)
  svc_linear              sklearn SVC(kernel='linear'), stesse colonne esplicite

balanced=True per svc_linear usa class_weight='balanced'-equivalente
(class_weights() esplicito, stessa formula di per_row_C) - la 04 storica
non aveva questa variante."""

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
from rules import MeanAndStdGradientSR
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_JOBS = int(os.environ.get("N_JOBS", "32"))  # server condiviso - vedi memoria server-32-core-condiviso

SOLVE_TIME_LIMIT = 15
SVC_MAX_ITER = 1_000_000

C_FIXED = 1.0
K_VALUES = list(range(2, 11))
BALANCES = [False, True]
RULE_NAME = "mean_and_std"
RULE_LAMBDA = 3

TASK_TIME_BUDGET = {
    "cancer": 5 * 60,
    "churn": 5 * 60,
    "german": 15 * 60,
    "ionosphere": 5 * 60,
    "sonar": 15 * 60,
}

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
COMMON_METRICS = ["wall_times", "objectives"] + QUALITY_METRICS

ENGINES = {
    "cold_barrier": {"kind": "cold", "method": 2, "crossover": 0, "numeric_focus": None},
    "cold_barrier_crossover": {"kind": "cold", "method": 2, "crossover": 1, "numeric_focus": None},
    "cold_primal": {"kind": "cold", "method": 0, "crossover": None, "numeric_focus": None},
    "cold_primal_numeric": {"kind": "cold", "method": 0, "crossover": None, "numeric_focus": 3},
    "cold_dual": {"kind": "cold", "method": 1, "crossover": None, "numeric_focus": None},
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


def class_weights(labels):
    n = len(labels)
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == -1))
    return {1: n / (2 * n_pos), -1: n / (2 * n_neg)}


def per_row_C(train_labels, C, balanced):
    if not balanced:
        return np.full(len(train_labels), float(C))
    weights = class_weights(train_labels)
    return np.array([C * weights[label] for label in train_labels])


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
    balanced_accuracy = (recall + (1 - fpr)) / 2

    mcc_denominator = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    mcc = (TP * TN - FP * FN) / mcc_denominator if mcc_denominator else 0

    return recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc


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
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def solve_cold(train_features, train_labels, c_vector, method, crossover=None, numeric_focus=None):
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

    coeff_matrix = train_labels[:, None] * np.hstack([train_features, np.ones((n_rows, 1))])
    constr = model.addConstr(coeff_matrix @ vars_all >= 1 - slack, name="hyperplane")
    model.setObjective(0.5 * (w @ w) + c_vector @ slack, gp.GRB.MINIMIZE)
    model.optimize()

    if model.Status != gp.GRB.OPTIMAL:
        return None, None, None, model.Runtime, None

    weights = vars_all.X[:n]
    bias = vars_all.X[n]
    dual_multiplier = constr.Pi
    return weights, bias, model.ObjVal, model.Runtime, dual_multiplier


def _alarm_handler(signum, frame):
    raise TimeoutError


def solve_svc_linear(train_features, train_labels, C, balanced):
    class_weight = class_weights(train_labels) if balanced else None
    wall_start = time.time()
    model = SVC(kernel="linear", C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)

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
    c_vector = per_row_C(train_labels, C, balanced)
    objective = 0.5 * float(np.sum(w**2)) + float(np.sum(c_vector * slack))

    alpha = np.zeros(len(train_labels))
    alpha[model.support_] = model.dual_coef_[0] * train_labels[model.support_]

    return w.tolist(), float(b), objective, wall_time, alpha


class WarmFold:
    def __init__(self, train_features, train_labels, c_vector):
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
            0.5 * gp.quicksum(wi * wi for wi in self.w)
            + gp.quicksum(float(c_vector[t]) * self.slack[t] for t in range(len(self.constrs))),
            gp.GRB.MINIMIZE,
        )

        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start

    def add_column(self, values):
        new_w = self.model.addVar(lb=-gp.GRB.INFINITY, name=f"w{len(self.w)}")
        self.model.setObjective(self.model.getObjective() + 0.5 * new_w * new_w, gp.GRB.MINIMIZE)
        for t, constr in enumerate(self.constrs):
            self.model.chgCoeff(constr, new_w, self.train_labels[t] * values[t])
        self.w = self.w + [new_w]

        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start

    def ok(self):
        return self.model.Status == gp.GRB.OPTIMAL

    def weights(self):
        return np.array([wi.X for wi in self.w])

    def bias(self):
        return self.b.X

    def dual_multiplier(self):
        return np.array([c.Pi for c in self.constrs])


def run_svm(task):
    full_start = time.time()  # 56: tempo completo, dall'ingresso (pool e primo solve compresi)
    name = task["name"]
    k = task["k"]
    engine = task["engine"]
    C = task["C"]
    balanced = task["balanced"]
    time_budget = task["time_budget"]
    spec = ENGINES[engine]
    rule = MeanAndStdGradientSR(RULE_NAME)

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    n_features = len(base_columns)

    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(k_fold_splits(n_negative, n_positive, k))

    kernel_names = None
    scaled_base_by_fold = []
    kernel_matrix_by_fold = []
    c_vector_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled = scaler.transform(raw_base_features)
        scaled_base_by_fold += [scaled]
        names, matrix = build_kernel_matrix(base_columns, scaled)
        kernel_names = names
        kernel_matrix_by_fold += [matrix]
        c_vector_by_fold += [per_row_C(labels[train_idx], C, balanced)]

    n_candidates = len(kernel_names)
    selected = [0] * n_candidates

    metrics = (["gurobi_times"] if spec["kind"] != "svc" else []) + COMMON_METRICS
    data = {
        "K_fold": k, "engine": engine, "rule": RULE_NAME, "lambda": RULE_LAMBDA,
        "C": C, "balanced": balanced, "feature_initial_number": n_features,
        "kernel_dimension": n_candidates, "dataset_dimension": len(dataset),
    }
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]

    warm_folds = None
    if spec["kind"] == "warm":
        warm_folds = []
        for i in range(k):
            train_idx, _ = splits[i]
            warm_folds += [
                WarmFold(current_features_by_fold[i][train_idx], labels[train_idx], c_vector_by_fold[i])
            ]

    added = 0
    failed = False
    timed_out = False
    wall_start = time.time()

    while sum(selected) <= len(selected):
        if time.time() - wall_start > time_budget:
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
                fold_wall_start = time.time()
                weights, bias, objective, gtime, dual = solve_cold(
                    train_features, train_labels, c_vector_by_fold[fold_i],
                    spec["method"], spec["crossover"], spec["numeric_focus"],
                )
                fold_wall = time.time() - fold_wall_start
                if weights is None:
                    iteration_failed = True
                    break
            elif spec["kind"] == "warm":
                warm_fold = warm_folds[fold_i]
                if not warm_fold.ok():
                    iteration_failed = True
                    break
                weights = warm_fold.weights()
                bias = warm_fold.bias()
                objective = warm_fold.model.ObjVal
                gtime = warm_fold.model.Runtime
                fold_wall = warm_fold.last_wall_time
                dual = warm_fold.dual_multiplier()
            else:  # svc
                weights, bias, objective, fold_wall, dual = solve_svc_linear(
                    train_features, train_labels, C, balanced
                )
                if weights is None:
                    iteration_failed = True
                    break
                gtime = None

            predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
            recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(
                test_labels, predictions
            )

            if "gurobi_times" in iter_metrics:
                iter_metrics["gurobi_times"] += [gtime]
            iter_metrics["wall_times"] += [fold_wall]
            iter_metrics["objectives"] += [objective]
            iter_metrics["recall"] += [recall]
            iter_metrics["precision"] += [precision]
            iter_metrics["accuracy"] += [accuracy]
            iter_metrics["FPR"] += [fpr]
            iter_metrics["f1"] += [f1]
            iter_metrics["balanced_accuracy"] += [balanced_accuracy]
            iter_metrics["mcc"] += [mcc]

            gradient = -(train_labels * dual) @ kernel_matrix_by_fold[fold_i][train_idx, :]
            fold_gradients[fold_i] = gradient.tolist()

        if iteration_failed:
            failed = True
            break

        for metric in metrics:
            data[metric] += [sum(iter_metrics[metric]) / k]

        gradient = rule.get_best_gradient({
            "gradient": fold_gradients, "lambda": RULE_LAMBDA,
            "recall": iter_metrics["recall"], "precision": iter_metrics["precision"],
            "accuracy": iter_metrics["accuracy"], "FPR": iter_metrics["FPR"],
            "f1": iter_metrics["f1"], "objectives": iter_metrics["objectives"],
        })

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
                warm_folds[fold_i].add_column(new_column[train_idx])

    data["total_wall_time"] = time.time() - full_start
    data["new_feature_number"] = added
    data["final_feature_number"] = n_features + added
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = [kernel_names[i] for i in range(n_candidates) if selected[i]]

    return data


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]

    svm_tasks = [
        {"name": name, "k": k, "engine": engine, "C": C_FIXED, "balanced": balanced, "time_budget": time_budget}
        for k in K_VALUES
        for balanced in BALANCES
        for engine in ENGINES
    ]

    print(f"{name}: {len(svm_tasks)} task SVM (K={K_VALUES}, motori={list(ENGINES)}, "
          f"regola={RULE_NAME} lambda={RULE_LAMBDA}, C={C_FIXED}, balanced={BALANCES}), "
          f"nessuna SVC_KT (gia' disponibile da 35/02) - budget {time_budget/60:.0f} min/task", flush=True)

    svm_results = Parallel(n_jobs=N_JOBS, verbose=10)(
        delayed(run_svm)(task) for task in svm_tasks
    )

    results = {
        "svm": svm_results, "C": C_FIXED, "rule": RULE_NAME,
        "lambda": RULE_LAMBDA, "engines": list(ENGINES), "k_values": K_VALUES, "balances": BALANCES,
    }

    with open(f"scelta_motore_{name}.json", "w") as f:
        json.dump(results, f)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
