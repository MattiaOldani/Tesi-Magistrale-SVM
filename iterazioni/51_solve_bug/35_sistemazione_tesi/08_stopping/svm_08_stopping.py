"""Sotto-iterazione 35/08: aggiunta dello STOPPING con patience di
Fibonacci alla macchina bare (mean_and_std lambda=3 da 35/03, warm_primal
da 35/04). Grado fisso a 2, C=1 fisso, K=2..10, non nested, due varianti.

Patience: stop se l'MCC medio di validazione interna (gia' calcolato
gratis a ogni round, media sui K fold) non migliora per N round
consecutivi, con rollback al miglior round osservato (stesso meccanismo
di 25_criterio_stop). Valori di N testati: la sequenza di Fibonacci
{1,1,2,3,5,8,13,21,...} fino a N = il piu' GRANDE Fibonacci < pool
candidati a grado 2 (binom(n_base,2)+n_base) - calcolato per dataset,
non un valore fisso uguale per tutti.

Riferimento "gradiente" (stop classico min(gradiente)>=0, nessuna
patience): NON ricalcolato - si riusa la riga con rule=="mean_and_std" e
lambda==3 gia' presente in
../03_scelta_regola_lambda/{name}/scelta_regola_lambda_{name}.json
(stesso C, stesso K, stesse varianti, stesso grado)."""

import json
import math
import os
import sys
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

N_JOBS = 64

SOLVE_TIME_LIMIT = 15
DEGREE = 2
C_FIXED = 1.0
K_VALUES = list(range(2, 11))
BALANCES = [False, True]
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

REFERENCE_03 = "../../03_scelta_regola_lambda/{name}/scelta_regola_lambda_{name}.json"


def fibonacci_up_to(limit):
    """Fibonacci unici (1,2,3,5,8,...) strettamente minori di `limit`."""
    seq = []
    a, b = 1, 2
    while a < limit:
        seq.append(a)
        a, b = b, a + b
    return seq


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


def rule_score(fold_gradients, lambda_value):
    stacked = np.stack(fold_gradients, axis=0)
    return stacked.mean(axis=0) + lambda_value * stacked.std(axis=0, ddof=1)


def run_svm_patience(task):
    name = task["name"]
    k = task["k"]
    C = task["C"]
    balanced = task["balanced"]
    patience = task["patience"]
    time_budget = task["time_budget"]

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
    scaled_by_fold = []
    kernel_matrix_by_fold = []
    c_vector_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled = scaler.transform(raw_base_features)
        scaled_by_fold += [scaled]
        names, matrix = build_kernel_matrix(base_columns, scaled)
        kernel_names = names
        kernel_matrix_by_fold += [matrix]
        c_vector_by_fold += [per_row_C(labels[train_idx], C, balanced)]

    n_candidates = len(kernel_names)
    selected = np.zeros(n_candidates, dtype=bool)
    selection_order = []  # indice selezionato ad ogni round, in ordine

    metrics = ["gurobi_times"] + COMMON_METRICS
    trajectory = {m: [] for m in metrics}

    current_features_by_fold = [scaled_by_fold[i].copy() for i in range(k)]

    warm_folds = []
    for i, (train_idx, _) in enumerate(splits):
        warm_folds += [
            WarmFold(current_features_by_fold[i][train_idx], labels[train_idx], c_vector_by_fold[i])
        ]

    failed = False
    timed_out = False
    best_mcc = -2.0
    best_round = 0  # numero di colonne selezionate al miglior round (rollback target)
    rounds_without_improvement = 0
    stopped_by_patience = False
    wall_start = time.time()
    round_idx = 0

    while int(selected.sum()) <= n_candidates:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        fold_gradients = []
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(splits):
            test_features = current_features_by_fold[fold_i][test_idx]
            test_labels = labels[test_idx]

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

            predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
            recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)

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

            fold_train_idx, _ = splits[fold_i]
            gradient = -(labels[fold_train_idx] * dual) @ kernel_matrix_by_fold[fold_i][fold_train_idx, :]
            fold_gradients += [gradient]

        if iteration_failed:
            failed = True
            break

        for metric in metrics:
            trajectory[metric] += [sum(iter_metrics[metric]) / k]

        round_mcc = trajectory["mcc"][-1]
        if round_mcc > best_mcc:
            best_mcc = round_mcc
            best_round = round_idx
            rounds_without_improvement = 0
        else:
            rounds_without_improvement += 1
            if rounds_without_improvement >= patience:
                stopped_by_patience = True
                break

        score = rule_score(fold_gradients, RULE_LAMBDA)
        score[selected] = np.inf

        min_value = float(score.min())
        if min_value >= 0:
            break

        index = int(score.argmin())
        selected[index] = True
        selection_order.append(index)
        round_idx += 1

        for fold_i in range(k):
            new_column = kernel_matrix_by_fold[fold_i][:, index]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )
            train_idx, _ = splits[fold_i]
            warm_folds[fold_i].add_column(new_column[train_idx])

    total_wall_time = time.time() - wall_start

    # Rollback: tronca la traiettoria e la selezione al miglior round
    # osservato (identita' se non c'e' stato patience-stop, cioe' se il
    # miglior round e' l'ultimo).
    rollback_len = best_round + 1 if trajectory["mcc"] else 0
    for metric in metrics:
        trajectory[metric] = trajectory[metric][:rollback_len]
    selected_names_rollback = [kernel_names[i] for i in selection_order[:best_round]]

    data = {"K_fold": k, "patience": patience, "C": C, "balanced": balanced}
    data.update(trajectory)
    data["total_wall_time"] = total_wall_time
    data["new_feature_number"] = len(selected_names_rollback)
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["stopped_by_patience"] = stopped_by_patience
    data["selected_names"] = selected_names_rollback

    return data


def load_reference_gradient(name):
    path = REFERENCE_03.format(name=name)
    with open(path) as f:
        d = json.load(f)
    return [r for r in d["svm"] if r["rule"] == "mean_and_std" and r["lambda"] == RULE_LAMBDA]


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    n_base = len(base_columns)
    pool_size = (n_base * (n_base - 1)) // 2 + n_base  # binom(n,2)+n, grado 2
    patience_values = fibonacci_up_to(pool_size)
    print(f"{name}: n_base={n_base}, pool={pool_size}, patience values={patience_values}", flush=True)

    print(f"{name}: carico riferimento gradiente (mean_and_std_3) da 35/03...", flush=True)
    gradient_reference = load_reference_gradient(name)
    print(f"{name}: {len(gradient_reference)} righe di riferimento gradiente", flush=True)

    tasks = [
        {"name": name, "k": k, "C": C_FIXED, "balanced": balanced, "patience": p, "time_budget": time_budget}
        for k in K_VALUES
        for balanced in BALANCES
        for p in patience_values
    ]
    print(f"{name}: {len(tasks)} task (K={K_VALUES}, patience={patience_values}, balanced={BALANCES})", flush=True)

    results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(run_svm_patience)(task) for task in tasks)

    with open(f"stopping_{name}.json", "w") as f:
        json.dump({
            "svm_patience": results, "svm_gradient_reference": gradient_reference,
            "patience_values": patience_values, "pool_size": pool_size,
        }, f)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
