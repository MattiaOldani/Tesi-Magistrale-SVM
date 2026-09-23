"""Sotto-iterazione 35/07: aggiunta dello SCREENING (regola correlazione
con la label, unica regola testata - vincitrice indiscussa in 20/22) alla
macchina bare (regola mean_and_std lambda=3 da 35/03, motore warm_primal
da 35/04 - stesso identico setup di quelle due, engine fissato invece che
in griglia). Grado fisso a 2 (come 03/04), C=1 fisso, K=2..10, non nested,
due varianti.

Screening: pre-filtro statico sul pool candidati, PRIMA che inizi il ciclo
di column generation - ogni candidato riceve un punteggio (|correlazione|
con la label sulle sole righe di training di quel fold, nessuna fuga di
informazione), poi sopravvive solo chi e' tra il top tau (frazione,
tau in {0.1,...,0.9}) per punteggio - taglio percentile, mai assoluto.
Fatto UNA volta per fold, prima del round 0 - non ripetuto ogni round.

Riferimento "senza screening" (tau=1.0, bare): NON ricalcolato - si riusa
la riga con engine=="warm_primal" gia' presente in
../04_scelta_motore/{name}/scelta_motore_{name}.json (stessa regola,
stesso motore, stesso C, stesso K, stesse varianti)."""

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

N_JOBS = 64  # aggiornato a runtime in base al carico server, vedi execute.sh/lancio manuale

SOLVE_TIME_LIMIT = 15
DEGREE = 2
C_FIXED = 1.0
K_VALUES = list(range(2, 11))
BALANCES = [False, True]
RULE_LAMBDA = 3
SCREENING_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

TASK_TIME_BUDGET = {
    "cancer": 5 * 60,
    "churn": 5 * 60,
    "german": 15 * 60,
    "ionosphere": 5 * 60,
    "sonar": 15 * 60,
}

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
COMMON_METRICS = ["wall_times", "objectives"] + QUALITY_METRICS

REFERENCE_04 = "../../04_scelta_motore/{name}/scelta_motore_{name}.json"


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
    """Storica, grado 2 fisso (triu_indices + sqrt(2) fuori diagonale)."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def screening_survivors(matrix, train_idx, labels_train_fold, tau):
    """Punteggio = |correlazione di Pearson| tra ogni colonna candidata e
    la label, sulle sole righe di training - top `tau` frazione sopravvive
    (taglio percentile, mai assoluto). Ritorna gli indici sopravvissuti."""
    x = matrix[train_idx]
    y = labels_train_fold.astype(float)
    y_centered = y - y.mean()
    x_centered = x - x.mean(axis=0)
    num = x_centered.T @ y_centered
    denom = np.sqrt((x_centered ** 2).sum(axis=0) * (y_centered ** 2).sum())
    denom[denom == 0] = 1.0
    scores = np.abs(num / denom)

    n_keep = max(1, int(np.ceil(tau * len(scores))))
    order = np.argsort(-scores)
    survivors = np.sort(order[:n_keep])
    return survivors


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


def run_svm_screened(task):
    name = task["name"]
    k = task["k"]
    C = task["C"]
    balanced = task["balanced"]
    tau = task["tau"]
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

    kernel_names_full = None
    scaled_by_fold = []
    kernel_matrix_by_fold = []
    survivors_by_fold = []
    c_vector_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled = scaler.transform(raw_base_features)
        scaled_by_fold += [scaled]
        names, matrix = build_kernel_matrix(base_columns, scaled)
        kernel_names_full = names
        kernel_matrix_by_fold += [matrix]
        survivors_by_fold += [screening_survivors(matrix, train_idx, labels[train_idx], tau)]
        c_vector_by_fold += [per_row_C(labels[train_idx], C, balanced)]

    # Sopravvissuti allo screening: intersezione dei 5 (idealmente uguali
    # se le righe di training si assomigliano, ma calcolati per fold per
    # non far trapelare info tra fold) - qui si usa lo stesso insieme di
    # indici per tutti i fold (pool candidati unico, screening applicato
    # in AND: una colonna partecipa solo se sopravvive in TUTTI i fold in
    # cui viene valutata come training) per mantenere la selezione
    # condivisa (stesso identico set di candidati per ogni fold, come
    # richiede mean_and_std).
    survivors = survivors_by_fold[0]
    for s in survivors_by_fold[1:]:
        survivors = np.intersect1d(survivors, s)
    survivors = np.sort(survivors)

    kernel_names = [kernel_names_full[i] for i in survivors]
    n_candidates = len(survivors)
    kernel_matrix_by_fold = [m[:, survivors] for m in kernel_matrix_by_fold]

    selected = np.zeros(n_candidates, dtype=bool)
    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {
        "K_fold": k, "tau": tau, "C": C, "balanced": balanced,
        "feature_initial_number": n_features, "kernel_dimension_full": len(kernel_names_full),
        "kernel_dimension_screened": n_candidates,
    }
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_by_fold[i].copy() for i in range(k)]

    warm_folds = []
    for i, (train_idx, _) in enumerate(splits):
        warm_folds += [
            WarmFold(current_features_by_fold[i][train_idx], labels[train_idx], c_vector_by_fold[i])
        ]

    added = 0
    failed = False
    timed_out = False
    wall_start = time.time()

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
            data[metric] += [sum(iter_metrics[metric]) / k]

        score = rule_score(fold_gradients, RULE_LAMBDA)
        score[selected] = np.inf

        min_value = float(score.min())
        if min_value >= 0:
            break

        index = int(score.argmin())
        selected[index] = True
        added += 1

        for fold_i in range(k):
            new_column = kernel_matrix_by_fold[fold_i][:, index]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )
            train_idx, _ = splits[fold_i]
            warm_folds[fold_i].add_column(new_column[train_idx])

    data["total_wall_time"] = time.time() - wall_start
    data["new_feature_number"] = added
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = [kernel_names[i] for i in range(n_candidates) if selected[i]]

    return data


def load_reference_bare(name):
    path = REFERENCE_04.format(name=name)
    with open(path) as f:
        d = json.load(f)
    return [r for r in d["svm"] if r["engine"] == "warm_primal"]


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]

    print(f"{name}: carico riferimento bare (warm_primal) da 35/04...", flush=True)
    bare_reference = load_reference_bare(name)
    print(f"{name}: {len(bare_reference)} righe di riferimento bare", flush=True)

    tasks = [
        {"name": name, "k": k, "C": C_FIXED, "balanced": balanced, "tau": tau, "time_budget": time_budget}
        for k in K_VALUES
        for balanced in BALANCES
        for tau in SCREENING_THRESHOLDS
    ]
    print(f"{name}: {len(tasks)} task (K={K_VALUES}, tau={SCREENING_THRESHOLDS}, balanced={BALANCES})", flush=True)

    results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(run_svm_screened)(task) for task in tasks)

    with open(f"screening_{name}.json", "w") as f:
        json.dump({"svm_screened": results, "svm_bare_reference": bare_reference, "thresholds": SCREENING_THRESHOLDS}, f)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
