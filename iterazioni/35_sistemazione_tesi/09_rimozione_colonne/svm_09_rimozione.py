"""Sotto-iterazione 35/09: rimozione fisica delle colonne, due modalita'
(dopo_colonna, fine_CG=fine_intera_selezione), aggiunta alla macchina
bare (mean_and_std lambda=3, warm_primal - 35/03/04). Grado fisso a 2,
C=1 fisso, K=2..10, non nested, due varianti. Soglia tau relativa al peso
massimo tra le colonne selezionate (mai assoluta), griglia standard
0.10-0.90.

dopo_colonna: dopo OGNI colonna aggiunta, si rivaluta il peso medio (sui
K fold) di tutte le colonne ancora selezionate; chi ha |peso| < tau *
peso_massimo viene rimossa fisicamente (il modello warm viene ricostruito
da zero sulle sole colonne sopravvissute - WarmFold non supporta la
rimozione incrementale, il rebuild e' il modo piu' semplice e corretto).

fine_CG: un solo sfoltimento alla fine dell'intera selezione (quando il
criterio di stop naturale scatta), poi un refit finale sulle sole colonne
sopravvissute.

Riferimento bare: riusato da 35/04 (engine==warm_primal), come in 35/07."""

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
TAU_VALUES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MODES = ["dopo_colonna", "fine_CG"]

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
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def solve_warm_fresh(train_features, train_labels, c_vector):
    """Ricostruisce un WarmFold da zero su un dato set di colonne (usato
    per il rebuild dopo una rimozione, e per il refit finale di fine_CG)."""
    model = gp.Model("SVM_warm_rebuild")
    model.setParam("Threads", 1)
    model.setParam("OutputFlag", 0)
    model.setParam("Method", 0)
    model.setParam("TimeLimit", SOLVE_TIME_LIMIT)
    model.setParam("LogFile", os.devnull)

    n_rows, n = train_features.shape
    vars_all = model.addMVar(n + 1, lb=-gp.GRB.INFINITY, name="wb")
    w = vars_all[:n]
    slack = model.addMVar(n_rows, lb=0.0, name="slack")

    coeff_matrix = train_labels[:, None] * np.hstack([train_features, np.ones((n_rows, 1))])
    constr = model.addConstr(coeff_matrix @ vars_all >= 1 - slack, name="hyperplane")
    model.setObjective(0.5 * (w @ w) + c_vector @ slack, gp.GRB.MINIMIZE)

    wall_start = time.time()
    model.optimize()
    wall_time = time.time() - wall_start

    if model.Status != gp.GRB.OPTIMAL:
        return None, None, None, model.Runtime, wall_time, None

    weights = vars_all.X[:n]
    bias = vars_all.X[n]
    dual = constr.Pi
    return weights, bias, model.ObjVal, model.Runtime, wall_time, dual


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


def run_svm_removal(task):
    name = task["name"]
    k = task["k"]
    C = task["C"]
    balanced = task["balanced"]
    tau = task["tau"]
    mode = task["mode"]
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
    # colonne CANDIDATE (indice nel pool) attualmente nel modello, in
    # ordine di aggiunta - separato da `selected` perche' dopo_colonna
    # puo' rimuoverne alcune (restano pero' marcate come "gia' provate",
    # non vengono mai riproposte).
    active_order = []

    metrics = ["gurobi_times"] + COMMON_METRICS
    trajectory = {m: [] for m in metrics}

    current_features_by_fold = [scaled_by_fold[i].copy() for i in range(k)]

    def rebuild_warm(fold_i, active_indices):
        train_idx, _ = splits[fold_i]
        feats = current_features_by_fold[fold_i][:, :n_features + len(active_indices)]
        return WarmFold(feats[train_idx], labels[train_idx], c_vector_by_fold[fold_i])

    warm_folds = [rebuild_warm(i, active_order) for i in range(k)]

    failed = False
    timed_out = False
    wall_start = time.time()

    while True:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        fold_gradients = []
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False
        avg_weights_by_fold = []

        for fold_i, (train_idx, test_idx) in enumerate(splits):
            test_features = current_features_by_fold[fold_i][test_idx][:, :n_features + len(active_order)]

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
            avg_weights_by_fold.append(weights)

            predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
            recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(labels[test_idx], predictions)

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
            train_matrix = current_features_by_fold[fold_i][fold_train_idx][:, :n_features + len(active_order)]
            gradient_full = -(labels[fold_train_idx] * dual) @ kernel_matrix_by_fold[fold_i][fold_train_idx, :]
            fold_gradients += [gradient_full]

        if iteration_failed:
            failed = True
            break

        for metric in metrics:
            trajectory[metric] += [sum(iter_metrics[metric]) / k]

        # dopo_colonna: rimuove ORA (prima di scegliere la prossima
        # colonna) le colonne attive con peso medio troppo basso.
        if mode == "dopo_colonna" and active_order:
            avg_w_active = np.mean([w[n_features:] for w in avg_weights_by_fold], axis=0)
            max_w = np.max(np.abs(avg_w_active)) if len(avg_w_active) else 0.0
            keep_mask = np.abs(avg_w_active) >= tau * max_w if max_w > 0 else np.ones(len(active_order), dtype=bool)
            if not keep_mask.all():
                active_order = [idx for idx, keep in zip(active_order, keep_mask) if keep]
                for fold_i in range(k):
                    base_part = current_features_by_fold[fold_i][:, :n_features]
                    extra_part = np.column_stack(
                        [kernel_matrix_by_fold[fold_i][:, idx] for idx in active_order]
                    ) if active_order else np.empty((current_features_by_fold[fold_i].shape[0], 0))
                    current_features_by_fold[fold_i] = np.hstack([base_part, extra_part])
                    warm_folds[fold_i] = rebuild_warm(fold_i, active_order)

        score = rule_score(fold_gradients, RULE_LAMBDA)
        score[selected] = np.inf

        min_value = float(score.min())
        if min_value >= 0:
            break

        index = int(score.argmin())
        selected[index] = True
        active_order.append(index)

        for fold_i in range(k):
            new_column = kernel_matrix_by_fold[fold_i][:, index]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )
            train_idx, _ = splits[fold_i]
            warm_folds[fold_i].add_column(new_column[train_idx])

    # fine_CG: un solo sfoltimento alla fine, poi un refit finale.
    pruned_at_end = False
    if mode == "fine_CG" and not failed and active_order:
        final_weights_by_fold = [wf.weights() for wf in warm_folds]
        avg_w_active = np.mean([w[n_features:] for w in final_weights_by_fold], axis=0)
        max_w = np.max(np.abs(avg_w_active)) if len(avg_w_active) else 0.0
        keep_mask = np.abs(avg_w_active) >= tau * max_w if max_w > 0 else np.ones(len(active_order), dtype=bool)
        if not keep_mask.all():
            pruned_at_end = True
            active_order = [idx for idx, keep in zip(active_order, keep_mask) if keep]
            refit_metrics = {m: [] for m in metrics}
            for fold_i, (train_idx, test_idx) in enumerate(splits):
                base_part = current_features_by_fold[fold_i][:, :n_features]
                extra_part = np.column_stack(
                    [kernel_matrix_by_fold[fold_i][:, idx] for idx in active_order]
                ) if active_order else np.empty((current_features_by_fold[fold_i].shape[0], 0))
                feats = np.hstack([base_part, extra_part])
                w, b, obj, gt, wt, dual = solve_warm_fresh(feats[train_idx], labels[train_idx], c_vector_by_fold[fold_i])
                if w is None:
                    failed = True
                    break
                pred = np.where(feats[test_idx] @ w + b >= 0, 1, -1)
                r, p, a, fp, f1v, ba, mcc = evaluate(labels[test_idx], pred)
                refit_metrics["gurobi_times"] += [gt]
                refit_metrics["wall_times"] += [wt]
                refit_metrics["objectives"] += [obj]
                refit_metrics["recall"] += [r]
                refit_metrics["precision"] += [p]
                refit_metrics["accuracy"] += [a]
                refit_metrics["FPR"] += [fp]
                refit_metrics["f1"] += [f1v]
                refit_metrics["balanced_accuracy"] += [ba]
                refit_metrics["mcc"] += [mcc]
            if not failed:
                for metric in metrics:
                    trajectory[metric] += [sum(refit_metrics[metric]) / k]

    total_wall_time = time.time() - wall_start

    data = {"K_fold": k, "tau": tau, "mode": mode, "C": C, "balanced": balanced}
    data.update(trajectory)
    data["total_wall_time"] = total_wall_time
    data["new_feature_number"] = len(active_order)
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["pruned_at_end"] = pruned_at_end
    data["selected_names"] = [kernel_names[i] for i in active_order]

    return data


def load_reference_bare(name):
    path = REFERENCE_04.format(name=name)
    with open(path) as f:
        d = json.load(f)
    return [r for r in d["svm"] if r["engine"] == "warm_primal"]


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]

    print(f"{name}: carico riferimento bare da 35/04...", flush=True)
    bare_reference = load_reference_bare(name)

    tasks = [
        {"name": name, "k": k, "C": C_FIXED, "balanced": balanced, "tau": tau, "mode": mode, "time_budget": time_budget}
        for k in K_VALUES
        for balanced in BALANCES
        for mode in MODES
        for tau in TAU_VALUES
    ]
    print(f"{name}: {len(tasks)} task (K={K_VALUES}, tau={TAU_VALUES}, mode={MODES}, balanced={BALANCES})", flush=True)

    results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(run_svm_removal)(task) for task in tasks)

    with open(f"rimozione_{name}.json", "w") as f:
        json.dump({"svm_removal": results, "svm_bare_reference": bare_reference}, f)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
