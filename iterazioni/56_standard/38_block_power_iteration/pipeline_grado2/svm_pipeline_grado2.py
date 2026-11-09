"""38/2: pipeline reale con power iteration A BLOCCO (rango r), kernel
fisso grado 2 - evoluzione di 36/11_power_iteration_grado2 (rango 1).
Vedi prossima_iterazione.typ, sezione "Evoluzione proposta: da rango 1
a rango r", e 38/1 (hitrate_grado2, che ha confermato la crescita netta
dell'hit-rate con r: 24.8% -> 80.2% da r=1 a r=5).

Variante "bare" = scansione esaustiva vera (pool completo materializzato
una volta, riferimento di qualita'/tempo). Varianti "pi_r{r}" per
r in R_GRID = power iteration a blocco (Z <- QR(M Z), M mai costruita,
shortlist = unione delle top-k_short coordinate su ciascuna delle r
colonne, candidati = combinazioni AND tra la shortlist). Bare e PI
calcolati nello stesso script/run per confronto diretto - stesso stile
di 37 (mai contro un riferimento vecchio ricalcolato)."""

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

N_JOBS = int(os.environ.get("N_JOBS", "64"))  # server scarico (1 processo in running) al momento del lancio -> soglia 0-30 -> 64 core

SOLVE_TIME_LIMIT = 15
C_FIXED = 1.0
K_VALUES = list(range(2, 11))
BALANCES = [False, True]
RULE_LAMBDA = 3
POWER_ITERATION_STEPS = 20
R_GRID = [1, 2, 3, 4, 5]
VARIANTS = ["bare"] + [f"pi_r{r}" for r in R_GRID]

TASK_TIME_BUDGET = {
    "cancer": 5 * 60,
    "churn": 5 * 60,
    "german": 15 * 60,
    "ionosphere": 5 * 60,
    "sonar": 15 * 60,
}

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
COMMON_METRICS = ["wall_times", "objectives"] + QUALITY_METRICS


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


def build_kernel_names(base_columns):
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, idx_i, idx_j, scale


def build_columns_on_demand(base_features, idx_i, idx_j, scale, indices):
    if len(indices) == 0:
        return np.empty((base_features.shape[0], 0))
    ii, jj, sc = idx_i[indices], idx_j[indices], scale[indices]
    return sc * base_features[:, ii] * base_features[:, jj]


def block_power_iteration_shortlist(X_train, w, n_base, r, k_short, steps=POWER_ITERATION_STEPS):
    """Rango r: sottospazio Z (n_base x r) iterato con ri-ortogonalizzazione
    QR ad ogni passo (mai M costruita per intero, sempre via
    fattorizzazione M Z = X^T (w*(X Z))). r=1 e' la power iteration
    classica di 36/11."""
    rng = np.random.default_rng(25)
    r_eff = min(r, n_base)
    Z = rng.normal(size=(n_base, r_eff))
    Z, _ = np.linalg.qr(Z)
    for _ in range(steps):
        XZ = X_train @ Z
        MZ = X_train.T @ (w[:, None] * XZ)
        norm = np.linalg.norm(MZ)
        if norm < 1e-12:
            break
        Z, _ = np.linalg.qr(MZ)
    union = set()
    for col in range(Z.shape[1]):
        union |= set(np.argsort(-np.abs(Z[:, col]))[:k_short].tolist())
    return union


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


def run_svm_pipeline(task):
    full_start = time.time()  # 56: tempo completo, dall'ingresso (pool e primo solve compresi)
    name = task["name"]
    k = task["k"]
    C = task["C"]
    balanced = task["balanced"]
    variant = task["variant"]
    time_budget = task["time_budget"]
    use_pi = variant != "bare"
    r = int(variant[4:]) if use_pi else None

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    n_base = len(base_columns)
    k_short = max(1, math.ceil(math.sqrt(n_base)))

    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(k_fold_splits(n_negative, n_positive, k))

    kernel_names, idx_i, idx_j, scale = build_kernel_names(base_columns)
    scaled_by_fold = []
    c_vector_by_fold = []
    full_matrix_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled = scaler.transform(raw_base_features)
        scaled_by_fold += [scaled]
        c_vector_by_fold += [per_row_C(labels[train_idx], C, balanced)]
        if not use_pi:
            full_matrix_by_fold += [build_columns_on_demand(scaled, idx_i, idx_j, scale, np.arange(len(kernel_names)))]
        else:
            full_matrix_by_fold += [None]

    n_candidates = len(kernel_names)
    selected = np.zeros(n_candidates, dtype=bool)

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
    wall_start = time.time()

    while int(selected.sum()) <= n_candidates:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        fold_gradients = []
        fold_feature_shortlists = []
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

            if use_pi:
                fold_train_idx, _ = splits[fold_i]
                X_train = scaled_by_fold[fold_i][fold_train_idx]
                w_fold = labels[fold_train_idx] * dual
                shortlist = block_power_iteration_shortlist(X_train, w_fold, n_base, r, k_short)
                fold_feature_shortlists.append(shortlist)

        if iteration_failed:
            failed = True
            break

        for metric in metrics:
            trajectory[metric] += [sum(iter_metrics[metric]) / k]

        if use_pi:
            # AND, non OR - vedi 36/11: coppie con ENTRAMBE le feature
            # nell'unione delle shortlist, mai una sola su due.
            feature_union = set()
            for s in fold_feature_shortlists:
                feature_union |= s
            candidate_mask = np.isin(idx_i, list(feature_union)) & np.isin(idx_j, list(feature_union))
            candidate_idx = np.where(candidate_mask & ~selected)[0]
        else:
            candidate_idx = np.where(~selected)[0]

        if len(candidate_idx) == 0:
            break

        exact_gradients = []
        for fold_i, (train_idx, _) in enumerate(splits):
            dual = warm_folds[fold_i].dual_multiplier()
            if use_pi:
                sub_matrix = build_columns_on_demand(
                    scaled_by_fold[fold_i][train_idx], idx_i, idx_j, scale, candidate_idx
                )
            else:
                sub_matrix = full_matrix_by_fold[fold_i][train_idx][:, candidate_idx]
            grad = -(labels[train_idx] * dual) @ sub_matrix
            exact_gradients.append(grad)

        score_sub = rule_score(exact_gradients, RULE_LAMBDA)
        min_value = float(score_sub.min())
        if min_value >= 0:
            break

        index = int(candidate_idx[int(score_sub.argmin())])
        selected[index] = True

        for fold_i in range(k):
            if use_pi:
                new_column = build_columns_on_demand(scaled_by_fold[fold_i], idx_i, idx_j, scale, [index])[:, 0]
            else:
                new_column = full_matrix_by_fold[fold_i][:, index]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )
            train_idx, _ = splits[fold_i]
            warm_folds[fold_i].add_column(new_column[train_idx])

    total_wall_time = time.time() - full_start

    data = {"K_fold": k, "C": C, "balanced": balanced, "variant": variant, "use_power_iteration": use_pi}
    if use_pi:
        data["r"] = r
        data["k_short"] = k_short
    data.update(trajectory)
    data["total_wall_time"] = total_wall_time
    data["new_feature_number"] = int(selected.sum())
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = [kernel_names[i] for i in range(n_candidates) if selected[i]]

    return data


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]

    tasks = [
        {"name": name, "k": k, "C": C_FIXED, "balanced": balanced, "variant": variant, "time_budget": time_budget}
        for k in K_VALUES
        for balanced in BALANCES
        for variant in VARIANTS
    ]
    print(f"{name}: {len(tasks)} task (K={K_VALUES}, varianti={VARIANTS}, balanced={BALANCES})", flush=True)

    results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(run_svm_pipeline)(task) for task in tasks)

    with open(f"pipeline_grado2_{name}.json", "w") as f:
        json.dump({"svm_results": results, "r_grid": R_GRID}, f)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
