"""38/5: diagnostica hit-rate della power iteration bipartita A BLOCCO
(rango r), kernel variabile - evoluzione di 37 (rango 1). Vedi
prossima_iterazione.typ, sezione "Evoluzione proposta: da rango 1 a
rango r" (caso bipartito: SVD troncata a rango r via block orthogonal
iteration, stesso QR pulito del caso a matrice - non tensoriale).

Segue lo STESSO percorso esatto (bare) per ogni round/fase - ad ogni
round si calcola il gradiente completo vero sul pool della fase
corrente (serve comunque per avanzare la selezione), e con GLI STESSI
duali si valuta la shortlist per ciascun r in R_GRID. Grado 2 (base x
base, insieme unico): stesso meccanismo di 38/1 (block power iteration
su matrice quadrata). Grado >=3 (base x sopravvissuti, rettangolare):
block orthogonal iteration bipartita, r coppie (u,v) invece di una
sola."""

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

N_JOBS = 64  # server scarico (1 processo in running) al momento del lancio -> soglia 0-30 -> 64 core

MAX_DEGREE = 10
C_FIXED = 1.0
K_VALUES = list(range(2, 11))
BALANCES = [False, True]
RULE_LAMBDA = 3
POWER_ITERATION_STEPS = 20
R_GRID = [1, 2, 3, 4, 5]

TASK_TIME_BUDGET = {"churn": 30 * 60, "orange": 30 * 60}


def load_dataset(name):
    dataset = pd.read_csv(f"{name}.csv")
    dataset = dataset.sample(frac=1, random_state=25).reset_index(drop=True)
    dataset.sort_values(by=dataset.columns.values[-1], inplace=True)

    columns = dataset.columns.values
    label_column = columns[-1]
    labels = dataset[label_column].to_numpy()
    labels = np.where(labels == labels.min(), -1, 1)

    feature_columns = columns[:-1]
    categorical_columns = [
        c for c in feature_columns if not pd.api.types.is_numeric_dtype(dataset[c])
    ]
    features = dataset[feature_columns]
    if categorical_columns:
        features = pd.get_dummies(features, columns=categorical_columns)

    dataset = features.copy()
    dataset[label_column] = labels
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


def build_kernel_matrix(base_features):
    """Pool completo grado 2 (base x base) - ground truth."""
    idx_i, idx_j = np.triu_indices(base_features.shape[1])
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    return matrix, idx_i, idx_j


def build_cross_kernel_matrix(values_a, values_b):
    """Pool completo base x sopravvissuti - ground truth."""
    n_a, n_b = values_a.shape[1], values_b.shape[1]
    matrix = math.sqrt(2) * (values_a[:, :, None] * values_b[:, None, :]).reshape(
        values_a.shape[0], n_a * n_b
    )
    return matrix


def block_power_iteration_square(X_train, w, n_base, r, k_short, steps=POWER_ITERATION_STEPS, seed=25):
    """Grado 2: identica a 38/1 (matrice quadrata simmetrica, QR
    pulito)."""
    rng = np.random.default_rng(seed)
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


def block_orthogonal_iteration_bipartite(X_base_train, Y_surv_train, w, r, k1_short, k2_short,
                                          steps=POWER_ITERATION_STEPS, seed=25):
    """Grado >=3: SVD troncata a rango r via block orthogonal iteration
    (matrice implicita G = X_base^T diag(w) Y_surv, mai materializzata),
    alternanza U/V. r=1 e' l'orthogonal iteration classica di 37."""
    n, B = X_base_train.shape[1], Y_surv_train.shape[1]
    rng = np.random.default_rng(seed)
    r_eff = min(r, n, B)
    V = rng.normal(size=(B, r_eff))
    V, _ = np.linalg.qr(V)
    U = None
    for _ in range(steps):
        YV = Y_surv_train @ V
        Un = X_base_train.T @ (w[:, None] * YV)
        norm_u = np.linalg.norm(Un)
        if norm_u < 1e-12:
            break
        U, _ = np.linalg.qr(Un)

        XU = X_base_train @ U
        Vn = Y_surv_train.T @ (w[:, None] * XU)
        norm_v = np.linalg.norm(Vn)
        if norm_v < 1e-12:
            break
        V, _ = np.linalg.qr(Vn)

    base_union, surv_union = set(), set()
    if U is not None:
        for col in range(U.shape[1]):
            base_union |= set(np.argsort(-np.abs(U[:, col]))[:k1_short].tolist())
    for col in range(V.shape[1]):
        surv_union |= set(np.argsort(-np.abs(V[:, col]))[:k2_short].tolist())
    return base_union, surv_union


class WarmFold:
    def __init__(self, train_features, train_labels, c_vector):
        self.train_labels = train_labels
        self.model = gp.Model("SVM_warm")
        self.model.setParam("Threads", 1)
        self.model.setParam("OutputFlag", 0)
        self.model.setParam("Method", 0)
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
        self.model.optimize()

    def add_column(self, values):
        new_w = self.model.addVar(lb=-gp.GRB.INFINITY, name=f"w{len(self.w)}")
        self.model.setObjective(self.model.getObjective() + 0.5 * new_w * new_w, gp.GRB.MINIMIZE)
        for t, constr in enumerate(self.constrs):
            self.model.chgCoeff(constr, new_w, self.train_labels[t] * values[t])
        self.w = self.w + [new_w]
        self.model.optimize()

    def ok(self):
        return self.model.Status == gp.GRB.OPTIMAL

    def dual_multiplier(self):
        return np.array([c.Pi for c in self.constrs])


def rule_score(fold_gradients, lambda_value):
    stacked = np.stack(fold_gradients, axis=0)
    return stacked.mean(axis=0) + lambda_value * stacked.std(axis=0, ddof=1)


def scale_column(column, train_idx):
    scaler = StandardScaler()
    scaler.fit(column[train_idx].reshape(-1, 1))
    return scaler.transform(column.reshape(-1, 1)).flatten()


def run_hitrate(task):
    name, k, C, balanced, time_budget = task["name"], task["k"], task["C"], task["balanced"], task["time_budget"]

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    n_base = len(base_columns)
    k1_short = max(1, math.ceil(math.sqrt(n_base)))
    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    splits = list(k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), k))

    scaled_base_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled_base_by_fold += [scaler.transform(raw_base_features)]

    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]
    degree1_values_by_fold = [scaled_base_by_fold[i] for i in range(k)]

    selected_order = []
    stats_by_degree = {}
    failed = False
    timed_out = False
    wall_start = time.time()
    degree = 2
    prev_layer_selected_names_count = None
    prev_layer_selected_values_by_fold = None

    warm_folds = []
    for i in range(k):
        train_idx, _ = splits[i]
        c_vector = per_row_C(labels[train_idx], C, balanced)
        warm_folds += [WarmFold(current_features_by_fold[i][train_idx], labels[train_idx], c_vector)]

    while True:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        if degree == 2:
            idx_i = idx_j = None
            full_matrix_by_fold = [None] * k
            for fold_i in range(k):
                full_matrix_by_fold[fold_i], idx_i, idx_j = build_kernel_matrix(degree1_values_by_fold[fold_i])
            n_candidates_layer = len(idx_i)
        else:
            B = prev_layer_selected_values_by_fold[0].shape[1]
            n_candidates_layer = n_base * B
            full_matrix_by_fold = [None] * k
            for fold_i in range(k):
                full_matrix_by_fold[fold_i] = build_cross_kernel_matrix(
                    degree1_values_by_fold[fold_i], prev_layer_selected_values_by_fold[fold_i]
                )

        stats = {r: {"hits": 0, "ranks": []} for r in R_GRID}
        total_rounds = 0
        n_selected_this_layer = 0
        selected_positions = set()

        while True:
            if n_candidates_layer == 0:
                break
            if time.time() - wall_start > time_budget:
                timed_out = True
                break

            fold_gradients_full = []
            fold_duals = []
            iteration_failed = False
            for fold_i, (train_idx, test_idx) in enumerate(splits):
                warm_fold = warm_folds[fold_i]
                if not warm_fold.ok():
                    iteration_failed = True
                    break
                dual = warm_fold.dual_multiplier()
                fold_duals.append(dual)
                train_labels = labels[train_idx]
                grad_full = -(train_labels * dual) @ full_matrix_by_fold[fold_i][train_idx, :]
                fold_gradients_full.append(grad_full)

            if iteration_failed:
                failed = True
                break

            score_full = rule_score(fold_gradients_full, RULE_LAMBDA)
            score_full_masked = score_full.copy()
            for p in selected_positions:
                score_full_masked[p] = np.inf
            true_min = float(score_full_masked.min())
            if true_min >= 0:
                break
            true_best_position = int(score_full_masked.argmin())
            order_full = np.argsort(score_full_masked)
            rank_of_true = {idx: r for r, idx in enumerate(order_full)}

            total_rounds += 1
            for r in R_GRID:
                base_union, surv_union = set(), set()
                for fold_i, (train_idx, _) in enumerate(splits):
                    X_base_train = degree1_values_by_fold[fold_i][train_idx]
                    w_fold = labels[train_idx] * fold_duals[fold_i]
                    if degree == 2:
                        base_union |= block_power_iteration_square(X_base_train, w_fold, n_base, r, k1_short)
                    else:
                        Y_surv_train = prev_layer_selected_values_by_fold[fold_i][train_idx]
                        B = Y_surv_train.shape[1]
                        k2_short = max(1, min(B, math.ceil(math.sqrt(B))))
                        bsl, ssl = block_orthogonal_iteration_bipartite(
                            X_base_train, Y_surv_train, w_fold, r, k1_short, k2_short
                        )
                        base_union |= bsl
                        surv_union |= ssl

                if degree == 2:
                    base_list = list(base_union)
                    candidate_mask = np.isin(idx_i, base_list) & np.isin(idx_j, base_list)
                    candidate_positions = np.where(candidate_mask)[0]
                else:
                    base_list = sorted(base_union)
                    surv_list = sorted(surv_union)
                    candidate_positions = np.array(
                        [i * B + j for i in base_list for j in surv_list], dtype=np.intp
                    ) if base_list and surv_list else np.array([], dtype=np.intp)
                candidate_positions = np.array(
                    [p for p in candidate_positions.tolist() if p not in selected_positions], dtype=np.intp
                )

                if true_best_position in candidate_positions.tolist():
                    stats[r]["hits"] += 1
                if len(candidate_positions) > 0:
                    score_candidates = score_full_masked[candidate_positions]
                    pi_choice = int(candidate_positions[int(score_candidates.argmin())])
                    stats[r]["ranks"].append(rank_of_true[pi_choice])

            selected_positions.add(true_best_position)
            n_selected_this_layer += 1
            for fold_i in range(k):
                new_column = full_matrix_by_fold[fold_i][:, true_best_position]
                train_idx, _ = splits[fold_i]
                try:
                    new_column_scaled = scale_column(new_column, train_idx)
                except ValueError:
                    iteration_failed = True
                    break
                current_features_by_fold[fold_i] = np.hstack(
                    [current_features_by_fold[fold_i], new_column_scaled[:, None]]
                )
                warm_folds[fold_i].add_column(new_column_scaled[train_idx])
            if iteration_failed:
                failed = True
                break
            selected_order += [f"deg{degree}_{true_best_position}"]

        per_r = {}
        for r in R_GRID:
            h, rk = stats[r]["hits"], stats[r]["ranks"]
            per_r[str(r)] = {
                "hits": h, "hit_rate": h / total_rounds if total_rounds else None,
                "mean_rank": sum(rk) / len(rk) if rk else None,
                "median_rank": sorted(rk)[len(rk) // 2] if rk else None,
            }
        stats_by_degree[degree] = {
            "n_candidates": n_candidates_layer, "n_selected": n_selected_this_layer,
            "total_rounds": total_rounds, "per_r": per_r,
        }
        print(
            f"[38_hitrate_bipartito] {name} K={k} balanced={balanced} degree={degree}"
            f" n_candidates={n_candidates_layer} n_selected={n_selected_this_layer}"
            f" total_rounds={total_rounds} tempo_tot={time.time() - wall_start:.1f}s", flush=True,
        )

        if failed or timed_out:
            break
        if n_selected_this_layer == 0:
            break
        if degree >= MAX_DEGREE:
            break

        prev_layer_selected_values_by_fold = [
            current_features_by_fold[fold_i][:, -n_selected_this_layer:] for fold_i in range(k)
        ]
        degree += 1

    return {
        "K_fold": k, "C": C, "balanced": balanced, "failed": failed, "timed_out": timed_out,
        "k1_short": k1_short, "n_base": n_base, "stats_by_degree": stats_by_degree,
        "max_degree_reached": degree,
    }


def run_task(task):
    return run_hitrate(task)


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]
    tasks = [
        {"name": name, "k": k, "C": C_FIXED, "balanced": balanced, "time_budget": time_budget}
        for k in K_VALUES
        for balanced in BALANCES
    ]
    print(f"{name}: {len(tasks)} task hitrate bipartito rango r (R_GRID={R_GRID})", flush=True)
    results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(run_task)(task) for task in tasks)

    with open(f"hitrate_bipartito_rango_r_{name}.json", "w") as f:
        json.dump({"results": results, "r_grid": R_GRID}, f)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
