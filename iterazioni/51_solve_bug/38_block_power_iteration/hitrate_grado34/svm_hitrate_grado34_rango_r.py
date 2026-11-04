"""38/3: diagnostica hit-rate della power iteration TENSORIALE A PIU'
COMPONENTI (rango r via deflazione sequenziale), kernel fisso grado 3 e
4 - evoluzione di 36/12_power_iteration_grado34 (rango 1). Vedi
prossima_iterazione.typ, sezione "Caso grado >=3 (kernel fisso, versione
tensoriale): niente QR pulito, serve deflazione".

A differenza del caso grado 2 (matrice simmetrica, QR pulito - vedi
38/1), qui il gradiente e' un tensore d-lineare e non esiste una
decomposizione ortogonale garantita: si usa il tensor power method con
deflazione sequenziale, verificato su dati sintetici (senza deflazione
le componenti collassano sulla stessa direzione, con deflazione si
separano nettamente - vedi nota). Generalizzazione euristica, non ha le
stesse garanzie del caso a matrice/bipartito.

Stessa struttura diagnostica di 38/1: un solo percorso esatto (bare) per
round e per grado, shortlist valutata per ogni r in R_GRID con gli
stessi duali (nessun ricalcolo del percorso)."""

import json
import math
import os
import sys
import time
from collections import Counter
from itertools import combinations_with_replacement

import gurobipy as gp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

N_JOBS = 64  # server scarico (1 processo in running) al momento del lancio -> soglia 0-30 -> 64 core
SOLVE_TIME_LIMIT = 15
DEGREES = [3, 4]
C_FIXED = 1.0
K_VALUES = list(range(2, 11))
BALANCES = [False, True]
RULE_LAMBDA = 3
POWER_ITERATION_STEPS = 20
R_GRID = [1, 2, 3, 4, 5]

TASK_TIME_BUDGET = {
    "cancer": 10 * 60, "churn": 10 * 60, "german": 20 * 60,
    "ionosphere": 10 * 60, "sonar": 20 * 60,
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


def build_kernel_spec(base_columns, degree):
    n_base = len(base_columns)
    combos = list(combinations_with_replacement(range(n_base), degree))
    combo_indices = np.array(combos, dtype=np.intp)

    fact_degree = math.factorial(degree)
    coeffs = np.empty(len(combos))
    for i, combo in enumerate(combos):
        counts = Counter(combo)
        denom = 1
        for c in counts.values():
            denom *= math.factorial(c)
        coeffs[i] = math.sqrt(fact_degree / denom)

    return {"degree": degree, "combo_indices": combo_indices, "coeffs": coeffs}


def build_kernel_matrix(base_features, kernel_spec):
    combo_indices = kernel_spec["combo_indices"]
    matrix = np.ones((base_features.shape[0], combo_indices.shape[0]))
    for k in range(combo_indices.shape[1]):
        matrix *= base_features[:, combo_indices[:, k]]
    matrix *= kernel_spec["coeffs"]
    return matrix


def tensor_power_deflation_shortlist(X_train, w, n_base, degree, r, k_short, steps=POWER_ITERATION_STEPS, seed=25):
    """Rango r via deflazione sequenziale del tensor power method (vedi
    prossima_iterazione.typ). r=1 e' il metodo classico di 36/12."""
    r_eff = min(r, n_base)
    zs, lambdas = [], []
    for comp in range(r_eff):
        rng = np.random.default_rng(seed + comp)
        z = rng.normal(size=n_base)
        for zp in zs:
            z -= (z @ zp) * zp
        norm0 = np.linalg.norm(z)
        if norm0 < 1e-12:
            break
        z /= norm0
        for _ in range(steps):
            Xz = X_train @ z
            Xz_pow = np.sign(Xz) * (np.abs(Xz) ** (degree - 1)) if degree % 2 == 0 else Xz ** (degree - 1)
            z_new = X_train.T @ (w * Xz_pow)
            for zp, lam in zip(zs, lambdas):
                z_new -= lam * ((zp @ z) ** (degree - 1)) * zp
            norm = np.linalg.norm(z_new)
            if norm < 1e-12:
                break
            z = z_new / norm
        Xz = X_train @ z
        lam = float(np.sum(w * (Xz ** degree)))
        zs.append(z)
        lambdas.append(lam)

    union = set()
    for z in zs:
        union |= set(np.argsort(-np.abs(z))[:k_short].tolist())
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
                label * (gp.quicksum(self.w[j] * feature[j] for j in range(n)) + self.b) >= 1 - self.slack[t],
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


def run_hitrate_one_degree(name, degree, k, C, balanced, time_budget, n_base, kernel_spec):
    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    splits = list(k_fold_splits(n_negative, n_positive, k))
    k_short = max(1, math.ceil(n_base ** (1.0 / degree)))

    scaled_by_fold, kernel_matrix_by_fold, c_vector_by_fold = [], [], []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled = scaler.transform(raw_base_features)
        scaled_by_fold += [scaled]
        kernel_matrix_by_fold += [build_kernel_matrix(scaled, kernel_spec)]
        c_vector_by_fold += [per_row_C(labels[train_idx], C, balanced)]

    combo_indices = kernel_spec["combo_indices"]
    n_candidates = combo_indices.shape[0]
    selected = np.zeros(n_candidates, dtype=bool)
    current_features_by_fold = [scaled_by_fold[i].copy() for i in range(k)]
    warm_folds = [
        WarmFold(current_features_by_fold[i][splits[i][0]], labels[splits[i][0]], c_vector_by_fold[i])
        for i in range(k)
    ]

    stats = {r: {"hits": 0, "ranks": []} for r in R_GRID}
    total_rounds = 0
    failed = False
    wall_start = time.time()

    while int(selected.sum()) <= n_candidates:
        if time.time() - wall_start > time_budget:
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
            grad_full = -(labels[train_idx] * dual) @ kernel_matrix_by_fold[fold_i][train_idx, :]
            fold_gradients_full.append(grad_full)

        if iteration_failed:
            failed = True
            break

        score_full = rule_score(fold_gradients_full, RULE_LAMBDA)
        score_full_masked = score_full.copy()
        score_full_masked[selected] = np.inf
        true_min = float(score_full_masked.min())
        if true_min >= 0:
            break
        true_best_index = int(score_full_masked.argmin())
        order_full = np.argsort(score_full_masked)
        rank_of_true = {idx: r for r, idx in enumerate(order_full)}

        total_rounds += 1
        for r in R_GRID:
            base_union = set()
            for fold_i, (train_idx, _) in enumerate(splits):
                X_train = scaled_by_fold[fold_i][train_idx]
                w_fold = labels[train_idx] * fold_duals[fold_i]
                base_union |= tensor_power_deflation_shortlist(X_train, w_fold, n_base, degree, r, k_short)
            base_list = list(base_union)
            candidate_mask = np.all(np.isin(combo_indices, base_list), axis=1) & ~selected
            candidate_idx = np.where(candidate_mask)[0]

            if true_best_index in candidate_idx:
                stats[r]["hits"] += 1
            if len(candidate_idx) > 0:
                score_candidates = score_full_masked[candidate_idx]
                pi_choice = int(candidate_idx[int(score_candidates.argmin())])
                stats[r]["ranks"].append(rank_of_true[pi_choice])

        selected[true_best_index] = True
        for fold_i in range(k):
            new_column = kernel_matrix_by_fold[fold_i][:, true_best_index]
            current_features_by_fold[fold_i] = np.hstack([current_features_by_fold[fold_i], new_column[:, None]])
            train_idx, _ = splits[fold_i]
            warm_folds[fold_i].add_column(new_column[train_idx])

    per_r = {}
    for r in R_GRID:
        h, rk = stats[r]["hits"], stats[r]["ranks"]
        per_r[str(r)] = {
            "hits": h,
            "hit_rate": h / total_rounds if total_rounds else None,
            "mean_rank": sum(rk) / len(rk) if rk else None,
            "median_rank": sorted(rk)[len(rk) // 2] if rk else None,
        }

    return {
        "degree": degree, "K_fold": k, "C": C, "balanced": balanced, "failed": failed,
        "total_rounds": total_rounds, "k_short": k_short, "n_candidates": n_candidates,
        "per_r": per_r,
    }


def run_task(task):
    return run_hitrate_one_degree(
        task["name"], task["degree"], task["k"], task["C"], task["balanced"],
        task["time_budget"], task["n_base"], task["kernel_spec"],
    )


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    n_base = len(base_columns)

    all_results = {}
    for degree in DEGREES:
        print(f"{name}: precalcolo pool grado {degree}...", flush=True)
        kernel_spec = build_kernel_spec(base_columns, degree)
        print(f"{name}: grado {degree}, {kernel_spec['combo_indices'].shape[0]} candidati", flush=True)

        tasks = [
            {"name": name, "degree": degree, "k": k, "C": C_FIXED, "balanced": balanced,
             "time_budget": time_budget, "n_base": n_base, "kernel_spec": kernel_spec}
            for k in K_VALUES
            for balanced in BALANCES
        ]
        print(f"{name} grado {degree}: {len(tasks)} task hitrate rango r", flush=True)
        results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(run_task)(task) for task in tasks)
        all_results[degree] = results

    with open(f"hitrate_grado34_rango_r_{name}.json", "w") as f:
        json.dump({"by_degree": all_results, "degrees": DEGREES, "r_grid": R_GRID}, f)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
