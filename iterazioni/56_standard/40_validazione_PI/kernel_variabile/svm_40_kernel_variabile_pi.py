"""40 (kernel variabile): validazione NESTED e sincera della PI
bipartita a rango r contro le baseline, per completare il confronto
gia' fatto con meta_exhaustive/macchina_perfetta (33). Stesso schema
esatto di 33 (K_outer=5, K_inner=5, C su griglia a 13 valori,
lambda=3, MAX_DEGREE praticamente illimitato, motore di fit finale
ColdBarrierCrossoverFit - "la macchina ColdBarrier con crossover",
vedi 14_scelta_motore_fit), sostituendo SOLO il motore di ricerca
interna: al posto di screening+filtro+patience (macchina_perfetta) si
usa la power iteration bipartita a rango r (37, 38). Due varianti
prodotte nello stesso run:
- "pi_singler": rango r fisso per l'intera ladder (r=4, punto dolce
  identificato in 38/6 su dati non-nested - miglior MCC con speedup
  ancora reale su orange).
- "pi_multir": r=3 a grado 2, r=4 da grado 3 in su - la variante
  validata (non-nested) in 39, inclusa qui SOLO se 39 ha dato buoni
  risultati.

Riferimento di selezione: meta_exhaustive, riusato da
final_{name}_motore_migliore.json (33_macchina_perfetta, nessun
ricalcolo) - stesso schema di scelta (survives/total_distance) di
27-33."""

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

N_JOBS = int(os.environ.get("N_JOBS", "48"))  # aggiornato a runtime in base al carico server (soglie in "informazioni generali") - server: ~/tesi/40_validazione_PI/kernel_variabile/

K_OUTER = 5
K_INNER = 5
MAX_DEGREE = 10**9  # praticamente illimitato, come 33 - confronto alla pari
Cs = [10.0 ** (e / 2) for e in range(-6, 7)]
RULE_LAMBDA = 3
BALANCES = [False, True]
POWER_ITERATION_STEPS = 20

PI_VARIANTS = {
    "pi_singler": {"r_grado2": 4, "r_grado_geq3": 4},
    "pi_multir": {"r_grado2": 3, "r_grado_geq3": 4},  # incluso solo se 39 valida bene
}

TASK_TIME_BUDGET = {"churn": 30 * 60, "orange": 30 * 60}

BASELINE_JSON = {
    "churn": "final_churn_motore_migliore.json",
    "orange": "final_orange_motore_migliore.json",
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


def higher_is_better(metric):
    return metric not in ("FPR", "total_wall_time", "objectives")


def final_value(value):
    return value[-1] if isinstance(value, list) else value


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


def record(bucket, weights, bias, objective, gurobi_time, wall_time, test_features, test_labels):
    bucket["gurobi_times"] += [gurobi_time]
    bucket["wall_times"] += [wall_time]
    predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)
    bucket["objectives"] += [objective]
    bucket["recall"] += [recall]
    bucket["precision"] += [precision]
    bucket["accuracy"] += [accuracy]
    bucket["FPR"] += [fpr]
    bucket["f1"] += [f1]
    bucket["balanced_accuracy"] += [balanced_accuracy]
    bucket["mcc"] += [mcc]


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

        self.n_fallbacks = 0
        self.fallback_statuses = []
        wall_start = time.time()
        self._optimize()
        self.last_wall_time = time.time() - wall_start

    def _optimize(self):
        """Simplesso primale (Method=0, warm start). Se Gurobi risponde con
        uno stato non ottimo (5 UNBOUNDED / 12 NUMERIC spuri su colonne di grado
        alto), si azzera il modello e si risolve con la barriera + crossover
        (Method=2), poi si torna al simplesso per i warm start successivi."""
        self.model.optimize()
        if self.model.Status != gp.GRB.OPTIMAL:
            self.n_fallbacks += 1
            self.fallback_statuses.append(int(self.model.Status))
            self.model.reset()
            self.model.setParam("Method", 2)
            self.model.optimize()
            self.model.setParam("Method", 0)

    def add_column(self, values):
        new_w = self.model.addVar(lb=-gp.GRB.INFINITY, name=f"w{len(self.w)}")
        self.model.setObjective(self.model.getObjective() + 0.5 * new_w * new_w, gp.GRB.MINIMIZE)
        for t, constr in enumerate(self.constrs):
            self.model.chgCoeff(constr, new_w, self.train_labels[t] * values[t])
        self.w = self.w + [new_w]

        wall_start = time.time()
        self._optimize()
        self.last_wall_time = time.time() - wall_start

    def ok(self):
        return self.model.Status == gp.GRB.OPTIMAL

    def weights(self):
        return [wi.X for wi in self.w]

    def bias(self):
        return self.b.X

    def dual_multiplier(self):
        return np.array([c.Pi for c in self.constrs])


class ColdBarrierCrossoverFit:
    """Motore del fit finale (Method=2/barrier, Crossover=1), scelto in
    14_scelta_motore_fit - identico a 15-33."""

    def __init__(self, train_features, train_labels, c_vector):
        self.model = gp.Model("SVM_final")
        self.model.setParam("Threads", 1)
        self.model.setParam("OutputFlag", 0)
        self.model.setParam("Method", 2)
        self.model.setParam("Crossover", 1)
        self.model.setParam("LogFile", os.devnull)

        n = train_features.shape[1]
        self.w = list(self.model.addVars(n, lb=-gp.GRB.INFINITY, name="w").values())
        self.b = self.model.addVar(lb=-gp.GRB.INFINITY, name="b")
        slack = self.model.addVars(train_features.shape[0], lb=0.0, name="slack")

        for t, (feature, label) in enumerate(zip(train_features, train_labels)):
            self.model.addConstr(
                label * (gp.quicksum(self.w[j] * feature[j] for j in range(n)) + self.b)
                >= 1 - slack[t]
            )

        self.model.setObjective(
            0.5 * gp.quicksum(wi * wi for wi in self.w)
            + gp.quicksum(
                float(c_vector[t]) * slack[t] for t in range(train_features.shape[0])
            ),
            gp.GRB.MINIMIZE,
        )
        self.model.optimize()

    def ok(self):
        return self.model.Status == gp.GRB.OPTIMAL

    def weights(self):
        return [wi.X for wi in self.w]

    def bias(self):
        return self.b.X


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
    """Firma a 2 valori, identica a 33_macchina_perfetta - usata da
    final_fit_and_evaluate_exhaustive (fit finale, ricostruzione per
    nome, mai in produzione dentro la ricerca PI)."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def build_cross_kernel_matrix(names_a, values_a, names_b, values_b):
    """Firma a 2 valori, identica a 33_macchina_perfetta - usata da
    final_fit_and_evaluate_exhaustive."""
    n_a, n_b = len(names_a), len(names_b)
    names = [
        f"{names_a[i].strip()}#{names_b[j].strip()}" for i in range(n_a) for j in range(n_b)
    ]
    matrix = math.sqrt(2) * (values_a[:, :, None] * values_b[:, None, :]).reshape(
        values_a.shape[0], n_a * n_b
    )
    return names, matrix


def build_kernel_matrix_idx(base_columns, base_features):
    """Come build_kernel_matrix ma ritorna anche idx_i/idx_j - usata
    SOLO dalla ricerca PI (grado 2) per la maschera AND sulla
    shortlist, mai dal fit finale."""
    names, matrix = build_kernel_matrix(base_columns, base_features)
    idx_i, idx_j = np.triu_indices(len(base_columns))
    return names, matrix, idx_i, idx_j


def build_pairs_on_demand_degree2(base_features, idx_i, idx_j):
    if len(idx_i) == 0:
        return np.empty((base_features.shape[0], 0))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    return scale * base_features[:, idx_i] * base_features[:, idx_j]


def build_pairs_on_demand_cross(base_features, survivor_values, idx_i, idx_j):
    if len(idx_i) == 0:
        return np.empty((base_features.shape[0], 0))
    return math.sqrt(2) * base_features[:, idx_i] * survivor_values[:, idx_j]


def column_degree(name):
    return name.count("#") + 1


def scale_column(column, train_idx):
    scaler = StandardScaler()
    scaler.fit(column[train_idx].reshape(-1, 1))
    return scaler.transform(column.reshape(-1, 1)).flatten()


def block_power_iteration_square(X_train, w, n_base, r, k_short, steps=POWER_ITERATION_STEPS, seed=25):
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


def run_bipartite_pi_search(base_columns, raw_base_features, labels, k, C, balanced,
                             r_grado2, r_grado_geq3, max_degree, time_budget, log_tag=""):
    full_start = time.time()  # 56: tempo completo, dall'ingresso (pool e primo solve compresi)
    n_base = len(base_columns)
    splits = list(k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), k))
    k1_short = max(1, math.ceil(math.sqrt(n_base)))

    scaled_base_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled_base_by_fold += [scaler.transform(raw_base_features)]

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {"C": C, "lambda": RULE_LAMBDA, "r_grado2": r_grado2, "r_grado_geq3": r_grado_geq3, "k1_short": k1_short}
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]
    degree1_names = list(base_columns)
    degree1_values_by_fold = [scaled_base_by_fold[i] for i in range(k)]

    selected_names = set()
    selected_order = []

    warm_folds = []
    for i in range(k):
        train_idx, _ = splits[i]
        train_labels_fold = labels[train_idx]
        c_vector = per_row_C(train_labels_fold, C, balanced)
        warm_folds += [WarmFold(current_features_by_fold[i][train_idx], train_labels_fold, c_vector)]

    failed = False
    failure_reason = None
    timed_out = False
    wall_start = time.time()
    degree = 2
    prev_layer_selected_names = None
    prev_layer_selected_values_by_fold = None

    while True:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        r_current = r_grado2 if degree == 2 else r_grado_geq3

        if degree == 2:
            _, _, idx_i, idx_j = build_kernel_matrix_idx(degree1_names, degree1_values_by_fold[0])
            names_full = [
                f"{degree1_names[i].strip()}#{degree1_names[j].strip()}"
                for i, j in zip(idx_i.tolist(), idx_j.tolist())
            ]
        else:
            survivor_names = prev_layer_selected_names
            B = len(survivor_names)
            names_full = [
                f"{degree1_names[i].strip()}#{survivor_names[j].strip()}"
                for i in range(n_base) for j in range(B)
            ]
        n_candidates_layer = len(names_full)

        n_selected_this_layer = 0

        while True:
            if n_candidates_layer == 0:
                break
            if time.time() - wall_start > time_budget:
                timed_out = True
                break

            fold_gradients = [None] * k
            iter_metrics = {metric: [] for metric in metrics}
            iteration_failed = False

            base_union, surv_union = set(), set()
            duals_by_fold = [None] * k
            for fold_i, (train_idx, _) in enumerate(splits):
                warm_fold = warm_folds[fold_i]
                if not warm_fold.ok():
                    iteration_failed = True
                    failure_reason = f"gurobi_status={warm_fold.model.Status} fold_interno={fold_i} grado={degree} n_selezionate={len(selected_order)}"
                    break
                dual = warm_fold.dual_multiplier()
                duals_by_fold[fold_i] = dual
                w_fold = labels[train_idx] * dual
                X_base_train = degree1_values_by_fold[fold_i][train_idx]
                if degree == 2:
                    shortlist = block_power_iteration_square(X_base_train, w_fold, n_base, r_current, k1_short)
                    base_union |= shortlist
                else:
                    Y_surv_train = prev_layer_selected_values_by_fold[fold_i][train_idx]
                    B = Y_surv_train.shape[1]
                    k2_short = max(1, min(B, math.ceil(math.sqrt(B))))
                    base_sl, surv_sl = block_orthogonal_iteration_bipartite(
                        X_base_train, Y_surv_train, w_fold, r_current, k1_short, k2_short
                    )
                    base_union |= base_sl
                    surv_union |= surv_sl
            if iteration_failed:
                failed = True
                break

            if degree == 2:
                base_list = sorted(base_union)
                keep_mask = np.isin(idx_i, base_list) & np.isin(idx_j, base_list)
                keep_positions = np.where(keep_mask)[0]
            else:
                base_list = sorted(base_union)
                surv_list = sorted(surv_union)
                keep_positions = np.array([
                    i * len(prev_layer_selected_names) + j
                    for i in base_list for j in surv_list
                ], dtype=np.intp)

            candidate_positions = [
                p for p in keep_positions.tolist() if names_full[p] not in selected_names
            ]
            if not candidate_positions:
                break

            for fold_i, (train_idx, test_idx) in enumerate(splits):
                test_features = current_features_by_fold[fold_i][test_idx]
                test_labels = labels[test_idx]
                train_labels = labels[train_idx]

                warm_fold = warm_folds[fold_i]
                weights = warm_fold.weights()
                bias = warm_fold.bias()
                objective = warm_fold.model.ObjVal
                gtime = warm_fold.model.Runtime
                wall = warm_fold.last_wall_time
                dual = duals_by_fold[fold_i]

                record(iter_metrics, weights, bias, objective, gtime, wall, test_features, test_labels)

                if degree == 2:
                    cand_i = idx_i[candidate_positions]
                    cand_j = idx_j[candidate_positions]
                    sub_matrix = build_pairs_on_demand_degree2(
                        degree1_values_by_fold[fold_i][train_idx], cand_i, cand_j
                    )
                else:
                    B = len(prev_layer_selected_names)
                    cand_i = np.array([p // B for p in candidate_positions], dtype=np.intp)
                    cand_j = np.array([p % B for p in candidate_positions], dtype=np.intp)
                    sub_matrix = build_pairs_on_demand_cross(
                        degree1_values_by_fold[fold_i][train_idx],
                        prev_layer_selected_values_by_fold[fold_i][train_idx],
                        cand_i, cand_j,
                    )

                full_gradient = -(train_labels * dual) @ sub_matrix
                fold_gradients[fold_i] = full_gradient.tolist()

            for metric in metrics:
                data[metric] += [sum(iter_metrics[metric]) / k]

            stacked = np.stack([np.array(g) for g in fold_gradients], axis=0)
            score = stacked.mean(axis=0) + RULE_LAMBDA * stacked.std(axis=0, ddof=1)
            min_value = float(score.min())
            if min_value >= 0:
                break

            local_index = int(score.argmin())
            full_position = candidate_positions[local_index]
            winning_name = names_full[full_position]

            selected_names.add(winning_name)
            selected_order += [winning_name]

            scaling_failed = False
            for fold_i in range(k):
                if degree == 2:
                    i, j = int(idx_i[full_position]), int(idx_j[full_position])
                    new_column = build_pairs_on_demand_degree2(
                        degree1_values_by_fold[fold_i], np.array([i]), np.array([j])
                    )[:, 0]
                else:
                    B = len(prev_layer_selected_names)
                    i, j = full_position // B, full_position % B
                    new_column = build_pairs_on_demand_cross(
                        degree1_values_by_fold[fold_i],
                        prev_layer_selected_values_by_fold[fold_i],
                        np.array([i]), np.array([j]),
                    )[:, 0]

                train_idx, _ = splits[fold_i]
                try:
                    new_column_scaled = scale_column(new_column, train_idx)
                except ValueError as exc:
                    scaling_failed = True
                    failure_reason = f"scaling ValueError: {exc}"
                    break
                current_features_by_fold[fold_i] = np.hstack(
                    [current_features_by_fold[fold_i], new_column_scaled[:, None]]
                )
                warm_folds[fold_i].add_column(new_column_scaled[train_idx])

            if scaling_failed:
                failed = True
                break

            n_selected_this_layer += 1

        if failed or timed_out:
            break
        if n_selected_this_layer == 0:
            break
        if degree >= max_degree:
            break

        this_layer_names = [name for name in selected_order if column_degree(name) == degree]
        prev_layer_selected_names = this_layer_names
        prev_layer_selected_values_by_fold = [
            current_features_by_fold[fold_i][:, -n_selected_this_layer:] for fold_i in range(k)
        ]
        degree += 1

    data["total_wall_time"] = time.time() - full_start
    data["failed"] = failed
    data["failure_reason"] = failure_reason
    data["n_solver_fallbacks"] = int(sum(wf.n_fallbacks for wf in warm_folds))
    data["solver_fallback_statuses"] = [wf.fallback_statuses for wf in warm_folds]
    data["timed_out"] = timed_out
    data["selected_names"] = selected_order
    data["max_degree_reached"] = max((column_degree(n) for n in selected_order), default=1)
    print(
        f"[40_PI_KV] {log_tag} FATTO max_degree={data['max_degree_reached']}"
        f" n_selected_tot={len(selected_order)} tempo_tot={data['total_wall_time']:.1f}s"
        f" failed={failed} timed_out={timed_out} failure_reason={failure_reason}",
        flush=True,
    )
    return data


def beats(sv, rc, higher_better):
    return sv > rc if higher_better else sv < rc


def survives(svm_row, reference):
    if svm_row.get("failed") or svm_row.get("timed_out"):
        return False
    for metric in QUALITY_METRICS:
        sv = final_value(svm_row[metric])
        rc = reference[metric]
        if not beats(sv, rc, higher_is_better(metric)):
            return False
    return True


def total_distance(svm_row, reference):
    total = 0.0
    for metric in QUALITY_METRICS:
        higher_better = higher_is_better(metric)
        sv = final_value(svm_row[metric])
        rc = reference[metric]
        total += (rc - sv) if higher_better else (sv - rc)
    return total


def choose_combo(svm_rows, reference):
    survivors = [row for row in svm_rows if survives(row, reference)]
    if survivors:
        winner = min(survivors, key=lambda row: row["total_wall_time"])
        return survivors, winner, False

    candidates = [row for row in svm_rows if not row.get("failed") and not row.get("timed_out")]
    if candidates:
        winner = min(candidates, key=lambda row: total_distance(row, reference))
        return survivors, winner, True

    winner = min(svm_rows, key=lambda row: row["C"])
    return survivors, winner, True


def final_fit_and_evaluate_exhaustive(base_columns, train_raw, train_labels, test_raw, test_labels,
                                       selected_names_ordered, C, balanced):
    """Fit finale - identico a 15-33, ricostruisce le colonne per nome a
    partire dalla base, indipendente da come sono state scelte."""
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_base = scaler.transform(train_raw)
    test_base = scaler.transform(test_raw)

    train_features = train_base.copy()
    test_features = test_base.copy()

    train_by_degree = {1: {name: train_base[:, i] for i, name in enumerate(base_columns)}}
    test_by_degree = {1: {name: test_base[:, i] for i, name in enumerate(base_columns)}}

    for name in selected_names_ordered:
        d = column_degree(name)
        if d == 2:
            base_names = list(train_by_degree[1].keys())
            train_vals = np.column_stack([train_by_degree[1][n] for n in base_names])
            test_vals = np.column_stack([test_by_degree[1][n] for n in base_names])
            names_pool, train_pool = build_kernel_matrix(base_names, train_vals)
            _, test_pool = build_kernel_matrix(base_names, test_vals)
        else:
            base_names = list(train_by_degree[1].keys())
            prev_names = list(train_by_degree[d - 1].keys())
            train_base_vals = np.column_stack([train_by_degree[1][n] for n in base_names])
            train_prev_vals = np.column_stack([train_by_degree[d - 1][n] for n in prev_names])
            test_base_vals = np.column_stack([test_by_degree[1][n] for n in base_names])
            test_prev_vals = np.column_stack([test_by_degree[d - 1][n] for n in prev_names])
            names_pool, train_pool = build_cross_kernel_matrix(
                base_names, train_base_vals, prev_names, train_prev_vals
            )
            _, test_pool = build_cross_kernel_matrix(
                base_names, test_base_vals, prev_names, test_prev_vals
            )

        idx = names_pool.index(name)
        train_col = train_pool[:, idx]
        test_col = test_pool[:, idx]

        if not (np.isfinite(train_col).all() and np.isfinite(test_col).all()):
            return None

        column_scaler = StandardScaler()
        column_scaler.fit(train_col.reshape(-1, 1))
        try:
            train_col_scaled = column_scaler.transform(train_col.reshape(-1, 1)).flatten()
            test_col_scaled = column_scaler.transform(test_col.reshape(-1, 1)).flatten()
        except ValueError:
            return None

        train_by_degree.setdefault(d, {})[name] = train_col_scaled
        test_by_degree.setdefault(d, {})[name] = test_col_scaled

        train_features = np.hstack([train_features, train_col_scaled[:, None]])
        test_features = np.hstack([test_features, test_col_scaled[:, None]])

    c_vector = per_row_C(train_labels, C, balanced)
    wall_start = time.time()
    model = ColdBarrierCrossoverFit(train_features, train_labels, c_vector)
    wall_time = time.time() - wall_start

    if not model.ok():
        return None

    weights = model.weights()
    bias = model.bias()
    predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)

    return {
        "recall": recall, "precision": precision, "accuracy": accuracy, "FPR": fpr,
        "f1": f1, "balanced_accuracy": balanced_accuracy, "mcc": mcc,
        "total_wall_time": wall_time, "n_features": train_features.shape[1],
    }


def run_task_tagged(tag, task):
    """Un job della coda = una ricerca (fold, balanced, variante, C). Il
    tag serve a riraggruppare le righe dopo la coda."""
    start = time.time()
    row = run_bipartite_pi_search(
        task["base_columns"], task["raw_features_train"], task["train_labels"], K_INNER,
        task["C"], task["balanced"], task["r_grado2"], task["r_grado_geq3"], MAX_DEGREE,
        task["time_budget"], log_tag=task["log_tag"],
    )
    row["task_wall_time_in_queue"] = time.time() - start
    return tag, row


def variant_key_of(balanced):
    return "sbilanciata" if balanced else "normale"


def build_queue_tasks(base_columns, raw_features, labels, outer_splits, time_budget, variants):
    """Tutti i task indipendenti del dataset in un'unica lista: outer fold
    x balanced x variante x C (130 per 5 outer, 2 balanced, 1 variante,
    13 C). Nessuna dipendenza tra task: la scelta del vincitore avviene
    dopo la coda, raggruppando per tag."""
    tasks = []
    for i, (outer_train_idx, _) in enumerate(outer_splits):
        train_raw = raw_features[outer_train_idx]
        train_labels = labels[outer_train_idx]
        for balanced in BALANCES:
            vk = variant_key_of(balanced)
            for pi_name, r_map in variants.items():
                for C in Cs:
                    task = {
                        "base_columns": base_columns, "raw_features_train": train_raw,
                        "train_labels": train_labels, "C": C, "balanced": balanced,
                        "r_grado2": r_map["r_grado2"], "r_grado_geq3": r_map["r_grado_geq3"],
                        "time_budget": time_budget,
                        "log_tag": f"fold={i + 1} variant={vk} {pi_name} C={C:.4g}",
                    }
                    tasks.append(((i + 1, vk, pi_name), task))
    return tasks


def save_queue_checkpoint(name, buckets, n_total, elapsed):
    """Scrittura atomica (file temporaneo + os.replace) delle righe gia'
    completate della coda: se il run muore, le ricerche finite non si
    perdono."""
    path = f"validazione_finale_pi_{name}_queue.json"
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump({
            "buckets": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in buckets.items()},
            "n_done": sum(len(v) for v in buckets.values()),
            "n_total": n_total,
            "elapsed": elapsed,
            "complete": False,
        }, f)
    os.replace(tmp_path, path)


def run_queue(name, tasks, n_jobs):
    start = time.time()
    buckets = {}
    n_done = 0
    generator = Parallel(n_jobs=n_jobs, verbose=0, return_as="generator_unordered")(
        delayed(run_task_tagged)(tag, task) for tag, task in tasks
    )
    for tag, row in generator:
        row["queue_finish_elapsed"] = time.time() - start
        buckets.setdefault(tag, []).append(row)
        n_done += 1
        save_queue_checkpoint(name, buckets, len(tasks), time.time() - start)
        print(
            f"[40_PI_KV] coda {n_done}/{len(tasks)} fold={tag[0]} variant={tag[1]} {tag[2]}"
            f" C={row['C']:.4g} failed={row.get('failed')} timed_out={row.get('timed_out')}"
            f" t={row['task_wall_time_in_queue']:.0f}s",
            flush=True,
        )
    return buckets, time.time() - start


def finalize_group(base_columns, train_raw, train_labels, test_raw, test_labels,
                   rows, reference, balanced):
    """Dopo la coda, per ogni (fold, balanced, variante): scelta del
    vincitore e fit finale."""
    rows = sorted(rows, key=lambda r: r["C"])
    survivors, winner, fallback = choose_combo(rows, reference)
    final_svm = final_fit_and_evaluate_exhaustive(
        base_columns, train_raw, train_labels, test_raw, test_labels,
        winner["selected_names"], winner["C"], balanced,
    )
    return {
        "svm_selection_grid": rows,
        "n_survivors": len(survivors),
        "fallback": fallback,
        "winner_C": winner["C"],
        "winner_selected_names": winner["selected_names"],
        "winner_max_degree": winner["max_degree_reached"],
        "final_svm": final_svm,
    }


def compute_summary(outer_results, variants):
    summary = {}
    for variant_key in ("normale", "sbilanciata"):
        summary[variant_key] = {}
        for pi_name in variants:
            for metric in QUALITY_METRICS + ["total_wall_time"]:
                values = [
                    r[variant_key][pi_name]["final_svm"][metric]
                    for r in outer_results if r[variant_key][pi_name]["final_svm"] is not None
                ]
                summary[variant_key][f"{pi_name}_{metric}_mean"] = sum(values) / len(values) if values else None
                summary[variant_key][f"{pi_name}_{metric}_std"] = float(np.std(values, ddof=1)) if values else None
    return summary


def write_final(name, outer_results, variants, queue_info):
    summary = compute_summary(outer_results, variants)
    path = f"validazione_finale_pi_{name}.json"
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump({
            "outer_folds": outer_results,
            "summary": summary,
            "pi_variants": {k: v for k, v in variants.items()},
            "rule_lambda": RULE_LAMBDA,
            "engine": "power_iteration_bipartita_rango_r",
            "final_fit_engine": "ColdBarrierCrossoverFit",
            "n_outer_completed": len(outer_results),
            "queue": queue_info,
            "complete": True,
        }, f)
    os.replace(tmp_path, path)


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]
    variants = {"pi_singler": PI_VARIANTS["pi_singler"]}
    if len(sys.argv) > 2 and sys.argv[-2] == "--multir":
        variants["pi_multir"] = PI_VARIANTS["pi_multir"]

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    baseline_path = BASELINE_JSON[name]
    with open(baseline_path) as f:
        baseline_data = json.load(f)
    if len(baseline_data["outer_folds"]) != K_OUTER:
        raise ValueError(
            f"baseline {baseline_path} ha {len(baseline_data['outer_folds'])} outer fold,"
            f" attesi {K_OUTER} - split non allineati"
        )

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))

    tasks = build_queue_tasks(base_columns, raw_features, labels, outer_splits, time_budget, variants)
    print(
        f"{name}: {K_OUTER} outer, {K_INNER} inner (fisso), varianti={list(variants)}, "
        f"Cs={len(Cs)} valori, lambda={RULE_LAMBDA}, MAX_DEGREE={MAX_DEGREE}, "
        f"budget {time_budget/60:.0f} min/task, riferimento=meta_exhaustive ({baseline_path}); "
        f"CODA UNICA: {len(tasks)} task, n_jobs={N_JOBS}",
        flush=True,
    )

    buckets, queue_wall_time = run_queue(name, tasks, N_JOBS)
    print(f"[40_PI_KV] coda finita in {queue_wall_time:.0f}s, scelta vincitori e fit finali", flush=True)

    # Fit finali in parallelo: un job per (fold, balanced, variante).
    final_calls = []
    keys = []
    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        train_raw = raw_features[outer_train_idx]
        train_labels = labels[outer_train_idx]
        test_raw = raw_features[outer_test_idx]
        test_labels = labels[outer_test_idx]
        baseline_fold = baseline_data["outer_folds"][i]
        for balanced in BALANCES:
            vk = variant_key_of(balanced)
            reference = baseline_fold[vk]["meta_exhaustive"]["svm"]
            for pi_name in variants:
                keys.append((i + 1, vk, pi_name))
                final_calls.append(delayed(finalize_group)(
                    base_columns, train_raw, train_labels, test_raw, test_labels,
                    buckets[(i + 1, vk, pi_name)], reference, balanced,
                ))
    finals = Parallel(n_jobs=min(N_JOBS, len(final_calls)))(final_calls)
    finals_by_key = dict(zip(keys, finals))

    outer_results = []
    for i, (_, outer_test_idx) in enumerate(outer_splits):
        result = {"outer_test_size": len(outer_test_idx)}
        for balanced in BALANCES:
            vk = variant_key_of(balanced)
            result[vk] = {}
            for pi_name in variants:
                block = finals_by_key[(i + 1, vk, pi_name)]
                result[vk][pi_name] = block
                final_svm = block["final_svm"]
                print(
                    f"[40_PI_KV] fold={i + 1} variant={vk} {pi_name} FATTO"
                    f" C_scelto={block['winner_C']:.4g} mcc_finale={(final_svm['mcc'] if final_svm else None)}"
                    f" n_selected={len(block['winner_selected_names'])} max_degree={block['winner_max_degree']}",
                    flush=True,
                )
        outer_results.append(result)

    queue_info = {
        "n_tasks": len(tasks), "n_jobs": N_JOBS, "queue_wall_time": queue_wall_time,
        "time_budget_per_task": time_budget,
    }
    write_final(name, outer_results, variants, queue_info)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
