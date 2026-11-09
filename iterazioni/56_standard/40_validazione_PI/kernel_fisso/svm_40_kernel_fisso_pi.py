"""40 (kernel fisso): validazione NESTED e sincera della PI a rango r
contro le baseline, per completare il confronto finale gia' fatto in
35/05_validazione_finale (SVM nostra, SVC_KT, SVC_A, SVC_L). Qui si
rifa' lo STESSO identico schema di 35/05 (K_outer=5, K_inner=5 fisso,
gradi [2,3,4], stessa griglia C a 13 valori, stesso motore di fit
finale solve_primal Method=2/Crossover=0 - "la macchina classica"),
sostituendo SOLO il motore di ricerca interna: al posto della scansione
esaustiva (run_svm_tuned di 35/05) si usa la power iteration a rango r
(36/11-12, 38), r=3 a grado 2 (QR pulito, matrice quadrata) e r=4 a
grado 3/4 (deflazione sequenziale del tensor power method - vedi
prossima_iterazione.typ). Protocollo NESTED apposta (non il diretto
K=2..10 usato in 35-39 per isolare le tecniche) perche' qui l'obiettivo
e' un confronto sincero, held-out, contro le baseline - vedi la
motivazione dell'utente per questa distinzione metodologica.

Riuso vs ricalcolo (stesso schema di 35/05, confermato dall'utente):
- SVC_KT: riusato WHOLESALE da 35/02 (../../35_sistemazione_tesi/
  02_primo_test_nested/{name}/...) - non dipende da quali colonne
  sceglie la SVM.
- SVC_L (svc_primal_same_space) e SVC_A (svc_approx_by_multiplier):
  ricalcolati sulle NUOVE selected_names/n_selected scelte dalla PI
  (dipendono da quali/quante colonne la SVM sceglie), con le stesse
  identiche funzioni di 35/05 - nessuna differenza li'."""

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
from sklearn.kernel_approximation import PolynomialCountSketch
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_JOBS = int(os.environ.get("N_JOBS", "64"))  # aggiornato a runtime in base al carico server (soglie in "informazioni generali") - server: ~/tesi/40_validazione_PI/kernel_fisso/ (percorso piatto, non iterazioni/)

MEMORY_BUDGET_GB = 300
BYTES_PER_FLOAT = 8

SOLVE_TIME_LIMIT = 15
SVC_MAX_ITER = 1_000_000
K_OUTER = 5
K_INNER = 5
DEGREES = [2, 3, 4]
APPROX_MULTIPLIERS = [1, 2, 5, 10, 20, 50]
APPROX_N_COMPONENTS_CAP = 10_000
APPROX_RANDOM_STATE = 25
POWER_ITERATION_STEPS = 20
R_BY_DEGREE = {2: 3, 3: 4, 4: 4}  # punto dolce identificato in 38

Cs = [10.0 ** (e / 2) for e in range(-6, 7)]
BALANCES = [False, True]

RULE_LAMBDA = 3  # scelta di 35/03
ENGINE_NAME = "warm_primal"

TASK_TIME_BUDGET = {
    "cancer": 5 * 60,
    "churn": 5 * 60,
    "german": 15 * 60,
    "ionosphere": 5 * 60,
    "sonar": 15 * 60,
}

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
COMMON_METRICS = ["wall_times"] + ["objectives"] + QUALITY_METRICS

REFERENCE_02 = "../../../35_sistemazione_tesi/02_primo_test_nested/{name}/primo_test_nested_{name}.json"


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


def worst_case(metric):
    return 1.0 if metric == "FPR" else 0.0


def final_value(value, metric=None):
    if isinstance(value, list):
        if not value:
            return worst_case(metric) if metric is not None else 0.0
        return value[-1]
    return value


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


def metrics_dict(recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc):
    return {
        "recall": recall, "precision": precision, "accuracy": accuracy, "FPR": fpr,
        "f1": f1, "balanced_accuracy": balanced_accuracy, "mcc": mcc,
    }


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
    names = []
    for i, combo in enumerate(combos):
        counts = Counter(combo)
        denom = 1
        for c in counts.values():
            denom *= math.factorial(c)
        coeffs[i] = math.sqrt(fact_degree / denom)
        names.append("#".join(
            base_columns[idx].strip() if counts[idx] == 1 else f"{base_columns[idx].strip()}^{counts[idx]}"
            for idx in sorted(counts)
        ))

    return {"degree": degree, "names": names, "combo_indices": combo_indices, "coeffs": coeffs}


def build_columns_on_demand(base_features, kernel_spec, indices):
    """Solo le colonne richieste - mai il pool per intero (motore PI)."""
    if len(indices) == 0:
        return np.empty((base_features.shape[0], 0))
    combo_indices = kernel_spec["combo_indices"][indices]
    coeffs = kernel_spec["coeffs"][indices]
    matrix = np.ones((base_features.shape[0], len(indices)))
    for k in range(combo_indices.shape[1]):
        matrix *= base_features[:, combo_indices[:, k]]
    matrix *= coeffs
    return matrix


def safe_n_jobs(n_samples, n_candidates):
    per_call_gb = n_samples * n_candidates * BYTES_PER_FLOAT * 2 / 1e9
    if per_call_gb <= 0:
        return N_JOBS
    return max(1, min(N_JOBS, int(MEMORY_BUDGET_GB / per_call_gb)))


def solve_primal(train_features, train_labels, c_vector):
    """Fit finale one-shot (Method=2, Crossover=0) - "la macchina
    classica", identica a 35/05."""
    model = gp.Model("SVM_cold_barrier")
    model.setParam("Threads", 1)
    model.setParam("OutputFlag", 0)
    model.setParam("Method", 2)
    model.setParam("Crossover", 0)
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


class WarmFold:
    """Motore warm_primal per la ricerca interna - identico a 35/04-05."""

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


def block_power_iteration_square(X_train, w, n_base, r, k_short, steps=POWER_ITERATION_STEPS, seed=25):
    """Grado 2: matrice quadrata simmetrica, QR pulito - identico a
    38/pipeline_grado2."""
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


def tensor_power_deflation_shortlist(X_train, w, n_base, degree, r, k_short, steps=POWER_ITERATION_STEPS, seed=25):
    """Grado >=3: deflazione sequenziale del tensor power method -
    identico a 38/pipeline_grado34."""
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


def run_svm_tuned_pi(train_raw, train_labels, kernel_spec, inner_splits, C, balanced, time_budget, degree, n_base):
    """Motore di ricerca interna: power iteration a rango r (r da
    R_BY_DEGREE[degree]) al posto della scansione esaustiva di 35/05 -
    tutto il resto (fold condivisi, regola mean_and_std lambda=3,
    motore warm_primal, selected_names condivise) identico."""
    full_start = time.time()  # 56: tempo completo, dall'ingresso (pool e primo solve compresi)
    r = R_BY_DEGREE[degree]
    k_short = max(1, math.ceil(n_base ** (1.0 / degree)))
    k = len(inner_splits)

    scaled_by_fold = []
    c_vector_by_fold = []
    for train_idx, _ in inner_splits:
        scaler = StandardScaler()
        scaler.fit(train_raw[train_idx])
        scaled = scaler.transform(train_raw)
        scaled_by_fold += [scaled]
        c_vector_by_fold += [per_row_C(train_labels[train_idx], C, balanced)]

    kernel_names = kernel_spec["names"]
    n_candidates = len(kernel_names)
    selected = np.zeros(n_candidates, dtype=bool)

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {"C": C, "r": r, "k_short": k_short}
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_by_fold[i].copy() for i in range(k)]

    warm_folds = []
    for i, (train_idx, _) in enumerate(inner_splits):
        warm_folds += [
            WarmFold(current_features_by_fold[i][train_idx], train_labels[train_idx], c_vector_by_fold[i])
        ]

    added = 0
    failed = False
    timed_out = False
    wall_start = time.time()

    while int(selected.sum()) <= n_candidates:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        fold_feature_shortlists = []
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(inner_splits):
            test_features = current_features_by_fold[fold_i][test_idx]
            test_labels = train_labels[test_idx]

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

            fold_train_idx, _ = inner_splits[fold_i]
            X_train = scaled_by_fold[fold_i][fold_train_idx]
            w_fold = train_labels[fold_train_idx] * dual
            if degree == 2:
                shortlist = block_power_iteration_square(X_train, w_fold, n_base, r, k_short)
            else:
                shortlist = tensor_power_deflation_shortlist(X_train, w_fold, n_base, degree, r, k_short)
            fold_feature_shortlists.append(shortlist)

        if iteration_failed:
            failed = True
            break

        for metric in metrics:
            data[metric] += [sum(iter_metrics[metric]) / k]

        feature_union = set()
        for s in fold_feature_shortlists:
            feature_union |= s
        combo_indices = kernel_spec["combo_indices"]
        # AND, non OR - identico a 36/11-12 e 38.
        candidate_mask = np.all(np.isin(combo_indices, list(feature_union)), axis=1)
        candidate_idx = np.where(candidate_mask & ~selected)[0]
        if len(candidate_idx) == 0:
            break

        exact_gradients = []
        for fold_i, (train_idx, _) in enumerate(inner_splits):
            dual = warm_folds[fold_i].dual_multiplier()
            sub_matrix = build_columns_on_demand(scaled_by_fold[fold_i][train_idx], kernel_spec, candidate_idx)
            grad = -(train_labels[train_idx] * dual) @ sub_matrix
            exact_gradients.append(grad)

        score = rule_score(exact_gradients, RULE_LAMBDA)
        min_value = float(score.min())
        if min_value >= 0:
            break

        index = int(candidate_idx[int(score.argmin())])
        selected[index] = True
        added += 1

        for fold_i in range(k):
            new_column = build_columns_on_demand(scaled_by_fold[fold_i], kernel_spec, [index])[:, 0]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )
            train_idx, _ = inner_splits[fold_i]
            warm_folds[fold_i].add_column(new_column[train_idx])

    data["total_wall_time"] = time.time() - full_start
    data["new_feature_number"] = added
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = [kernel_names[i] for i in range(n_candidates) if selected[i]]

    return data


def beats(sv, rc, higher_better):
    return sv > rc if higher_better else sv < rc


def survives(svm_row, svc_row):
    if svm_row.get("failed") or svm_row.get("timed_out"):
        return False
    for metric in QUALITY_METRICS:
        sv = final_value(svm_row[metric], metric)
        rc = svc_row[metric]
        if not beats(sv, rc, higher_is_better(metric)):
            return False
    return True


def total_distance(svm_row, svc_row):
    total = 0.0
    for metric in QUALITY_METRICS:
        higher_better = higher_is_better(metric)
        sv = final_value(svm_row[metric], metric)
        rc = svc_row[metric]
        total += (rc - sv) if higher_better else (sv - rc)
    return total


def choose_combo(svm_rows, svc_by_C):
    survivors = [row for row in svm_rows if survives(row, svc_by_C[row["C"]])]
    if survivors:
        winner = min(survivors, key=lambda row: row["total_wall_time"])
        return survivors, winner, False

    winner = min(svm_rows, key=lambda row: total_distance(row, svc_by_C[row["C"]]))
    return survivors, winner, True


def build_selected_columns(base_features, kernel_spec, selected_idx):
    combo_indices = kernel_spec["combo_indices"][selected_idx]
    coeffs = kernel_spec["coeffs"][selected_idx]
    matrix = np.ones((base_features.shape[0], len(selected_idx)))
    for k in range(combo_indices.shape[1]):
        matrix *= base_features[:, combo_indices[:, k]]
    matrix *= coeffs
    return matrix


def build_selected_features(kernel_spec, selected_names, train_raw, test_raw):
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_scaled = scaler.transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    name_to_idx = {name: i for i, name in enumerate(kernel_spec["names"])}
    selected_idx = [name_to_idx[name] for name in selected_names]

    if selected_idx:
        train_selected = build_selected_columns(train_scaled, kernel_spec, selected_idx)
        test_selected = build_selected_columns(test_scaled, kernel_spec, selected_idx)
        train_features = np.hstack([train_scaled, train_selected])
        test_features = np.hstack([test_scaled, test_selected])
    else:
        train_features, test_features = train_scaled, test_scaled
    return train_features, test_features


def fit_evaluate_svc_primal(train_features, train_labels, test_features, test_labels, C, balanced):
    class_weight = class_weights(train_labels) if balanced else None
    wall_start = time.time()
    model = SVC(kernel="linear", C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)
    model.fit(train_features, train_labels)
    wall_time = time.time() - wall_start

    predictions = model.predict(test_features)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)
    result = metrics_dict(recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc)
    result["total_wall_time"] = wall_time
    result["converged"] = model.fit_status_ == 0
    result["n_features"] = train_features.shape[1]
    return result


def fit_evaluate_svc_approx(train_raw, train_labels, test_raw, test_labels, degree, n_components, C, balanced):
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)
    class_weight = class_weights(train_labels) if balanced else None

    sketch = PolynomialCountSketch(degree=degree, n_components=n_components, random_state=APPROX_RANDOM_STATE)
    wall_start = time.time()
    train_sketched = sketch.fit_transform(train_scaled)
    test_sketched = sketch.transform(test_scaled)

    model = SVC(kernel="linear", C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)
    model.fit(train_sketched, train_labels)
    wall_time = time.time() - wall_start

    predictions = model.predict(test_sketched)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)
    result = metrics_dict(recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc)
    result["total_wall_time"] = wall_time
    result["converged"] = model.fit_status_ == 0
    result["n_components"] = n_components
    return result


def _svc_primal_C_task(kernel_spec, selected_names, train_raw, train_labels, k, balanced, C):
    n_negative = int(np.sum(train_labels == -1))
    n_positive = int(np.sum(train_labels == 1))

    fold_metrics = []
    for inner_train_idx, inner_test_idx in k_fold_splits(n_negative, n_positive, k):
        inner_train_feat, inner_test_feat = build_selected_features(
            kernel_spec, selected_names, train_raw[inner_train_idx], train_raw[inner_test_idx]
        )
        fold_metrics += [
            fit_evaluate_svc_primal(
                inner_train_feat, train_labels[inner_train_idx],
                inner_test_feat, train_labels[inner_test_idx], C, balanced,
            )
        ]

    mcc_mean = sum(m["mcc"] for m in fold_metrics) / k
    return {"C": C, "fold_metrics": fold_metrics, "mcc_mean": mcc_mean}


def _svc_approx_C_task(train_raw, train_labels, k, degree, n_components, balanced, C):
    n_negative = int(np.sum(train_labels == -1))
    n_positive = int(np.sum(train_labels == 1))

    fold_metrics = []
    for inner_train_idx, inner_test_idx in k_fold_splits(n_negative, n_positive, k):
        fold_metrics += [
            fit_evaluate_svc_approx(
                train_raw[inner_train_idx], train_labels[inner_train_idx],
                train_raw[inner_test_idx], train_labels[inner_test_idx],
                degree, n_components, C, balanced,
            )
        ]

    mcc_mean = sum(m["mcc"] for m in fold_metrics) / k
    return {"degree": degree, "n_components": n_components, "C": C, "fold_metrics": fold_metrics, "mcc_mean": mcc_mean}


def search_and_finalize_svc_primal(kernel_spec, selected_names, train_raw, train_labels, test_raw, test_labels, k, balanced):
    grid = Parallel(n_jobs=N_JOBS)(
        delayed(_svc_primal_C_task)(kernel_spec, selected_names, train_raw, train_labels, k, balanced, C)
        for C in Cs
    )
    chosen_C = max(grid, key=lambda row: row["mcc_mean"])["C"]

    train_feat, test_feat = build_selected_features(kernel_spec, selected_names, train_raw, test_raw)
    final = fit_evaluate_svc_primal(train_feat, train_labels, test_feat, test_labels, chosen_C, balanced)
    return {"C_grid": grid, "chosen_C": chosen_C, "final": final}


def search_and_finalize_svc_approx(train_raw, train_labels, test_raw, test_labels, k, balanced, degree, n_selected):
    tasks = []
    for multiplier in APPROX_MULTIPLIERS:
        n_components = min(max(multiplier * n_selected, 1), APPROX_N_COMPONENTS_CAP)
        for C in Cs:
            tasks += [(multiplier, n_components, C)]

    flat = Parallel(n_jobs=N_JOBS)(
        delayed(_svc_approx_C_task)(train_raw, train_labels, k, degree, n_components, balanced, C)
        for multiplier, n_components, C in tasks
    )
    for (multiplier, n_components, C), row in zip(tasks, flat):
        row["multiplier"] = multiplier

    by_multiplier = {}
    for multiplier in APPROX_MULTIPLIERS:
        grid_m = [row for row in flat if row["multiplier"] == multiplier]
        best = max(grid_m, key=lambda row: row["mcc_mean"])
        chosen_C = best["C"]
        n_components = best["n_components"]
        final = fit_evaluate_svc_approx(
            train_raw, train_labels, test_raw, test_labels, degree, n_components, chosen_C, balanced
        )
        by_multiplier[multiplier] = {
            "C_grid": grid_m, "chosen_C": chosen_C, "n_components": n_components, "final": final,
        }

    return by_multiplier


def load_reference_02(name):
    path = REFERENCE_02.format(name=name)
    with open(path) as f:
        return json.load(f)["outer_folds"]


def run_outer_fold(kernel_specs, raw_features, labels, outer_train_idx, outer_test_idx, time_budget, ref_fold, n_base):
    train_raw = raw_features[outer_train_idx]
    train_labels = labels[outer_train_idx]
    test_raw = raw_features[outer_test_idx]
    test_labels = labels[outer_test_idx]

    result = {}
    for balanced in BALANCES:
        variant = "sbilanciata" if balanced else "normale"
        ref_variant = ref_fold[variant]

        svc_kt_by_degree_ref = ref_variant["svc_kt_by_degree"]

        by_degree = {}
        for degree in DEGREES:
            kernel_spec = kernel_specs[degree]

            svc_rows = ref_variant["by_degree"][str(degree)]["svc_kt_deg_selection_grid"]
            svc_by_C = {row["C"]: row for row in svc_rows}

            inner_splits = list(k_fold_splits(
                int(np.sum(train_labels == -1)), int(np.sum(train_labels == 1)), K_INNER
            ))
            n_jobs_pool = safe_n_jobs(len(train_raw) * K_INNER, kernel_spec["combo_indices"].shape[0])
            svm_rows = Parallel(n_jobs=n_jobs_pool)(
                delayed(run_svm_tuned_pi)(train_raw, train_labels, kernel_spec, inner_splits, C, balanced, time_budget, degree, n_base)
                for C in Cs
            )

            survivors, winner, fallback = choose_combo(svm_rows, svc_by_C)
            svm_chosen_C = winner["C"]
            selected_names = winner["selected_names"]
            n_selected = len(selected_names)

            train_feat, test_feat = build_selected_features(kernel_spec, selected_names, train_raw, test_raw)
            c_vector = per_row_C(train_labels, svm_chosen_C, balanced)
            fit_wall_start = time.time()
            weights, bias, objective, gtime, _ = solve_primal(train_feat, train_labels, c_vector)
            fit_wall_time = time.time() - fit_wall_start

            if weights is None:
                final_svm = {"failed": True, "total_wall_time": fit_wall_time}
                for metric in QUALITY_METRICS:
                    final_svm[f"{metric}_final"] = worst_case(metric)
            else:
                predictions = np.where(test_feat @ weights + bias >= 0, 1, -1)
                recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)
                metrics_final = metrics_dict(recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc)
                final_svm = {"failed": False, "total_wall_time": fit_wall_time, "gurobi_time": gtime, "objective": objective}
                for metric in QUALITY_METRICS:
                    final_svm[f"{metric}_final"] = metrics_final[metric]
            final_svm["n_selected_features"] = n_selected
            final_svm["selected_names"] = selected_names
            final_svm["chosen_C"] = svm_chosen_C

            svc_primal_result = search_and_finalize_svc_primal(
                kernel_spec, selected_names, train_raw, train_labels, test_raw, test_labels, K_INNER, balanced
            )
            svc_approx_result = search_and_finalize_svc_approx(
                train_raw, train_labels, test_raw, test_labels, K_INNER, balanced, degree, n_selected
            )

            by_degree[degree] = {
                "svm_chosen_C": svm_chosen_C,
                "n_survivors": len(survivors),
                "n_combos": len(svm_rows),
                "fallback": fallback,
                "n_selected_features": n_selected,
                "svm_selection_grid": svm_rows,
                "svc_kt_deg_selection_grid": svc_rows,
                "svm": final_svm,
                "svc_primal_same_space": svc_primal_result,
                "svc_approx_by_multiplier": svc_approx_result,
            }

        result[variant] = {
            "outer_test_size": len(outer_test_idx),
            "svc_kt_by_degree": svc_kt_by_degree_ref,
            "by_degree": by_degree,
        }

    return result


def compute_summary(outer_results):
    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for metric in ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc", "total_wall_time"]:
            for degree in DEGREES:
                svm_key = f"{metric}_final" if metric != "total_wall_time" else "total_wall_time"
                svm_values = [
                    r[variant]["by_degree"][degree]["svm"][svm_key]
                    for r in outer_results if not r[variant]["by_degree"][degree]["svm"]["failed"]
                ]
                summary[variant][f"svm_deg{degree}_{metric}_mean"] = sum(svm_values) / len(svm_values) if svm_values else None
                summary[variant][f"svm_deg{degree}_{metric}_std"] = float(np.std(svm_values, ddof=1)) if svm_values else None

                svc_primal_values = [
                    r[variant]["by_degree"][degree]["svc_primal_same_space"]["final"][metric]
                    for r in outer_results
                ]
                summary[variant][f"svc_primal_deg{degree}_{metric}_mean"] = sum(svc_primal_values) / len(svc_primal_values)
                summary[variant][f"svc_primal_deg{degree}_{metric}_std"] = float(np.std(svc_primal_values, ddof=1))

                kt_values = [r[variant]["svc_kt_by_degree"][str(degree)]["final"][metric] for r in outer_results]
                summary[variant][f"svc_kt_deg{degree}_{metric}_mean"] = sum(kt_values) / len(kt_values)
                summary[variant][f"svc_kt_deg{degree}_{metric}_std"] = float(np.std(kt_values, ddof=1))

                for multiplier in APPROX_MULTIPLIERS:
                    approx_values = [
                        r[variant]["by_degree"][degree]["svc_approx_by_multiplier"][multiplier]["final"][metric]
                        for r in outer_results
                    ]
                    key = f"svc_approx_deg{degree}_x{multiplier}_{metric}"
                    summary[variant][f"{key}_mean"] = sum(approx_values) / len(approx_values)
                    summary[variant][f"{key}_std"] = float(np.std(approx_values, ddof=1))

        summary[variant]["svm_chosen_Cs_by_degree"] = {
            degree: [r[variant]["by_degree"][degree]["svm_chosen_C"] for r in outer_results]
            for degree in DEGREES
        }
        summary[variant]["fallback_by_degree"] = {
            degree: any(r[variant]["by_degree"][degree]["fallback"] for r in outer_results)
            for degree in DEGREES
        }
        summary[variant]["n_selected_features_by_fold_by_degree"] = {
            degree: [r[variant]["by_degree"][degree]["n_selected_features"] for r in outer_results]
            for degree in DEGREES
        }

    return summary


def checkpoint(name, outer_results, complete):
    summary = compute_summary(outer_results)
    with open(f"validazione_finale_pi_{name}.json", "w") as f:
        json.dump(
            {
                "outer_folds": outer_results,
                "summary": summary,
                "degrees": DEGREES,
                "approx_multipliers": APPROX_MULTIPLIERS,
                "approx_n_components_cap": APPROX_N_COMPONENTS_CAP,
                "rule": "mean_and_std",
                "rule_lambda": RULE_LAMBDA,
                "engine": "power_iteration_rango_r",
                "r_by_degree": R_BY_DEGREE,
                "n_outer_completed": len(outer_results),
                "complete": complete,
            },
            f,
        )


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    n_base = len(base_columns)
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    print(f"{name}: precalcolo pool candidati per grado {DEGREES}...", flush=True)
    kernel_specs = {degree: build_kernel_spec(base_columns, degree) for degree in DEGREES}
    for degree in DEGREES:
        print(f"  grado {degree}: {len(kernel_specs[degree]['names'])} candidati, r={R_BY_DEGREE[degree]}", flush=True)

    print(f"{name}: carico riferimento SVC_KT da 35/02...", flush=True)
    ref_outer_folds = load_reference_02(name)
    if len(ref_outer_folds) != K_OUTER:
        raise RuntimeError(
            f"{name}: 35/02 ha {len(ref_outer_folds)} outer fold, atteso {K_OUTER} - dati incompatibili"
        )

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))

    print(f"{name}: {K_OUTER} outer, {K_INNER} inner (fisso), gradi {DEGREES}, "
          f"regola=mean_and_std lambda={RULE_LAMBDA}, motore=power_iteration_rango_r (r={R_BY_DEGREE}), "
          f"budget {time_budget/60:.0f} min/task", flush=True)

    outer_results = []
    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        print(f"  outer fold {i+1}/{K_OUTER}...", flush=True)
        ref_fold = ref_outer_folds[i]
        if ref_fold["normale"]["outer_test_size"] != len(outer_test_idx):
            raise RuntimeError(
                f"{name}: outer fold {i} disallineato con 35/02 "
                f"({ref_fold['normale']['outer_test_size']} vs {len(outer_test_idx)}) - split non riproducibili"
            )
        outer_results += [
            run_outer_fold(kernel_specs, raw_features, labels, outer_train_idx, outer_test_idx, time_budget, ref_fold, n_base)
        ]
        checkpoint(name, outer_results, complete=(i + 1 == K_OUTER))
        print(f"  outer fold {i+1}/{K_OUTER}: checkpoint scritto", flush=True)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
