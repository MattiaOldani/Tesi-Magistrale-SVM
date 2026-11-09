"""Sotto-iterazione 35/14: aggiunta di PCA e feature agglomeration (viste
in 23/32) alla macchina meta_exhaustive (ladder a gradi crescenti,
motore nuovo della 14), sul dominio meta-kernel (churn/orange).
Protocollo K=2..10, non nested, C=1 fisso, due varianti - stesso stile
di 35/10-13, tecnica diversa (mai insieme a screening/filtro/stopping/
beam).

4 modalita' (mutualmente esclusive): pca, pca_weighted, agglomeration,
agglomeration_weighted. In tutte e 4, le n_base feature raw vengono
ridotte a k componenti/cluster UNA VOLTA SOLA prima del ciclo di
selezione (non ripetuto per fase) - il "grado 1" della ladder diventa
quelle k componenti invece delle n_base feature originali, poi
ExhaustiveSearch pura (nessun beam/filtro/screening/stopping) come 22.
Le varianti "_weighted" pesano le feature per |corr(feature,label)| sul
train fold PRIMA della riduzione (PCA/agglomeration supervisionata).

Griglia k = 1..n_base-1 (componenti/cluster, stessa di 23/32): churn
n_base=13 -> k 1..12, orange n_base=15 -> k 1..14. Nessun vincitore da
estrarre - solo dati.

Riferimento "meta_exhaustive" (salvato per completezza, nessun vincitore
da estrarre qui): NON ricalcolato - riusa la sezione "summary" di
../../../24_rimozione_colonne/{name}/final_{name}_motore_migliore.json."""

import json
import math
import os
import sys
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rules import MeanAndStdGradientSR
from sklearn.cluster import FeatureAgglomeration
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

N_JOBS = int(os.environ.get("N_JOBS", "32"))  # aggiornato a runtime in base al carico server (soglie in task_motore.typ)

MAX_DEGREE = 10
C_FIXED = 1.0
K_VALUES = list(range(2, 11))
BALANCES = [False, True]
RULE_LAMBDA = 3
RULE = MeanAndStdGradientSR("mean_and_std", "")

REDUCTION_MODES = ["pca", "pca_weighted", "agglomeration", "agglomeration_weighted"]
N_BASE = {"churn": 13, "orange": 15}
REDUCTION_K_GRID = {name: list(range(1, n)) for name, n in N_BASE.items()}  # 1..n_base-1

TASK_TIME_BUDGET = {"churn": 30 * 60, "orange": 30 * 60}

BASELINE_JSON = "../../../24_rimozione_colonne/{name}/final_{name}_motore_migliore.json"

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
COMMON_METRICS = ["wall_times", "objectives"] + QUALITY_METRICS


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

    denom = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    mcc = ((TP * TN) - (FP * FN)) / denom if denom else 0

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
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def build_cross_kernel_matrix(names_a, values_a, names_b, values_b):
    n_a, n_b = len(names_a), len(names_b)
    names = [
        f"{names_a[i].strip()}#{names_b[j].strip()}" for i in range(n_a) for j in range(n_b)
    ]
    matrix = math.sqrt(2) * (values_a[:, :, None] * values_b[:, None, :]).reshape(
        values_a.shape[0], n_a * n_b
    )
    return names, matrix


def column_degree(name):
    return name.count("#") + 1


def scale_column(column, train_idx):
    scaler = StandardScaler()
    scaler.fit(column[train_idx].reshape(-1, 1))
    return scaler.transform(column.reshape(-1, 1)).flatten()


def correlation_weights(scaled_features, train_idx, labels):
    x = scaled_features[train_idx]
    y = labels[train_idx].astype(float)
    x_centered = x - x.mean(axis=0)
    y_centered = y - y.mean()
    num = x_centered.T @ y_centered
    denom = np.sqrt((x_centered ** 2).sum(axis=0)) * np.sqrt((y_centered ** 2).sum())
    denom = np.where(denom == 0, np.inf, denom)
    return np.abs(num / denom)


def fit_pca_fixed_k(weighted_features, train_idx, k):
    pca = PCA(n_components=k, svd_solver="full")
    pca.fit(weighted_features[train_idx])
    values_all = pca.transform(weighted_features)
    explained = float(pca.explained_variance_ratio_.sum())
    return values_all, explained


def fit_agglomeration_fixed_k(weighted_features, train_idx, k):
    agglo = FeatureAgglomeration(n_clusters=k, linkage="ward")
    agglo.fit(weighted_features[train_idx])
    values_all = agglo.transform(weighted_features)
    labels_ = agglo.labels_
    cluster_sizes = [int(np.sum(labels_ == c)) for c in range(k)]
    return values_all, cluster_sizes


def run_svm_selection_reduction(base_columns, raw_base_features, labels, k, C, balanced,
                                 reduction_mode, reduction_k, time_budget, log_tag=""):
    full_start = time.time()  # 56: tempo completo, dall'ingresso (pool e primo solve compresi)
    is_pca = reduction_mode.startswith("pca")
    weighted = reduction_mode.endswith("_weighted")

    splits = list(k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), k))

    scaled_base_by_fold = []
    weighted_base_by_fold = []
    weights_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled_all = scaler.transform(raw_base_features)
        scaled_base_by_fold += [scaled_all]
        if weighted:
            w = correlation_weights(scaled_all, train_idx, labels)
            weighted_base_by_fold += [scaled_all * w]
            weights_by_fold += [w.tolist()]
        else:
            weighted_base_by_fold += [scaled_all]
            weights_by_fold += [None]

    prefix = "PC" if is_pca else "Cluster"
    degree1_names = [f"{prefix}{j + 1}" for j in range(reduction_k)]
    degree1_values_by_fold = []
    reduction_diagnostics_by_fold = []
    for i in range(k):
        train_idx, _ = splits[i]
        if is_pca:
            values_all, diag = fit_pca_fixed_k(weighted_base_by_fold[i], train_idx, reduction_k)
        else:
            values_all, diag = fit_agglomeration_fixed_k(weighted_base_by_fold[i], train_idx, reduction_k)
        scaled_components = np.column_stack(
            [scale_column(values_all[:, j], train_idx) for j in range(reduction_k)]
        )
        degree1_values_by_fold += [scaled_components]
        reduction_diagnostics_by_fold += [diag]

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {
        "K_fold": k, "C": C, "balanced": balanced,
        "reduction_mode": reduction_mode, "reduction_k": reduction_k,
        "reduction_diagnostics_per_fold": reduction_diagnostics_by_fold,
        "correlation_weights_per_fold": weights_by_fold,
    }
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [degree1_values_by_fold[i].copy() for i in range(k)]

    selected_names = set()
    selected_order = []
    layer_diagnostics = []

    warm_folds = []
    for i in range(k):
        train_idx, _ = splits[i]
        train_labels_fold = labels[train_idx]
        c_vector = per_row_C(train_labels_fold, C, balanced)
        warm_folds += [WarmFold(current_features_by_fold[i][train_idx], train_labels_fold, c_vector)]

    failed = False
    timed_out = False
    stopped_by_degree_cap = False
    wall_start = time.time()
    degree = 2
    prev_layer_selected_names = None
    prev_layer_selected_values_by_fold = None

    while True:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        if degree == 2:
            names_full = None
            matrix_by_fold = [None] * k
            for fold_i in range(k):
                names_full, matrix_by_fold[fold_i] = build_kernel_matrix(
                    degree1_names, degree1_values_by_fold[fold_i]
                )
        else:
            names_full = None
            matrix_by_fold = [None] * k
            for fold_i in range(k):
                names_full, matrix_by_fold[fold_i] = build_cross_kernel_matrix(
                    degree1_names, degree1_values_by_fold[fold_i],
                    prev_layer_selected_names, prev_layer_selected_values_by_fold[fold_i],
                )

        n_candidates_layer = len(names_full)
        candidate_positions = [j for j, name in enumerate(names_full) if name not in selected_names]

        layer_wall_start = time.time()
        n_selected_this_layer = 0

        while True:
            if not candidate_positions:
                break
            if time.time() - wall_start > time_budget:
                timed_out = True
                break

            finite_mask_local = np.ones(len(candidate_positions), dtype=bool)
            for fold_i in range(k):
                finite_mask_local &= np.isfinite(matrix_by_fold[fold_i][:, candidate_positions]).all(axis=0)
            candidate_positions = [p for p, ok in zip(candidate_positions, finite_mask_local) if ok]
            if not candidate_positions:
                break

            fold_gradients = [None] * k
            iter_metrics = {metric: [] for metric in metrics}
            iteration_failed = False

            for fold_i, (train_idx, test_idx) in enumerate(splits):
                test_features = current_features_by_fold[fold_i][test_idx]
                test_labels = labels[test_idx]
                train_labels = labels[train_idx]

                warm_fold = warm_folds[fold_i]
                if not warm_fold.ok():
                    iteration_failed = True
                    break
                weights = warm_fold.weights()
                bias = warm_fold.bias()
                objective = warm_fold.model.ObjVal
                gtime = warm_fold.model.Runtime
                wall = warm_fold.last_wall_time
                dual = warm_fold.dual_multiplier()

                record(iter_metrics, weights, bias, objective, gtime, wall, test_features, test_labels)

                full_gradient = -(train_labels * dual) @ matrix_by_fold[fold_i][train_idx, :]
                fold_gradients[fold_i] = full_gradient[candidate_positions].tolist()

            if iteration_failed:
                failed = True
                break

            for metric in metrics:
                data[metric] += [sum(iter_metrics[metric]) / k]

            gradient = RULE.get_best_gradient({"gradient": fold_gradients, "lambda": RULE_LAMBDA})
            min_value = min(gradient)
            if min_value >= 0:
                break

            local_index = gradient.index(min_value)
            full_index = candidate_positions[local_index]
            winning_name = names_full[full_index]

            selected_names.add(winning_name)
            selected_order += [winning_name]
            candidate_positions.remove(full_index)

            scaling_failed = False
            for fold_i in range(k):
                new_column = matrix_by_fold[fold_i][:, full_index]
                train_idx, _ = splits[fold_i]
                try:
                    new_column_scaled = scale_column(new_column, train_idx)
                except ValueError:
                    scaling_failed = True
                    break
                current_features_by_fold[fold_i] = np.hstack(
                    [current_features_by_fold[fold_i], new_column_scaled[:, None]]
                )
                warm_folds[fold_i].add_column(new_column_scaled[train_idx])

            if scaling_failed:
                failed = True
                break

            n_selected_this_layer += 1

        if not failed and n_selected_this_layer > 0 and not all(warm_folds[fold_i].ok() for fold_i in range(k)):
            failed = True

        layer_diagnostics += [{
            "degree": degree, "n_candidates": n_candidates_layer,
            "n_selected": n_selected_this_layer, "wall_time": time.time() - layer_wall_start,
        }]
        print(
            f"[14_PCA_AGGLO] {log_tag} degree={degree} n_candidates={n_candidates_layer}"
            f" n_selected_fase={n_selected_this_layer} n_selected_tot={len(selected_order)}"
            f" tempo_tot={time.time() - wall_start:.1f}s",
            flush=True,
        )

        if failed or timed_out:
            break
        if n_selected_this_layer == 0:
            break

        stopped_by_degree_cap = degree >= MAX_DEGREE
        if stopped_by_degree_cap:
            break

        prev_layer_selected_names = [name for name in selected_order if column_degree(name) == degree]
        prev_layer_selected_values_by_fold = [
            current_features_by_fold[fold_i][:, -n_selected_this_layer:] for fold_i in range(k)
        ]
        degree += 1

    data["total_wall_time"] = time.time() - full_start
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["new_feature_number"] = len(selected_order)
    data["selected_names"] = selected_order
    data["layer_diagnostics"] = layer_diagnostics
    data["max_degree_reached"] = max((column_degree(n) for n in selected_order), default=1)
    data["stopped_by_degree_cap"] = stopped_by_degree_cap
    print(
        f"[14_PCA_AGGLO] {log_tag} FATTO max_degree={data['max_degree_reached']}"
        f" n_selected_tot={len(selected_order)} tempo_tot={data['total_wall_time']:.1f}s"
        f" failed={failed} timed_out={timed_out} stopped_by_degree_cap={stopped_by_degree_cap}",
        flush=True,
    )
    return data


def run_task(task):
    name = task["name"]
    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    log_tag = f"{name} K={task['k']} balanced={task['balanced']} mode={task['reduction_mode']} k={task['reduction_k']}"
    return run_svm_selection_reduction(
        base_columns, raw_base_features, labels, task["k"], task["C"], task["balanced"],
        task["reduction_mode"], task["reduction_k"], task["time_budget"], log_tag=log_tag,
    )


def load_baseline_summary(name):
    path = BASELINE_JSON.format(name=name)
    with open(path) as f:
        d = json.load(f)
    return d["summary"]


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]

    print(f"{name}: carico riferimento baseline meta_exhaustive (24_rimozione_colonne)...", flush=True)
    baseline_summary = load_baseline_summary(name)
    print(f"{name}: baseline caricata", flush=True)

    k_grid = REDUCTION_K_GRID[name]
    tasks = [
        {"name": name, "k": k, "C": C_FIXED, "balanced": balanced,
         "reduction_mode": mode, "reduction_k": rk, "time_budget": time_budget}
        for k in K_VALUES
        for balanced in BALANCES
        for mode in REDUCTION_MODES
        for rk in k_grid
    ]
    print(f"{name}: {len(tasks)} task (K={K_VALUES}, modes={REDUCTION_MODES}, "
          f"reduction_k={k_grid}, balanced={BALANCES})", flush=True)

    results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(run_task)(task) for task in tasks)

    with open(f"pca_agglomeration_{name}.json", "w") as f:
        json.dump({
            "svm_reduction": results,
            "baseline_summary_reference": baseline_summary,
            "reduction_modes": REDUCTION_MODES,
            "reduction_k_grid": k_grid,
        }, f)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
