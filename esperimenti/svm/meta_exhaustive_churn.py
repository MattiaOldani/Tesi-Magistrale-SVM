import json
import math
import os
import sys
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from regole_exhaustive import MeanAndStdGradientSR
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


K_OUTER = 5
K_INNER = 5

Cs = [0.1, 0.3162, 1, 3.162, 10, 31.62]
LAMBDAS = [3]
BALANCES = [False, True]

MAX_DEGREE = 10

DEGREES = list(range(3, MAX_DEGREE + 1))

SVC_MAX_ITER = 1_000_000

N_JOBS = int(os.environ.get("N_JOBS", "32"))

DATASET_NOTES = {
    "usps": (
        "usps (ex usps_pca55_4vs9): cifre 4 e 9 di USPS (train+test uniti,"
        " 1673 righe), 256 pixel ridotti a 55 componenti principali via PCA"
        " (fit solo sul sottoinsieme 4vs9, 91.66% varianza spiegata)."
        " Scelto perche' 4vs9 e' la coppia di cifre piu' confusa in"
        " letteratura e USPS e' il dataset storico dove un kernel"
        " polinomiale di grado 3 risultava ottimale (Schoelkopf, Burges,"
        " Vapnik)."
    ),
    "orange": (
        "orange: Orange Telecom Churn Dataset (merge churn-bigml-80 +"
        " churn-bigml-20, 3333 righe). Colonne categoriche (State, Area"
        " code) e binarie (International plan, Voice mail plan) tolte in"
        " prepare_orange.py - restano 15 feature numeriche continue/di"
        " conteggio + label Churn. Scelto perche' uno studio dedicato"
        " (Poyraz et al./PMC, dataset telecom churn affine) riporta grado"
        " polinomiale 3 come ottimo senza SMOTE (95.05% accuracy) e grado"
        " 5 come migliore con SMOTE ENN (97.14% accuracy)."
    ),
    "churn": (
        "churn: dataset telecom churn iraniano (3150 righe, 13 feature"
        " numeriche, nessuna categorica/binaria da togliere), gia' usato"
        " in 05-08 - qui alla sua PRIMA esecuzione con ExhaustiveSearch"
        " (senza limiti di tempo/grado) e col motore del fit finale gia'"
        " corretto (ColdBarrierCrossoverFit) fin dall'inizio, non scoperto"
        " a posteriori come per orange. Scelto per verificare se il"
        " pattern trovato su orange (grado 3 ottimo per una SVC a kernel"
        " puro, saturazione numerica oltre) si ripete su un secondo"
        " dataset telecom churn indipendente - non c'e' una fonte di"
        " letteratura specifica per questo dataset che raccomandi un"
        " grado polinomiale preciso, la verifica e' di robustezza del"
        " fenomeno, non di conferma bibliografica. Sbilanciamento ~5.4:1"
        " (495 churn su 3150), il piu' marcato tra i dataset usati nel"
        " progetto - gia' noto da 06/07 come il caso dove nessuna coppia"
        " (C, lambda) chiudeva il divario con SVC_KT (causa strutturale,"
        " sotto-utilizzo del pool, non i due iperparametri)."
    ),
}

QUALITY_METRICS = [
    "recall",
    "precision",
    "accuracy",
    "FPR",
    "f1",
    "balanced_accuracy",
    "mcc",
]
COMMON_METRICS = [
    "wall_times",
    "objectives",
    "recall",
    "precision",
    "accuracy",
    "FPR",
    "f1",
    "balanced_accuracy",
    "mcc",
]


def load_dataset(name):
    dataset = pd.read_csv(f"INSERISCI_PERCORSO_DATASET/{name}/{name}.csv")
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
    denom = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    mcc = ((TP * TN) - (FP * FN)) / denom if denom else 0
    balanced_accuracy = (recall + (TN / (TN + FP) if (TN + FP) else 0)) / 2

    return recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc


def record(
    bucket, weights, bias, objective, gurobi_time, wall_time, test_features, test_labels
):
    if "gurobi_times" in bucket:
        bucket["gurobi_times"] += [gurobi_time]
    bucket["wall_times"] += [wall_time]

    predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(
        test_labels, predictions
    )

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
            + gp.quicksum(
                float(c_vector[t]) * self.slack[t] for t in range(len(self.constrs))
            ),
            gp.GRB.MINIMIZE,
        )

        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start

    def add_column(self, values):
        new_w = self.model.addVar(lb=-gp.GRB.INFINITY, name=f"w{len(self.w)}")
        self.model.setObjective(
            self.model.getObjective() + 0.5 * new_w * new_w, gp.GRB.MINIMIZE
        )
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


class ColdBarrierCrossoverFit:
    def __init__(self, train_features, train_labels, c_vector):
        self.model = gp.Model("SVM_cold_barrier_crossover")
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
                >= 1 - slack[t],
                name=f"hyperplane_{t}",
            )

        self.model.setObjective(
            0.5 * gp.quicksum(wi * wi for wi in self.w)
            + gp.quicksum(float(c_vector[t]) * slack[t] for t in range(train_features.shape[0])),
            gp.GRB.MINIMIZE,
        )

        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start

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
        f"{names_a[i].strip()}#{names_b[j].strip()}"
        for i in range(n_a)
        for j in range(n_b)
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


def run_svm_selection(
    base_columns,
    raw_base_features,
    labels,
    k,
    C,
    lambda_value,
    balanced,
    rule,
    log_tag="",
):
    full_start = time.time()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(k_fold_splits(n_negative, n_positive, k))

    kernel_names = None
    scaled_base_by_fold = []
    kernel_matrix_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled = scaler.transform(raw_base_features)
        scaled_base_by_fold += [scaled]
        names, matrix = build_kernel_matrix(base_columns, scaled)
        kernel_names = names
        kernel_matrix_by_fold += [matrix]

    n_candidates = len(kernel_names)
    selected = [0 for _ in range(n_candidates)]

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {"C": C, "lambda": lambda_value, "balanced": balanced}
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]

    warm_folds = []
    for i in range(k):
        train_idx, _ = splits[i]
        train_labels_fold = labels[train_idx]
        c_vector = per_row_C(train_labels_fold, C, balanced)
        warm_folds += [
            WarmFold(
                current_features_by_fold[i][train_idx], train_labels_fold, c_vector
            )
        ]

    selected_order = []
    failed = False
    wall_start = time.time()

    while sum(selected) <= len(selected):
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

            record(
                iter_metrics,
                weights,
                bias,
                objective,
                gtime,
                wall,
                test_features,
                test_labels,
            )

            gradient = (
                -(train_labels * dual) @ kernel_matrix_by_fold[fold_i][train_idx, :]
            )
            fold_gradients[fold_i] = gradient.tolist()

        if iteration_failed:
            failed = True
            break

        for metric in metrics:
            data[metric] += [sum(iter_metrics[metric]) / k]

        gradient = rule.get_best_gradient(
            {
                "gradient": fold_gradients,
                "lambda": lambda_value,
                "recall": iter_metrics["recall"],
                "precision": iter_metrics["precision"],
                "accuracy": iter_metrics["accuracy"],
                "FPR": iter_metrics["FPR"],
                "f1": iter_metrics["f1"],
                "objectives": iter_metrics["objectives"],
            }
        )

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
        selected_order += [kernel_names[index]]

        for fold_i in range(k):
            new_column = kernel_matrix_by_fold[fold_i][:, index]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )
            train_idx, _ = splits[fold_i]
            warm_folds[fold_i].add_column(new_column[train_idx])

        if len(selected_order) % 20 == 0:
            print(
                f"[CLASSIC] {log_tag} degree=2 n_selected_tot={len(selected_order)}"
                f" tempo_tot={time.time() - wall_start:.1f}s",
                flush=True,
            )

    data["total_wall_time"] = time.time() - full_start
    data["failed"] = failed
    data["timed_out"] = False
    data["selected_names"] = selected_order
    print(
        f"[CLASSIC] {log_tag} FATTO n_selected_tot={len(selected_order)}"
        f" tempo_tot={data['total_wall_time']:.1f}s failed={failed}",
        flush=True,
    )
    return data


def run_svm_selection_exhaustive(
    base_columns,
    raw_base_features,
    labels,
    k,
    C,
    lambda_value,
    balanced,
    rule,
    log_tag="",
):
    full_start = time.time()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(k_fold_splits(n_negative, n_positive, k))

    scaled_base_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled_base_by_fold += [scaler.transform(raw_base_features)]

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {"C": C, "lambda": lambda_value, "balanced": balanced}
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]
    degree1_names = list(base_columns)
    degree1_values_by_fold = [scaled_base_by_fold[i] for i in range(k)]

    selected_names = set()
    selected_order = []
    round_diagnostics = []
    column_scale_diagnostics = []
    layer_diagnostics = []

    warm_folds = []
    for i in range(k):
        train_idx, _ = splits[i]
        train_labels_fold = labels[train_idx]
        c_vector = per_row_C(train_labels_fold, C, balanced)
        warm_folds += [
            WarmFold(
                current_features_by_fold[i][train_idx], train_labels_fold, c_vector
            )
        ]

    failed = False
    stopped_by_cap = False
    wall_start = time.time()
    degree = 2
    prev_layer_selected_names = None
    prev_layer_selected_values_by_fold = None

    while True:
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
                    degree1_names,
                    degree1_values_by_fold[fold_i],
                    prev_layer_selected_names,
                    prev_layer_selected_values_by_fold[fold_i],
                )

        n_candidates_layer = len(names_full)
        candidate_positions = [
            j for j, name in enumerate(names_full) if name not in selected_names
        ]

        layer_wall_start = time.time()
        n_selected_this_layer = 0

        while True:
            if not candidate_positions:
                break

            finite_mask_local = np.ones(len(candidate_positions), dtype=bool)
            for fold_i in range(k):
                finite_mask_local &= np.isfinite(
                    matrix_by_fold[fold_i][:, candidate_positions]
                ).all(axis=0)
            candidate_positions = [
                p for p, ok in zip(candidate_positions, finite_mask_local) if ok
            ]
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

                record(
                    iter_metrics,
                    weights,
                    bias,
                    objective,
                    gtime,
                    wall,
                    test_features,
                    test_labels,
                )

                full_gradient = (
                    -(train_labels * dual) @ matrix_by_fold[fold_i][train_idx, :]
                )
                fold_gradients[fold_i] = full_gradient[candidate_positions].tolist()

            if iteration_failed:
                failed = True
                break

            for metric in metrics:
                data[metric] += [sum(iter_metrics[metric]) / k]

            gradient = rule.get_best_gradient(
                {
                    "gradient": fold_gradients,
                    "lambda": lambda_value,
                    "recall": iter_metrics["recall"],
                    "precision": iter_metrics["precision"],
                    "accuracy": iter_metrics["accuracy"],
                    "FPR": iter_metrics["FPR"],
                    "f1": iter_metrics["f1"],
                    "objectives": iter_metrics["objectives"],
                }
            )

            n_eligible = sum(1 for g in gradient if g < 0)
            round_diagnostics += [
                {
                    "degree": degree,
                    "n_candidates": len(candidate_positions),
                    "n_eligible": n_eligible,
                }
            ]

            min_value = min(gradient)
            if min_value >= 0:
                break

            local_index = gradient.index(min_value)
            full_index = candidate_positions[local_index]
            winning_name = names_full[full_index]

            selected_names.add(winning_name)
            selected_order += [winning_name]
            candidate_positions.remove(full_index)

            max_abs_before_scaling = 0.0
            scaling_failed = False
            for fold_i in range(k):
                new_column = matrix_by_fold[fold_i][:, full_index]
                train_idx, _ = splits[fold_i]
                max_abs_before_scaling = max(
                    max_abs_before_scaling, float(np.max(np.abs(new_column)))
                )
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

            column_scale_diagnostics += [
                {
                    "name": winning_name,
                    "degree": degree,
                    "max_abs_before_scaling": max_abs_before_scaling,
                }
            ]
            n_selected_this_layer += 1

        layer_diagnostics += [
            {
                "degree": degree,
                "n_candidates": n_candidates_layer,
                "n_selected": n_selected_this_layer,
                "wall_time": time.time() - layer_wall_start,
                "failed": failed,
            }
        ]
        print(
            f"[EXHAUSTIVE] {log_tag} degree={degree} n_candidates={n_candidates_layer}"
            f" n_selected_fase={n_selected_this_layer} n_selected_tot={len(selected_order)}"
            f" tempo_fase={time.time() - layer_wall_start:.1f}s"
            f" tempo_tot={time.time() - wall_start:.1f}s",
            flush=True,
        )

        if failed:
            break
        if n_selected_this_layer == 0:
            break

        stopped_by_cap = degree >= MAX_DEGREE
        if stopped_by_cap:
            break

        prev_layer_selected_names = [
            name for name in selected_order if column_degree(name) == degree
        ]
        prev_layer_selected_values_by_fold = [
            current_features_by_fold[fold_i][:, -n_selected_this_layer:]
            for fold_i in range(k)
        ]
        degree += 1

    data["total_wall_time"] = time.time() - full_start
    data["failed"] = failed
    data["timed_out"] = False
    data["selected_names"] = selected_order
    data["round_diagnostics"] = round_diagnostics
    data["column_scale_diagnostics"] = column_scale_diagnostics
    data["layer_diagnostics"] = layer_diagnostics
    data["max_degree_reached"] = (
        max(column_degree(n) for n in selected_order) if selected_order else 1
    )
    data["stopped_by_degree_cap"] = stopped_by_cap
    print(
        f"[EXHAUSTIVE] {log_tag} FATTO max_degree={data['max_degree_reached']}"
        f" n_selected_tot={len(selected_order)} tempo_tot={data['total_wall_time']:.1f}s"
        f" failed={failed} stopped_by_degree_cap={stopped_by_cap}",
        flush=True,
    )
    return data


def run_svc_selection(raw_base_features, labels, k, C, balanced):
    def quadratic_kernel(X, Y):
        return (X @ Y.T) ** 2

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    data = {
        "C": C,
        "balanced": balanced,
        "recall": [],
        "precision": [],
        "accuracy": [],
        "FPR": [],
        "f1": [],
        "balanced_accuracy": [],
        "mcc": [],
    }

    wall_start = time.time()
    for train_idx, test_idx in k_fold_splits(n_negative, n_positive, k):
        train_features = raw_base_features[train_idx]
        train_labels = labels[train_idx]
        test_features = raw_base_features[test_idx]
        test_labels = labels[test_idx]

        scaler = StandardScaler()
        train_features = scaler.fit_transform(train_features)
        test_features = scaler.transform(test_features)

        class_weight = class_weights(train_labels) if balanced else None
        model = SVC(
            kernel=quadratic_kernel,
            C=C,
            class_weight=class_weight,
            max_iter=SVC_MAX_ITER,
        )
        model.fit(train_features, train_labels)
        predictions = model.predict(test_features)

        recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(
            test_labels, predictions
        )
        data["recall"] += [recall]
        data["precision"] += [precision]
        data["accuracy"] += [accuracy]
        data["FPR"] += [fpr]
        data["f1"] += [f1]
        data["balanced_accuracy"] += [balanced_accuracy]
        data["mcc"] += [mcc]
    data["total_wall_time"] = time.time() - wall_start
    for metric in (
        "recall",
        "precision",
        "accuracy",
        "FPR",
        "f1",
        "balanced_accuracy",
        "mcc",
    ):
        data[metric] = sum(data[metric]) / k

    return data


def poly_kernel(degree):
    def kernel(X, Y):
        return (X @ Y.T) ** degree

    return kernel


def run_svc_poly_selection(raw_base_features, labels, k, C, degree, balanced):
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    data = {
        "C": C,
        "degree": degree,
        "balanced": balanced,
        "recall": [],
        "precision": [],
        "accuracy": [],
        "FPR": [],
        "f1": [],
        "balanced_accuracy": [],
        "mcc": [],
    }

    wall_start = time.time()
    for train_idx, test_idx in k_fold_splits(n_negative, n_positive, k):
        train_features = raw_base_features[train_idx]
        train_labels = labels[train_idx]
        test_features = raw_base_features[test_idx]
        test_labels = labels[test_idx]

        scaler = StandardScaler()
        train_features = scaler.fit_transform(train_features)
        test_features = scaler.transform(test_features)

        class_weight = class_weights(train_labels) if balanced else None
        model = SVC(
            kernel=poly_kernel(degree),
            C=C,
            class_weight=class_weight,
            max_iter=SVC_MAX_ITER,
        )
        model.fit(train_features, train_labels)
        predictions = model.predict(test_features)

        recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(
            test_labels, predictions
        )
        data["recall"] += [recall]
        data["precision"] += [precision]
        data["accuracy"] += [accuracy]
        data["FPR"] += [fpr]
        data["f1"] += [f1]
        data["balanced_accuracy"] += [balanced_accuracy]
        data["mcc"] += [mcc]
    data["total_wall_time"] = time.time() - wall_start
    for metric in (
        "recall",
        "precision",
        "accuracy",
        "FPR",
        "f1",
        "balanced_accuracy",
        "mcc",
    ):
        data[metric] = sum(data[metric]) / k

    return data


def final_svc_poly_and_evaluate(
    train_raw, train_labels, test_raw, test_labels, C, degree, balanced
):
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    class_weight = class_weights(train_labels) if balanced else None
    wall_start = time.time()
    model = SVC(
        kernel=poly_kernel(degree),
        C=C,
        class_weight=class_weight,
        max_iter=SVC_MAX_ITER,
    )
    model.fit(train_scaled, train_labels)
    wall_time = time.time() - wall_start

    predictions = model.predict(test_scaled)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(
        test_labels, predictions
    )
    return {
        "recall": recall,
        "precision": precision,
        "accuracy": accuracy,
        "FPR": fpr,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "total_wall_time": wall_time,
        "C": C,
        "degree": degree,
    }


def beats(sv, rc, higher_better):
    return sv > rc if higher_better else sv < rc


def survives(svm_row, svc_row):
    if svm_row.get("failed") or svm_row.get("timed_out"):
        return False
    for metric in QUALITY_METRICS:
        sv = final_value(svm_row[metric])
        rc = svc_row[metric]
        if not beats(sv, rc, higher_is_better(metric)):
            return False
    return True


def total_distance(svm_row, svc_row):
    total = 0.0
    for metric in QUALITY_METRICS:
        higher_better = higher_is_better(metric)
        sv = final_value(svm_row[metric])
        rc = svc_row[metric]
        total += (rc - sv) if higher_better else (sv - rc)
    return total


def metric_margin(mine, svc):
    return -total_distance(mine, svc)


def choose_combo(svm_rows, svc_by_C):
    survivors = [row for row in svm_rows if survives(row, svc_by_C[row["C"]])]
    if survivors:
        winner = min(survivors, key=lambda row: row["total_wall_time"])
        return survivors, winner, False, False

    candidates = [
        row for row in svm_rows if not row.get("failed") and not row.get("timed_out")
    ]
    if candidates:
        winner = min(
            candidates, key=lambda row: total_distance(row, svc_by_C[row["C"]])
        )
        return survivors, winner, True, False

    dirty_candidates = [row for row in svm_rows if row["mcc"]]
    if dirty_candidates:
        winner = min(
            dirty_candidates, key=lambda row: total_distance(row, svc_by_C[row["C"]])
        )
        return survivors, winner, True, True

    winner = min(svm_rows, key=lambda row: (row["C"], row["lambda"]))
    return survivors, winner, True, True


def combo_summary(rows):
    result = []
    for row in rows:
        degrees = [column_degree(n) for n in row["selected_names"]]
        entry = {
            "C": row["C"],
            "lambda": row["lambda"],
            "n_selected": len(row["selected_names"]),
            "max_degree": max(degrees) if degrees else 1,
            "failed": row["failed"],
            "timed_out": row["timed_out"],
            "total_wall_time": row["total_wall_time"],
            "mcc": row["mcc"][-1] if row["mcc"] else None,
            "selected_names": row["selected_names"],
            "metrics_trajectory": {metric: row[metric] for metric in COMMON_METRICS},
        }
        if "round_diagnostics" in row:
            entry["round_diagnostics"] = row["round_diagnostics"]
        if "column_scale_diagnostics" in row:
            entry["column_scale_diagnostics"] = row["column_scale_diagnostics"]
        if "layer_diagnostics" in row:
            entry["layer_diagnostics"] = row["layer_diagnostics"]
        result += [entry]
    return result


def final_fit_and_evaluate(
    base_columns,
    train_raw,
    train_labels,
    test_raw,
    test_labels,
    selected_names,
    C,
    balanced,
):
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_scaled = scaler.transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    names, train_kernel = build_kernel_matrix(base_columns, train_scaled)
    _, test_kernel = build_kernel_matrix(base_columns, test_scaled)
    name_to_idx = {name: i for i, name in enumerate(names)}
    selected_idx = [name_to_idx[name] for name in selected_names]

    train_features = (
        np.hstack([train_scaled, train_kernel[:, selected_idx]])
        if selected_idx
        else train_scaled
    )
    test_features = (
        np.hstack([test_scaled, test_kernel[:, selected_idx]])
        if selected_idx
        else test_scaled
    )

    c_vector = per_row_C(train_labels, C, balanced)
    wall_start = time.time()
    model = ColdBarrierCrossoverFit(train_features, train_labels, c_vector)
    wall_time = time.time() - wall_start

    if not model.ok():
        return None

    weights = model.weights()
    bias = model.bias()
    predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(
        test_labels, predictions
    )

    return {
        "recall": recall,
        "precision": precision,
        "accuracy": accuracy,
        "FPR": fpr,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "total_wall_time": wall_time,
        "n_features": train_features.shape[1],
    }


def final_fit_and_evaluate_exhaustive(
    base_columns,
    train_raw,
    train_labels,
    test_raw,
    test_labels,
    selected_names_ordered,
    C,
    balanced,
):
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
            train_prev_vals = np.column_stack(
                [train_by_degree[d - 1][n] for n in prev_names]
            )
            test_base_vals = np.column_stack([test_by_degree[1][n] for n in base_names])
            test_prev_vals = np.column_stack(
                [test_by_degree[d - 1][n] for n in prev_names]
            )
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
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(
        test_labels, predictions
    )

    return {
        "recall": recall,
        "precision": precision,
        "accuracy": accuracy,
        "FPR": fpr,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "total_wall_time": wall_time,
        "n_features": train_features.shape[1],
    }


def final_svc_and_evaluate(train_raw, train_labels, test_raw, test_labels, C, balanced):
    def quadratic_kernel(X, Y):
        return (X @ Y.T) ** 2

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    class_weight = class_weights(train_labels) if balanced else None
    wall_start = time.time()
    model = SVC(
        kernel=quadratic_kernel, C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER
    )
    model.fit(train_scaled, train_labels)
    wall_time = time.time() - wall_start

    predictions = model.predict(test_scaled)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(
        test_labels, predictions
    )
    return {
        "recall": recall,
        "precision": precision,
        "accuracy": accuracy,
        "FPR": fpr,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "total_wall_time": wall_time,
        "converged": model.fit_status_ == 0,
    }


def build_new_algo_result(
    rows, winner, survivors, fallback, degenerate, final_svm, final_svc, parallel_wall_time
):
    degrees = [column_degree(n) for n in winner["selected_names"]]
    n_failed = sum(1 for row in rows if row["failed"])
    n_timed_out = sum(1 for row in rows if row["timed_out"])
    selection_wall_time = sum(row["total_wall_time"] for row in rows)
    result = {
        "chosen_C": winner["C"],
        "chosen_lambda": winner["lambda"],
        "n_survivors": len(survivors),
        "n_combos": len(rows),
        "n_combos_failed": n_failed,
        "n_combos_timed_out": n_timed_out,
        "fallback": fallback,
        "degenerate": degenerate,
        "n_selected_features": len(winner["selected_names"]),
        "selected_degrees": degrees,
        "max_degree": max(degrees) if degrees else 1,
        "selection_wall_time": selection_wall_time,
        "parallel_wall_time": parallel_wall_time,
        "winner_full": winner,
        "all_combos": combo_summary(rows),
        "svm": final_svm,
        "svc": final_svc,
        "final_margin_vs_svc": metric_margin(final_svm, final_svc) if final_svm is not None else None,
    }
    if "round_diagnostics" in winner:
        result["winner_round_diagnostics"] = winner["round_diagnostics"]
    if "column_scale_diagnostics" in winner:
        result["winner_column_scale_diagnostics"] = winner["column_scale_diagnostics"]
    if "layer_diagnostics" in winner:
        result["winner_layer_diagnostics"] = winner["layer_diagnostics"]
    return result


def save_checkpoint(name, config, outer_results, in_progress=None):
    with open(f"exhaustive_{name}.json", "w") as f:
        json.dump(
            {
                "config": config,
                "outer_folds": outer_results,
                "in_progress_fold": in_progress,
                "summary": None,
                "complete": False,
            },
            f,
        )


def _tagged(tag, fn, *args, **kwargs):
    return tag, fn(*args, **kwargs)


def run_mixed_parallel_checkpointed(n_jobs, tagged_delayed_calls, on_update):
    start = time.time()
    buckets = {}
    for tag, row in Parallel(n_jobs=n_jobs, verbose=10, return_as="generator_unordered")(
        tagged_delayed_calls
    ):
        row["queue_finish_elapsed"] = time.time() - start
        buckets.setdefault(tag, []).append(row)
        on_update(buckets)
    return buckets


def run_outer_fold(
    base_columns,
    raw_features,
    labels,
    outer_train_idx,
    outer_test_idx,
    rule,
    n_jobs,
    outer_fold_index,
    name,
    config,
    outer_results_so_far,
):
    train_raw = raw_features[outer_train_idx]
    train_labels = labels[outer_train_idx]
    test_raw = raw_features[outer_test_idx]
    test_labels = labels[outer_test_idx]

    in_progress = {"outer_fold_index": outer_fold_index, "variants": {}}

    def checkpoint(variant, key, rows):
        in_progress["variants"].setdefault(variant, {})[key] = rows
        save_checkpoint(name, config, outer_results_so_far, in_progress)

    result = {}
    for balanced in BALANCES:
        variant = "sbilanciata" if balanced else "normale"

        parallel_start = time.time()
        tagged_calls = (
            [
                delayed(_tagged)(
                    "svc", run_svc_selection, train_raw, train_labels, K_INNER, C, balanced
                )
                for C in Cs
            ]
            + [
                delayed(_tagged)(
                    "classic",
                    run_svm_selection,
                    base_columns,
                    train_raw,
                    train_labels,
                    K_INNER,
                    C,
                    lambda_value,
                    balanced,
                    rule,
                    log_tag=f"fold={outer_fold_index} variant={variant} C={C:.4g} lambda={lambda_value}",
                )
                for C in Cs
                for lambda_value in LAMBDAS
            ]
            + [
                delayed(_tagged)(
                    "exhaustive",
                    run_svm_selection_exhaustive,
                    base_columns,
                    train_raw,
                    train_labels,
                    K_INNER,
                    C,
                    lambda_value,
                    balanced,
                    rule,
                    log_tag=f"fold={outer_fold_index} variant={variant} C={C:.4g} lambda={lambda_value}",
                )
                for C in Cs
                for lambda_value in LAMBDAS
            ]
            + [
                delayed(_tagged)(
                    f"svc_poly_{degree}",
                    run_svc_poly_selection,
                    train_raw,
                    train_labels,
                    K_INNER,
                    C,
                    degree,
                    balanced,
                )
                for degree in DEGREES
                for C in Cs
            ]
        )
        buckets = run_mixed_parallel_checkpointed(
            n_jobs,
            tagged_calls,
            lambda buckets, variant=variant: checkpoint(variant, "mixed_buckets", buckets),
        )
        parallel_wall_time = time.time() - parallel_start

        svc_rows = buckets.get("svc", [])
        classic_rows = buckets.get("classic", [])
        exhaustive_rows = buckets.get("exhaustive", [])
        svc_by_C = {row["C"]: row for row in svc_rows}

        svc_parallel_wall_time = max(
            (r["queue_finish_elapsed"] for r in svc_rows), default=0.0
        )
        classic_parallel_wall_time = max(
            (r["queue_finish_elapsed"] for r in classic_rows), default=0.0
        )
        exhaustive_parallel_wall_time = max(
            (r["queue_finish_elapsed"] for r in exhaustive_rows), default=0.0
        )

        classic_survivors, classic_winner, classic_fallback, classic_degenerate = (
            choose_combo(classic_rows, svc_by_C)
        )
        classic_final_svm = final_fit_and_evaluate(
            base_columns,
            train_raw,
            train_labels,
            test_raw,
            test_labels,
            classic_winner["selected_names"],
            classic_winner["C"],
            balanced,
        )
        classic_final_svc = final_svc_and_evaluate(
            train_raw, train_labels, test_raw, test_labels, classic_winner["C"], balanced
        )
        classic_result = build_new_algo_result(
            classic_rows,
            classic_winner,
            classic_survivors,
            classic_fallback,
            classic_degenerate,
            classic_final_svm,
            classic_final_svc,
            classic_parallel_wall_time,
        )

        exh_survivors, exh_winner, exh_fallback, exh_degenerate = choose_combo(
            exhaustive_rows, svc_by_C
        )
        exh_final_svm = final_fit_and_evaluate_exhaustive(
            base_columns,
            train_raw,
            train_labels,
            test_raw,
            test_labels,
            exh_winner["selected_names"],
            exh_winner["C"],
            balanced,
        )
        exh_final_svc = final_svc_and_evaluate(
            train_raw, train_labels, test_raw, test_labels, exh_winner["C"], balanced
        )
        exhaustive_result = build_new_algo_result(
            exhaustive_rows,
            exh_winner,
            exh_survivors,
            exh_fallback,
            exh_degenerate,
            exh_final_svm,
            exh_final_svc,
            exhaustive_parallel_wall_time,
        )

        svc_poly_result = {}
        for degree in DEGREES:
            poly_rows = buckets.get(f"svc_poly_{degree}", [])
            if not poly_rows:
                continue
            best = max(poly_rows, key=lambda r: r["mcc"])
            poly_final = final_svc_poly_and_evaluate(
                train_raw, train_labels, test_raw, test_labels, best["C"], degree, balanced
            )
            print(
                f"[SVC-POLY] fold={outer_fold_index} variant={variant} degree={degree}"
                f" FATTO C_scelto={best['C']:.4g} mcc_finale={poly_final['mcc']:.4f}"
                f" tempo_tot={sum(r['total_wall_time'] for r in poly_rows):.1f}s",
                flush=True,
            )
            svc_poly_result[f"degree_{degree}"] = {
                "grid": poly_rows,
                "chosen_C": best["C"],
                "final": poly_final,
            }

        result[variant] = {
            "outer_test_size": len(outer_test_idx),
            "svc_selection_wall_time": sum(row["total_wall_time"] for row in svc_rows),
            "svc_parallel_wall_time": svc_parallel_wall_time,
            "mixed_queue_wall_time": parallel_wall_time,
            "svc_grid": svc_rows,
            "classic": classic_result,
            "meta_exhaustive": exhaustive_result,
            "svc_poly": svc_poly_result,
        }

    return result


ALGOS = ("classic", "meta_exhaustive")


def main():
    run_wall_start = time.time()
    name = sys.argv[-1]
    rule = MeanAndStdGradientSR("mean_and_std")
    n_jobs = N_JOBS

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))

    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, n_jobs={n_jobs}"
        f" - NESSUN limite di tempo (ne' per combo, ne' per singolo solve Gurobi)"
        f" - si va fino a convergenza naturale o fallimento genuino"
        f" (SVC_MAX_ITER={SVC_MAX_ITER}: valvola di sicurezza del solver,"
        f" non un tetto di onesta' del confronto)",
        flush=True,
    )

    config = {
        "n_jobs": n_jobs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "lambdas": LAMBDAS,
        "max_degree_cap": None,
        "time_limits": None,
        "svc_max_iter": SVC_MAX_ITER,
        "column_scaling": True,
        "algos": list(ALGOS),
        "algorithm_notes": (
            "meta_exhaustive (ex 'Ladder' di 12): grado 2 = base x base"
            " (pool statico, come classic); grado K>=3 = base x (SOLE"
            " colonne di grado K-1 selezionate nella fase precedente),"
            " pool fisso per fase, si avanza di grado solo se la fase"
            " precedente ha selezionato almeno una colonna. NESSUN limite"
            " di tempo in questa iterazione (ne' per combo ne' per singolo"
            " solve): il relatore vuole le metriche di accuratezza vere,"
            " indipendentemente dal tempo."
        ),
        "dataset_notes": DATASET_NOTES.get(name, "nessuna nota specifica per questo dataset"),
    }

    outer_results = []
    checkpoint_path = f"exhaustive_{name}.json"
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path) as f:
            previous = json.load(f)
        outer_results = previous.get("outer_folds", [])
        if outer_results:
            print(
                f"  resume: {len(outer_results)} outer fold gia' completi trovati"
                f" in {checkpoint_path}, riparto da li'",
                flush=True,
            )

    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        if i < len(outer_results):
            continue
        print(f"  outer fold {i + 1}/{K_OUTER}...", flush=True)
        outer_results += [
            run_outer_fold(
                base_columns,
                raw_features,
                labels,
                outer_train_idx,
                outer_test_idx,
                rule,
                n_jobs,
                i + 1,
                name,
                config,
                outer_results,
            )
        ]
        save_checkpoint(name, config, outer_results)

    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for algo in ALGOS:
            summary[variant][algo] = {}
            for metric in [
                "recall",
                "precision",
                "accuracy",
                "FPR",
                "f1",
                "balanced_accuracy",
                "mcc",
                "total_wall_time",
            ]:
                svm_values = [
                    r[variant][algo]["svm"][metric]
                    for r in outer_results
                    if r[variant][algo]["svm"] is not None
                ]
                svc_values = [r[variant][algo]["svc"][metric] for r in outer_results]
                summary[variant][algo][f"svm_{metric}_mean"] = (
                    sum(svm_values) / len(svm_values) if svm_values else None
                )
                summary[variant][algo][f"svm_{metric}_std"] = (
                    float(np.std(svm_values, ddof=1)) if svm_values else None
                )
                summary[variant][algo][f"svc_{metric}_mean"] = (
                    sum(svc_values) / len(svc_values) if svc_values else None
                )
                summary[variant][algo][f"svc_{metric}_std"] = (
                    float(np.std(svc_values, ddof=1)) if svc_values else None
                )
            summary[variant][algo]["chosen_combos"] = [
                (r[variant][algo]["chosen_C"], r[variant][algo]["chosen_lambda"])
                for r in outer_results
            ]
            summary[variant][algo]["any_fallback"] = any(
                r[variant][algo]["fallback"] for r in outer_results
            )
            summary[variant][algo]["n_degenerate_outer_folds"] = sum(
                r[variant][algo]["degenerate"] for r in outer_results
            )
            selection_times = [
                r[variant][algo]["selection_wall_time"] for r in outer_results
            ]
            summary[variant][algo]["selection_wall_time_mean"] = sum(
                selection_times
            ) / len(selection_times)
            summary[variant][algo]["selection_wall_time_std"] = float(
                np.std(selection_times, ddof=1)
            )

            degrees = [r[variant][algo]["max_degree"] for r in outer_results]
            summary[variant][algo]["max_degree_mean"] = sum(degrees) / len(degrees)
            summary[variant][algo]["max_degree_std"] = float(np.std(degrees, ddof=1))

            summary[variant][algo]["n_combos_failed_total"] = sum(
                r[variant][algo]["n_combos_failed"] for r in outer_results
            )
            summary[variant][algo]["n_combos_timed_out_total"] = sum(
                r[variant][algo]["n_combos_timed_out"] for r in outer_results
            )

        svc_selection_times = [
            r[variant]["svc_selection_wall_time"] for r in outer_results
        ]
        summary[variant]["svc_selection_wall_time_mean"] = sum(
            svc_selection_times
        ) / len(svc_selection_times)
        summary[variant]["svc_selection_wall_time_std"] = float(
            np.std(svc_selection_times, ddof=1)
        )

    total_run_wall_time = time.time() - run_wall_start
    summary["total_run_wall_time"] = total_run_wall_time

    with open(f"exhaustive_{name}.json", "w") as f:
        json.dump(
            {
                "config": config,
                "outer_folds": outer_results,
                "summary": summary,
                "complete": True,
            },
            f,
        )

    print(f"FATTO in {total_run_wall_time / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
