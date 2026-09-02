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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Settima iterazione: stima CONGIUNTA di C e lambda della regola
# mean_and_std, non piu' separata come nel primo giro di questa iterazione
# (C=1 fisso). Motivo: lambda pesa std(gradient)/mean(gradient), entrambi
# lineari nei moltiplicatori duali Pi - che scalano con C in modo non
# uniforme (i vincoli al bound scalano ~C, quelli interni no) - quindi il
# lambda ottimo NON e' indipendente da C. Stimarli separatamente (prima C a
# lambda fissato, poi lambda alla C scelta) introdurrebbe un bias
# d'ordine; la griglia congiunta lo evita.
#
# C: stessa griglia half-decade di 06_stima_del_C (T=13, 0.001...1000) - non
# ridotta a T=7 (esponenti interi) perche' quella griglia piu' grezza non
# contiene i C vincenti non interi trovati in 06 (german=0.00316,
# ionosphere=3.16, sonar normale=3.16): li avrebbe persi proprio sui
# dataset dove servono. balanced resta True/False come in 06, stessa
# formula di bilanciamento.
#
# lambda: quarto e ULTIMO giro, si chiude la ricerca qui. 2..10 (terzo
# giro) ha confermato che il bordo si sposta sempre piu' in alto invece di
# chiudersi - 5 combinazioni vincenti su 8 sono finite esattamente su
# lambda=10, il massimo testato (german entrambe le varianti, ionosphere
# normale, sonar entrambe le varianti). Continuare a inseguirlo (10, poi
# 20, poi...) non converge mai su questi dataset: il tie-break sulla
# velocita' spinge sempre verso lambda alto finche' la qualita' non rompe,
# e su german/sonar non si rompe mai nel range testato.
#
# Invece di rincorrere un bordo mobile, si torna a un range piccolo e
# statisticamente interpretabile: lambda in {0,1,2,3}. Motivo: il termine
# "std" nella regola mean_and_std e' calcolato su soli 8 valori (uno per
# fold/configurazione K) - una stima gia' rumorosa di suo con cosi' pochi
# punti. lambda=3 (regola dei 3-sigma, ~99.85% di copertura per una
# normale) e' l'ultimo punto dove il coefficiente ha ancora un significato
# probabilistico pulito ("quante deviazioni standard rare") - oltre, sta
# solo diventando una soglia di stop sempre piu' severa (quasi nessuna
# colonna passa), perdendo il legame con la robustezza tra fold che la
# regola dovrebbe misurare. lambda=0 incluso per completare il range verso
# il basso (nessuna correzione per la varianza tra fold, solo il gradiente
# medio) - mai testato nei giri precedenti di questa iterazione (era pero'
# gia' nel giro grezzo iniziale di 03/04, [0, 0.5, 1, 2]).
#
# Costo: griglia piu' piccola dei due giri precedenti (4 valori di lambda
# invece di 5 o 9) - run piu' leggero, non piu' pesante.
#
# Unico motore rimasto: warm_primal (la scelta finale di 06, robusta su
# tutti i dataset/C testati li').
#
# Totale per dataset: 1 regola x 1 motore x 8 K-fold x 13 C x 2 balanced x
# 4 lambda = 832 task SVM, + 8 K-fold x 13 C x 2 balanced = 208 run SVC_KT
# di riferimento (indipendente da lambda, non ripetuto per ogni valore).

SOLVE_TIME_LIMIT = 15  # secondi, per singolo solve (non per l'intero task)
SVC_MAX_ITER = 1_000_000

TASK_TIME_BUDGET = {
    "cancer": 5 * 60,
    "churn": 5 * 60,
    "german": 15 * 60,
    "ionosphere": 5 * 60,
    "sonar": 15 * 60,
}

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

ENGINES = {"warm_primal": {"kind": "warm"}}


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
    """{+1: peso, -1: peso} secondo la stessa formula di sklearn
    class_weight="balanced" - usata sia per pesare le righe nell'obiettivo
    primale (Gurobi) sia passata esplicitamente a SVC."""
    n = len(labels)
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == -1))
    return {1: n / (2 * n_pos), -1: n / (2 * n_neg)}


def per_row_C(train_labels, C, balanced):
    """Vettore C_t per ogni riga di training - C costante se `balanced`
    e' False, altrimenti C*peso_classe(label_t)."""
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
    """Modello Gurobi persistente per un fold, Method=0 (simplesso
    primale, l'unico con warm-start in Gurobi). Vedi
    06_stima_del_C/svm_stima_C.py per i dettagli - c_vector (C_t per riga,
    vedi per_row_C) e' fissato una volta all'inizializzazione."""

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
    """base_features: (n_rows, n_base), gia' scalate per il fold a cui
    appartiene. Ritorna (names, matrix) con matrix (n_rows, n_candidates),
    colonne in ordine fisso i<=j su base_columns."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def run_svm(configuration):
    name = configuration["name"]
    k = configuration["k"]
    rule = configuration["rule"]
    lambda_value = configuration["lambda"]
    engine = configuration["engine"]
    C = configuration["C"]
    balanced = configuration["balanced"]
    spec = ENGINES[engine]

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

    n_candidates = len(kernel_names)  # type: ignore
    selected = [0 for _ in range(n_candidates)]

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {
        "K_fold": k,
        "engine": engine,
        "rule": rule.get_description(),
        "lambda": lambda_value,
        "C": C,
        "balanced": balanced,
        "feature_initial_number": n_features,
        "kernel_dimension": n_candidates,
        "dataset_dimension": len(dataset),
    }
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

    added = 0
    failed = False
    timed_out = False
    wall_start = time.time()

    while sum(selected) <= len(selected):
        if time.time() - wall_start > TASK_TIME_BUDGET[name]:
            timed_out = True
            break

        fold_gradients = [None] * k
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(splits):
            train_features = current_features_by_fold[fold_i][train_idx]
            train_labels = labels[train_idx]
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
        added += 1

        for fold_i in range(k):
            new_column = kernel_matrix_by_fold[fold_i][:, index]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )

            train_idx, _ = splits[fold_i]
            warm_folds[fold_i].add_column(new_column[train_idx])
    wall_time = time.time() - wall_start

    data["total_wall_time"] = wall_time
    data["new_feature_number"] = added
    data["final_feature_number"] = n_features + added
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["failed_at_added"] = added if (failed or timed_out) else None
    data["selected"] = [i + 1 for i in range(len(selected)) if selected[i] == 1]
    data["selected_names"] = [
        kernel_names[i]  # type: ignore
        for i in range(len(selected))
        if selected[i] == 1
    ]

    return data


def run_svc(configuration):
    """SVC_KT: SVC con vero kernel quadratico, nessuna selezione
    incrementale - riferimento fisso, indipendente da lambda (la regola
    di selezione non lo tocca), stessa C e stesso bilanciamento dei motori
    SVM per lo stesso (K, C, balanced)."""
    name = configuration["name"]
    k = configuration["k"]
    C = configuration["C"]
    balanced = configuration["balanced"]

    def quadratic_kernel(X, Y):
        return (X @ Y.T) ** 2

    dataset = load_dataset(name)
    columns = dataset.columns.values
    labels = dataset[columns[-1]].to_numpy()
    features = dataset[columns[:-1]].to_numpy(dtype=float)

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    data = {
        "K_fold": k,
        "C": C,
        "balanced": balanced,
        "recall": [],
        "precision": [],
        "accuracy": [],
        "FPR": [],
        "f1": [],
        "balanced_accuracy": [],
        "mcc": [],
        "converged": [],
    }

    wall_start = time.time()
    for train_idx, test_idx in k_fold_splits(n_negative, n_positive, k):
        train_features = features[train_idx]
        train_labels = labels[train_idx]
        test_features = features[test_idx]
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
        data["converged"] += [model.fit_status_ == 0]
    wall_time = time.time() - wall_start

    data["total_wall_time"] = wall_time
    for metric in ("recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"):
        data[metric] = sum(data[metric]) / k

    return data


def main():
    name = sys.argv[-1]
    ks = list(range(10, 2, -1))
    Cs = [10.0 ** (e / 2) for e in range(-6, 7)]  # 0.001 ... 1000, T=13
    balances = [False, True]
    lambdas = [0, 1, 2, 3]

    print("time_budget per dataset (minuti):", flush=True)
    for dataset_name, budget in TASK_TIME_BUDGET.items():
        marker = " <-- questo run" if dataset_name == name else ""
        print(f"  {dataset_name}: {budget / 60:.0f} min{marker}", flush=True)

    svm_tasks = [
        {
            "name": name,
            "k": k,
            "rule": MeanAndStdGradientSR("mean_and_std"),
            "lambda": lambda_value,
            "engine": engine,
            "C": C,
            "balanced": balanced,
        }
        for k in ks
        for C in Cs
        for balanced in balances
        for lambda_value in lambdas
        for engine in ENGINES
    ]

    svc_tasks = [
        {"name": name, "k": k, "C": C, "balanced": balanced}
        for k in ks
        for C in Cs
        for balanced in balances
    ]

    svm_results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_svm)(task) for task in svm_tasks
    )
    svc_results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_svc)(task) for task in svc_tasks
    )

    results = {"svm": svm_results, "svc": svc_results}

    with open(f"stima_lambda_{name}.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
