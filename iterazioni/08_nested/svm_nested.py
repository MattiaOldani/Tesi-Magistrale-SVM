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

# Ottava iterazione: nested CV, per validare onestamente il confronto SVM
# vs SVC_KT dopo che regola (mean_and_std), motore (warm_primal), C e
# lambda sono stati tutti fissati/stimati (03-07). Motivo: 06/07 scelgono
# la combinazione (C, lambda) che va meglio SUGLI STESSI fold usati poi
# per riportare quanto va bene - stesso dato usato per scegliere e per
# valutare, bias ottimistico (winner's curse, tanto piu' forte quante piu'
# combinazioni si confrontano - fino a 117 (C x lambda) per variante nei
# giri esplorativi di 07, 52 nella griglia finale usata qui). Il nested separa i due
# ruoli: K_OUTER fold mai toccati dalla selezione danno la stima onesta,
# un giro INTERNO di selezione (dentro ogni outer_train) sceglie C/lambda
# esattamente come 07 ma solo sui dati di quel fold esterno.
#
# K_OUTER=5, K_INNER=8: nessuna preferenza specifica del progetto, scelti
# come valori standard (5 esterno e' la scelta piu' comune in letteratura
# per nested CV; 8 interno riprende l'ordine di grandezza gia' usato in
# 06/07). Semplificazione rispetto a 07: l'interno usa un SOLO K (8), non
# lo sweep 3..10 - quel controllo di robustezza al variare di K e' gia'
# stato validato nei giri precedenti, ripeterlo dentro ognuno dei 5 fold
# esterni moltiplicherebbe il costo per un ulteriore ~8x senza aggiungere
# informazione nuova rispetto allo scopo di questa iterazione (validare i
# numeri, non la scelta di K).
#
# Il modello finale per ogni fold esterno NON rifa' la column generation
# incrementale da capo su outer_train: mean_and_std ha bisogno di PIU'
# fold simultanei per calcolare uno std (con un solo training set std=0,
# la regola degenera nel puro gradiente medio) - la CG e' quindi
# strutturalmente un meccanismo di FEATURE SELECTION che gira nel giro
# interno (K_INNER fold condividono la stessa sequenza di colonne scelte,
# vedi run_svm_selection). Una volta decise le colonne dalla combinazione
# vincente (C*, lambda*), il fit finale su outer_train e' un singolo QP
# risolto UNA volta con esattamente quelle colonne (base + selezionate) -
# niente ricostruzione incrementale, niente warm-start, un solo solve.
#
# Costo per dataset: 5 outer fold x 2 varianti x (13 C x 4 lambda giro
# interno con K_INNER=8 fold + 13 C SVC_KT interno) task di selezione, +
# 5 x 2 fit finali SVM + 5 x 2 fit finali SVC_KT di riferimento (valutati
# UNA VOLTA su outer_test, mai visto durante la selezione). Stesso ordine
# di grandezza di calcolo grezzo (fold-solve) di un giro di 07, moltiplicato
# per i 5 fold esterni.

SOLVE_TIME_LIMIT = 15  # secondi, per singolo solve Gurobi
SVC_MAX_ITER = 1_000_000
K_OUTER = 5
K_INNER = 8

Cs = [10.0 ** (e / 2) for e in range(-6, 7)]  # 0.001 ... 1000, T=13
LAMBDAS = [0, 1, 2, 3]  # stessa griglia finale (quarto giro) di 07 - range statisticamente interpretabile, non piu' un bordo mobile
BALANCES = [False, True]

TASK_TIME_BUDGET = {
    "cancer": 5 * 60,
    "churn": 5 * 60,
    "german": 15 * 60,
    "ionosphere": 5 * 60,
    "sonar": 15 * 60,
}

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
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
    if "gurobi_times" in bucket:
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
    """Modello Gurobi persistente per un fold, Method=0 (simplesso
    primale, l'unico con warm-start in Gurobi) - vedi 07 per i dettagli.
    Usato qui anche per il fit finale a colonne fisse: senza mai chiamare
    add_column, il costruttore stesso e' un singolo solve one-shot con
    tutte le colonne (base + selezionate) gia' incluse in train_features."""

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


def run_svm_selection(base_columns, raw_base_features, labels, k, C, lambda_value, balanced, rule, time_budget):
    """Stesso algoritmo di run_svm in 07/svm_stima_lambda.py (column
    generation incrementale, ensemble su k fold simultanei), ma
    parametrizzato su features/labels GIA' IN MEMORIA (il sottoinsieme
    outer_train di questo fold esterno) invece che caricate da CSV per
    nome, e per un SOLO valore di k (K_INNER, non uno sweep)."""
    n_features = len(base_columns)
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
        warm_folds += [WarmFold(current_features_by_fold[i][train_idx], train_labels_fold, c_vector)]

    added = 0
    failed = False
    timed_out = False
    wall_start = time.time()

    while sum(selected) <= len(selected):
        if time.time() - wall_start > time_budget:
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

            record(iter_metrics, weights, bias, objective, gtime, wall, test_features, test_labels)

            gradient = -(train_labels * dual) @ kernel_matrix_by_fold[fold_i][train_idx, :]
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

    data["total_wall_time"] = time.time() - wall_start
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = [kernel_names[i] for i in range(len(selected)) if selected[i] == 1]
    return data


def run_svc_selection(raw_base_features, labels, k, C, balanced, time_budget):
    def quadratic_kernel(X, Y):
        return (X @ Y.T) ** 2

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    data = {"C": C, "balanced": balanced, "recall": [], "precision": [], "accuracy": [],
            "FPR": [], "f1": [], "balanced_accuracy": [], "mcc": []}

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
        model = SVC(kernel=quadratic_kernel, C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)
        model.fit(train_features, train_labels)
        predictions = model.predict(test_features)

        recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)
        data["recall"] += [recall]
        data["precision"] += [precision]
        data["accuracy"] += [accuracy]
        data["FPR"] += [fpr]
        data["f1"] += [f1]
        data["balanced_accuracy"] += [balanced_accuracy]
        data["mcc"] += [mcc]
    data["total_wall_time"] = time.time() - wall_start
    for metric in ("recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"):
        data[metric] = sum(data[metric]) / k

    return data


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


def choose_combo(svm_rows, svc_by_C):
    """Versione a singolo K (nessuna maggioranza su piu' configurazioni,
    a differenza di scegli_lambda.py in 07) - sopravvive chi batte SVC_KT
    su tutte le 7 metriche di qualita' in QUESTA UNICA valutazione K_INNER-
    fold. Tra le sopravvissute vince la piu' veloce; fallback su minima
    distanza totale se nessuna sopravvive."""
    survivors = [row for row in svm_rows if survives(row, svc_by_C[row["C"]])]
    if survivors:
        winner = min(survivors, key=lambda row: row["total_wall_time"])
        return survivors, winner, False

    winner = min(svm_rows, key=lambda row: total_distance(row, svc_by_C[row["C"]]))
    return survivors, winner, True


def final_fit_and_evaluate(base_columns, train_raw, train_labels, test_raw, test_labels,
                            selected_names, C, balanced):
    """Un singolo QP: le colonne (base + selezionate dal giro interno)
    sono gia' decise - niente column generation, niente warm-start, un
    solo solve su TUTTO outer_train, valutato UNA VOLTA su outer_test
    (mai visto durante la selezione)."""
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_scaled = scaler.transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    names, train_kernel = build_kernel_matrix(base_columns, train_scaled)
    _, test_kernel = build_kernel_matrix(base_columns, test_scaled)
    name_to_idx = {name: i for i, name in enumerate(names)}
    selected_idx = [name_to_idx[name] for name in selected_names]

    train_features = np.hstack([train_scaled, train_kernel[:, selected_idx]]) if selected_idx else train_scaled
    test_features = np.hstack([test_scaled, test_kernel[:, selected_idx]]) if selected_idx else test_scaled

    c_vector = per_row_C(train_labels, C, balanced)
    wall_start = time.time()
    model = WarmFold(train_features, train_labels, c_vector)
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


def final_svc_and_evaluate(train_raw, train_labels, test_raw, test_labels, C, balanced):
    def quadratic_kernel(X, Y):
        return (X @ Y.T) ** 2

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    class_weight = class_weights(train_labels) if balanced else None
    wall_start = time.time()
    model = SVC(kernel=quadratic_kernel, C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)
    model.fit(train_scaled, train_labels)
    wall_time = time.time() - wall_start

    predictions = model.predict(test_scaled)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)
    return {
        "recall": recall, "precision": precision, "accuracy": accuracy, "FPR": fpr,
        "f1": f1, "balanced_accuracy": balanced_accuracy, "mcc": mcc,
        "total_wall_time": wall_time, "converged": model.fit_status_ == 0,
    }


def run_outer_fold(name, base_columns, raw_features, labels, outer_train_idx, outer_test_idx,
                    rule, time_budget):
    train_raw = raw_features[outer_train_idx]
    train_labels = labels[outer_train_idx]
    test_raw = raw_features[outer_test_idx]
    test_labels = labels[outer_test_idx]

    result = {}
    for balanced in BALANCES:
        variant = "sbilanciata" if balanced else "normale"

        svc_rows = Parallel(n_jobs=32)(
            delayed(run_svc_selection)(train_raw, train_labels, K_INNER, C, balanced, time_budget)
            for C in Cs
        )
        svc_by_C = {row["C"]: row for row in svc_rows}

        svm_rows = Parallel(n_jobs=32)(
            delayed(run_svm_selection)(
                base_columns, train_raw, train_labels, K_INNER, C, lambda_value, balanced, rule, time_budget
            )
            for C in Cs
            for lambda_value in LAMBDAS
        )

        survivors, winner, fallback = choose_combo(svm_rows, svc_by_C)

        final_svm = final_fit_and_evaluate(
            base_columns, train_raw, train_labels, test_raw, test_labels,
            winner["selected_names"], winner["C"], balanced,
        )
        final_svc = final_svc_and_evaluate(train_raw, train_labels, test_raw, test_labels, winner["C"], balanced)

        result[variant] = {
            "chosen_C": winner["C"],
            "chosen_lambda": winner["lambda"],
            "n_survivors": len(survivors),
            "n_combos": len(svm_rows),
            "fallback": fallback,
            "n_selected_features": len(winner["selected_names"]),
            "outer_test_size": len(outer_test_idx),
            "svm": final_svm,
            "svc": final_svc,
        }

    return result


def main():
    name = sys.argv[-1]
    rule = MeanAndStdGradientSR("mean_and_std")
    time_budget = TASK_TIME_BUDGET[name]

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))

    print(f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, budget {time_budget/60:.0f} min/task", flush=True)

    outer_results = []
    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        print(f"  outer fold {i+1}/{K_OUTER}...", flush=True)
        outer_results += [
            run_outer_fold(
                name, base_columns, raw_features, labels, outer_train_idx, outer_test_idx, rule, time_budget
            )
        ]

    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for metric in ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc", "total_wall_time"]:
            svm_values = [r[variant]["svm"][metric] for r in outer_results if r[variant]["svm"] is not None]
            svc_values = [r[variant]["svc"][metric] for r in outer_results]
            summary[variant][f"svm_{metric}_mean"] = sum(svm_values) / len(svm_values) if svm_values else None
            summary[variant][f"svm_{metric}_std"] = float(np.std(svm_values)) if svm_values else None
            summary[variant][f"svc_{metric}_mean"] = sum(svc_values) / len(svc_values) if svc_values else None
            summary[variant][f"svc_{metric}_std"] = float(np.std(svc_values)) if svc_values else None
        summary[variant]["chosen_combos"] = [
            (r[variant]["chosen_C"], r[variant]["chosen_lambda"]) for r in outer_results
        ]
        summary[variant]["any_fallback"] = any(r[variant]["fallback"] for r in outer_results)

    with open(f"nested_{name}.json", "w") as f:
        json.dump({"outer_folds": outer_results, "summary": summary}, f)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
