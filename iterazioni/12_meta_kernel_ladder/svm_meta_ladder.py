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

# Dodicesima iterazione: nuova regola richiesta dal relatore dopo il
# collasso visto in 09/10 e il fix (solo del crash numerico, non del
# costo) di 11 - "Ladder" ("Breadth esaustivo" nella discussione con
# l'utente, rinominata per non confondersi con BreadthGradientSR di
# 10_meta_depth_breadth, che e' un meccanismo diverso: quella sceglie il
# grado minimo dentro il pool "a valanga" di 09/11 (generatori = base +
# TUTTE le colonne selezionate finora, pool ricalcolato per intero ogni
# round - crescita quadratica nel numero di round, causa nota
# dell'esaurimento RAM di 11 su ttt). Ladder cambia invece la
# GENERAZIONE del pool:
#
# - grado 2: pool statico base x base (identico al pool della CG
#   classica) - si esplora finche' un candidato ha ancora gradiente
#   medio + lambda*std negativo sugli inner fold, poi la fase si chiude.
# - grado K (K >= 3): pool = base x (SOLO le colonne di grado K-1
#   effettivamente selezionate nella fase precedente) - niente prodotti
#   tra due colonne di grado K-1 (che darebbero grado 2*(K-1), un altro
#   percorso per raggiungere lo stesso grado, escluso di proposito), e
#   niente generatori piu' vecchi di K-1 (a differenza dello snowball di
#   09/11). Il pool di ogni fase e' quindi FISSO per tutta la fase
#   (calcolato una volta sola, non ad ogni round) - gia' di per se'
#   evita la crescita quadratica per round che affliggeva 09/10/11.
# - si passa al grado K+1 solo se la fase K ha selezionato almeno una
#   colonna; se una fase non seleziona nulla, la CG si ferma li' (non
#   esistono generatori per il grado successivo) - "fino a quando
#   abbiamo delle colonne che possiamo selezionare", come da richiesta.
#
# Il criterio di selezione dentro ogni fase resta mean_and_std (stesso
# rules.py di tutte le iterazioni precedenti, solo Depth/Breadth tolte
# perche' non usate qui). Le colonne selezionate vengono scalate subito
# dopo la selezione (stesso fix di 11) prima di diventare generatori
# della fase successiva.
#
# Ambito di questa iterazione (deciso con l'utente): nessun riuso di
# baseline da iterazioni precedenti - "classic" e la griglia SVC_KT
# intera vengono ricalcolati da zero qui, non presi da json di 09/10/11
# (a differenza di 10 e 11, che riusavano "classic" verbatim). Si
# testa una sola regola nuova (Ladder), non un confronto a piu' regole
# come in 09/10/11 - il confronto e' solo classic vs meta_ladder vs
# SVC_KT.
#
# Dataset: cancer, eye, gamma, spambase - ttt escluso (feature
# categoriche x/o/vuoto, elevarle a potenza non ha senso; e' anche il
# dataset che aveva mandato 11 in OOM). TASK_TIME_BUDGET IDENTICO a
# 09/10/11 (non aumentato): inizialmente si era ipotizzato un budget
# piu' largo dato che Ladder attraversa piu' fasi di grado in sequenza,
# ma 11 (stesso identico budget) mostra che il tempo non era il collo
# di bottiglia neanche li' (Depth arrivava a gradi 10918-132308 su
# gamma, mean_and_std produceva MCC medi plausibili via fallback su
# gamma/spambase, tutto entro 300s/combo) - il vero limite era il
# criterio di sopravvivenza "batte SVC_KT su tutte le metriche insieme",
# non il tempo disponibile. Il pool di Ladder si costruisce una volta
# per fase (non ad ogni round come in 09/10/11), quindi a parita' di
# budget fa PIU' round: alzarlo aumenterebbe solo la profondita'
# raggiunta (piu' rischio overflow o fit finale che non converge),
# allungando il run senza risultati piu' puliti - l'opposto di quanto
# richiesto ("buon tempo per la SVM, non essere lenti").
#
# Novita' di salvataggio (principio "salviamo tutto"): "layer_diagnostics"
# per il combo vincitore - una entry per fase di grado attraversata
# (grado, ampiezza del pool a inizio fase, quante colonne selezionate,
# tempo impiegato, se la fase e' finita per timeout/fallimento) - dato
# che nessuna iterazione precedente registrava l'andamento per FASE,
# solo per round; "svc_grid" (tutti i 13 C, come in 11).

SOLVE_TIME_LIMIT = 15
FINAL_SOLVE_TIME_LIMIT = 180
SVC_MAX_ITER = 1_000_000
K_OUTER = 5
K_INNER = 5

Cs = [10.0 ** (e / 2) for e in range(-6, 7)]  # 0.001 ... 1000, T=13
LAMBDAS = [0, 1, 2, 3]
BALANCES = [False, True]

TASK_TIME_BUDGET = {
    "cancer": 1 * 60,
    "eye": 5 * 60,
    "gamma": 5 * 60,
    "spambase": 5 * 60,
}
# Valori identici a 09/10/11 - NON aumentati nonostante Ladder attraversi
# piu' fasi di grado: 11 (stesso budget) ha gia' mostrato che il tempo
# non e' il collo di bottiglia (Depth arrivava a gradi 10918-132308 su
# gamma proprio in 300s, mean_and_std produceva MCC medi plausibili via
# fallback su gamma/spambase nello stesso budget) - il vero limite era
# il criterio "batte SVC_KT su tutte le metriche insieme", non il tempo.
# Il pool di Ladder si costruisce una volta per fase (non ad ogni round
# come in 09/10/11), quindi a parita' di budget fa PIU' round, non meno:
# alzare il budget aumenterebbe solo la profondita' raggiunta (piu'
# rischio di overflow o di un fit finale che non converge entro
# FINAL_SOLVE_TIME_LIMIT), allungando il run senza migliorare la qualita'
# dei risultati - l'opposto di quanto richiesto ("buon tempo, non lenti").

# Server condiviso, solo 32 core disponibili per questo processo (vedi
# 11: a 64 il pool cresciuto in parallelo su troppi worker ha saturato
# la RAM del server condiviso con un altro utente).
N_JOBS = 32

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
    """Identica a 09/10/11 - vedi li' per i dettagli."""

    def __init__(self, train_features, train_labels, c_vector, time_limit=None):
        self.train_labels = train_labels

        self.model = gp.Model("SVM_warm")
        self.model.setParam("Threads", 1)
        self.model.setParam("OutputFlag", 0)
        self.model.setParam("Method", 0)
        self.model.setParam(
            "TimeLimit", time_limit if time_limit is not None else SOLVE_TIME_LIMIT
        )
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
    """Pool statico grado 2 (base x base, quadrati inclusi) - identico a
    09/10/11. Usato da Ladder per la fase di grado 2, che quindi
    coincide esattamente con il pool della CG classica."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def build_cross_kernel_matrix(names_a, values_a, names_b, values_b):
    """Prodotto incrociato bipartito: un fattore da names_a (sempre le
    feature base, grado 1) e uno da names_b (le colonne di grado K-1
    selezionate nella fase precedente) - MAI un prodotto dentro lo
    stesso insieme (niente quadrati/incroci tra colonne di grado K-1,
    che darebbero grado 2*(K-1) invece di K). I due insiemi sono
    strutturalmente disgiunti (una feature base non e' mai anche una
    colonna generata), quindi ogni prodotto e' un termine "incrociato"
    per costruzione - scala sqrt(2) sempre, stessa convenzione dei
    termini fuori diagonale di build_kernel_matrix."""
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
    """StandardScaler indipendente per QUESTA colonna soltanto (fit sui
    soli valori di train del fold), applicato subito dopo la selezione,
    PRIMA che la colonna diventi generatore della fase successiva -
    stesso fix di 11."""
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
    time_budget,
):
    """CG classica: pool statico, espansione quadratica delle sole
    feature base, calcolata una volta sola prima del ciclo. Identica a
    09/10/11 - la baseline "SVM di ora" del confronto."""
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

    data["total_wall_time"] = time.time() - wall_start
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = selected_order
    return data


def run_svm_selection_ladder(
    base_columns,
    raw_base_features,
    labels,
    k,
    C,
    lambda_value,
    balanced,
    rule,
    time_budget,
):
    """CG a fasi di grado ("Ladder"). Grado 2: pool statico base x base
    (identico alla CG classica). Grado K >= 3: pool = base x (SOLO le
    colonne di grado K-1 selezionate nella fase precedente) - vedi
    build_cross_kernel_matrix e il commento in testa al file. Il pool e'
    fisso per l'intera fase (costruito una volta, non ad ogni round);
    dentro la fase la selezione procede round per round come la CG
    classica (un candidato per round, gradiente piu' negativo secondo
    mean_and_std). Una fase termina quando nessun candidato residuo ha
    punteggio negativo, o quando il budget di tempo globale del combo
    scade. Si passa alla fase successiva solo se quella appena chiusa ha
    selezionato almeno una colonna."""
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
    timed_out = False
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
            if time.time() - wall_start > time_budget:
                timed_out = True
                break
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
                "timed_out": timed_out,
                "failed": failed,
            }
        ]

        if failed or timed_out:
            break
        if n_selected_this_layer == 0:
            break

        prev_layer_selected_names = [
            name for name in selected_order if column_degree(name) == degree
        ]
        prev_layer_selected_values_by_fold = [
            current_features_by_fold[fold_i][:, -n_selected_this_layer:]
            for fold_i in range(k)
        ]
        degree += 1

    data["total_wall_time"] = time.time() - wall_start
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = selected_order
    data["round_diagnostics"] = round_diagnostics
    data["column_scale_diagnostics"] = column_scale_diagnostics
    data["layer_diagnostics"] = layer_diagnostics
    data["max_degree_reached"] = (
        max(column_degree(n) for n in selected_order) if selected_order else 1
    )
    return data


def run_svc_selection(raw_base_features, labels, k, C, balanced, time_budget):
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
    """Somma, su tutte le QUALITY_METRICS, della differenza (mio - SVC_KT,
    segno invertito per FPR dove piu' basso e' meglio) - l'esatto opposto
    di total_distance (che scelto_combo minimizza per il fallback):
    positivo = io piu' forte su SVC_KT sommato su tutte le metriche,
    negativo = SVC_KT piu' forte. Utile come singolo numero riassuntivo
    per confrontare quanto un risultato batte SVC_KT, invece di guardare
    le 7 metriche una per una. Richiede due dict con tutte le
    QUALITY_METRICS gia' come valori finali (es. i dict "svm"/"svc" del
    fit finale, non le liste per-round della selezione)."""
    return -total_distance(mine, svc)


def choose_combo(svm_rows, svc_by_C):
    """Identica a 09/10/11 - vedi li' per i 4 livelli di fallback e il
    significato di "degenerate"."""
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
    """Una entry per OGNI combinazione C x lambda della griglia (non solo
    il vincitore) - campi piatti (C, lambda, mcc finale, ...) invariati
    per compatibilita' con gli script di plot esistenti, PIU' la
    traiettoria completa round per round di tutte le metriche standard
    (metrics_trajectory) e i nomi selezionati - dati gia' calcolati
    durante la selezione ma prima scartati per tutti i combo tranne il
    vincitore. Costo di salvarli: trascurabile; costo di NON salvarli:
    impossibile calcolare a posteriori un punteggio aggregato (es. il
    margine su tutte le 7 metriche vs SVC_KT, non solo mcc) sull'intera
    griglia senza rilanciare tutto - vedi memoria "salva-tutto"."""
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
    """Fit finale CG classica: un solo QP su base + colonne selezionate,
    ricostruite dal pool statico grado 2 (l'ordine non conta, name->idx)."""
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
    model = WarmFold(
        train_features, train_labels, c_vector, time_limit=FINAL_SOLVE_TIME_LIMIT
    )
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


def final_fit_and_evaluate_ladder(
    base_columns,
    train_raw,
    train_labels,
    test_raw,
    test_labels,
    selected_names_ordered,
    C,
    balanced,
):
    """Fit finale Ladder sul singolo split esterno: rigioca la stessa
    costruzione a fasi della selezione (grado 2 = base x base, grado K =
    base x grado K-1 selezionate in quella fase) - il nome di una
    colonna (es. "x1#x2#x3") non basta da solo a ricostruirne i valori,
    serve rifare la stessa sequenza di prodotti. Stesso fix di scaling
    per colonna di final_fit_and_evaluate_meta (10/11): un nuovo
    StandardScaler indipendente fit sul solo train esterno, applicato
    PRIMA che la colonna diventi generatore della fase successiva."""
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

        # Stessa rete di sicurezza di final_fit_and_evaluate_meta (10/11):
        # una colonna che restava finita sui fold interni di train puo'
        # comunque sforare qui, ricostruita sul test esterno mai visto in
        # selezione - trattato come fit non riuscito, non c'e' un altro
        # combo su cui ripiegare in questo punto del codice.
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
    model = WarmFold(
        train_features, train_labels, c_vector, time_limit=FINAL_SOLVE_TIME_LIMIT
    )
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
        # Riga COMPLETA del vincitore (tutte le metriche round per round,
        # non solo le 4 di prima) - vedi memoria "salva-tutto": lo spazio
        # su disco non e' mai un motivo per scartare dati gia' calcolati.
        "winner_full": winner,
        "all_combos": combo_summary(rows),
        "svm": final_svm,
        "svc": final_svc,
        # Singolo numero riassuntivo del confronto onesto (fit finale su
        # outer test): somma delle 7 metriche, mio - SVC_KT (FPR con
        # segno invertito) - positivo = margine a favore dell'SVM,
        # negativo = a favore di SVC_KT. Vedi metric_margin().
        "final_margin_vs_svc": metric_margin(final_svm, final_svc) if final_svm is not None else None,
    }
    if "round_diagnostics" in winner:
        result["winner_round_diagnostics"] = winner["round_diagnostics"]
    if "column_scale_diagnostics" in winner:
        result["winner_column_scale_diagnostics"] = winner["column_scale_diagnostics"]
    if "layer_diagnostics" in winner:
        result["winner_layer_diagnostics"] = winner["layer_diagnostics"]
    return result


def run_outer_fold(
    base_columns,
    raw_features,
    labels,
    outer_train_idx,
    outer_test_idx,
    rule,
    time_budget,
    n_jobs,
):
    train_raw = raw_features[outer_train_idx]
    train_labels = labels[outer_train_idx]
    test_raw = raw_features[outer_test_idx]
    test_labels = labels[outer_test_idx]

    result = {}
    for balanced in BALANCES:
        variant = "sbilanciata" if balanced else "normale"

        svc_parallel_start = time.time()
        svc_rows = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(run_svc_selection)(
                train_raw, train_labels, K_INNER, C, balanced, time_budget
            )
            for C in Cs
        )
        svc_parallel_wall_time = time.time() - svc_parallel_start
        svc_by_C = {row["C"]: row for row in svc_rows}

        classic_parallel_start = time.time()
        classic_rows = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(run_svm_selection)(
                base_columns,
                train_raw,
                train_labels,
                K_INNER,
                C,
                lambda_value,
                balanced,
                rule,
                time_budget,
            )
            for C in Cs
            for lambda_value in LAMBDAS
        )
        classic_parallel_wall_time = time.time() - classic_parallel_start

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

        ladder_parallel_start = time.time()
        ladder_rows = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(run_svm_selection_ladder)(
                base_columns,
                train_raw,
                train_labels,
                K_INNER,
                C,
                lambda_value,
                balanced,
                rule,
                time_budget,
            )
            for C in Cs
            for lambda_value in LAMBDAS
        )
        ladder_parallel_wall_time = time.time() - ladder_parallel_start

        ladder_survivors, ladder_winner, ladder_fallback, ladder_degenerate = (
            choose_combo(ladder_rows, svc_by_C)
        )
        ladder_final_svm = final_fit_and_evaluate_ladder(
            base_columns,
            train_raw,
            train_labels,
            test_raw,
            test_labels,
            ladder_winner["selected_names"],
            ladder_winner["C"],
            balanced,
        )
        ladder_final_svc = final_svc_and_evaluate(
            train_raw, train_labels, test_raw, test_labels, ladder_winner["C"], balanced
        )
        ladder_result = build_new_algo_result(
            ladder_rows,
            ladder_winner,
            ladder_survivors,
            ladder_fallback,
            ladder_degenerate,
            ladder_final_svm,
            ladder_final_svc,
            ladder_parallel_wall_time,
        )

        result[variant] = {
            "outer_test_size": len(outer_test_idx),
            "svc_selection_wall_time": sum(row["total_wall_time"] for row in svc_rows),
            "svc_parallel_wall_time": svc_parallel_wall_time,
            "svc_grid": svc_rows,
            "classic": classic_result,
            "meta_ladder": ladder_result,
        }

    return result


ALGOS = ("classic", "meta_ladder")


def main():
    run_wall_start = time.time()
    name = sys.argv[-1]
    rule = MeanAndStdGradientSR("mean_and_std")
    time_budget = TASK_TIME_BUDGET[name]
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
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, budget {time_budget / 60:.0f} min/task,"
        f" n_jobs={n_jobs} (classic e SVC_KT ricalcolati da zero, nessun riuso di baseline)",
        flush=True,
    )

    config = {
        "solve_time_limit": SOLVE_TIME_LIMIT,
        "final_solve_time_limit": FINAL_SOLVE_TIME_LIMIT,
        "task_time_budget": time_budget,
        "n_jobs": n_jobs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "lambdas": LAMBDAS,
        "max_degree_cap": None,
        "column_scaling": True,
        "algos": list(ALGOS),
        "algorithm_notes": (
            "meta_ladder: grado 2 = base x base (pool statico, come classic);"
            " grado K>=3 = base x (SOLE colonne di grado K-1 selezionate nella"
            " fase precedente), pool fisso per fase, si avanza di grado solo se"
            " la fase precedente ha selezionato almeno una colonna."
        ),
    }

    outer_results = []
    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        print(f"  outer fold {i + 1}/{K_OUTER}...", flush=True)
        outer_results += [
            run_outer_fold(
                base_columns,
                raw_features,
                labels,
                outer_train_idx,
                outer_test_idx,
                rule,
                time_budget,
                n_jobs,
            )
        ]
        with open(f"ladder_{name}.json", "w") as f:
            json.dump(
                {
                    "config": config,
                    "outer_folds": outer_results,
                    "summary": None,
                    "complete": False,
                },
                f,
            )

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
                    float(np.std(svm_values)) if svm_values else None
                )
                summary[variant][algo][f"svc_{metric}_mean"] = (
                    sum(svc_values) / len(svc_values) if svc_values else None
                )
                summary[variant][algo][f"svc_{metric}_std"] = (
                    float(np.std(svc_values)) if svc_values else None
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
                np.std(selection_times)
            )

            degrees = [r[variant][algo]["max_degree"] for r in outer_results]
            summary[variant][algo]["max_degree_mean"] = sum(degrees) / len(degrees)
            summary[variant][algo]["max_degree_std"] = float(np.std(degrees))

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
            np.std(svc_selection_times)
        )

    total_run_wall_time = time.time() - run_wall_start
    summary["total_run_wall_time"] = total_run_wall_time

    with open(f"ladder_{name}.json", "w") as f:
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
