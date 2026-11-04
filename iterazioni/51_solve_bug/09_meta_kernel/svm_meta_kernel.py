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

# Nona iterazione: meta-kernel (kernel misto). Idea del prof: invece di
# generare UNA VOLTA il pool completo dell'espansione quadratica delle
# feature base (kernel di grado fisso 2, quello che usa la CG "classica"
# nelle iterazioni precedenti), il pool viene RIGENERATO a ogni round
# della column generation come espansione quadratica (coppie + quadrati)
# dell'insieme base + colonne gia' selezionate finora. Il grado dei
# monomi non e' piu' fissato: base*base resta grado 2, base*(colonna
# selezionata di grado 2) da' grado 3, (colonna selezionata di grado 2)
# al quadrato da' grado 4, e cosi' via - round dopo round convivono
# monomi di gradi diversi nello stesso pool candidati (da qui il nome).
#
# Struttura identica alla nested CV di 08 (K_OUTER fold esterni mai
# toccati dalla selezione, K_INNER interno per scegliere C/lambda),
# ma qui ogni run interno esegue DUE algoritmi di column generation in
# parallelo sugli stessi fold: quello classico (pool statico grado 2,
# gia' validato in 08) e quello meta-kernel (pool rigenerato). La SVC
# di riferimento e' calcolata una sola volta per griglia di C (non
# dipende dall'algoritmo di generazione delle colonne: usa sempre e solo
# il dataset base, mai modificato) e riusata per scegliere sia il
# vincitore classico sia il vincitore meta.
#
# Dataset: non i soliti 5 (mai stressato il kernel oltre grado 2 su
# quelli). Servono dataset dove interazioni di ordine >2 tra le feature
# contano davvero: tic_tac_toe (tris = prodotto di 3 celle, struttura
# nativa di grado 3) e monks2 (label = "esattamente 2 di 6 attributi",
# tipo funzione parity, serve grado alto).

SOLVE_TIME_LIMIT = 15  # secondi, per singolo solve del giro CG interno
# (round-by-round, sempre warm-started tranne il primo di ogni combo) -
# misurato in locale: resta ben sotto i 15s anche a C=1000. NON usare
# questo valore per il refit finale (vedi FINAL_SOLVE_TIME_LIMIT sotto):
# un solo round "difficile" su k=5 fold puo' costare fino a
# k*SOLVE_TIME_LIMIT, e con TASK_TIME_BUDGET nell'ordine dei minuti un
# valore alto qui fa scattare troppo presto il timeout per l'intera combo
# (era successo con SOLVE_TIME_LIMIT=180 su ttt/spambase/gamma: choose_combo
# ha trovato TUTTE le combo del meta-kernel fallite/timed_out in un fold).
FINAL_SOLVE_TIME_LIMIT = 180  # secondi, solo per il refit finale a freddo
# (colonne selezionate incluse, niente warm-start, un solo QP grande):
# su eye/gamma impiegava 50-100s con 50 feature circa su 12-15k righe
# (misurato in locale, single-thread, senza contesa con Parallel(n_jobs=32))
SVC_MAX_ITER = 1_000_000
K_OUTER = 5
K_INNER = 5  # fissato (non sweep): su 07 lo scarto di MCC al variare di K era
# trascurabile ovunque tranne sonar (std fino a 0.19, range fino a 0.49) - qui
# non abbiamo un dataset altrettanto piccolo/rumoroso, si accetta il rischio
# per dimezzare il costo del giro interno (K=5 invece di 8)

Cs = [10.0 ** (e / 2) for e in range(-6, 7)]  # 0.001 ... 1000, T=13
LAMBDAS = [0, 1, 2, 3]
BALANCES = [False, True]

TASK_TIME_BUDGET = {
    "ttt": 15 * 60,
    "spirals": 15 * 60,
    "cancer": 5 * 60,
    "spambase": 20 * 60,
    "eye": 20 * 60,
    "gamma": 20 * 60,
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
    """A differenza di 08 (dataset sempre numerici), qui tic_tac_toe e'
    fatto di colonne categoriche (x/o/b): un ordinal encoding imporrebbe
    un ordine/distanza falsi tra le categorie, che il kernel polinomiale
    userebbe come se fossero quantita' vere. One-hot (senza drop della
    prima categoria: la SVM e' regolarizzata, la ridondanza non e' un
    problema) le trasforma in indicatori 0/1 - ogni colonna non numerica
    viene espansa, quelle gia' numeriche (es. spirals) passano invariate."""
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
    primale, l'unico con warm-start in Gurobi) - vedi 07/08 per i
    dettagli. Usato qui anche per il fit finale a colonne fisse."""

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
    """Espansione quadratica (coppie + quadrati) di un insieme di
    generatori qualunque. Usata sia per il pool statico grado-2 della
    CG classica (generatori = sole feature base, chiamata una volta)
    sia per il meta-kernel (generatori = base + colonne selezionate
    finora, richiamata a ogni round della CG - vedi run_svm_selection_meta)."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def column_degree(name):
    """Grado del monomio a partire dal suo nome: ogni fattore base
    contribuisce un token '#'-separato (build_kernel_matrix compone
    sempre due nomi con '#', e per il meta-kernel i nomi selezionati
    si riusano com'e' come generatori del round successivo - vedi
    esempio.typ), quindi grado = numero di '#' + 1. Vale sia per il
    pool statico (sempre 2) sia per i nomi composti del meta-kernel."""
    return name.count("#") + 1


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
    08/svm_nested.py - la baseline "SVM di ora" del confronto a tre."""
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
            train_features = current_features_by_fold[fold_i][train_idx]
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


def run_svm_selection_meta(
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
    """CG meta-kernel: NESSUN pool precalcolato. A ogni round, i
    generatori sono base + colonne gia' selezionate (current_features_by_fold
    stesso, cresce di round in round) e build_kernel_matrix viene
    richiamata da capo su questi generatori per produrre i candidati del
    round. Un candidato il cui nome coincide con una colonna gia' attiva
    viene escluso (altrimenti si riselezionerebbe la stessa colonna).
    Il pool non e' mai materializzato per intero a un grado fissato: cresce
    di binom(n+round+1, 2) round dopo round, ma il grado massimo raggiungibile
    non e' limitato a priori (vedi esempio.typ in root del progetto)."""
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
    generator_names = list(base_columns)
    selected_names = set()
    selected_order = []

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

    while True:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        names_full, matrix_by_fold = None, [None] * k
        for fold_i in range(k):
            names_full, matrix_by_fold[fold_i] = build_kernel_matrix(
                generator_names, current_features_by_fold[fold_i]
            )

        candidate_positions = [
            j for j, name in enumerate(names_full) if name not in selected_names
        ]
        if not candidate_positions:
            break

        fold_gradients = [None] * k
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(splits):
            train_features = current_features_by_fold[fold_i][train_idx]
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

        min_value = min(gradient)
        if min_value >= 0:
            break

        local_index = gradient.index(min_value)
        full_index = candidate_positions[local_index]
        winning_name = names_full[full_index]

        selected_names.add(winning_name)
        selected_order += [winning_name]
        generator_names = generator_names + [winning_name]

        for fold_i in range(k):
            new_column = matrix_by_fold[fold_i][:, full_index]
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


def choose_combo(svm_rows, svc_by_C):
    """Sceglie il combo vincitore. 3 livelli, dal migliore al peggiore:
    1) sopravvive alla SVC su tutte le QUALITY_METRICS -> il piu' veloce;
    2) nessun sopravvissuto ma qualche combo pulita (non failed/timed_out)
       -> la piu' vicina alla SVC (total_distance);
    3) TUTTE le combo sono failed/timed_out (visto su gamma/spambase/ttt col
       meta-kernel senza cap di grado: alcune combo collassano numericamente
       dopo N round) -> non si perde il fold intero, si ripesca tra le combo
       "sporche" quella con almeno un round completato (le sue liste di
       metriche non sono vuote: i round completati PRIMA del fallimento/
       timeout restano validi), sempre per total_distance. Se anche questo
       manca (fallita/timeout gia' al primo round, liste vuote) si usa un
       ultimo fallback deterministico (C piu' piccolo, lambda piu' piccolo)
       con selected_names vuoto -> equivale al fit sulle sole feature base.
    Ritorna (survivors, winner, fallback, degenerate): degenerate=True nei
    casi 3 - da usare per NON contare quell'outer fold come attendibile in
    analisi/plot senza doverlo ributtare via del tutto."""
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
    """Sunto compatto di tutte le 52 combinazioni C x lambda provate nel
    giro interno (non solo il vincitore scelto da choose_combo) - poco
    costoso (i dati sono gia' li', altrimenti scartati a fine funzione)
    e permette analisi sull'intera griglia (quali combo sopravvivono,
    quante falliscono, MCC per cella) senza dover rilanciare tutto."""
    result = []
    for row in rows:
        degrees = [column_degree(n) for n in row["selected_names"]]
        result += [
            {
                "C": row["C"],
                "lambda": row["lambda"],
                "n_selected": len(row["selected_names"]),
                "max_degree": max(degrees) if degrees else 1,
                "failed": row["failed"],
                "timed_out": row["timed_out"],
                "total_wall_time": row["total_wall_time"],
                "mcc": row["mcc"][-1] if row["mcc"] else None,
            }
        ]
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


def final_fit_and_evaluate_meta(
    base_columns,
    train_raw,
    train_labels,
    test_raw,
    test_labels,
    selected_names_ordered,
    C,
    balanced,
):
    """Fit finale meta-kernel: le colonne selezionate dal giro interno NON
    si possono ripescare da un pool statico (i loro nomi sono monomi di
    grado misto, mai materializzati tutti insieme). Si RIGIOCA la stessa
    sequenza di espansioni fatta durante la selezione: a ogni nome, si
    ricalcola il pool sui generatori correnti e si estrae la colonna
    richiesta, sia su train che su test (stesso scaler, fittato solo su
    train). L'ordine e' quello esatto in cui la CG le ha scelte."""
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_generators = scaler.transform(train_raw)
    test_generators = scaler.transform(test_raw)
    generator_names = list(base_columns)

    for name in selected_names_ordered:
        names_full, train_matrix = build_kernel_matrix(
            generator_names, train_generators
        )
        _, test_matrix = build_kernel_matrix(generator_names, test_generators)
        idx = names_full.index(name)
        train_generators = np.hstack([train_generators, train_matrix[:, idx : idx + 1]])
        test_generators = np.hstack([test_generators, test_matrix[:, idx : idx + 1]])
        generator_names = generator_names + [name]

    train_features = train_generators
    test_features = test_generators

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


def run_outer_fold(
    base_columns,
    raw_features,
    labels,
    outer_train_idx,
    outer_test_idx,
    rule,
    time_budget,
):
    train_raw = raw_features[outer_train_idx]
    train_labels = labels[outer_train_idx]
    test_raw = raw_features[outer_test_idx]
    test_labels = labels[outer_test_idx]

    result = {}
    for balanced in BALANCES:
        variant = "sbilanciata" if balanced else "normale"

        # SVC di riferimento: non dipende dall'algoritmo di generazione
        # delle colonne (usa sempre e solo il dataset base), calcolata
        # una volta sola e riusata sia per il confronto classico sia
        # per quello meta.
        svc_parallel_start = time.time()
        svc_rows = Parallel(n_jobs=32, verbose=10)(
            delayed(run_svc_selection)(
                train_raw, train_labels, K_INNER, C, balanced, time_budget
            )
            for C in Cs
        )
        svc_parallel_wall_time = time.time() - svc_parallel_start
        svc_by_C = {row["C"]: row for row in svc_rows}

        classic_parallel_start = time.time()
        classic_rows = Parallel(n_jobs=32, verbose=10)(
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

        meta_parallel_start = time.time()
        meta_rows = Parallel(n_jobs=32, verbose=10)(
            delayed(run_svm_selection_meta)(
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
        meta_parallel_wall_time = time.time() - meta_parallel_start

        classic_survivors, classic_winner, classic_fallback, classic_degenerate = (
            choose_combo(classic_rows, svc_by_C)
        )
        meta_survivors, meta_winner, meta_fallback, meta_degenerate = choose_combo(
            meta_rows, svc_by_C
        )

        final_svm_classic = final_fit_and_evaluate(
            base_columns,
            train_raw,
            train_labels,
            test_raw,
            test_labels,
            classic_winner["selected_names"],
            classic_winner["C"],
            balanced,
        )
        final_svc_classic = final_svc_and_evaluate(
            train_raw,
            train_labels,
            test_raw,
            test_labels,
            classic_winner["C"],
            balanced,
        )

        final_svm_meta = final_fit_and_evaluate_meta(
            base_columns,
            train_raw,
            train_labels,
            test_raw,
            test_labels,
            meta_winner["selected_names"],
            meta_winner["C"],
            balanced,
        )
        final_svc_meta = final_svc_and_evaluate(
            train_raw, train_labels, test_raw, test_labels, meta_winner["C"], balanced
        )

        # Tempo totale del giro interno (somma dei total_wall_time di ogni
        # combinazione provata, non solo del fit finale) - la SVC_KT ha
        # una sola griglia (13 C), condivisa tra classica e meta; per
        # avere il tempo "vero" speso su un algoritmo va sommato al suo
        # svc_selection_wall_time (condiviso, pagato una volta sola).
        svc_selection_wall_time = sum(row["total_wall_time"] for row in svc_rows)
        classic_selection_wall_time = sum(
            row["total_wall_time"] for row in classic_rows
        )
        meta_selection_wall_time = sum(row["total_wall_time"] for row in meta_rows)

        # Grado del monomio piu' alto tra le colonne selezionate dal
        # vincitore - per la classica e' sempre <=2 per costruzione (pool
        # statico grado 2), per il meta-kernel puo' salire round dopo
        # round: e' IL numero che dice se il meta-kernel sta davvero
        # sfruttando gradi misti o si comporta come la classica.
        classic_degrees = [column_degree(n) for n in classic_winner["selected_names"]]
        meta_degrees = [column_degree(n) for n in meta_winner["selected_names"]]

        # Quante delle 52 combinazioni (C x lambda) provate nel giro
        # interno sono fallite (QP non arrivato a OPTIMAL) o sono andate
        # in timeout (budget del task esaurito) - utile per giudicare se
        # SOLVE_TIME_LIMIT/TASK_TIME_BUDGET sono adeguati a questo dataset,
        # indipendentemente dall'esito del fit finale.
        classic_n_failed = sum(1 for row in classic_rows if row["failed"])
        classic_n_timed_out = sum(1 for row in classic_rows if row["timed_out"])
        meta_n_failed = sum(1 for row in meta_rows if row["failed"])
        meta_n_timed_out = sum(1 for row in meta_rows if row["timed_out"])

        # Traiettoria round-per-round del SOLO combo vincitore (le altre 51
        # combo restano riassunte in all_combos) - permette di plottare come
        # mcc/objective/wall_time evolvono aggiungendo colonne una a una nel
        # giro che poi genera il fit finale, non solo il suo risultato
        # all'ultimo round. Dato gia' calcolato da run_svm_selection*, prima
        # scartato dopo choose_combo: costo aggiuntivo nullo.
        classic_trajectory = {
            metric: classic_winner[metric]
            for metric in ("gurobi_times", "wall_times", "objectives", "mcc")
        }
        meta_trajectory = {
            metric: meta_winner[metric]
            for metric in ("gurobi_times", "wall_times", "objectives", "mcc")
        }

        result[variant] = {
            "outer_test_size": len(outer_test_idx),
            "svc_selection_wall_time": svc_selection_wall_time,
            "svc_parallel_wall_time": svc_parallel_wall_time,
            "classic": {
                "chosen_C": classic_winner["C"],
                "chosen_lambda": classic_winner["lambda"],
                "n_survivors": len(classic_survivors),
                "n_combos": len(classic_rows),
                "n_combos_failed": classic_n_failed,
                "n_combos_timed_out": classic_n_timed_out,
                "fallback": classic_fallback,
                "degenerate": classic_degenerate,
                "n_selected_features": len(classic_winner["selected_names"]),
                "selected_degrees": classic_degrees,
                "max_degree": max(classic_degrees) if classic_degrees else 1,
                "selection_wall_time": classic_selection_wall_time,
                "parallel_wall_time": classic_parallel_wall_time,
                "winner_trajectory": classic_trajectory,
                "all_combos": combo_summary(classic_rows),
                "svm": final_svm_classic,
                "svc": final_svc_classic,
            },
            "meta": {
                "chosen_C": meta_winner["C"],
                "chosen_lambda": meta_winner["lambda"],
                "n_survivors": len(meta_survivors),
                "n_combos": len(meta_rows),
                "n_combos_failed": meta_n_failed,
                "n_combos_timed_out": meta_n_timed_out,
                "fallback": meta_fallback,
                "degenerate": meta_degenerate,
                "n_selected_features": len(meta_winner["selected_names"]),
                "selected_degrees": meta_degrees,
                "max_degree": max(meta_degrees) if meta_degrees else 1,
                "selection_wall_time": meta_selection_wall_time,
                "parallel_wall_time": meta_parallel_wall_time,
                "winner_trajectory": meta_trajectory,
                "all_combos": combo_summary(meta_rows),
                "svm": final_svm_meta,
                "svc": final_svc_meta,
            },
        }

    return result


def main():
    run_wall_start = time.time()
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

    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, budget {time_budget / 60:.0f} min/task",
        flush=True,
    )

    # Snapshot dei parametri usati per QUESTO run - costruito qui (non
    # dipende dai risultati) cosi' e' gia' pronto per i checkpoint parziali
    # sotto, senza sapremmo piu' con quali limiti/griglia e' stato prodotto
    # un dato json una volta che questi valori cambieranno in run futuri.
    config = {
        "solve_time_limit": SOLVE_TIME_LIMIT,
        "final_solve_time_limit": FINAL_SOLVE_TIME_LIMIT,
        "task_time_budget": time_budget,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "lambdas": LAMBDAS,
        "max_degree_cap": None,  # meta-kernel senza limite di grado in questo run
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
            )
        ]
        # Checkpoint dopo ogni outer fold: se un fold successivo va in crash
        # (bug non ancora visto, OOM, kill del processo...) i fold gia'
        # completati non vanno persi - costo trascurabile rispetto ai minuti
        # spesi per calcolare un outer fold. "complete": False finche' il
        # run non arriva in fondo, cosi' un'analisi non scambia un json
        # parziale per uno finito.
        with open(f"meta_{name}.json", "w") as f:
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
        for algo in ("classic", "meta"):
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

    with open(f"meta_{name}.json", "w") as f:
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
