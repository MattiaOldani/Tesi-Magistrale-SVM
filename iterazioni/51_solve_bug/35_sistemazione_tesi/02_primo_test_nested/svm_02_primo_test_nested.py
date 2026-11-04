"""Sotto-iterazione 35/02: primo test onesto della macchina ancora GREZZA
(vettorializzata numpy/MVar, motore `cold_barrier` - Method=2 barrier,
Crossover=0, ricostruito da zero ad ogni colonna - NESSUNA regola: ogni
fold del giro interno seleziona per conto proprio, nessun gradiente
condiviso tra fold) contro tutte le baseline a grado fisso: `SVC_KT`,
`SVC_L` (primale, stesso spazio esplicito, nessun kernel trick) e `SVC_A`
(approssimazione del kernel, Tensor Sketch). Nested 5+5 fisso (outer=5
onesto, inner=5 fisso per la scelta di C).

A differenza della prima versione di questo script, qui la SVM stessa
gira su piu' gradi fissi (2, 3, 4 - non solo 2): ogni macchina (SVM,
SVC_KT, SVC_L, SVC_A) e' confrontata al proprio grado, con il proprio C
migliore scelto indipendentemente (nessuna macchina eredita
l'iperparametro di un'altra - principio generale del progetto). Il grado
5 e' stato escluso PER TUTTI i dataset (non solo quelli con piu' feature)
per coerenza: a grado 5 il pool di monomi candidati (combinazioni con
ripetizione delle feature base, C(n+d-1,d)) esplode fino a 7.6M colonne
su `sonar` (60 feature), rendendo la costruzione esplicita della matrice
candidati troppo pesante in memoria - si e' scelto di tenere lo stesso
tetto (grado 4) su tutti i dataset piuttosto che un tetto diverso per
dataset, per non introdurre un'asimmetria nel confronto.

Generalizzazione del pool candidati: per grado 2 il pool storico era
"tutte le coppie base x base" (`x_i * x_j`, scalate sqrt(2) sui termini
incrociati - lo spazio esplicito esatto del kernel omogeneo (x.y)^2). Qui
si generalizza a grado d qualsiasi: un monomio per ogni multi-indice di
grado d sulle feature base (combinazioni CON ripetizione), scalato per il
coefficiente multinomiale sqrt(d! / prod(molteplicita'!)) - la stessa
identita' che per d=2 riduce esattamente allo sqrt(2) storico, generale
per qualunque d cosi' che il prodotto scalare nello spazio esplicito
coincida sempre con (x.y)^d. Il pool (indici dei monomi + coefficienti +
nomi) e' precalcolato UNA sola volta per grado in `main()` (dipende solo
da quante feature base ci sono, non dai dati) e riusato per ogni
combinazione di C/fold/outer - costruirlo da capo a ogni chiamata di
`run_svm_cg` (come nella prima versione, dove non serviva perche' grado 2
e' piccolo) sarebbe troppo lento sui pool da centinaia di migliaia di
colonne.

Ogni chiamata di `run_svm_cg`/`build_selected_features` materializza
comunque la matrice candidati esplicita (n_samples x n_candidati) per il
grado in corso - grande ma non enorme per grado <=4 (sotto i 2GB anche nel
caso peggiore, sonar grado 4), pero' moltiplicata per N_JOBS=64 in
parallelo potrebbe sommare a decine di GB. `safe_n_jobs` mette un tetto
dinamico soft sul parallelismo per le sole chiamate che costruiscono
questa matrice, tarato sulla RAM del server (755GB, con margine)."""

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

N_JOBS = 64  # allocazione dedicata dell'utente per questo riordino

MEMORY_BUDGET_GB = 300  # margine soft sui 755GB del server, vedi safe_n_jobs
BYTES_PER_FLOAT = 8

SOLVE_TIME_LIMIT = 15
SVC_MAX_ITER = 1_000_000
K_OUTER = 5
K_INNER = 5  # fisso, non piu' uno sweep - "nested 5+5" come 08/26
DEGREES = [2, 3, 4]
APPROX_MULTIPLIERS = [1, 2, 5, 10, 20, 50]
APPROX_N_COMPONENTS_CAP = 10_000
APPROX_RANDOM_STATE = 25

Cs = [10.0 ** (e / 2) for e in range(-6, 7)]  # griglia standard, 13 valori
BALANCES = [False, True]

TASK_TIME_BUDGET = {
    "cancer": 5 * 60,
    "churn": 5 * 60,
    "german": 15 * 60,
    "ionosphere": 5 * 60,
    "sonar": 15 * 60,
}

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
COMMON_METRICS = ["wall_times"] + ["objectives"] + QUALITY_METRICS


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
    """Valore peggiore possibile per una metrica - usato SOLO quando un
    fold fallisce al primissimo solve Gurobi (nessuna iterazione
    registrata, traiettoria vuota): una C che fallisce subito deve essere
    penalizzata come pessima, non far crashare l'aggregazione."""
    return 1.0 if metric == "FPR" else 0.0


def final_value(value, metric=None):
    """Ultimo valore di una traiettoria. Se la traiettoria e' vuota (CG
    fallita prima di registrare anche una sola iterazione), ritorna il
    caso peggiore per quella metrica invece di far esplodere un
    IndexError su value[-1]."""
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
    """Pool candidati per il kernel omogeneo (x.y)^degree: un monomio per
    ogni multi-indice di grado `degree` sulle feature base (combinazioni
    CON ripetizione), scalato per il coefficiente multinomiale sqrt(degree!
    / prod(molteplicita'!)) cosi' che il prodotto scalare nello spazio
    esplicito coincida esattamente con (x.y)^degree - per degree=2 questo
    riduce esattamente allo sqrt(2) storico sui termini incrociati.
    Dipende solo dal numero di feature base (non dai dati): calcolato una
    volta sola per grado, mai dentro il ciclo caldo."""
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


def build_kernel_matrix(base_features, kernel_spec):
    """Materializza l'intero pool candidati (n_samples x n_candidati) per
    il grado di `kernel_spec`. Accumulo iterativo (un fattore alla volta)
    invece di un tensore 3D intermedio: tiene il picco di memoria a
    ~2x la matrice finale invece di ~degree x, indipendente dal grado."""
    combo_indices = kernel_spec["combo_indices"]
    matrix = np.ones((base_features.shape[0], combo_indices.shape[0]))
    for k in range(combo_indices.shape[1]):
        matrix *= base_features[:, combo_indices[:, k]]
    matrix *= kernel_spec["coeffs"]
    return matrix


def build_selected_columns(base_features, kernel_spec, selected_idx):
    """Come build_kernel_matrix ma costruisce SOLO le colonne scelte
    (selected_idx), non l'intero pool - usato dalla baseline SVC_L, dove
    materializzare l'intero pool per poi tenerne solo una manciata di
    colonne sarebbe uno spreco enorme a grado alto."""
    combo_indices = kernel_spec["combo_indices"][selected_idx]
    coeffs = kernel_spec["coeffs"][selected_idx]
    matrix = np.ones((base_features.shape[0], len(selected_idx)))
    for k in range(combo_indices.shape[1]):
        matrix *= base_features[:, combo_indices[:, k]]
    matrix *= coeffs
    return matrix


def safe_n_jobs(n_samples, n_candidates):
    """Tetto dinamico su N_JOBS per le chiamate che materializzano
    l'intero pool candidati esplicito (build_kernel_matrix dentro
    run_svm_cg): a grado alto su dataset con molte feature una singola
    matrice puo' pesare qualche GB, e N_JOBS=64 in parallelo potrebbe
    sommare a centinaia di GB. Il server ha 755GB di RAM; MEMORY_BUDGET_GB
    lascia un margine di sicurezza, non e' pensato come limite stretto."""
    per_call_gb = n_samples * n_candidates * BYTES_PER_FLOAT * 2 / 1e9
    if per_call_gb <= 0:
        return N_JOBS
    return max(1, min(N_JOBS, int(MEMORY_BUDGET_GB / per_call_gb)))


def solve_primal(train_features, train_labels, c_vector):
    """Motore `cold_barrier`: Method=2, Crossover=0, ricostruito da zero -
    la macchina "grezza" di questa sotto-iterazione, non ancora
    warm-started (quello e' scelta della 04)."""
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


def run_svm_cg(raw_train, labels_train, kernel_spec, train_idx, test_idx, C, balanced, time_budget):
    """CG grezza, no rule: un solo run, direttamente sui dati passati (che
    siano un fold interno o l'intero outer_train - la funzione non lo sa e
    non le importa, e' sempre lo stesso algoritmo solitario della 02
    storica), sul pool candidati del grado indicato da `kernel_spec`.
    Salva l'intera traiettoria (ogni iterazione della CG), non solo il
    valore finale."""
    scaler = StandardScaler()
    scaler.fit(raw_train[train_idx])
    scaled = scaler.transform(raw_train)

    kernel_names = kernel_spec["names"]
    kernel_matrix = build_kernel_matrix(scaled, kernel_spec)
    n_candidates = len(kernel_names)
    selected = [0] * n_candidates

    fold_train_labels = labels_train[train_idx]
    fold_test_labels = labels_train[test_idx]
    c_vector = per_row_C(fold_train_labels, C, balanced)

    current_features = scaled.copy()
    data = {m: [] for m in ["gurobi_times"] + COMMON_METRICS}
    added = 0
    failed = False
    timed_out = False
    wall_start = time.time()

    while sum(selected) <= len(selected):
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        tr_feat = current_features[train_idx]
        te_feat = current_features[test_idx]

        fold_wall_start = time.time()
        weights, bias, objective, gtime, dual = solve_primal(tr_feat, fold_train_labels, c_vector)
        fold_wall = time.time() - fold_wall_start

        if weights is None:
            failed = True
            break

        predictions = np.where(te_feat @ weights + bias >= 0, 1, -1)
        recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(fold_test_labels, predictions)

        data["gurobi_times"] += [gtime]
        data["wall_times"] += [fold_wall]
        data["objectives"] += [objective]
        data["recall"] += [recall]
        data["precision"] += [precision]
        data["accuracy"] += [accuracy]
        data["FPR"] += [fpr]
        data["f1"] += [f1]
        data["balanced_accuracy"] += [balanced_accuracy]
        data["mcc"] += [mcc]

        gradient = np.asarray(-(fold_train_labels * dual) @ kernel_matrix[train_idx, :])
        min_value = float(gradient.min())
        if min_value >= 0:
            break

        index = int(gradient.argmin())
        while selected[index] == 1 and min_value < 0:
            gradient[index] = 0
            min_value = float(gradient.min())
            index = int(gradient.argmin())

        if min_value >= 0:
            break

        selected[index] = 1
        added += 1
        current_features = np.hstack([current_features, kernel_matrix[:, index][:, None]])

    data["total_wall_time"] = time.time() - wall_start
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = [kernel_names[i] for i in range(len(selected)) if selected[i] == 1]
    return data


def run_svc_selection(raw_train, labels_train, k, degree, C, balanced, time_budget):
    """SVC_KT allo stesso grado della SVM in corso, usata SOLO per la
    scelta interna di C - identica a 26/08 ma generalizzata a grado
    qualsiasi invece di fissa a 2."""
    def poly_kernel(X, Y, degree=degree):
        return (X @ Y.T) ** degree

    n_negative = int(np.sum(labels_train == -1))
    n_positive = int(np.sum(labels_train == 1))

    data = {"C": C, "degree": degree, "balanced": balanced, "recall": [], "precision": [], "accuracy": [],
            "FPR": [], "f1": [], "balanced_accuracy": [], "mcc": []}

    wall_start = time.time()
    for train_idx, test_idx in k_fold_splits(n_negative, n_positive, k):
        train_features = raw_train[train_idx]
        train_labels = labels_train[train_idx]
        test_features = raw_train[test_idx]
        test_labels = labels_train[test_idx]

        scaler = StandardScaler()
        train_features = scaler.fit_transform(train_features)
        test_features = scaler.transform(test_features)

        class_weight = class_weights(train_labels) if balanced else None
        model = SVC(kernel=poly_kernel, C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)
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
    for metric in QUALITY_METRICS:
        data[metric] = sum(data[metric]) / k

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


def fit_evaluate_svc_kt(train_raw, train_labels, test_raw, test_labels, degree, C, balanced):
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)
    class_weight = class_weights(train_labels) if balanced else None

    def poly_kernel(X, Y, degree=degree):
        return (X @ Y.T) ** degree

    wall_start = time.time()
    model = SVC(kernel=poly_kernel, C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)
    model.fit(train_scaled, train_labels)
    wall_time = time.time() - wall_start

    predictions = model.predict(test_scaled)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)
    result = metrics_dict(recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc)
    result["total_wall_time"] = wall_time
    result["converged"] = model.fit_status_ == 0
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


def _svc_kt_C_task(train_raw, train_labels, k, degree, balanced, C):
    n_negative = int(np.sum(train_labels == -1))
    n_positive = int(np.sum(train_labels == 1))

    fold_metrics = []
    for inner_train_idx, inner_test_idx in k_fold_splits(n_negative, n_positive, k):
        fold_metrics += [
            fit_evaluate_svc_kt(
                train_raw[inner_train_idx], train_labels[inner_train_idx],
                train_raw[inner_test_idx], train_labels[inner_test_idx], degree, C, balanced,
            )
        ]

    mcc_mean = sum(m["mcc"] for m in fold_metrics) / k
    return {"degree": degree, "C": C, "fold_metrics": fold_metrics, "mcc_mean": mcc_mean}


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


def search_and_finalize_svc_kt(train_raw, train_labels, test_raw, test_labels, k, balanced):
    """Baseline SVC_KT multi-grado indipendente dalla SVM (nessuno spazio
    esplicito da riusare, il kernel trick non lo materializza mai) -
    calcolata una sola volta per variante e riusata come riferimento
    "curva gradi" per ciascuno dei gradi della SVM."""
    tasks = [(degree, C) for degree in DEGREES for C in Cs]
    flat = Parallel(n_jobs=N_JOBS)(
        delayed(_svc_kt_C_task)(train_raw, train_labels, k, degree, balanced, C) for degree, C in tasks
    )

    by_degree = {}
    for degree in DEGREES:
        grid_d = [row for row in flat if row["degree"] == degree]
        chosen_C = max(grid_d, key=lambda row: row["mcc_mean"])["C"]
        final = fit_evaluate_svc_kt(train_raw, train_labels, test_raw, test_labels, degree, chosen_C, balanced)
        by_degree[degree] = {"C_grid": grid_d, "chosen_C": chosen_C, "final": final}

    return by_degree


def search_and_finalize_svc_approx(train_raw, train_labels, test_raw, test_labels, k, balanced, degree, n_selected):
    """SVC_A per il SOLO grado in corso, sized su n_selected (il numero di
    colonne scelte dalla SVM a QUESTO grado) - a differenza di SVC_KT, la
    dimensione dello sketch deve seguire la SVM del grado corrispondente,
    non ha senso condividerla tra gradi diversi."""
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


def run_outer_fold(kernel_specs, raw_features, labels, outer_train_idx, outer_test_idx, time_budget):
    train_raw = raw_features[outer_train_idx]
    train_labels = labels[outer_train_idx]
    test_raw = raw_features[outer_test_idx]
    test_labels = labels[outer_test_idx]

    result = {}
    for balanced in BALANCES:
        variant = "sbilanciata" if balanced else "normale"

        svc_kt_result = search_and_finalize_svc_kt(train_raw, train_labels, test_raw, test_labels, K_INNER, balanced)

        by_degree = {}
        for degree in DEGREES:
            kernel_spec = kernel_specs[degree]
            n_jobs_pool = safe_n_jobs(len(train_raw), kernel_spec["combo_indices"].shape[0])

            # SVC_KT allo STESSO grado, usata SOLO per la scelta interna di
            # C della SVM a questo grado (survives/total_distance) - stesso
            # criterio di 08/26, ripetuto per ciascun grado.
            svc_rows = Parallel(n_jobs=N_JOBS)(
                delayed(run_svc_selection)(train_raw, train_labels, K_INNER, degree, C, balanced, time_budget)
                for C in Cs
            )
            svc_by_C = {row["C"]: row for row in svc_rows}

            # Giro interno: 5 fold FISSI, un run di CG grezza (no rule) per
            # fold, SOLO per scegliere C - le colonne che sceglie qui non
            # sono riusate da nessuna parte.
            inner_splits = list(k_fold_splits(
                int(np.sum(train_labels == -1)), int(np.sum(train_labels == 1)), K_INNER
            ))
            svm_tasks = [
                (train_raw, train_labels, kernel_spec, inner_train_idx, inner_test_idx, C, balanced, time_budget)
                for C in Cs
                for inner_train_idx, inner_test_idx in inner_splits
            ]
            svm_flat = Parallel(n_jobs=n_jobs_pool)(delayed(run_svm_cg)(*args) for args in svm_tasks)

            # Traiettoria RAW di ogni singolo fold interno (C, fold_idx) -
            # salvata per intero (principio "salviamo tutto"), non solo
            # l'aggregato usato per scegliere C.
            task_keys = [(C, fold_idx) for C in Cs for fold_idx in range(K_INNER)]
            svm_inner_raw = [
                {"C": C, "fold_idx": fold_idx, **trajectory}
                for (C, fold_idx), trajectory in zip(task_keys, svm_flat)
            ]

            svm_by_C = {}
            idx = 0
            for C in Cs:
                fold_rows = svm_flat[idx: idx + K_INNER]
                idx += K_INNER
                aggregated = {"C": C}
                for metric in ["gurobi_times"] + COMMON_METRICS:
                    aggregated[metric] = sum(final_value(r[metric], metric) for r in fold_rows) / K_INNER
                aggregated["total_wall_time"] = sum(r["total_wall_time"] for r in fold_rows)
                aggregated["failed"] = any(r["failed"] for r in fold_rows)
                aggregated["timed_out"] = any(r["timed_out"] for r in fold_rows)
                svm_by_C[C] = aggregated

            svm_rows = list(svm_by_C.values())
            survivors, winner, fallback = choose_combo(svm_rows, svc_by_C)
            svm_chosen_C = winner["C"]

            # Fit finale: CG grezza SOLITARIA, un solo run su tutto
            # l'outer_train - le colonne che sceglie QUI (non quelle del
            # giro interno) definiscono lo spazio esplicito per SVC_L e la
            # dimensione relativa per SVC_A. Traiettoria completa salvata.
            final_svm = run_svm_cg(
                raw_features, labels, kernel_spec, outer_train_idx, outer_test_idx, svm_chosen_C, balanced, time_budget
            )
            n_selected = len(final_svm["selected_names"])
            final_svm_summary = dict(final_svm)
            final_svm_summary["n_selected_features"] = n_selected
            for metric in QUALITY_METRICS + ["objectives"]:
                final_svm_summary[f"{metric}_final"] = final_value(final_svm[metric], metric)

            svc_primal_result = search_and_finalize_svc_primal(
                kernel_spec, final_svm["selected_names"], train_raw, train_labels, test_raw, test_labels, K_INNER, balanced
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
                "svm_selection_grid_raw": svm_inner_raw,
                "svc_kt_deg_selection_grid": svc_rows,
                "svm": final_svm_summary,
                "svc_primal_same_space": svc_primal_result,
                "svc_approx_by_multiplier": svc_approx_result,
            }

        result[variant] = {
            "outer_test_size": len(outer_test_idx),
            "svc_kt_by_degree": svc_kt_result,
            "by_degree": by_degree,
        }

    return result


def compute_summary(outer_results):
    """Fattorizzata fuori da main() cosi' puo' essere richiamata anche sui
    checkpoint intermedi (outer_results parziale, non solo a fine
    dataset) - un crash a meta' non deve lasciare solo dati grezzi
    illeggibili, il checkpoint parziale ha gia' un summary valido su
    quanti outer fold sono completati finora."""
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
                summary[variant][f"svm_deg{degree}_{metric}_std"] = float(np.std(svm_values)) if svm_values else None

                svc_primal_values = [
                    r[variant]["by_degree"][degree]["svc_primal_same_space"]["final"][metric]
                    for r in outer_results
                ]
                summary[variant][f"svc_primal_deg{degree}_{metric}_mean"] = sum(svc_primal_values) / len(svc_primal_values)
                summary[variant][f"svc_primal_deg{degree}_{metric}_std"] = float(np.std(svc_primal_values))

                kt_values = [r[variant]["svc_kt_by_degree"][degree]["final"][metric] for r in outer_results]
                summary[variant][f"svc_kt_deg{degree}_{metric}_mean"] = sum(kt_values) / len(kt_values)
                summary[variant][f"svc_kt_deg{degree}_{metric}_std"] = float(np.std(kt_values))

                for multiplier in APPROX_MULTIPLIERS:
                    approx_values = [
                        r[variant]["by_degree"][degree]["svc_approx_by_multiplier"][multiplier]["final"][metric]
                        for r in outer_results
                    ]
                    key = f"svc_approx_deg{degree}_x{multiplier}_{metric}"
                    summary[variant][f"{key}_mean"] = sum(approx_values) / len(approx_values)
                    summary[variant][f"{key}_std"] = float(np.std(approx_values))

        summary[variant]["svm_chosen_Cs_by_degree"] = {
            degree: [r[variant]["by_degree"][degree]["svm_chosen_C"] for r in outer_results]
            for degree in DEGREES
        }
        summary[variant]["svc_primal_chosen_Cs_by_degree"] = {
            degree: [r[variant]["by_degree"][degree]["svc_primal_same_space"]["chosen_C"] for r in outer_results]
            for degree in DEGREES
        }
        summary[variant]["svc_kt_chosen_Cs_by_degree"] = {
            degree: [r[variant]["svc_kt_by_degree"][degree]["chosen_C"] for r in outer_results]
            for degree in DEGREES
        }
        summary[variant]["svc_approx_chosen_Cs_by_degree_multiplier"] = {
            degree: {
                multiplier: [
                    r[variant]["by_degree"][degree]["svc_approx_by_multiplier"][multiplier]["chosen_C"]
                    for r in outer_results
                ]
                for multiplier in APPROX_MULTIPLIERS
            }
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
    """Scritto dopo OGNI outer fold, non solo a fine dataset - un crash a
    meta' lascia comunque su disco i risultati degli outer fold gia'
    completati, con un summary valido su quelli, invece di perdere tutto
    il run fino a quel punto."""
    summary = compute_summary(outer_results)
    with open(f"primo_test_nested_{name}.json", "w") as f:
        json.dump(
            {
                "outer_folds": outer_results,
                "summary": summary,
                "degrees": DEGREES,
                "approx_multipliers": APPROX_MULTIPLIERS,
                "approx_n_components_cap": APPROX_N_COMPONENTS_CAP,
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
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    print(f"{name}: precalcolo pool candidati per grado {DEGREES}...", flush=True)
    kernel_specs = {degree: build_kernel_spec(base_columns, degree) for degree in DEGREES}
    for degree in DEGREES:
        print(f"  grado {degree}: {len(kernel_specs[degree]['names'])} candidati", flush=True)

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))

    print(f"{name}: {K_OUTER} outer, {K_INNER} inner (fisso), gradi {DEGREES}, budget {time_budget/60:.0f} min/task", flush=True)

    outer_results = []
    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        print(f"  outer fold {i+1}/{K_OUTER}...", flush=True)
        outer_results += [
            run_outer_fold(kernel_specs, raw_features, labels, outer_train_idx, outer_test_idx, time_budget)
        ]
        checkpoint(name, outer_results, complete=(i + 1 == K_OUTER))
        print(f"  outer fold {i+1}/{K_OUTER}: checkpoint scritto", flush=True)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
