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

# Ventiduesima iterazione: screening pre-Gurobi (terza leva del capitolo,
# introdotta in 20) testato DA SOLO per la prima volta - in 20 era sempre
# sommato a beam o a filtro sul peso, mai isolato (lezione imparata,
# vedi todo.md: "lo screening e' nato gia' combinato con beam/filtro, non
# si sa ancora quanto valga isolato"). Qui il motore di selezione e'
# ExhaustiveSearch pura (nessun beam_width, nessun filtro sul peso dopo la
# fase - IDENTICO a 15/17-senza-beam): l'unico taglio sul pool e' lo
# screening stesso, applicato a ogni fase prima del ciclo di selezione
# greedy, esattamente come in 20.
#
# Meccanismo di screening (identico a 20, non toccato): ogni colonna
# candidata di una fase riceve un punteggio economico (nessun solve Gurobi)
# calcolato una sola volta sui K_INNER fold interni; solo chi supera un
# taglio percentile (mai una soglia assoluta - vedi memoria di progetto
# "soglie relative non assolute") sopravvive ed entra nel ciclo di
# selezione vero e proprio guidato dal gradiente. Tre regole:
#   - variance: percentile sulla varianza della colonna sul train fold,
#     tiene il TOP score (scarta candidati quasi costanti);
#   - correlation: |corr(colonna, label)| sul train fold, tiene il TOP
#     score (segnale diretto ma univariato, cieco alle interazioni);
#   - redundancy: |corr(colonna, colonna gia' nel modello)| massimo tra
#     tutte le colonne gia' accettate, tiene il BOTTOM score (si tiene la
#     frazione MENO ridondante, punta alla diversita' del pool).
# Punteggio mediato sui K_INNER fold (solo indici di train) - il pool
# candidato deve restare identico tra i fold, quindi anche il taglio dello
# screening deve esserlo.
#
# Nessuna nozione di "sopravvissuti dopo la fase" qui (a differenza del
# filtro sul peso di 18/20): TUTTE le colonne scelte dal ciclo greedy in
# una fase diventano generatrici per la fase successiva, esattamente come
# in ExhaustiveSearch/17-senza-beam. L'unico punto della pipeline dove lo
# screening agisce e' PRIMA del ciclo greedy, sul pool appena costruito.
#
# BUG FIX riportato da 20 (trovato dopo un crash reale su churn, fold 2):
# dopo l'ultima add_column() di una fase, il modello potrebbe non essere
# tornato OPTIMAL (Method=0 a caldo su colonne candidate numericamente
# estreme - lo screening per varianza le seleziona apposta) senza che
# nessun controllo lo intercetti prima di usare le colonne di quella fase
# come generatrici della fase successiva. Qui il controllo esplicito
# .ok() e' fatto subito dopo il ciclo greedy di ogni fase, prima di
# proseguire al grado successivo.
#
# Cap sul grado: ABBASSATO da 30 a 10 dopo audit del run reale su churn
# (nohup.out, fold 1, dopo il taglio dei percentili 0.6-0.9). MAX_DEGREE=30
# era stato ereditato da 17/19 "per prudenza", ma li' era sicuro perche' il
# BEAM tiene un tetto fisso sul pool per fase - lo screening taglia solo
# una PERCENTUALE del pool, quindi se il pool cresce (regola correlation,
# certi C/bilanciamento) la percentuale cresce con lui e niente lo ferma
# prima del cap. Misurato: 3 combo su 180 (correlation, percentile
# 0.3-0.5, C basso o C=1) con crescita esponenziale del costo per fase -
# es. correlation@0.4/sbilanciata/C=0.1: 292s a grado 10, 30209s (8.4h) a
# grado 16 e ancora in salita, MAI arrivato al cap di 30. Un cap piu' alto
# (20) NON basta: estrapolando la stessa crescita, quel combo avrebbe
# impiegato giorni per arrivarci. Cap=10 lo risolve (292s, stesso ordine
# di grandezza di 15, l'ExhaustiveSearch pura originale senza beam - non a
# caso lo stesso valore, stesso motivo: nessun meccanismo che limiti il
# pool per fase). Costo per gli altri 177 combo, quelli "sani": TRADE-OFF
# esplicito, non gratuito - i combo con crescita lineare (es.
# variance@0.1/normale/C=1: 1 colonna per grado, 29 colonne a grado 30 in
# soli 5.9s) si fermeranno a ~9-10 colonne invece di ~29-90, un modello
# piu' povero per costruzione. Stesso tipo di taglio gia' fatto su
# C/tau/B in altre iterazioni: costo vs completezza, va scritto in
# analisi.typ e va validato a posteriori sull'MCC risultante (se il
# taglio penalizza la qualita' va rivisto, non ignorato). Stessa
# revisione da fare anche in 25 (motore ancora piu' esposto: zero
# beam/screening/PCA/filtro, quindi zero bound sul pool).
MAX_DEGREE = 10

# Percentili 0.6-0.9 RIMOSSI dopo audit del run reale su churn (nohup.out,
# fold 1): screening cosi' debole non taglia quasi nulla del pool per fase,
# il costo per job si avvicina a ExhaustiveSearch pura (identico a
# meta_exhaustive, gia' noto da 15/17) ma ripetuto per 3 regole x 6 C x 2
# bilanciamenti - alcuni job osservati ancora in corso oltre le 2.7h, a
# meta' del cap di grado, con costo per fase crescente (pool candidati
# ancora in crescita). Stesso tipo di intervento gia' fatto sull'asse C/tau
# in altre iterazioni: si taglia l'estremo che costa senza aggiungere
# informazione nuova (0.6-0.9 ~ nessuno screening, gia' rappresentato da
# meta_exhaustive). Se in fase di assemblaggio finale servisse comunque il
# punto debole della griglia, va rimesso li' - qui resta fuori solo per
# limite di tempo del run in isolamento.
SCREENING_RULES = ["variance", "correlation", "redundancy"]
SCREENING_PERCENTILES = [0.5, 0.4, 0.3, 0.2, 0.1]

K_OUTER = 5
K_INNER = 5

Cs = [0.1, 0.3162, 1, 3.162, 10, 31.62]
LAMBDAS = [3]
BALANCES = [False, True]

# SVC con trucco del kernel non calcolata (come 17/19/20) - meta_exhaustive
# resta il riferimento di qualita', classic il riferimento di tempo,
# entrambi riusati da final_{name}_motore_migliore.json (15) senza
# ricalcolo.
COMPUTE_SVC = False

N_JOBS = 32

# Griglia molto piu' piccola di 20 (nessun asse beam/filtro): 3 regole x 9
# percentili x 2 bilanciamenti x 6 C x 1 lambda = 324 job per outer fold,
# 1620 totali per dataset - checkpoint a ogni job completato (come 16-19),
# non serve il batching ogni-50 di 20 (pensato per le decine di migliaia
# di job di quella griglia).
BASELINE_JSON = {
    "churn": "final_churn_motore_migliore.json",
    "orange": "final_orange_motore_migliore.json",
}

DATASET_NOTES = {
    "orange": (
        "orange: Orange Telecom Churn Dataset (merge churn-bigml-80 +"
        " churn-bigml-20, 3333 righe), 15 feature numeriche continue/di"
        " conteggio + label Churn (colonne categoriche/binarie tolte in"
        " prepare_orange.py, vedi 13_meta_kernel_exhaustive_search)."
    ),
    "churn": (
        "churn: dataset telecom churn iraniano (3150 righe, 13 feature"
        " numeriche, nessuna categorica/binaria da togliere), gia' usato"
        " in 05-08 e 15-20. Sbilanciamento ~5.4:1 (495 churn su 3150), il"
        " piu' marcato tra i dataset usati nel progetto."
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
    """Identica a 09-20: nessun TimeLimit impostato su Gurobi, il solve
    gira fino a OPTIMAL vero."""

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
    """Motore del fit finale (Method=2/barrier, Crossover=1), scelto in
    14_scelta_motore_fit - vedi li' per il confronto tra motori."""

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
    """Pool statico grado 2 (base x base, quadrati inclusi) - identico a
    09-20."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def build_cross_kernel_matrix(names_a, values_a, names_b, values_b):
    """Prodotto incrociato bipartito: un fattore da names_a (sempre TUTTA
    la base, grado 1 - mai ristretta, come 17/20) e uno da names_b (le
    colonne di grado K-1 selezionate nella fase precedente, gia' filtrate
    dallo screening di quella fase)."""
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
    """StandardScaler indipendente per questa colonna soltanto (fit sui
    soli valori di train del fold), applicato subito dopo la selezione."""
    scaler = StandardScaler()
    scaler.fit(column[train_idx].reshape(-1, 1))
    return scaler.transform(column.reshape(-1, 1)).flatten()


def compute_screening_scores(rule, matrix_by_fold, splits, labels, current_features_by_fold, k):
    """Identica a 20: punteggio per candidato, mediato sui K_INNER fold
    interni (solo indici di train). Ritorna (scores, keep_highest):
    keep_highest=True significa che il taglio percentile tiene i punteggi
    PIU' alti (varianza, correlazione), False che tiene i PIU' bassi
    (redundancy - si tiene la frazione meno ridondante)."""
    if rule == "variance":
        per_fold = [
            np.var(matrix_by_fold[i][splits[i][0]], axis=0) for i in range(k)
        ]
        return np.mean(per_fold, axis=0), True

    if rule == "correlation":
        per_fold = []
        for i in range(k):
            train_idx = splits[i][0]
            x = matrix_by_fold[i][train_idx]
            y = labels[train_idx].astype(float)
            x_centered = x - x.mean(axis=0)
            y_centered = y - y.mean()
            num = x_centered.T @ y_centered
            denom = np.sqrt((x_centered ** 2).sum(axis=0)) * np.sqrt((y_centered ** 2).sum())
            denom = np.where(denom == 0, np.inf, denom)
            per_fold += [np.abs(num / denom)]
        return np.mean(per_fold, axis=0), True

    if rule == "redundancy":
        per_fold = []
        for i in range(k):
            train_idx = splits[i][0]
            x = matrix_by_fold[i][train_idx]
            ref = current_features_by_fold[i][train_idx]
            if ref.shape[1] == 0:
                per_fold += [np.zeros(x.shape[1])]
                continue
            x_c = x - x.mean(axis=0)
            ref_c = ref - ref.mean(axis=0)
            x_norm = np.sqrt((x_c ** 2).sum(axis=0))
            ref_norm = np.sqrt((ref_c ** 2).sum(axis=0))
            x_norm = np.where(x_norm == 0, np.inf, x_norm)
            ref_norm = np.where(ref_norm == 0, np.inf, ref_norm)
            cov = x_c.T @ ref_c
            corr = np.abs(cov / (x_norm[:, None] * ref_norm[None, :]))
            per_fold += [corr.max(axis=1)]
        return np.mean(per_fold, axis=0), False

    raise ValueError(f"regola di screening sconosciuta: {rule}")


def screen_pool(rule, percentile, matrix_by_fold, splits, labels, current_features_by_fold, k):
    """Identica a 20: taglio percentile (mai assoluto - vedi memoria di
    progetto "soglie relative non assolute"), ricalcolato da zero su OGNI
    fase, sul pool di QUELLA fase soltanto. Ritorna gli indici da tenere,
    sempre almeno 1."""
    scores, keep_highest = compute_screening_scores(
        rule, matrix_by_fold, splits, labels, current_features_by_fold, k
    )
    n = len(scores)
    if n == 0:
        return list(range(n))

    if keep_highest:
        threshold = np.percentile(scores, (1 - percentile) * 100)
        keep_idx = np.where(scores >= threshold)[0]
    else:
        threshold = np.percentile(scores, percentile * 100)
        keep_idx = np.where(scores <= threshold)[0]

    if len(keep_idx) == 0:
        best = int(np.argmax(scores) if keep_highest else np.argmin(scores))
        keep_idx = np.array([best])

    return sorted(keep_idx.tolist())


def run_svm_selection_exhaustive_screening(
    base_columns,
    raw_base_features,
    labels,
    k,
    C,
    lambda_value,
    balanced,
    rule,
    screening_rule,
    screening_percentile,
    log_tag="",
):
    """ExhaustiveSearch pura (nessun beam_width, nessun filtro sul peso
    dopo la fase - identica a 15/17-senza-beam) con lo screening pre-Gurobi
    di 20 applicato a ogni fase, prima del ciclo di selezione greedy. TUTTE
    le colonne scelte dal ciclo greedy in una fase diventano generatrici
    per la fase successiva (nessuna nozione di sopravvissuti/filtro
    aggiuntivo dopo la fase, a differenza del filtro sul peso di 18/20)."""
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(k_fold_splits(n_negative, n_positive, k))

    scaled_base_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled_base_by_fold += [scaler.transform(raw_base_features)]

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {
        "C": C,
        "lambda": lambda_value,
        "balanced": balanced,
        "screening_rule": screening_rule,
        "screening_percentile": screening_percentile,
    }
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
    stopped_by_degree_cap = False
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

        n_candidates_before_screening = len(names_full)
        keep_idx = screen_pool(
            screening_rule, screening_percentile, matrix_by_fold, splits, labels,
            current_features_by_fold, k,
        )
        names_full = [names_full[i] for i in keep_idx]
        matrix_by_fold = [matrix_by_fold[fold_i][:, keep_idx] for fold_i in range(k)]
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

        # BUG FIX riportato da 20 (vedi nota in testa al file): l'ultima
        # add_column() della fase potrebbe non essere tornata OPTIMAL senza
        # che il ciclo sopra lo intercettasse (nessun round successivo la
        # verifica se e' anche l'ultima della fase) - controllo esplicito
        # prima di usare le colonne di questa fase come generatrici della
        # fase successiva.
        if not failed and n_selected_this_layer > 0 and not all(
            warm_folds[fold_i].ok() for fold_i in range(k)
        ):
            failed = True

        layer_diagnostics += [
            {
                "degree": degree,
                "n_candidates_before_screening": n_candidates_before_screening,
                "n_candidates": n_candidates_layer,
                "n_selected": n_selected_this_layer,
                "wall_time": time.time() - layer_wall_start,
                "failed": failed,
            }
        ]
        print(
            f"[SCREENING-SOLITARIO] {log_tag} degree={degree}"
            f" n_candidates_pre={n_candidates_before_screening}"
            f" n_candidates_post={n_candidates_layer}"
            f" n_selected_fase={n_selected_this_layer}"
            f" n_selected_tot={len(selected_order)}"
            f" tempo_fase={time.time() - layer_wall_start:.1f}s"
            f" tempo_tot={time.time() - wall_start:.1f}s",
            flush=True,
        )

        if failed:
            break
        if n_selected_this_layer == 0:
            break

        stopped_by_degree_cap = degree >= MAX_DEGREE
        if stopped_by_degree_cap:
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
    data["timed_out"] = False
    data["selected_names"] = selected_order
    data["round_diagnostics"] = round_diagnostics
    data["column_scale_diagnostics"] = column_scale_diagnostics
    data["layer_diagnostics"] = layer_diagnostics
    data["max_degree_reached"] = (
        max(column_degree(n) for n in selected_order) if selected_order else 1
    )
    data["stopped_by_degree_cap"] = stopped_by_degree_cap
    print(
        f"[SCREENING-SOLITARIO] {log_tag} FATTO max_degree={data['max_degree_reached']}"
        f" n_selected_tot={len(selected_order)} tempo_tot={data['total_wall_time']:.1f}s"
        f" failed={failed} stopped_by_degree_cap={stopped_by_degree_cap}",
        flush=True,
    )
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
    return -total_distance(mine, svc)


def choose_combo(svm_rows, svc_by_C):
    """Identica a 08-20 - vedi li' per i 4 livelli di fallback."""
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
    """Una entry per OGNI combinazione C x lambda (6 righe per punto di
    griglia screening_rule/percentile) con dati completi - convenzione
    standard "salva tutto" di 09-19. A differenza di 20 (griglia 61.560
    job, richiedeva di tenere il dettaglio round-per-round solo sul
    vincitore per stare sotto qualche GB), qui la griglia e' molto piu'
    piccola (1620 job totali per dataset) - nessuna ragione per applicare
    la stessa deviazione, si torna al formato pieno."""
    result = []
    for row in rows:
        degrees = [column_degree(n) for n in row["selected_names"]]
        entry = {
            "C": row["C"],
            "lambda": row["lambda"],
            "screening_rule": row.get("screening_rule"),
            "screening_percentile": row.get("screening_percentile"),
            "n_selected": len(row["selected_names"]),
            "max_degree": max(degrees) if degrees else 1,
            "failed": row["failed"],
            "timed_out": row["timed_out"],
            "total_wall_time": row["total_wall_time"],
            "mcc": row["mcc"][-1] if row["mcc"] else None,
            "selected_names": row["selected_names"],
            "stopped_by_degree_cap": row.get("stopped_by_degree_cap"),
            "metrics_trajectory": {metric: row[metric] for metric in COMMON_METRICS},
            "round_diagnostics": row["round_diagnostics"],
            "column_scale_diagnostics": row["column_scale_diagnostics"],
            "layer_diagnostics": row["layer_diagnostics"],
        }
        result += [entry]
    return result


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
    """Fit finale - identico a 15-20."""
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


def build_new_algo_result(rows, winner, survivors, fallback, degenerate, final_svm, parallel_wall_time):
    degrees = [column_degree(n) for n in winner["selected_names"]]
    n_failed = sum(1 for row in rows if row["failed"])
    n_timed_out = sum(1 for row in rows if row["timed_out"])
    selection_wall_time = sum(row["total_wall_time"] for row in rows)
    result = {
        "screening_rule": winner.get("screening_rule"),
        "screening_percentile": winner.get("screening_percentile"),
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
        "svc": None,
        "final_margin_vs_svc": None,
    }
    return result


def save_checkpoint(name, config, outer_results, in_progress=None):
    """Scrittura atomica (file temporaneo + os.replace) - identica a
    16-20."""
    path = f"screening_solitario_{name}.json"
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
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
    os.replace(tmp_path, path)


def _tagged(tag, fn, *args, **kwargs):
    return tag, fn(*args, **kwargs)


def run_mixed_parallel_checkpointed(n_jobs, tagged_delayed_calls, on_update):
    """Identica a 16-19 - griglia piccola (324 job/fold), checkpoint a ogni
    singolo completamento, nessun bisogno del batching ogni-50 di 20."""
    start = time.time()
    buckets = {}
    for tag, row in Parallel(n_jobs=n_jobs, verbose=10, return_as="generator_unordered")(
        tagged_delayed_calls
    ):
        row["queue_finish_elapsed"] = time.time() - start
        buckets.setdefault(tag, []).append(row)
        on_update(buckets)
    return buckets


def run_outer_fold_screening_solitario(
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
    baseline_fold,
):
    train_raw = raw_features[outer_train_idx]
    train_labels = labels[outer_train_idx]
    test_raw = raw_features[outer_test_idx]
    test_labels = labels[outer_test_idx]

    in_progress = {"outer_fold_index": outer_fold_index, "buckets": {}}

    def checkpoint(buckets):
        in_progress["buckets"] = {str(k): v for k, v in buckets.items()}
        save_checkpoint(name, config, outer_results_so_far, in_progress)

    tagged_calls = (
        delayed(_tagged)(
            (screening_rule, percentile, balanced),
            run_svm_selection_exhaustive_screening,
            base_columns,
            train_raw,
            train_labels,
            K_INNER,
            C,
            lambda_value,
            balanced,
            rule,
            screening_rule,
            percentile,
            log_tag=(
                f"fold={outer_fold_index} screen={screening_rule}@{percentile:.1f}"
                f" variant={'sbilanciata' if balanced else 'normale'}"
                f" C={C:.4g} lambda={lambda_value}"
            ),
        )
        for screening_rule in SCREENING_RULES
        for percentile in SCREENING_PERCENTILES
        for balanced in BALANCES
        for C in Cs
        for lambda_value in LAMBDAS
    )

    parallel_start = time.time()
    buckets = run_mixed_parallel_checkpointed(n_jobs, tagged_calls, checkpoint)
    combined_queue_wall_time = time.time() - parallel_start

    result = {"outer_test_size": len(outer_test_idx), "combined_queue_wall_time": combined_queue_wall_time}
    for balanced in BALANCES:
        variant = "sbilanciata" if balanced else "normale"
        svc_by_C = {row["C"]: row for row in baseline_fold[variant]["svc_grid"]}

        variant_result = {"exhaustive_screening": {}}
        for screening_rule in SCREENING_RULES:
            for percentile in SCREENING_PERCENTILES:
                rows = buckets.get((screening_rule, percentile, balanced), [])
                survivors, winner, fallback, degenerate = choose_combo(rows, svc_by_C)
                final_svm = final_fit_and_evaluate_exhaustive(
                    base_columns, train_raw, train_labels, test_raw, test_labels,
                    winner["selected_names"], winner["C"], balanced,
                )
                group_parallel_wall_time = max(
                    (r["queue_finish_elapsed"] for r in rows), default=0.0
                )
                entry = build_new_algo_result(
                    rows, winner, survivors, fallback, degenerate, final_svm,
                    group_parallel_wall_time,
                )
                key = f"{screening_rule}_{percentile:.1f}"
                variant_result["exhaustive_screening"][key] = entry
                print(
                    f"[SCREENING-SOLITARIO] fold={outer_fold_index} variant={variant}"
                    f" screen={key} FATTO C_scelto={winner['C']:.4g}"
                    f" mcc_finale={(final_svm['mcc'] if final_svm else None)}"
                    f" n_selected={len(winner['selected_names'])}"
                    f" max_degree={entry['max_degree']}"
                    f" tempo_tot={sum(r['total_wall_time'] for r in rows):.1f}s",
                    flush=True,
                )
        result[variant] = variant_result

    return result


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

    baseline_path = BASELINE_JSON[name]
    with open(baseline_path) as f:
        baseline_data = json.load(f)
    if len(baseline_data["outer_folds"]) != K_OUTER:
        raise ValueError(
            f"baseline {baseline_path} ha {len(baseline_data['outer_folds'])} outer fold,"
            f" attesi {K_OUTER} - split non allineati, non posso riusare svc_by_C da li'"
        )

    n_screen = len(SCREENING_RULES) * len(SCREENING_PERCENTILES)
    n_jobs_per_fold = n_screen * len(BALANCES) * len(Cs) * len(LAMBDAS)
    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, n_jobs={n_jobs},"
        f" screening_rules={SCREENING_RULES}, screening_percentiles={SCREENING_PERCENTILES},"
        f" MAX_DEGREE={MAX_DEGREE}, ~{n_jobs_per_fold} job per outer fold,"
        f" ~{n_jobs_per_fold * K_OUTER} job totali, NESSUN limite di tempo,"
        f" NESSUN beam/filtro (ExhaustiveSearch pura + screening) - classic/"
        f"meta_exhaustive riusati da {baseline_path}",
        flush=True,
    )

    config = {
        "n_jobs": n_jobs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "lambdas": LAMBDAS,
        "screening_rules": SCREENING_RULES,
        "screening_percentiles": SCREENING_PERCENTILES,
        "max_degree_cap": MAX_DEGREE,
        "time_limits": None,
        "svc_max_iter": None,
        "column_scaling": True,
        "compute_svc": COMPUTE_SVC,
        "baseline_json_path": baseline_path,
        "baseline_summary_reference": baseline_data.get("summary"),
        "algorithm_notes": (
            "screening_solitario (22): screening pre-Gurobi di 20 testato"
            " DA SOLO per la prima volta, sopra ExhaustiveSearch pura"
            " (nessun beam_width, nessun filtro sul peso dopo la fase -"
            " identico a 15/17-senza-beam). Lo screening taglia il pool di"
            " OGNI fase, prima del ciclo di selezione greedy, per"
            " percentile (mai soglia assoluta): variance (varianza della"
            " colonna sul train fold, tiene il top score), correlation"
            " (|corr(colonna, label)| sul train fold, tiene il top score),"
            " redundancy (|corr(colonna, colonna gia' nel modello)|"
            " massimo, tiene il BOTTOM score - la frazione meno"
            " ridondante). Punteggio mediato sui K_INNER fold, taglio"
            " identico su tutti i fold. Cap di grado MAX_DEGREE=10 (vedi"
            " commento alla costante: abbassato da 30 dopo audit reale,"
            " lo screening non bounda il pool come il beam quindi il"
            " cap alto da 17/19 non era sicuro qui). SVC con trucco del kernel non"
            " calcolata (COMPUTE_SVC=False) - meta_exhaustive resta il"
            " riferimento di qualita', classic il riferimento di tempo,"
            " entrambi riusati da final_{name}_motore_migliore.json (15)"
            " senza ricalcolo. Griglia ridotta rispetto a 20 (nessun asse"
            " B/tau): 3 regole x 5 percentili x 2 bilanciamenti x 6 C x 1"
            " lambda = 180 job per outer fold, 900 totali per dataset -"
            " permette di tornare al formato 'salva tutto' pieno"
            " (round_diagnostics/column_scale_diagnostics per OGNI"
            " combinazione, non solo il vincitore) senza il problema di"
            " spazio che aveva costretto 20 a salvare solo il vincitore"
            " per intero. Percentili 0.6-0.9 (screening debole, quasi nullo)"
            " rimossi dalla griglia dopo audit del run reale su churn: costo"
            " per job vicino a ExhaustiveSearch pura (identico a"
            " meta_exhaustive, gia' noto) ma ripetuto su tutta la griglia"
            " regola/C/bilanciamento, con job singoli oltre le 2.7h e non"
            " ancora a meta' del cap di grado. Nessuna perdita di"
            " informazione nuova attesa (0.6-0.9 ~ nessuno screening); il"
            " punto va rimesso in griglia solo in fase di assemblaggio"
            " finale, se servisse confrontarlo di nuovo. MAX_DEGREE"
            " ABBASSATO A 10 (era 30) dopo un secondo audit, ANCORA sui"
            " percentili 0.1-0.5: 3 combo su 180 (regola correlation,"
            " C basso o C=1) mostravano crescita ESPONENZIALE del costo"
            " per fase (pool non bounded dallo screening come lo sarebbe"
            " dal beam), fino a 8+ ore SENZA arrivare al cap di 30 -"
            " un cap a 20 non sarebbe bastato (stessa crescita,"
            " estrapolata a giorni). Cap=10 riporta al valore sicuro"
            " originale di 15 (ExhaustiveSearch senza beam). TRADE-OFF"
            " esplicito per i combo sani (crescita lineare, es. 1"
            " colonna/grado): si fermano a ~9-10 colonne invece di"
            " ~29-90 raggiungibili a grado 30 in pochi secondi - va"
            " validato sull'MCC risultante, non ignorato."
        ),
        "dataset_notes": DATASET_NOTES.get(name, "nessuna nota specifica per questo dataset"),
    }

    outer_results = []
    checkpoint_path = f"screening_solitario_{name}.json"
    if os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path) as f:
                previous = json.load(f)
            outer_results = previous.get("outer_folds", [])
        except json.JSONDecodeError as e:
            print(
                f"  ATTENZIONE: {checkpoint_path} esistente ma corrotto"
                f" ({e}) - riparto da zero per questo dataset invece di"
                f" fermarmi",
                flush=True,
            )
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
        baseline_fold = baseline_data["outer_folds"][i]
        outer_results += [
            run_outer_fold_screening_solitario(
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
                baseline_fold,
            )
        ]
        save_checkpoint(name, config, outer_results)

    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for screening_rule in SCREENING_RULES:
            for percentile in SCREENING_PERCENTILES:
                key = f"{screening_rule}_{percentile:.1f}"
                summary[variant][key] = {}
                for metric in [
                    "recall", "precision", "accuracy", "FPR", "f1",
                    "balanced_accuracy", "mcc", "total_wall_time",
                ]:
                    svm_values = [
                        r[variant]["exhaustive_screening"][key]["svm"][metric]
                        for r in outer_results
                        if r[variant]["exhaustive_screening"][key]["svm"] is not None
                    ]
                    summary[variant][key][f"svm_{metric}_mean"] = (
                        sum(svm_values) / len(svm_values) if svm_values else None
                    )
                    summary[variant][key][f"svm_{metric}_std"] = (
                        float(np.std(svm_values)) if svm_values else None
                    )
                summary[variant][key]["chosen_combos"] = [
                    (
                        r[variant]["exhaustive_screening"][key]["chosen_C"],
                        r[variant]["exhaustive_screening"][key]["chosen_lambda"],
                    )
                    for r in outer_results
                ]
                summary[variant][key]["any_fallback"] = any(
                    r[variant]["exhaustive_screening"][key]["fallback"] for r in outer_results
                )
                summary[variant][key]["n_degenerate_outer_folds"] = sum(
                    r[variant]["exhaustive_screening"][key]["degenerate"] for r in outer_results
                )
                selection_times = [
                    r[variant]["exhaustive_screening"][key]["selection_wall_time"]
                    for r in outer_results
                ]
                summary[variant][key]["selection_wall_time_mean"] = sum(
                    selection_times
                ) / len(selection_times)
                summary[variant][key]["selection_wall_time_std"] = float(
                    np.std(selection_times)
                )
                degrees = [
                    r[variant]["exhaustive_screening"][key]["max_degree"]
                    for r in outer_results
                ]
                summary[variant][key]["max_degree_mean"] = sum(degrees) / len(degrees)
                summary[variant][key]["max_degree_std"] = float(np.std(degrees))
                summary[variant][key]["n_stopped_by_degree_cap"] = sum(
                    1 for r in outer_results
                    if r[variant]["exhaustive_screening"][key]["winner_full"]["stopped_by_degree_cap"]
                )
                summary[variant][key]["n_combos_failed_total"] = sum(
                    r[variant]["exhaustive_screening"][key]["n_combos_failed"]
                    for r in outer_results
                )
                summary[variant][key]["n_combos_timed_out_total"] = sum(
                    r[variant]["exhaustive_screening"][key]["n_combos_timed_out"]
                    for r in outer_results
                )

    total_run_wall_time = time.time() - run_wall_start
    summary["total_run_wall_time"] = total_run_wall_time

    final_path = f"screening_solitario_{name}.json"
    final_tmp_path = f"{final_path}.tmp"
    with open(final_tmp_path, "w") as f:
        json.dump(
            {
                "config": config,
                "outer_folds": outer_results,
                "summary": summary,
                "complete": True,
            },
            f,
        )
    os.replace(final_tmp_path, final_path)

    print(f"FATTO in {total_run_wall_time / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
