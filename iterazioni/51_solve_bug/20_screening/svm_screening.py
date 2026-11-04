import itertools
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

# Ventesima iterazione: terza leva del capitolo (screening pre-Gurobi),
# sommata sopra le due leve gia' testate (beam width, 17; filtro sul peso,
# 18) invece di sostituirle - come gia' deciso col relatore, il beam
# aggressivo B^2 (19) resta escluso perche' a parita' di B perde in
# qualita' su 42/52 confronti contro il beam denso, senza un vantaggio di
# tempo abbastanza sistematico da giustificarlo.
#
# Screening: prima ancora che il pool di una fase venga passato al ciclo
# di selezione greedy (round per round, guidato dal gradiente Gurobi), ogni
# colonna candidata riceve un punteggio economico (nessun solve, nessuna
# ottimizzazione) calcolato una sola volta sui K_INNER fold interni; solo
# chi supera un taglio percentile (mai una soglia assoluta - vedi memoria
# di progetto "soglie relative non assolute") sopravvive ed entra nel ciclo
# di selezione vero e proprio. Tre regole:
#   - varianza: scarta candidati quasi costanti sul train fold (nessun
#     potere separatore per costruzione), percentile sulla varianza della
#     colonna stessa;
#   - correlazione: |corr(colonna, label)| sul train fold, un segnale
#     diretto ma univariato e cieco alle interazioni (a differenza del
#     filtro sul peso di 18, che guarda il modello gia' ottimizzato);
#   - redundancy: |corr(colonna, colonna gia' nel modello)| massimo tra
#     tutte le colonne gia' accettate, percentile ribaltato (si tiene la
#     frazione MENO ridondante, non la piu' punteggiata) - punta alla
#     diversita' del pool, non alla sua intensita' di segnale.
# Ogni punteggio e' calcolato per fold sui soli indici di train, poi
# mediato sui K_INNER fold - stessa convenzione gia' usata per il ranking
# dei generatori in 19 e per il gradiente aggregato in 09-19: il pool
# candidato deve restare identico tra i fold (la selezione e' condivisa),
# quindi anche il taglio dello screening deve esserlo.
#
# Beam e filtro restano ORTOGONALI allo screening (leve diverse, sommabili,
# gia' individuate come tali nel capitolo): lo screening taglia il pool
# PRIMA che la fase inizi; il beam tronca la selezione greedy A META' fase
# (n_selected_this_layer >= beam_width); il filtro taglia i sopravvissuti
# DOPO che la fase e' conversa per intero, in base al peso. I due
# esperimenti (beam+screening, filtro+screening) condividono lo stesso
# script e la stessa coda parallela (un solo file, una sola run per
# dataset, su richiesta esplicita dell'utente), ma restano leve separate:
# nessun job usa contemporaneamente beam E filtro.
#
# Griglie (decisione esplicita utente + relatore, sessione di progettazione
# dedicata):
#   - B: tutti i valori gia' usati in 17 TRANNE il massimo per dataset (il
#     valore piu' costoso, gia' il piu' vicino a "nessun taglio" - escluso
#     per tenere sotto controllo il costo totale della griglia, non per
#     scarsa qualita').
#   - tau: gli stessi 7 valori gia' noti da 18 (0.90..0.30, passo 0.10),
#     tau=0.20 ESCLUSO - outlier di costo gia' documentato (5h25m su un
#     singolo fold di churn normale) - e tau=0.10 mai testato per lo stesso
#     motivo. L'utente ha esplicitamente rifiutato un tetto rigido (top-K
#     fisso) per poter reintrodurre 0.20 in sicurezza: avrebbe reso il
#     confronto tra i punti della griglia non piu' omogeneo (vedi memoria
#     di progetto "soglie relative non assolute").
#   - percentile di screening: 0.9, 0.8, ..., 0.1 (9 valori, stesso passo
#     di tau), applicati a tutte e tre le regole di screening.
# Griglia "super-intensiva" per esplicita richiesta dell'utente ("tanto
# domani studio, il codice puo' andare avanti per molto tempo") - deroga
# consapevole al vincolo di durata pratica dei run altrove nel progetto,
# non una nuova convenzione.
BEAM_WIDTHS = {"churn": list(range(1, 12)), "orange": list(range(1, 14))}
FILTER_THRESHOLDS = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
SCREENING_RULES = ["variance", "correlation", "redundancy"]
SCREENING_PERCENTILES = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]

# Tetto sul grado: stessi valori gia' usati per ciascun meccanismo in
# isolamento (30 per il beam in 17/19, 20 per il filtro in 18) - non
# rimessi in discussione qui, lo screening si somma sopra un meccanismo
# gia' calibrato, non lo sostituisce.
MAX_DEGREE_BEAM = 30
MAX_DEGREE_FILTRO = 20

K_OUTER = 5
K_INNER = 5

Cs = [0.1, 0.3162, 1, 3.162, 10, 31.62]
LAMBDAS = [3]
BALANCES = [False, True]

N_JOBS = 32

# Checkpoint ogni CHECKPOINT_EVERY job completati invece che a ogni singolo
# job (come 16-19): a questa scala (decine di migliaia di job per fold)
# scrivere l'intero buckets su disco a ogni completamento satura l'I/O
# senza benefico reale - il resume resta comunque granulare per fold
# intero (vedi main: solo len(outer_folds) viene controllato), quindi il
# checkpoint infra-fold serve solo a monitorare l'avanzamento nei log, non
# alla correttezza del resume.
CHECKPOINT_EVERY = 50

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
        " in 05-08 e 15-19. Sbilanciamento ~5.4:1 (495 churn su 3150), il"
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
    """Identica a 09-19: nessun TimeLimit impostato su Gurobi, il solve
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
    09-19."""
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
    la base, grado 1 - mai ristretta, a differenza di 19) e uno da names_b
    (le colonne di grado K-1 sopravvissute alla fase precedente, dopo beam
    o filtro)."""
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
    """Punteggio per candidato, mediato sui K_INNER fold interni (solo
    indici di train di ciascun fold) - identico principio di aggregazione
    gia' usato per il ranking dei generatori in 19 e per il gradiente in
    09-19. Ritorna (scores, keep_highest): keep_highest=True significa che
    il taglio percentile tiene i punteggi PIU' alti (varianza,
    correlazione), False che tiene i PIU' bassi (redundancy - si tiene la
    frazione meno ridondante)."""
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
    """Taglio percentile (mai assoluto - vedi memoria di progetto "soglie
    relative non assolute"): ricalcolato da zero su OGNI fase, sul pool di
    QUELLA fase soltanto - la frazione tenuta e' sempre `percentile`, il
    numero assoluto di sopravvissuti varia fase per fase con quanti
    candidati c'erano. Ritorna gli indici (posizioni in names_full /
    colonne di matrix_by_fold) da tenere, sempre almeno 1 (caso limite di
    tante colonne a punteggio identico che altrimenti svuoterebbe il
    pool)."""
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


def run_svm_selection_screening(
    base_columns,
    raw_base_features,
    labels,
    k,
    C,
    lambda_value,
    balanced,
    rule,
    mode,
    beam_width,
    filter_threshold,
    screening_rule,
    screening_percentile,
    max_degree,
    log_tag="",
):
    """Fonde 17 (beam) e 18 (filtro sul peso) in un solo meccanismo
    parametrico (`mode` in {"beam","filtro"}), con lo screening pre-Gurobi
    (20, nuovo) applicato identicamente in entrambe le modalita', subito
    dopo la costruzione del pool di ogni fase e prima del ciclo di
    selezione greedy. La base (grado 1) resta SEMPRE l'intera base, mai
    ristretta (a differenza di 19, escluso da questa run) - lo screening
    taglia solo i CANDIDATI della fase corrente, mai le feature raw."""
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
        "mode": mode,
        "beam_width": beam_width,
        "filter_threshold": filter_threshold,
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
    column_weight_diagnostics = []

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
        this_layer_columns = []  # [(name, index_in_w_list), ...]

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
            col_index = len(warm_folds[0].w) - 1
            this_layer_columns += [(winning_name, col_index)]

            if mode == "beam" and len(this_layer_columns) >= beam_width:
                break

        n_selected_this_layer = len(this_layer_columns)

        # Sopravvissuti alla fase: in modalita' filtro, soglia sul peso
        # come 18 (sopravvive chi ha |peso| medio >= filter_threshold *
        # peso massimo della fase). In modalita' beam, TUTTE le colonne
        # selezionate in fase sopravvivono senza altro taglio - sono gia'
        # limitate a <= beam_width dal break sopra. Il peso viene comunque
        # calcolato e salvato in entrambi i casi (convenzione "salviamo
        # tutto": informativo anche quando non guida la selezione).
        #
        # BUG FIX (trovato dopo il crash di churn, fold 2): dopo l'ultima
        # add_column() di una fase, il modello potrebbe non essere tornato
        # OPTIMAL (Method=0 a caldo su colonne candidate numericamente
        # estreme - lo screening per varianza le seleziona apposta) senza
        # che nessun controllo lo intercetti prima di leggere .weights(),
        # a differenza del ciclo round-per-round che verifica .ok() a ogni
        # iterazione successiva. Se l'ultima add_column della fase e'
        # anche l'ultima del job (es. beam_width raggiunto subito dopo),
        # quel controllo non scatta mai: AttributeError non gestita,
        # 'Unable to retrieve attribute X'. Stessa struttura, stesso
        # rischio latente, presente anche in 18 (mai innescato li',
        # griglia troppo piccola per incontrarlo) - non toccato, i
        # risultati di 18 restano validi cosi' come sono.
        survivor_names = []
        survivor_values_by_fold = [None] * k
        if not failed and n_selected_this_layer > 0 and not all(
            warm_folds[fold_i].ok() for fold_i in range(k)
        ):
            failed = True
        if not failed and n_selected_this_layer > 0:
            fold_weights = [warm_folds[fold_i].weights() for fold_i in range(k)]
            scores = []
            for name, idx in this_layer_columns:
                per_fold_abs = [abs(fold_weights[fold_i][idx]) for fold_i in range(k)]
                scores += [float(np.mean(per_fold_abs))]
            max_score = max(scores) if scores else 0.0

            if mode == "filtro":
                survived_mask = [
                    (max_score > 0 and s >= filter_threshold * max_score) for s in scores
                ]
            else:
                survived_mask = [True for _ in scores]

            for (name, idx), score, survived in zip(this_layer_columns, scores, survived_mask):
                column_weight_diagnostics += [
                    {
                        "name": name,
                        "degree": degree,
                        "score": score,
                        "survived": survived,
                    }
                ]
                if survived:
                    survivor_names += [name]
            survivor_positions = [
                current_features_by_fold[0].shape[1] - n_selected_this_layer + i
                for i, survived in enumerate(survived_mask) if survived
            ]
            for fold_i in range(k):
                survivor_values_by_fold[fold_i] = current_features_by_fold[fold_i][
                    :, survivor_positions
                ]

        layer_diagnostics += [
            {
                "degree": degree,
                "n_candidates_before_screening": n_candidates_before_screening,
                "n_candidates": n_candidates_layer,
                "n_selected": n_selected_this_layer,
                "n_survivors": len(survivor_names),
                "beam_width": beam_width,
                "filter_threshold": filter_threshold,
                "screening_rule": screening_rule,
                "screening_percentile": screening_percentile,
                "wall_time": time.time() - layer_wall_start,
                "failed": failed,
                "hit_beam_width": mode == "beam" and n_selected_this_layer >= beam_width,
            }
        ]
        print(
            f"[SCREENING] {log_tag} degree={degree}"
            f" n_candidates_pre={n_candidates_before_screening}"
            f" n_candidates_post={n_candidates_layer}"
            f" n_selected_fase={n_selected_this_layer} n_survivors={len(survivor_names)}"
            f" n_selected_tot={len(selected_order)}"
            f" tempo_fase={time.time() - layer_wall_start:.1f}s"
            f" tempo_tot={time.time() - wall_start:.1f}s",
            flush=True,
        )

        if failed:
            break
        if n_selected_this_layer == 0:
            break

        stopped_by_degree_cap = degree >= max_degree
        if stopped_by_degree_cap:
            break
        if not survivor_names:
            break

        prev_layer_selected_names = survivor_names
        prev_layer_selected_values_by_fold = survivor_values_by_fold
        degree += 1

    data["total_wall_time"] = time.time() - wall_start
    data["failed"] = failed
    data["timed_out"] = False
    data["selected_names"] = selected_order
    data["round_diagnostics"] = round_diagnostics
    data["column_scale_diagnostics"] = column_scale_diagnostics
    data["layer_diagnostics"] = layer_diagnostics
    data["column_weight_diagnostics"] = column_weight_diagnostics
    data["max_degree_reached"] = (
        max(column_degree(n) for n in selected_order) if selected_order else 1
    )
    data["stopped_by_degree_cap"] = stopped_by_degree_cap
    print(
        f"[SCREENING] {log_tag} FATTO max_degree={data['max_degree_reached']}"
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


def choose_combo(svm_rows, svc_by_C):
    """Identica a 08-19 - vedi li' per i 4 livelli di fallback."""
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


def combo_summary(rows, winner):
    """Una entry per OGNI combinazione C x lambda di un dato punto di
    griglia (mode/beam_width-o-filter_threshold/screening_rule/percentile).
    A questa scala (61.560 job totali, contro le poche centinaia di 17-19)
    salvare round_diagnostics/column_scale_diagnostics/
    column_weight_diagnostics per intero su OGNI riga (non solo il
    vincitore) gonfierebbe i JSON finali a ~4.5GB, stimato da dati reali di
    19 (74KB/job medi a MAX_DEGREE pieno) - nessuno script di plotting o
    analisi, in nessuna iterazione precedente, ha mai letto quei campi se
    non su `winner_full` (gia' salvato per intero altrove, vedi
    build_new_algo_result). Deviazione esplicita e concordata con l'utente
    dalla convenzione "salva tutto" di 09-19: qui il dettaglio round-per-
    round/colonna-per-colonna resta completo SOLO sulla riga vincente,
    le altre 5 C tengono solo i conteggi (n_rounds/n_columns_scaled/
    n_weight_diagnostics) - riduce la stima a ~750MB-1GB, senza perdere
    nulla che venga effettivamente consultato."""
    result = []
    for row in rows:
        degrees = [column_degree(n) for n in row["selected_names"]]
        is_winner = row is winner
        entry = {
            "C": row["C"],
            "lambda": row["lambda"],
            "mode": row["mode"],
            "beam_width": row.get("beam_width"),
            "filter_threshold": row.get("filter_threshold"),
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
            "layer_diagnostics": row["layer_diagnostics"],
            "is_winner": is_winner,
        }
        if is_winner:
            entry["round_diagnostics"] = row["round_diagnostics"]
            entry["column_scale_diagnostics"] = row["column_scale_diagnostics"]
            entry["column_weight_diagnostics"] = row["column_weight_diagnostics"]
        else:
            entry["n_rounds"] = len(row["round_diagnostics"])
            entry["n_columns_scaled"] = len(row["column_scale_diagnostics"])
            entry["n_weight_diagnostics"] = len(row["column_weight_diagnostics"])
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
    """Fit finale - identico a 15-19: riceve la lista ordinata di TUTTE le
    colonne selezionate (anche quelle scartate come generatrici da filtro
    o screening, mai rimosse dal modello), a prescindere da come sono
    state scelte."""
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


def build_new_algo_result(
    rows, winner, survivors, fallback, degenerate, final_svm, parallel_wall_time
):
    degrees = [column_degree(n) for n in winner["selected_names"]]
    n_failed = sum(1 for row in rows if row["failed"])
    n_timed_out = sum(1 for row in rows if row["timed_out"])
    selection_wall_time = sum(row["total_wall_time"] for row in rows)
    result = {
        "mode": winner["mode"],
        "beam_width": winner.get("beam_width"),
        "filter_threshold": winner.get("filter_threshold"),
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
        "all_combos": combo_summary(rows, winner),
        "svm": final_svm,
        "svc": None,
    }
    return result


def save_checkpoint(name, config, outer_results, in_progress=None):
    """Scrittura atomica (file temporaneo + os.replace) - identica a
    16-19."""
    path = f"screening_{name}.json"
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


def run_mixed_parallel_checkpointed(n_jobs, tagged_delayed_calls, on_update, checkpoint_every=CHECKPOINT_EVERY):
    """Come 16-19, ma con checkpoint ogni `checkpoint_every` completamenti
    invece che a ogni singolo job: a questa scala (decine di migliaia di
    job per fold, beam+filtro+screening insieme in un'unica coda) scrivere
    l'intero buckets su disco a ogni completamento satura l'I/O senza
    benefico reale - il resume resta comunque granulare per fold intero
    (solo len(outer_folds) viene controllato in main), quindi il
    checkpoint infra-fold serve solo a monitorare l'avanzamento nei log,
    non alla correttezza del resume."""
    start = time.time()
    buckets = {}
    n_done = 0
    for tag, row in Parallel(n_jobs=n_jobs, verbose=10, return_as="generator_unordered")(
        tagged_delayed_calls
    ):
        row["queue_finish_elapsed"] = time.time() - start
        buckets.setdefault(tag, []).append(row)
        n_done += 1
        if n_done % checkpoint_every == 0:
            on_update(buckets)
    on_update(buckets)
    return buckets


def run_outer_fold_screening(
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

    beam_widths_this_dataset = BEAM_WIDTHS[name]

    in_progress = {"outer_fold_index": outer_fold_index, "buckets": {}}

    def checkpoint(buckets):
        in_progress["buckets"] = {str(k): v for k, v in buckets.items()}
        save_checkpoint(name, config, outer_results_so_far, in_progress)

    beam_calls = (
        delayed(_tagged)(
            ("beam", B, screening_rule, percentile, balanced),
            run_svm_selection_screening,
            base_columns,
            train_raw,
            train_labels,
            K_INNER,
            C,
            lambda_value,
            balanced,
            rule,
            "beam",
            B,
            None,
            screening_rule,
            percentile,
            MAX_DEGREE_BEAM,
            log_tag=(
                f"fold={outer_fold_index} mode=beam B={B} screen={screening_rule}"
                f"@{percentile:.1f} variant={'sbilanciata' if balanced else 'normale'}"
                f" C={C:.4g} lambda={lambda_value}"
            ),
        )
        for B in beam_widths_this_dataset
        for screening_rule in SCREENING_RULES
        for percentile in SCREENING_PERCENTILES
        for balanced in BALANCES
        for C in Cs
        for lambda_value in LAMBDAS
    )

    filtro_calls = (
        delayed(_tagged)(
            ("filtro", tau, screening_rule, percentile, balanced),
            run_svm_selection_screening,
            base_columns,
            train_raw,
            train_labels,
            K_INNER,
            C,
            lambda_value,
            balanced,
            rule,
            "filtro",
            None,
            tau,
            screening_rule,
            percentile,
            MAX_DEGREE_FILTRO,
            log_tag=(
                f"fold={outer_fold_index} mode=filtro tau={tau} screen={screening_rule}"
                f"@{percentile:.1f} variant={'sbilanciata' if balanced else 'normale'}"
                f" C={C:.4g} lambda={lambda_value}"
            ),
        )
        for tau in FILTER_THRESHOLDS
        for screening_rule in SCREENING_RULES
        for percentile in SCREENING_PERCENTILES
        for balanced in BALANCES
        for C in Cs
        for lambda_value in LAMBDAS
    )

    tagged_calls = itertools.chain(beam_calls, filtro_calls)

    parallel_start = time.time()
    buckets = run_mixed_parallel_checkpointed(n_jobs, tagged_calls, checkpoint)
    combined_queue_wall_time = time.time() - parallel_start

    result = {"outer_test_size": len(outer_test_idx), "combined_queue_wall_time": combined_queue_wall_time}
    for balanced in BALANCES:
        variant = "sbilanciata" if balanced else "normale"
        svc_by_C = {row["C"]: row for row in baseline_fold[variant]["svc_grid"]}

        variant_result = {"beam_screening": {}, "filtro_screening": {}}

        for B in beam_widths_this_dataset:
            for screening_rule in SCREENING_RULES:
                for percentile in SCREENING_PERCENTILES:
                    rows = buckets.get(("beam", B, screening_rule, percentile, balanced), [])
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
                    key = f"beam_{B}_{screening_rule}_{percentile:.1f}"
                    variant_result["beam_screening"][key] = entry

        for tau in FILTER_THRESHOLDS:
            for screening_rule in SCREENING_RULES:
                for percentile in SCREENING_PERCENTILES:
                    rows = buckets.get(("filtro", tau, screening_rule, percentile, balanced), [])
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
                    key = f"filtro_{tau:.2f}_{screening_rule}_{percentile:.1f}"
                    variant_result["filtro_screening"][key] = entry

        print(
            f"[SCREENING] fold={outer_fold_index} variant={variant} FATTO"
            f" (tutti i B/tau x regole x percentili)",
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

    n_beam = len(BEAM_WIDTHS[name])
    n_filtro = len(FILTER_THRESHOLDS)
    n_screen = len(SCREENING_RULES) * len(SCREENING_PERCENTILES)
    n_jobs_per_fold = (n_beam + n_filtro) * n_screen * len(BALANCES) * len(Cs) * len(LAMBDAS)
    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, n_jobs={n_jobs},"
        f" beam_widths={BEAM_WIDTHS[name]}, filter_thresholds={FILTER_THRESHOLDS},"
        f" screening_rules={SCREENING_RULES}, screening_percentiles={SCREENING_PERCENTILES},"
        f" ~{n_jobs_per_fold} job per outer fold, ~{n_jobs_per_fold * K_OUTER} job totali,"
        f" NESSUN limite di tempo - beam e filtro riusati identici a 17/18 in isolamento"
        f" (senza screening) per il confronto finale, non ricalcolati qui.",
        flush=True,
    )

    config = {
        "n_jobs": n_jobs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "lambdas": LAMBDAS,
        "beam_widths": BEAM_WIDTHS[name],
        "filter_thresholds": FILTER_THRESHOLDS,
        "screening_rules": SCREENING_RULES,
        "screening_percentiles": SCREENING_PERCENTILES,
        "max_degree_cap_beam": MAX_DEGREE_BEAM,
        "max_degree_cap_filtro": MAX_DEGREE_FILTRO,
        "time_limits": None,
        "column_scaling": True,
        "compute_svc": False,
        "baseline_json_path": baseline_path,
        "baseline_summary_reference": baseline_data.get("summary"),
        "algorithm_notes": (
            "screening (20): terza leva, sommata sopra beam (17) e filtro"
            " sul peso (18) - beam^2 aggressivo (19) escluso, perde in"
            " qualita' su 42/52 confronti a parita' di B senza vantaggio"
            " di tempo sistematico. Lo screening taglia il pool di OGNI"
            " fase, prima del ciclo di selezione greedy, per percentile"
            " (mai soglia assoluta): variance (varianza della colonna sul"
            " train fold, tiene il top score), correlation (|corr(colonna,"
            " label)| sul train fold, tiene il top score), redundancy"
            " (|corr(colonna, colonna gia' nel modello)| massimo, tiene il"
            " BOTTOM score - la frazione meno ridondante). Punteggio"
            " mediato sui K_INNER fold, taglio identico su tutti - il pool"
            " deve restare condiviso tra i fold per la selezione greedy"
            " aggregata. Beam e filtro restano leve ortogonali allo"
            " screening e tra loro: nessun job usa contemporaneamente"
            " beam e filtro. Griglie: B = tutti i valori di 17 tranne il"
            " massimo per dataset; tau = 7 valori gia' noti da 18"
            " (0.90-0.30, passo 0.10, 0.20 escluso per costo - outlier"
            " gia' documentato); percentile screening = 0.9..0.1 passo"
            " 0.1, su tutte e tre le regole. MAX_DEGREE invariato per"
            " ciascun meccanismo (30 beam, 20 filtro, gia' calibrati in"
            " isolamento)."
        ),
        "dataset_notes": DATASET_NOTES.get(name, "nessuna nota specifica per questo dataset"),
    }

    outer_results = []
    checkpoint_path = f"screening_{name}.json"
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
            run_outer_fold_screening(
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
        for group, keys_iter in (
            (
                "beam_screening",
                [
                    f"beam_{B}_{sr}_{p:.1f}"
                    for B in BEAM_WIDTHS[name]
                    for sr in SCREENING_RULES
                    for p in SCREENING_PERCENTILES
                ],
            ),
            (
                "filtro_screening",
                [
                    f"filtro_{tau:.2f}_{sr}_{p:.1f}"
                    for tau in FILTER_THRESHOLDS
                    for sr in SCREENING_RULES
                    for p in SCREENING_PERCENTILES
                ],
            ),
        ):
            summary[variant][group] = {}
            for key in keys_iter:
                summary[variant][group][key] = {}
                for metric in [
                    "recall", "precision", "accuracy", "FPR", "f1",
                    "balanced_accuracy", "mcc", "total_wall_time",
                ]:
                    svm_values = [
                        r[variant][group][key]["svm"][metric]
                        for r in outer_results
                        if r[variant][group][key]["svm"] is not None
                    ]
                    summary[variant][group][key][f"svm_{metric}_mean"] = (
                        sum(svm_values) / len(svm_values) if svm_values else None
                    )
                    summary[variant][group][key][f"svm_{metric}_std"] = (
                        float(np.std(svm_values)) if svm_values else None
                    )
                summary[variant][group][key]["chosen_combos"] = [
                    (r[variant][group][key]["chosen_C"], r[variant][group][key]["chosen_lambda"])
                    for r in outer_results
                ]
                summary[variant][group][key]["any_fallback"] = any(
                    r[variant][group][key]["fallback"] for r in outer_results
                )
                summary[variant][group][key]["n_degenerate_outer_folds"] = sum(
                    r[variant][group][key]["degenerate"] for r in outer_results
                )
                selection_times = [
                    r[variant][group][key]["selection_wall_time"] for r in outer_results
                ]
                summary[variant][group][key]["selection_wall_time_mean"] = (
                    sum(selection_times) / len(selection_times)
                )
                summary[variant][group][key]["selection_wall_time_std"] = float(
                    np.std(selection_times)
                )
                degrees = [r[variant][group][key]["max_degree"] for r in outer_results]
                summary[variant][group][key]["max_degree_mean"] = sum(degrees) / len(degrees)
                summary[variant][group][key]["max_degree_std"] = float(np.std(degrees))
                summary[variant][group][key]["n_stopped_by_degree_cap"] = sum(
                    1 for r in outer_results
                    if r[variant][group][key]["winner_full"]["stopped_by_degree_cap"]
                )
                summary[variant][group][key]["n_combos_failed_total"] = sum(
                    r[variant][group][key]["n_combos_failed"] for r in outer_results
                )
                summary[variant][group][key]["n_combos_timed_out_total"] = sum(
                    r[variant][group][key]["n_combos_timed_out"] for r in outer_results
                )

    total_run_wall_time = time.time() - run_wall_start
    summary["total_run_wall_time"] = total_run_wall_time

    final_path = f"screening_{name}.json"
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
