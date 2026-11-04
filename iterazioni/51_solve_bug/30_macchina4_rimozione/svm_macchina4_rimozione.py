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

# Trentesima iterazione: macchina4, quarta delle macchine di assemblaggio.
# Base = macchina3 (29: screening pre-round + filtro sul peso a fine fase
# + criterio di stop patience), pool screening/filtro ereditato IDENTICO
# dal test statistico Friedman+Nemenyi della 27 (gia' riusato in 28/29):
# screening in {0.7,0.8,0.9}, filtro in {0.1,0.2,0.3} - 9 combo, stessa
# logica "dataset-agnostica" di Cs/lambda/screening_rule (valori fissi
# condivisi, non un dizionario per dataset).
#
# NIENTE PCA in questa macchina: la 28 (screening+filtro+PCA/PCA_weighted)
# non ha portato beneficio netto di MCC rispetto alla 27 pura su nessun
# incrocio dataset/variante tranne un pareggio (orange sbilanciata) -
# decisione esplicita dell'utente di lasciarla fuori dall'assemblaggio per
# ora, si rivaluta piu' avanti.
#
# Leva aggiunta qui: rimozione fisica delle colonne (dalla 24) - a
# differenza del filtro (27, "soft": non rimuove mai nulla dal modello,
# decide solo quali colonne generano il pool del grado successivo), la
# rimozione e' "hard": toglie fisicamente la colonna dal modello Gurobi
# (variabile rimossa, mai piu' rivalutata). Le due leve agiscono sullo
# STESSO tipo di segnale (peso/contributo medio assoluto della colonna sui
# fold interni) ma con soglie e conseguenze diverse, e vengono testate
# INSIEME cosi' come sono (nessun motivo a priori per disattivare l'una in
# presenza dell'altra) - punto di attenzione esplicito per l'analisi dei
# risultati: rischio di ridondanza tra le due leve, specialmente in
# modalita' "fine_fase" che nella 24 in isolamento era gia' concettualmente
# equivalente a "filtro+rimozione nello stesso punto di decisione" (vedi
# capitoli/meta_kernel.typ, sezione "Rimozione fisica delle colonne").
#
# Modalita' incluse: SOLO "dopo_colonna" (REMOVAL_MODES). "fine_run"
# escluso: nella 24 in isolamento e' risultato quasi sempre il
# peggiore/degenere su tutti gli incroci dataset/variante - stesso
# principio gia' applicato altrove nel progetto per eliminare varianti
# nettamente dominate (screening_rule fissato a "correlation", stop_mode
# fissato a "patience"). "fine_fase" escluso ANCH'ESSO qui, per decisione
# esplicita dell'utente: e' la modalita' concettualmente piu' ridondante
# con il filtro sul peso gia' presente nella macchina (stesso punto di
# decisione, sfoltimento aggregato sul peso a fine fase - vedi nota sopra),
# e nella 24 in isolamento perdeva comunque contro il filtro da solo.
# "dopo_colonna" resta l'unica modalita' testata qui perche' e' l'unica
# meccanicamente distinta dal filtro (rivaluta e rimuove fisicamente dopo
# OGNI singola colonna aggiunta, non solo a fine fase) - la domanda a cui
# questa iterazione risponde e' se QUESTA aggiunta specifica, da sola,
# migliora o peggiora la macchina ereditata dalla 29.
#
# INTERAZIONE NON BANALE rimozione+patience - rollback per NOME, non per
# POSIZIONE: nella 29 (nessuna rimozione fisica) il rollback al best round
# di patience prendeva semplicemente il PREFISSO posizionale di
# selected_order (le colonne erano sempre tutte ancora vive, in ordine).
# Qui non e' piu' valido: una colonna aggiunta al round i puo' essere
# stata fisicamente rimossa a un round successivo j>i, quindi
# "selected_order[:best_length]" includerebbe per errore colonne che NON
# erano piu' nel modello al momento del best_mcc. Soluzione: ad ogni round
# si salva uno SNAPSHOT delle colonne effettivamente vive in quel momento
# (live_names_by_fold[0], sempre uguale su tutti i fold per costruzione -
# la rimozione e' sempre decisa sulla media aggregata, mai fold per fold,
# stesso principio della 24), e il rollback ripristina quello snapshot
# esatto invece di un prefisso posizionale - vedi "best_live_names" nel
# codice sotto.
#
# Costo per outer fold: 3 (screening) x 3 (filtro) x |patience_pool| x 2
# (removal_mode) x |removal_threshold_pool| x 13 (C) x 1 (lambda) x 2
# (balance) - dipende dai pool vincitori/placeholder sotto, vedi guardie
# ValueError in main().
#
# Selezione interna contro meta_exhaustive (baseline fissa per
# outer_fold/variante, riletta da final_{name}_motore_migliore.json della
# 15, nessun ricalcolo) - stessa correzione metodologica di 27/28/29.
#
# CHECKPOINT: stesso schema di 27/28/29, scrittura ogni CHECKPOINT_EVERY
# job completati, scrittura atomica (tmp + os.replace), resume che salta i
# job gia' presenti nel checkpoint in corso.

MAX_DEGREE = {"churn": 10, "orange": 10}

SCREENING_RULE = "correlation"  # fissa, vedi nota in testa al file
SCREENING_PERCENTILES = [0.7, 0.8, 0.9]
FILTER_THRESHOLDS = [0.1, 0.2, 0.3]

STOP_MODE = "patience"  # fisso, vedi nota in testa al file (ereditato da 25/29)

REMOVAL_MODES = ["dopo_colonna"]  # "fine_fase" e "fine_run" esclusi, vedi nota in testa

# Pool vincente preso dalla 29 (Friedman+Nemenyi, stesso metodo gia' usato
# in 27 per screening/filtro): 9 trattamenti, blocchi = dataset x variante x
# screening_percentile x filter_threshold x fold, post-hoc Nemenyi su MCC
# per-fold - vedi 29_macchina3_stopping/friedman_patience_macchina3.py e la
# sezione finale di analisi.typ. Test fortemente significativo (aggregato:
# statistica 762.70, p=2.25e-159). Pool robusto: identico guardando churn da
# solo, orange aggiunge solo un valore adiacente (13). Rank-1 aggregato: 34.
WINNING_PATIENCE_VALUES = [21, 34, 55]

# Griglia piena ereditata identica dalla 24 (0.90..0.10, stesso principio
# gia' applicato a screening/filtro/patience prima di un test statistico:
# meglio lanciare largo e tagliare a posteriori con Friedman+Nemenyi che
# rischiare di perdere l'ottimo). La 24 in isolamento (senza screening/
# filtro/patience attivi) mostrava un picco sempre in zona intermedia (tau
# 0.30-0.60, mai 0.90 o 0.10 vincenti), ma il comportamento in combinazione
# con le altre leve - specie l'interazione con il filtro, che agisce sullo
# stesso segnale - non e' ancora verificato: decisione esplicita
# dell'utente di non tagliare a priori. Pool ridotto derivato dopo il run,
# stesso schema statistico gia' usato per patience tra 29 e 30.
WINNING_REMOVAL_THRESHOLDS = [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10]

K_OUTER = 5
K_INNER = 5

Cs = [10.0 ** (e / 2) for e in range(-6, 7)]  # griglia piena, 13 valori, 0.001..1000
LAMBDAS = [3]
BALANCES = [False, True]

N_JOBS = 48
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
        " in 05-08 e 15-29. Sbilanciamento ~5.4:1 (495 churn su 3150), il"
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


def record(
    bucket, weights, bias, objective, gurobi_time, wall_time, test_features, test_labels
):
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
    """Come 24 (non 29): le colonne oltre la base sono tenute in un
    dizionario nome->Var (self.added_vars) invece che in una lista
    posizionale, per supportare la rimozione fisica per nome
    (remove_column) - le feature di base (self.base_w) non vengono mai
    rimosse. Necessario qui perche' a differenza della 29 questa macchina
    rimuove fisicamente colonne dal modello Gurobi."""

    def __init__(self, train_features, train_labels, c_vector):
        self.train_labels = train_labels

        self.model = gp.Model("SVM_warm")
        self.model.setParam("Threads", 1)
        self.model.setParam("OutputFlag", 0)
        self.model.setParam("Method", 0)
        self.model.setParam("LogFile", os.devnull)

        n = train_features.shape[1]
        self.base_w = list(self.model.addVars(n, lb=-gp.GRB.INFINITY, name="w").values())
        self.added_names = []
        self.added_vars = {}
        self.b = self.model.addVar(lb=-gp.GRB.INFINITY, name="b")
        self.slack = self.model.addVars(train_features.shape[0], lb=0.0, name="slack")

        self.constrs = []
        for t, (feature, label) in enumerate(zip(train_features, train_labels)):
            c = self.model.addConstr(
                label * (gp.quicksum(self.base_w[j] * feature[j] for j in range(n)) + self.b)
                >= 1 - self.slack[t],
                name=f"hyperplane_{t}",
            )
            self.constrs += [c]

        self.model.setObjective(
            0.5 * gp.quicksum(wi * wi for wi in self.base_w)
            + gp.quicksum(
                float(c_vector[t]) * self.slack[t] for t in range(len(self.constrs))
            ),
            gp.GRB.MINIMIZE,
        )

        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start

    def add_column(self, name, values):
        # nome Gurobi progressivo e corto (solo per display interno) - il
        # nome REALE della colonna vive solo in self.added_names/
        # self.added_vars, mai passato a Gurobi: a gradi alti i nomi di
        # colonna concatenano "#" ripetutamente e superano facilmente il
        # limite di 255 caratteri di Gurobi.
        new_w = self.model.addVar(
            lb=-gp.GRB.INFINITY, name=f"w{len(self.base_w) + len(self.added_names)}"
        )
        self.model.setObjective(
            self.model.getObjective() + 0.5 * new_w * new_w, gp.GRB.MINIMIZE
        )
        for t, constr in enumerate(self.constrs):
            self.model.chgCoeff(constr, new_w, self.train_labels[t] * values[t])
        self.added_names += [name]
        self.added_vars[name] = new_w

        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start

    def remove_column(self, name):
        var = self.added_vars.pop(name)
        self.added_names.remove(name)
        self.model.remove(var)

        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start

    def ok(self):
        return self.model.Status == gp.GRB.OPTIMAL

    def weights(self):
        """Ordine: base + colonne vive nell'ordine di aggiunta (meno le
        rimosse) - deve restare coerente con build_current_matrix."""
        return [wi.X for wi in self.base_w] + [self.added_vars[n].X for n in self.added_names]

    def bias(self):
        return self.b.X

    def dual_multiplier(self):
        return np.array([c.Pi for c in self.constrs])


class ColdBarrierCrossoverFit:
    """Motore del fit finale (Method=2/barrier, Crossover=1), scelto in
    14_scelta_motore_fit - identico a 15-29."""

    def __init__(self, train_features, train_labels, c_vector):
        self.model = gp.Model("SVM_final")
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
                >= 1 - slack[t]
            )

        self.model.setObjective(
            0.5 * gp.quicksum(wi * wi for wi in self.w)
            + gp.quicksum(
                float(c_vector[t]) * slack[t] for t in range(train_features.shape[0])
            ),
            gp.GRB.MINIMIZE,
        )
        self.model.optimize()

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
    """names_a = base intera (grado 1, mai ristretta); names_b = colonne
    SOPRAVVISSUTE al filtro (soft) della fase precedente, gia' al netto di
    eventuale rimozione (hard) gia' applicata."""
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


def build_current_matrix(scaled_base, column_store, live_names):
    """Ricostruisce la matrice di feature 'viva' (base + colonne
    attualmente nel modello, nell'ordine di aggiunta) - MAI un array
    persistente cresciuto in append-only, perche' con la rimozione le
    colonne vive non formano piu' necessariamente un blocco contiguo
    (identico a 24). Costo trascurabile: poche decine di colonne."""
    if not live_names:
        return scaled_base
    return np.column_stack([scaled_base] + [column_store[n] for n in live_names])


def average_abs_weights(warm_folds, names, k):
    """Peso medio assoluto sui K_INNER fold per ciascun nome - sia filtro
    che rimozione decidono SEMPRE su questa media aggregata, mai fold per
    fold (il pool/il set vivo deve restare identico tra i fold)."""
    return {
        n: float(np.mean([abs(warm_folds[i].added_vars[n].X) for i in range(k)]))
        for n in names
    }


def decide_survivors_filtro(scores, filter_threshold):
    """Filtro SOFT (27/29): chi ha peso medio >= filter_threshold * peso
    massimo TRA I VALUTATI sopravvive come generatore del grado successivo
    - non rimuove mai nulla dal modello."""
    if not scores:
        return []
    max_score = max(scores.values())
    if max_score <= 0:
        return []
    return [n for n, s in scores.items() if s >= filter_threshold * max_score]


def decide_removals(scores, tau):
    """Rimozione HARD (24): chi ha peso medio < tau * peso massimo TRA I
    VALUTATI in questo controllo viene rimosso fisicamente - soglia
    relativa, mai assoluta."""
    if not scores:
        return set()
    max_score = max(scores.values())
    if max_score <= 0:
        return set()
    return {n for n, s in scores.items() if s < tau * max_score}


def apply_removals(to_remove, warm_folds, column_store_by_fold, live_names_by_fold, k):
    """Rimuove fisicamente le colonne (da Gurobi, dal column store, dai
    nomi vivi) su TUTTI i fold contemporaneamente - stessa lista di nomi
    ovunque, mai decisioni fold-specifiche (identico a 24)."""
    for name in to_remove:
        for i in range(k):
            warm_folds[i].remove_column(name)
            del column_store_by_fold[i][name]
            live_names_by_fold[i].remove(name)


def compute_screening_scores(matrix_by_fold, splits, labels, k):
    """Regola FISSA a correlation: punteggio |corr(colonna, label)|
    mediato sui K_INNER fold (solo indici di train), tiene il TOP score."""
    per_fold = []
    for i in range(k):
        train_idx = splits[i][0]
        x = matrix_by_fold[i][train_idx]
        y = labels[train_idx].astype(float)
        x_centered = x - x.mean(axis=0)
        y_centered = y - y.mean()
        num = x_centered.T @ y_centered
        denom = np.sqrt((x_centered**2).sum(axis=0)) * np.sqrt((y_centered**2).sum())
        denom = np.where(denom == 0, np.inf, denom)
        per_fold += [np.abs(num / denom)]
    return np.mean(per_fold, axis=0)


def screen_pool(percentile, matrix_by_fold, splits, labels, k):
    """Taglio percentile (mai assoluto), ricalcolato da zero su OGNI fase,
    sul pool di quella fase soltanto. Ritorna gli indici da tenere, sempre
    almeno 1."""
    scores = compute_screening_scores(matrix_by_fold, splits, labels, k)
    n = len(scores)
    if n == 0:
        return list(range(n))

    threshold = np.percentile(scores, (1 - percentile) * 100)
    keep_idx = np.where(scores >= threshold)[0]
    if len(keep_idx) == 0:
        keep_idx = np.array([int(np.argmax(scores))])
    return sorted(keep_idx.tolist())


def run_svm_selection_macchina4(
    base_columns,
    raw_base_features,
    labels,
    k,
    C,
    lambda_value,
    balanced,
    rule,
    screening_percentile,
    filter_threshold,
    patience,
    removal_mode,
    removal_threshold,
    max_degree,
    log_tag="",
):
    """Screening pre-round + filtro sul peso (soft, 27) + criterio di stop
    patience (rollback per NOME, 25/29) + rimozione fisica delle colonne
    (hard, 24, fine_fase/dopo_colonna) - vedi header del file per come si
    combinano. Il criterio min(gradient)>=0 resta SEMPRE un vincolo
    necessario, patience puo' fermare la selezione PRIMA."""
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
        "screening_rule": SCREENING_RULE,
        "screening_percentile": screening_percentile,
        "filter_threshold": filter_threshold,
        "stop_mode": STOP_MODE,
        "patience": patience,
        "removal_mode": removal_mode,
        "removal_threshold": removal_threshold,
    }
    for metric in metrics:
        data[metric] = []

    degree1_names = list(base_columns)
    degree1_values_by_fold = [scaled_base_by_fold[i] for i in range(k)]

    column_store_by_fold = [{} for _ in range(k)]
    live_names_by_fold = [[] for _ in range(k)]

    selected_names = set()
    selected_order = []
    removed_names_log = []
    round_diagnostics = []
    column_scale_diagnostics = []
    layer_diagnostics = []
    column_weight_diagnostics = []
    removal_diagnostics = []
    mcc_trajectory = []

    warm_folds = []
    for i in range(k):
        train_idx, _ = splits[i]
        train_labels_fold = labels[train_idx]
        c_vector = per_row_C(train_labels_fold, C, balanced)
        warm_folds += [
            WarmFold(scaled_base_by_fold[i][train_idx], train_labels_fold, c_vector)
        ]

    failed = False
    stopped_by_degree_cap = False
    stopped_by_criterion = False
    wall_start = time.time()
    degree = 2
    prev_layer_survivor_names = None
    prev_layer_survivor_values_by_fold = None

    # Rollback al best round PER NOME (non posizionale, vedi nota in testa
    # al file): best_live_names e' lo snapshot esatto delle colonne vive
    # nel momento in cui e' stato osservato best_mcc, non un prefisso di
    # selected_order.
    best_mcc = -1.0
    best_live_names = []
    rounds_without_improvement = 0

    outer_stop = False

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
                    prev_layer_survivor_names,
                    prev_layer_survivor_values_by_fold[fold_i],  # type: ignore
                )

        n_candidates_before_screening = len(names_full)  # type: ignore
        keep_idx = screen_pool(screening_percentile, matrix_by_fold, splits, labels, k)
        names_full = [names_full[i] for i in keep_idx]  # type: ignore
        matrix_by_fold = [matrix_by_fold[fold_i][:, keep_idx] for fold_i in range(k)]
        n_candidates_layer = len(names_full)

        candidate_positions = [
            j for j, name in enumerate(names_full) if name not in selected_names
        ]

        layer_wall_start = time.time()
        this_layer_names = []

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
                current_matrix = build_current_matrix(
                    scaled_base_by_fold[fold_i], column_store_by_fold[fold_i],
                    live_names_by_fold[fold_i],
                )
                test_features = current_matrix[test_idx]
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

            # Snapshot delle colonne vive AL MOMENTO in cui questo MCC e'
            # stato misurato (prima dell'aggiunta di questo round) - vedi
            # nota rollback in testa al file. Copia esplicita: live_names
            # e' identica su tutti i fold per costruzione.
            pending_live_snapshot = list(live_names_by_fold[0])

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
            this_layer_names += [winning_name]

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
                column_store_by_fold[fold_i][winning_name] = new_column_scaled
                live_names_by_fold[fold_i] += [winning_name]
                warm_folds[fold_i].add_column(winning_name, new_column_scaled[train_idx])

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

            if removal_mode == "dopo_colonna":
                # controllo ok() PRIMA di leggere i pesi: l'add_column()
                # appena fatta puo' non essere tornata OPTIMAL (Method=0 a
                # caldo, rischio numerico) - identico a 24.
                if not all(warm_folds[i].ok() for i in range(k)):
                    failed = True
                    break
                scores = average_abs_weights(warm_folds, live_names_by_fold[0], k)
                to_remove = decide_removals(scores, removal_threshold)
                if to_remove:
                    apply_removals(
                        to_remove, warm_folds, column_store_by_fold, live_names_by_fold, k
                    )
                    removed_names_log += list(to_remove)
                    removal_diagnostics += [
                        {
                            "degree": degree,
                            "trigger": "dopo_colonna",
                            "removed": sorted(to_remove),
                            "scores": scores,
                        }
                    ]
                    if not all(warm_folds[i].ok() for i in range(k)):
                        failed = True
                        break

            # Patience: new_mcc e' quello registrato PRIMA della selezione
            # di QUESTO round (riflette il modello com'era all'inizio del
            # round, stesso bug-fix gia' applicato in 25/29). Il rollback
            # usa pending_live_snapshot (nomi), non una lunghezza.
            new_mcc = data["mcc"][-1]
            mcc_trajectory += [new_mcc]

            if new_mcc > best_mcc:
                best_mcc = new_mcc
                best_live_names = pending_live_snapshot
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1
            if rounds_without_improvement >= patience:
                outer_stop = True
                stopped_by_criterion = True
                break

        n_selected_this_layer = len(this_layer_names)

        if (
            not failed
            and n_selected_this_layer > 0
            and not all(warm_folds[fold_i].ok() for fold_i in range(k))
        ):
            failed = True

        # Rimozione fine_fase (24): sfoltimento HARD aggregato SOLO sulle
        # colonne di QUESTA fase, dopo che il ciclo greedy converge (o e'
        # stato interrotto da patience a meta' strada - eseguito comunque,
        # costo trascurabile, coerente con 29 che fa lo stesso per il
        # filtro anche in caso di stop anticipato).
        if not failed and removal_mode == "fine_fase" and this_layer_names:
            if not all(warm_folds[i].ok() for i in range(k)):
                failed = True
            else:
                scores = average_abs_weights(warm_folds, this_layer_names, k)
                to_remove = decide_removals(scores, removal_threshold)
                if to_remove:
                    apply_removals(
                        to_remove, warm_folds, column_store_by_fold, live_names_by_fold, k
                    )
                    removed_names_log += list(to_remove)
                    removal_diagnostics += [
                        {
                            "degree": degree,
                            "trigger": "fine_fase",
                            "removed": sorted(to_remove),
                            "scores": scores,
                        }
                    ]
                    if not all(warm_folds[i].ok() for i in range(k)):
                        failed = True

        # Filtro SOFT a fine fase (27/29): peso medio assoluto sui K_INNER
        # fold, calcolato SOLO sulle colonne di questa fase ancora vive
        # (al netto di un'eventuale rimozione hard gia' applicata sopra,
        # sia fine_fase che dopo_colonna) - sopravvive chi ha peso >=
        # filter_threshold * peso massimo della fase. Non rimuove MAI
        # nulla dal modello, decide solo il pool generatore del grado
        # successivo.
        survivor_names = []
        survivor_values_by_fold = [None] * k
        if not failed and this_layer_names:
            live_this_layer = [
                n for n in this_layer_names if n in live_names_by_fold[0]
            ]
            if live_this_layer:
                scores = average_abs_weights(warm_folds, live_this_layer, k)
                survivor_names = decide_survivors_filtro(scores, filter_threshold)
                for name in live_this_layer:
                    column_weight_diagnostics += [
                        {
                            "name": name,
                            "degree": degree,
                            "score": scores[name],
                            "survived": name in survivor_names,
                        }
                    ]
                if survivor_names:
                    for fold_i in range(k):
                        survivor_values_by_fold[fold_i] = np.column_stack(
                            [column_store_by_fold[fold_i][n] for n in survivor_names]
                        )
                # survivor_names vuota (peso massimo di fase esattamente 0,
                # caso degenere): survivor_values_by_fold resta [None]*k,
                # nessuno stack tentato - il ciclo principale si ferma da
                # solo al prossimo controllo "if not survivor_names: break".

        layer_diagnostics += [
            {
                "degree": degree,
                "n_candidates_before_screening": n_candidates_before_screening,
                "n_candidates_after_screening": n_candidates_layer,
                "n_selected": n_selected_this_layer,
                "n_live_this_layer_post_rimozione": len(
                    [n for n in this_layer_names if n in live_names_by_fold[0]]
                ),
                "n_survivors_filtro": len(survivor_names),
                "n_live_totali": len(live_names_by_fold[0]),
                "wall_time": time.time() - layer_wall_start,
                "failed": failed,
                "stopped_here": outer_stop,
            }
        ]
        print(
            f"[MACCHINA4] {log_tag} degree={degree}"
            f" n_candidates_pre_screen={n_candidates_before_screening}"
            f" n_candidates_post_screen={n_candidates_layer}"
            f" n_selected_fase={n_selected_this_layer}"
            f" n_survivors_filtro={len(survivor_names)}"
            f" n_live_tot={len(live_names_by_fold[0])}"
            f" tempo_fase={time.time() - layer_wall_start:.1f}s"
            f" tempo_tot={time.time() - wall_start:.1f}s",
            flush=True,
        )

        if failed or outer_stop:
            break
        if n_selected_this_layer == 0:
            break

        stopped_by_degree_cap = degree >= max_degree
        if stopped_by_degree_cap:
            break
        if not survivor_names:
            break

        prev_layer_survivor_names = survivor_names
        prev_layer_survivor_values_by_fold = survivor_values_by_fold
        degree += 1

    # Rollback al best round (per nome, vedi nota in testa al file).
    if not failed:
        final_selected_names = list(best_live_names)
    else:
        final_selected_names = list(live_names_by_fold[0])

    data["total_wall_time"] = time.time() - wall_start
    data["failed"] = failed
    data["timed_out"] = False
    data["selected_names"] = final_selected_names
    data["selected_order_full"] = selected_order
    data["removed_names"] = removed_names_log
    data["mcc_trajectory"] = mcc_trajectory
    data["best_mcc_at_stop"] = best_mcc
    data["best_length_at_stop"] = len(best_live_names)
    data["round_diagnostics"] = round_diagnostics
    data["column_scale_diagnostics"] = column_scale_diagnostics
    data["layer_diagnostics"] = layer_diagnostics
    data["column_weight_diagnostics"] = column_weight_diagnostics
    data["removal_diagnostics"] = removal_diagnostics
    data["max_degree_reached"] = (
        max(column_degree(n) for n in final_selected_names) if final_selected_names else 1
    )
    data["stopped_by_degree_cap"] = stopped_by_degree_cap
    data["stopped_by_criterion"] = stopped_by_criterion
    print(
        f"[MACCHINA4] {log_tag} FATTO max_degree={data['max_degree_reached']}"
        f" n_selected_finale={len(final_selected_names)}"
        f" n_selected_pre_rollback={len(selected_order)}"
        f" n_rimosse_tot={len(removed_names_log)}"
        f" tempo_tot={data['total_wall_time']:.1f}s failed={failed}"
        f" stopped_by_criterion={stopped_by_criterion} stopped_by_degree_cap={stopped_by_degree_cap}",
        flush=True,
    )
    return data


def beats(sv, rc, higher_better):
    return sv > rc if higher_better else sv < rc


def survives(svm_row, reference):
    """reference e' un singolo dizionario fisso (meta_exhaustive di quel
    fold/variante) - stessa correzione metodologica di 27/28/29."""
    if svm_row.get("failed") or svm_row.get("timed_out"):
        return False
    for metric in QUALITY_METRICS:
        sv = final_value(svm_row[metric])
        rc = reference[metric]
        if not beats(sv, rc, higher_is_better(metric)):
            return False
    return True


def total_distance(svm_row, reference):
    total = 0.0
    for metric in QUALITY_METRICS:
        higher_better = higher_is_better(metric)
        sv = final_value(svm_row[metric])
        rc = reference[metric]
        total += (rc - sv) if higher_better else (sv - rc)
    return total


def choose_combo(svm_rows, reference):
    """4 livelli di fallback, identici a 08-29."""
    survivors = [row for row in svm_rows if survives(row, reference)]
    if survivors:
        winner = min(survivors, key=lambda row: row["total_wall_time"])
        return survivors, winner, False, False

    candidates = [
        row for row in svm_rows if not row.get("failed") and not row.get("timed_out")
    ]
    if candidates:
        winner = min(candidates, key=lambda row: total_distance(row, reference))
        return survivors, winner, True, False

    dirty_candidates = [row for row in svm_rows if row["mcc"]]
    if dirty_candidates:
        winner = min(dirty_candidates, key=lambda row: total_distance(row, reference))
        return survivors, winner, True, True

    winner = min(svm_rows, key=lambda row: (row["C"], row["lambda"]))
    return survivors, winner, True, True


def combo_summary(rows):
    """Una entry per OGNI combinazione C x lambda - convenzione "salva
    tutto" (09-29)."""
    result = []
    for row in rows:
        degrees = [column_degree(n) for n in row["selected_names"]]
        entry = {
            "C": row["C"],
            "lambda": row["lambda"],
            "screening_percentile": row.get("screening_percentile"),
            "filter_threshold": row.get("filter_threshold"),
            "stop_mode": row.get("stop_mode"),
            "patience": row.get("patience"),
            "removal_mode": row.get("removal_mode"),
            "removal_threshold": row.get("removal_threshold"),
            "n_selected": len(row["selected_names"]),
            "n_selected_pre_rollback": len(row["selected_order_full"]),
            "n_removed_total": len(row["removed_names"]),
            "max_degree": max(degrees) if degrees else 1,
            "failed": row["failed"],
            "timed_out": row["timed_out"],
            "total_wall_time": row["total_wall_time"],
            "mcc": row["mcc"][-1] if row["mcc"] else None,
            "best_mcc_at_stop": row.get("best_mcc_at_stop"),
            "stopped_by_criterion": row.get("stopped_by_criterion"),
            "selected_names": row["selected_names"],
            "stopped_by_degree_cap": row.get("stopped_by_degree_cap"),
            "metrics_trajectory": {metric: row[metric] for metric in COMMON_METRICS},
            "mcc_trajectory": row["mcc_trajectory"],
            "round_diagnostics": row["round_diagnostics"],
            "column_scale_diagnostics": row["column_scale_diagnostics"],
            "layer_diagnostics": row["layer_diagnostics"],
            "column_weight_diagnostics": row["column_weight_diagnostics"],
            "removal_diagnostics": row["removal_diagnostics"],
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
    """Fit finale - identico a 15-29, ricostruisce le colonne per nome a
    partire dalla base, indipendente dal mix screening/filtro/patience/
    rimozione che le ha scelte (usa solo l'insieme finale post-rollback e
    post-rimozione)."""
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_base = scaler.transform(train_raw)
    test_base = scaler.transform(test_raw)

    train_features = train_base.copy()
    test_features = test_base.copy()

    train_by_degree = {
        1: {name: train_base[:, i] for i, name in enumerate(base_columns)}
    }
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
            train_base_vals = np.column_stack(
                [train_by_degree[1][n] for n in base_names]
            )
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
            train_col_scaled = column_scaler.transform(
                train_col.reshape(-1, 1)
            ).flatten()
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
    return {
        "screening_rule": SCREENING_RULE,
        "screening_percentile": winner.get("screening_percentile"),
        "filter_threshold": winner.get("filter_threshold"),
        "stop_mode": winner.get("stop_mode"),
        "patience": winner.get("patience"),
        "removal_mode": winner.get("removal_mode"),
        "removal_threshold": winner.get("removal_threshold"),
        "chosen_C": winner["C"],
        "chosen_lambda": winner["lambda"],
        "n_survivors": len(survivors),
        "n_combos": len(rows),
        "n_combos_failed": n_failed,
        "n_combos_timed_out": n_timed_out,
        "fallback": fallback,
        "degenerate": degenerate,
        "n_selected_features": len(winner["selected_names"]),
        "n_selected_pre_rollback": len(winner["selected_order_full"]),
        "n_removed_total": len(winner["removed_names"]),
        "selected_degrees": degrees,
        "max_degree": max(degrees) if degrees else 1,
        "stopped_by_criterion": winner.get("stopped_by_criterion"),
        "selection_wall_time": selection_wall_time,
        "parallel_wall_time": parallel_wall_time,
        "winner_full": winner,
        "all_combos": combo_summary(rows),
        "svm": final_svm,
    }


def save_checkpoint(name, config, outer_results, in_progress=None):
    """Scrittura atomica (tmp + os.replace). in_progress["buckets"] usa
    json.dumps(tag) come chiave (non str() del tuple - serve poterla
    riparsare con json.loads al resume, vedi load_in_progress_jobs)."""
    path = f"macchina4_rimozione_{name}.json"
    tmp_path = f"{path}.tmp"
    serializable_in_progress = None
    if in_progress is not None:
        serializable_in_progress = {
            "outer_fold_index": in_progress["outer_fold_index"],
            "buckets": {
                json.dumps(list(k)): v for k, v in in_progress["buckets"].items()
            },
        }
    with open(tmp_path, "w") as f:
        json.dump(
            {
                "config": config,
                "outer_folds": outer_results,
                "in_progress_fold": serializable_in_progress,
                "summary": None,
                "complete": False,
            },
            f,
        )
    os.replace(tmp_path, path)


def load_in_progress_jobs(name, outer_fold_index):
    """Al resume: se esiste un checkpoint con un fold IN CORSO che
    corrisponde a questo indice, ritorna (buckets preesistenti, set di job
    gia' completati) - i job gia' fatti (identificati da (percentile, tau,
    patience, removal_mode, removal_threshold, balanced, C, lambda))
    vengono saltati invece di essere ricalcolati."""
    path = f"macchina4_rimozione_{name}.json"
    if not os.path.exists(path):
        return {}, set()
    try:
        with open(path) as f:
            previous = json.load(f)
    except json.JSONDecodeError:
        return {}, set()

    in_progress = previous.get("in_progress_fold")
    if not in_progress or in_progress.get("outer_fold_index") != outer_fold_index:
        return {}, set()

    buckets = {}
    done_jobs = set()
    for key_str, rows in in_progress.get("buckets", {}).items():
        tag = tuple(json.loads(key_str))
        buckets[tag] = rows
        for row in rows:
            done_jobs.add(
                (tag[0], tag[1], tag[2], tag[3], tag[4], tag[5], row["C"], row["lambda"])
            )
    return buckets, done_jobs


def _tagged(tag, fn, *args, **kwargs):
    return tag, fn(*args, **kwargs)


def run_mixed_parallel_checkpointed(
    n_jobs, tagged_delayed_calls, on_update, initial_buckets
):
    """Checkpoint ogni CHECKPOINT_EVERY completamenti, piu' un salvataggio
    finale per non perdere l'ultimo batch parziale. initial_buckets = job
    gia' completati in un run precedente (resume), inclusi nel risultato
    senza essere ricalcolati."""
    start = time.time()
    buckets = {k: list(v) for k, v in initial_buckets.items()}
    since_checkpoint = 0
    for tag, row in Parallel(  # type: ignore
        n_jobs=n_jobs, verbose=10, return_as="generator_unordered"
    )(tagged_delayed_calls):
        row["queue_finish_elapsed"] = time.time() - start
        buckets.setdefault(tag, []).append(row)
        since_checkpoint += 1
        if since_checkpoint >= CHECKPOINT_EVERY:
            on_update(buckets)
            since_checkpoint = 0
    on_update(buckets)
    return buckets


def run_outer_fold_macchina4(
    base_columns,
    raw_features,
    labels,
    outer_train_idx,
    outer_test_idx,
    rule,
    n_jobs,
    outer_fold_index,
    name,
    max_degree,
    patience_values,
    removal_thresholds,
    config,
    outer_results_so_far,
    baseline_fold,
):
    train_raw = raw_features[outer_train_idx]
    train_labels = labels[outer_train_idx]
    test_raw = raw_features[outer_test_idx]
    test_labels = labels[outer_test_idx]

    initial_buckets, done_jobs = load_in_progress_jobs(name, outer_fold_index)
    if done_jobs:
        print(
            f"  fold={outer_fold_index}: resume, {len(done_jobs)} job gia' completi trovati"
            f" nel checkpoint in corso - saltati",
            flush=True,
        )

    in_progress = {
        "outer_fold_index": outer_fold_index,
        "buckets": dict(initial_buckets),
    }

    def checkpoint(buckets):
        in_progress["buckets"] = buckets
        save_checkpoint(name, config, outer_results_so_far, in_progress)

    tagged_calls = (
        delayed(_tagged)(
            (screening_percentile, tau, patience, removal_mode, removal_threshold, balanced),
            run_svm_selection_macchina4,
            base_columns,
            train_raw,
            train_labels,
            K_INNER,
            C,
            lambda_value,
            balanced,
            rule,
            screening_percentile,
            tau,
            patience,
            removal_mode,
            removal_threshold,
            max_degree,
            log_tag=(
                f"fold={outer_fold_index} screen={SCREENING_RULE}@{screening_percentile:.1f}"
                f" filtro_tau={tau:.1f} patience={patience} rimozione={removal_mode}"
                f"@{removal_threshold:.2f}"
                f" variant={'sbilanciata' if balanced else 'normale'}"
                f" C={C:.4g} lambda={lambda_value}"
            ),
        )
        for screening_percentile in SCREENING_PERCENTILES
        for tau in FILTER_THRESHOLDS
        for patience in patience_values
        for removal_mode in REMOVAL_MODES
        for removal_threshold in removal_thresholds
        for balanced in BALANCES
        for C in Cs
        for lambda_value in LAMBDAS
        if (
            screening_percentile, tau, patience, removal_mode, removal_threshold,
            balanced, C, lambda_value,
        )
        not in done_jobs
    )

    parallel_start = time.time()
    buckets = run_mixed_parallel_checkpointed(
        n_jobs, tagged_calls, checkpoint, initial_buckets
    )
    combined_queue_wall_time = time.time() - parallel_start

    result = {
        "outer_test_size": len(outer_test_idx),
        "combined_queue_wall_time": combined_queue_wall_time,
    }
    for balanced in BALANCES:
        variant = "sbilanciata" if balanced else "normale"
        reference = baseline_fold[variant]["meta_exhaustive"]["svm"]

        variant_result = {"macchina4": {}}
        for screening_percentile in SCREENING_PERCENTILES:
            for tau in FILTER_THRESHOLDS:
                for patience in patience_values:
                    for removal_mode in REMOVAL_MODES:
                        for removal_threshold in removal_thresholds:
                            rows = buckets.get(
                                (
                                    screening_percentile, tau, patience, removal_mode,
                                    removal_threshold, balanced,
                                ),
                                [],
                            )
                            survivors, winner, fallback, degenerate = choose_combo(
                                rows, reference
                            )
                            final_svm = final_fit_and_evaluate_exhaustive(
                                base_columns,
                                train_raw,
                                train_labels,
                                test_raw,
                                test_labels,
                                winner["selected_names"],
                                winner["C"],
                                balanced,
                            )
                            group_parallel_wall_time = max(
                                (r["queue_finish_elapsed"] for r in rows), default=0.0
                            )
                            entry = build_new_algo_result(
                                rows,
                                winner,
                                survivors,
                                fallback,
                                degenerate,
                                final_svm,
                                group_parallel_wall_time,
                            )
                            key = (
                                f"scr{screening_percentile:.1f}_filt{tau:.1f}"
                                f"_pat{patience}_{removal_mode}_tau{removal_threshold:.2f}"
                            )
                            variant_result["macchina4"][key] = entry
                            print(
                                f"[MACCHINA4] fold={outer_fold_index} variant={variant} {key} FATTO"
                                f" C_scelto={winner['C']:.4g}"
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
    max_degree = MAX_DEGREE[name]

    patience_values = WINNING_PATIENCE_VALUES
    removal_thresholds = WINNING_REMOVAL_THRESHOLDS
    if not patience_values or not removal_thresholds:
        raise ValueError(
            "WINNING_PATIENCE_VALUES/WINNING_REMOVAL_THRESHOLDS non ancora impostati"
            " (liste vuote) - aggiornare con i pool vincitori (Friedman+Nemenyi sulla"
            " 29, e i risultati di rimozione in questa stessa 30 o un run di"
            " calibrazione dedicato) prima di lanciare la 30"
        )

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
            f" attesi {K_OUTER} - split non allineati, non posso riusare meta_exhaustive da li'"
        )

    n_jobs_per_fold = (
        len(SCREENING_PERCENTILES)
        * len(FILTER_THRESHOLDS)
        * len(patience_values)
        * len(REMOVAL_MODES)
        * len(removal_thresholds)
        * len(BALANCES)
        * len(Cs)
        * len(LAMBDAS)
    )
    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, n_jobs={n_jobs},"
        f" screening_rule={SCREENING_RULE}, screening_percentiles={SCREENING_PERCENTILES},"
        f" filter_thresholds={FILTER_THRESHOLDS}, stop_mode={STOP_MODE},"
        f" patience_values={patience_values}, removal_modes={REMOVAL_MODES},"
        f" removal_thresholds={removal_thresholds}, MAX_DEGREE={max_degree},"
        f" ~{n_jobs_per_fold} job per outer fold, ~{n_jobs_per_fold * K_OUTER} job totali,"
        f" checkpoint ogni {CHECKPOINT_EVERY} job, riferimento di selezione=meta_exhaustive"
        f" (letto da {baseline_path}, nessun ricalcolo)",
        flush=True,
    )

    config = {
        "n_jobs": n_jobs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "lambdas": LAMBDAS,
        "screening_rule": SCREENING_RULE,
        "screening_percentiles_pool": SCREENING_PERCENTILES,
        "filter_thresholds_pool": FILTER_THRESHOLDS,
        "stop_mode": STOP_MODE,
        "patience_values_pool": patience_values,
        "removal_modes_pool": REMOVAL_MODES,
        "removal_thresholds_pool": removal_thresholds,
        "max_degree_cap": max_degree,
        "checkpoint_every": CHECKPOINT_EVERY,
        "selection_reference": "meta_exhaustive",
        "baseline_json_path": baseline_path,
        "baseline_summary_reference": baseline_data.get("summary"),
        "algorithm_notes": (
            "macchina4_rimozione (30): quarta macchina di assemblaggio."
            " Base = macchina3 (29, screening+filtro+patience), pool"
            " screening/filtro ereditato dal test statistico"
            " Friedman+Nemenyi della 27 (gia' riusato in 28/29): screening"
            " in {0.7,0.8,0.9}, filtro in {0.1,0.2,0.3}. NIENTE PCA (28 non"
            " ha portato beneficio netto, decisione esplicita dell'utente"
            " di lasciarla fuori per ora). Aggiunge la rimozione fisica"
            " delle colonne (24, hard: rimuove davvero dal modello Gurobi,"
            " a differenza del filtro che e' soft) - solo dopo_colonna"
            " (fine_run nettamente dominato in 24, fine_fase escluso per"
            " ridondanza concettuale col filtro gia' presente in macchina)."
            " Rollback di patience per NOME (non posizionale) per restare"
            " corretto in presenza di rimozione fisica - vedi header del"
            " file. Selezione interna contro meta_exhaustive, come"
            " 27/28/29."
        ),
        "dataset_notes": DATASET_NOTES.get(
            name, "nessuna nota specifica per questo dataset"
        ),
    }

    outer_results = []
    checkpoint_path = f"macchina4_rimozione_{name}.json"
    if os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path) as f:
                previous = json.load(f)
            outer_results = previous.get("outer_folds", [])
        except json.JSONDecodeError as e:
            print(
                f"  ATTENZIONE: {checkpoint_path} esistente ma corrotto ({e}) - riparto da zero",
                flush=True,
            )
        if outer_results:
            print(
                f"  resume: {len(outer_results)} outer fold gia' completi trovati in"
                f" {checkpoint_path}, riparto da li'",
                flush=True,
            )

    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        if i < len(outer_results):
            continue
        print(f"  outer fold {i + 1}/{K_OUTER}...", flush=True)
        baseline_fold = baseline_data["outer_folds"][i]
        outer_results += [
            run_outer_fold_macchina4(
                base_columns,
                raw_features,
                labels,
                outer_train_idx,
                outer_test_idx,
                rule,
                n_jobs,
                i + 1,
                name,
                max_degree,
                patience_values,
                removal_thresholds,
                config,
                outer_results,
                baseline_fold,
            )
        ]
        save_checkpoint(name, config, outer_results)

    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for screening_percentile in SCREENING_PERCENTILES:
            for tau in FILTER_THRESHOLDS:
                for patience in patience_values:
                    for removal_mode in REMOVAL_MODES:
                        for removal_threshold in removal_thresholds:
                            key = (
                                f"scr{screening_percentile:.1f}_filt{tau:.1f}"
                                f"_pat{patience}_{removal_mode}_tau{removal_threshold:.2f}"
                            )
                            summary[variant][key] = {}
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
                                    r[variant]["macchina4"][key]["svm"][metric]
                                    for r in outer_results
                                    if r[variant]["macchina4"][key]["svm"] is not None
                                ]
                                summary[variant][key][f"svm_{metric}_mean"] = (
                                    sum(svm_values) / len(svm_values) if svm_values else None
                                )
                                summary[variant][key][f"svm_{metric}_std"] = (
                                    float(np.std(svm_values)) if svm_values else None
                                )
                            summary[variant][key]["chosen_combos"] = [
                                (
                                    r[variant]["macchina4"][key]["chosen_C"],
                                    r[variant]["macchina4"][key]["chosen_lambda"],
                                )
                                for r in outer_results
                            ]
                            summary[variant][key]["any_fallback"] = any(
                                r[variant]["macchina4"][key]["fallback"]
                                for r in outer_results
                            )
                            summary[variant][key]["n_degenerate_outer_folds"] = sum(
                                r[variant]["macchina4"][key]["degenerate"]
                                for r in outer_results
                            )
                            selection_times = [
                                r[variant]["macchina4"][key]["selection_wall_time"]
                                for r in outer_results
                            ]
                            summary[variant][key]["selection_wall_time_mean"] = sum(
                                selection_times
                            ) / len(selection_times)
                            summary[variant][key]["selection_wall_time_std"] = float(
                                np.std(selection_times)
                            )
                            degrees = [
                                r[variant]["macchina4"][key]["max_degree"]
                                for r in outer_results
                            ]
                            summary[variant][key]["max_degree_mean"] = sum(
                                degrees
                            ) / len(degrees)
                            summary[variant][key]["max_degree_std"] = float(
                                np.std(degrees)
                            )
                            summary[variant][key]["n_stopped_by_degree_cap"] = sum(
                                1
                                for r in outer_results
                                if r[variant]["macchina4"][key]["winner_full"][
                                    "stopped_by_degree_cap"
                                ]
                            )
                            summary[variant][key]["n_stopped_by_criterion"] = sum(
                                1
                                for r in outer_results
                                if r[variant]["macchina4"][key]["winner_full"][
                                    "stopped_by_criterion"
                                ]
                            )
                            summary[variant][key]["n_combos_failed_total"] = sum(
                                r[variant]["macchina4"][key]["n_combos_failed"]
                                for r in outer_results
                            )
                            summary[variant][key]["n_combos_timed_out_total"] = sum(
                                r[variant]["macchina4"][key]["n_combos_timed_out"]
                                for r in outer_results
                            )
                            summary[variant][key]["n_removed_total_mean"] = sum(
                                r[variant]["macchina4"][key]["n_removed_total"]
                                for r in outer_results
                            ) / len(outer_results)

    total_run_wall_time = time.time() - run_wall_start
    summary["total_run_wall_time"] = total_run_wall_time

    final_path = f"macchina4_rimozione_{name}.json"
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
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
