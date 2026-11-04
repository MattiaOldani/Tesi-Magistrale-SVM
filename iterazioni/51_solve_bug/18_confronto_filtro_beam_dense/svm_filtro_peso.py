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

# Diciottesima iterazione: idea proposta direttamente dal relatore, dopo
# aver visto i risultati di 17 (nessun beam width universale - su `churn`
# la qualita' cresce fino al tetto testabile, su `orange` sbilanciata
# esiste invece un ottimo basso e netto a B=3). Invece di troncare la
# selezione a meta' fase per ordine di gradiente (il meccanismo del beam),
# qui ogni fase converge per intero come in ExhaustiveSearch (13-15,
# nessun beam) - poi, quando il grado corrente satura (nessun candidato a
# gradiente negativo residuo, l'ultima ottimizzazione della fase e' quella
# buona), le colonne APPENA selezionate in quella fase vengono filtrate in
# base al peso che il modello gli ha assegnato nell'ultima ottimizzazione:
# sopravvivono solo quelle con |peso| almeno pari a una frazione
# FILTER_THRESHOLD del peso massimo tra le colonne appena aggiunte in
# quella fase. Solo le sopravvissute generano il pool del grado successivo
# (base x sopravvissute, come in Ladder/12) - le colonne gia' selezionate,
# comprese quelle scartate dal filtro, restano tutte nel modello finale:
# il filtro decide solo chi genera avanti, mai cosa viene rimosso dal
# modello (nessun `remove_column` in questo script - quella e' una vera
# potatura del modello, un meccanismo diverso, rimandato a un'iterazione
# futura quando/se costruito). Il filtro si applica a OGNI confine di fase,
# dal primo (grado 2 -> 3) in poi, senza eccezioni.
#
# Soglia scelta relativa (frazione del peso massimo della fase), non
# assoluta: il peso scala con C (meno regolarizzazione, pesi piu' grandi),
# un valore assoluto fisso non generalizzerebbe tra C diversi ne' tra
# dataset. Il peso qui e' definito come media, sui K_INNER fold interni,
# del valore assoluto del peso Gurobi assegnato alla colonna nell'ultima
# ottimizzazione della fase (stesso indice di colonna in ogni fold, perche'
# la stessa colonna vincente viene aggiunta a tutti i fold nello stesso
# round - la selezione e' condivisa tra i fold, solo il gradiente per
# sceglierla viene aggregato).
#
# Griglia scelta piccola apposta (non densa come 17): a differenza del
# beam, qui ogni valore di soglia richiede una run indipendente per intero
# (il filtro decide chi genera la fase successiva, quindi dal secondo
# grado in poi run con soglie diverse divergono completamente - non si
# puo' calcolare una fase costosa una sola volta e riusarla per piu'
# soglie). Il costo per fase e' quello di un round completo, cioe' quello
# di meta_exhaustive (13-15), non quello basso e piatto del beam - una
# griglia densa come quella di 17 sarebbe qui troppo costosa.
#
# AGGIORNAMENTO dopo il primo run (soglie {0.75,0.50,0.25}, cap 10/20): il
# meccanismo si e' rivelato molto piu' economico del previsto (9.3 minuti
# l'intera run su `churn`, 5 su `orange`, contro le ore stimate a tavolino
# per un costo-per-fase alla meta_exhaustive) - il filtro stesso mantiene
# il pool per fase piccolo, indipendentemente dal cap. Griglia ampliata a
# quattro soglie equidistanti {0.8, 0.6, 0.4, 0.2}, con un pavimento a 0.2:
# valori piu' bassi filtrerebbero troppo poco per essere un filtro vero
# (decisione dell'utente). I risultati del primo run (soglie e cap
# precedenti) sono archiviati in `filtro_peso_{name}_run1_soglie-075-050-
# 025_cap{10,20}.json` e `risultati_confronto_run1_.../` dentro le
# cartelle dei dataset - non cancellati, serviranno per mostrare come la
# griglia e' stata rivista sulla base dei primi dati.
#
# AGGIORNAMENTO dopo il secondo run (soglie {0.8,0.6,0.4,0.2}, cap 20 su
# entrambi): nessun vincitore universale contro beam (spaccato per
# dataset/variante), ma la griglia a 4 valori non basta a escludere un
# punto di lavoro migliore ancora non campionato - stessa logica che ha
# gia' motivato la griglia densa di B in 17. Tentata una terza run
# "intensiva" con soglia su tutti i decimi da 0.1 a 0.9 (9 valori),
# MAX_DEGREE invariato (20 su entrambi) - ABORTITA a meta' del secondo
# outer fold dopo aver osservato nel log che tau=0.1 (e in misura minore
# tau=0.2) non convergono naturalmente: il pool per fase non si autolimita
# come alle soglie alte, cresce fase dopo fase (n_candidates oltre 2000
# gia' a degree 14-16, ancora in salita) verso un costo dello stesso
# ordine di grandezza - o peggiore - dell'outlier gia' visto nel secondo
# run (fold 1, churn normale, tau=0.20: 5h25m, 3046 round, cap raggiunto
# senza convergenza naturale). Inoltre, rilanciare tau in {0.8, 0.6, 0.4,
# 0.2} in questa terza run era puro spreco: quei quattro valori sono gia'
# stati calcolati per intero (5 fold completi) nel secondo run e non
# vanno ricalcolati - lezione da applicare da qui in avanti, non solo per
# questa griglia.
#
# Decisione finale (utente + relatore): griglia ridotta ai soli 4 valori
# genuinamente nuovi e non ancora esplosi in run precedenti, {0.9, 0.7,
# 0.5, 0.3}. tau=0.1 escluso e documentato solo per costo (nessuna nuova
# evidenza qualitativa da scartare, la soglia semplicemente non arriva a
# convergere in una finestra pratica sul server condiviso) - stesso
# precedente gia' visto in 15 (`svm_meta_exhaustive.py`, C=0.03162 escluso
# su orange: un solo punto di griglia da 11h+ contro minuti degli altri,
# stessa memoria di progetto sul vincolo di durata dei run). tau=0.2
# resta escluso da QUESTA run non per costo ma perche' ridondante: gia'
# completo nel secondo run. L'analisi finale unira' i risultati del
# secondo run (0.8, 0.6, 0.4, 0.2) con quelli di questa run ridotta (0.9,
# 0.7, 0.5, 0.3), per una copertura densa equivalente a 8 soglie invece
# delle 9 originarie, escluso solo 0.1. I risultati del secondo run sono
# archiviati in `filtro_peso_{name}_run2_soglie-08-06-04-02_cap20.json` e
# `risultati_confronto_run2_.../`.
FILTER_THRESHOLDS = [0.9, 0.7, 0.5, 0.3]
#
# Tetto sul grado: reintrodotto fin da subito (lezione imparata dal
# tentativo senza cap di 16), non aspettiamo un crash per rimetterlo.
# MAX_DEGREE = 20 per `churn` (alzato da 10 dopo il primo run: la soglia
# piu' permissiva, 0.25, colpiva il tetto 5/5 fold su entrambe le
# varianti, con l'MCC ancora in crescita al momento del taglio - stesso
# segnale che aveva gia' giustificato l'alzata 15->16 sul beam). MAX_DEGREE
# = 20 per `orange`: mai raggiunto nel primo run (0/5 su tutte le soglie,
# entrambe le varianti) ne' in nessun esperimento precedente su questo
# dataset (13, 15, 16, 17) - lasciato invariato, rete di sicurezza a costo
# marginale nullo.
MAX_DEGREE = {"churn": 20, "orange": 20}
#
# Metodologia di confronto: SVC con trucco del kernel non viene calcolata
# (COMPUTE_SVC=False, come deciso in 17 - non e' piu' il termine di
# paragone di qualita' per la linea meta-kernel, vedi memoria di progetto
# "svc-kt-non-piu-baseline-meta-kernel"). classic e meta_exhaustive sono
# riusati da final_{name}_motore_migliore.json (15), copiato qui per
# restare autosufficienti sul server remoto. I risultati beam_B densi di
# 17 (meta_beam_dense_{name}.json) sono copiati qui SOLO per il confronto
# finale nel plot/analisi - non vengono letti da questo script, che calcola
# esclusivamente la nuova variante filtro_peso.
#
# Coda "super parallela" (identica a 16/17): tutta la griglia di un outer
# fold - soglia x C x lambda x balanced - viene sottomessa in un'unica
# Parallel per fold.

K_OUTER = 5
K_INNER = 5

Cs = [0.1, 0.3162, 1, 3.162, 10, 31.62]
LAMBDAS = [3]
BALANCES = [False, True]

N_JOBS = 32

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
        " in 05-08 e 15-17. Sbilanciamento ~5.4:1 (495 churn su 3150), il"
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
    """Identica a 09-17: nessun TimeLimit impostato su Gurobi, il solve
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
    09-17."""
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
    feature base, grado 1, MAI toccate dal filtro) e uno da names_b (le
    colonne di grado K-1 selezionate E sopravvissute al filtro per peso
    nella fase precedente)."""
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


def run_svm_selection_exhaustive_filter(
    base_columns,
    raw_base_features,
    labels,
    k,
    C,
    lambda_value,
    balanced,
    rule,
    filter_threshold,
    max_degree,
    log_tag="",
):
    """ExhaustiveSearch (15) invariato nella costruzione del pool e nella
    selezione greedy round per round (nessun troncamento a meta' fase,
    diversamente dal beam di 16/17): ogni fase converge per intero, fino al
    criterio naturale di arresto (gradiente minimo non negativo) o
    all'esaurimento dei candidati. La differenza è SOLO al confine tra una
    fase e la successiva: le colonne selezionate nella fase appena
    conclusa vengono filtrate in base al peso assegnato dal modello
    nell'ultima ottimizzazione (media, sui K_INNER fold interni, del
    valore assoluto del peso) - sopravvive solo chi ha peso almeno
    `filter_threshold` volte il peso massimo tra le colonne di quella
    fase. Solo le sopravvissute generano il pool della fase successiva; le
    colonne scartate dal filtro restano comunque nel modello (mai rimosse,
    nessun `remove_column` qui)."""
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
        "filter_threshold": filter_threshold,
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

        n_selected_this_layer = len(this_layer_columns)

        # Filtro per peso: applicato una sola volta, alla fine della fase,
        # sull'ultima ottimizzazione riuscita (quella dopo l'ultima colonna
        # accettata) - non ad ogni round intermedio. Peso di una colonna =
        # media, sui K_INNER fold, del valore assoluto del peso Gurobi
        # nell'indice che quella colonna occupa nel modello (stesso indice
        # in ogni fold, le colonne vengono aggiunte nello stesso ordine a
        # tutti i fold). Sopravvive chi ha peso >= filter_threshold * peso
        # massimo della fase - il massimo stesso sopravvive sempre per
        # costruzione (rapporto 1 >= qualunque soglia <= 1).
        survivor_names = []
        survivor_values_by_fold = [None] * k
        if not failed and n_selected_this_layer > 0:
            fold_weights = [warm_folds[fold_i].weights() for fold_i in range(k)]
            scores = []
            for name, idx in this_layer_columns:
                per_fold_abs = [abs(fold_weights[fold_i][idx]) for fold_i in range(k)]
                scores += [float(np.mean(per_fold_abs))]
            max_score = max(scores) if scores else 0.0
            survived_mask = [
                (max_score > 0 and s >= filter_threshold * max_score) for s in scores
            ]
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
                for i, (_, survived) in enumerate(zip(this_layer_columns, survived_mask))
                if survived
            ]
            for fold_i in range(k):
                survivor_values_by_fold[fold_i] = current_features_by_fold[fold_i][
                    :, survivor_positions
                ]

        layer_diagnostics += [
            {
                "degree": degree,
                "n_candidates": n_candidates_layer,
                "n_selected": n_selected_this_layer,
                "n_survivors": len(survivor_names),
                "filter_threshold": filter_threshold,
                "wall_time": time.time() - layer_wall_start,
                "failed": failed,
            }
        ]
        print(
            f"[FILTRO-PESO] {log_tag} degree={degree} n_candidates={n_candidates_layer}"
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
            # Non dovrebbe accadere per costruzione (il massimo sopravvive
            # sempre), ma se capitasse (tutti i punteggi a zero, caso
            # degenere) ci si ferma qui invece di generare un pool vuoto.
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
        f"[FILTRO-PESO] {log_tag} FATTO max_degree={data['max_degree_reached']}"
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
    """Identica a 08-17 - vedi li' per i 4 livelli di fallback. Usa la
    griglia svc_by_C gia' presente nel JSON di baseline (15), nessun fit
    nuovo qui."""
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
    """Una entry per OGNI combinazione della griglia (C x lambda, per una
    data soglia), dati completi - vedi memoria progetto "salva tutto"."""
    result = []
    for row in rows:
        degrees = [column_degree(n) for n in row["selected_names"]]
        entry = {
            "C": row["C"],
            "lambda": row["lambda"],
            "filter_threshold": row.get("filter_threshold"),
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
            "column_weight_diagnostics": row["column_weight_diagnostics"],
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
    """Fit finale - stessa costruzione a fasi della selezione, risolto con
    ColdBarrierCrossoverFit. Identica a 15-17: riceve la lista ordinata di
    TUTTE le colonne selezionate (anche quelle scartate dal filtro come
    generatrici, mai rimosse dal modello), a prescindere da come sono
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
        "filter_threshold": winner.get("filter_threshold"),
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
    }
    return result


def save_checkpoint(name, config, outer_results, in_progress=None):
    """Scrittura atomica (file temporaneo + os.replace) - identica a
    16/17, vedi li' per il bug di corruzione che questo evita."""
    path = f"filtro_peso_{name}.json"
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
    """Identica a 16/17 - la coda unica mescola tutte le combinazioni
    soglia x C x lambda x balanced di un intero outer fold."""
    start = time.time()
    buckets = {}
    for tag, row in Parallel(n_jobs=n_jobs, verbose=10, return_as="generator_unordered")(
        tagged_delayed_calls
    ):
        row["queue_finish_elapsed"] = time.time() - start
        buckets.setdefault(tag, []).append(row)
        on_update(buckets)
    return buckets


def run_outer_fold_filter(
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
            (tau, balanced),
            run_svm_selection_exhaustive_filter,
            base_columns,
            train_raw,
            train_labels,
            K_INNER,
            C,
            lambda_value,
            balanced,
            rule,
            tau,
            max_degree,
            log_tag=(
                f"fold={outer_fold_index} tau={tau}"
                f" variant={'sbilanciata' if balanced else 'normale'}"
                f" C={C:.4g} lambda={lambda_value}"
            ),
        )
        for tau in FILTER_THRESHOLDS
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

        variant_result = {"filtro_peso": {}}
        for tau in FILTER_THRESHOLDS:
            rows_tau = buckets.get((tau, balanced), [])
            survivors, winner, fallback, degenerate = choose_combo(rows_tau, svc_by_C)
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
                (r["queue_finish_elapsed"] for r in rows_tau), default=0.0
            )
            filter_entry = build_new_algo_result(
                rows_tau, winner, survivors, fallback, degenerate, final_svm,
                group_parallel_wall_time,
            )
            key = f"filtro_{tau:.2f}"
            variant_result["filtro_peso"][key] = filter_entry
            print(
                f"[FILTRO-PESO] fold={outer_fold_index} variant={variant} tau={tau} FATTO"
                f" C_scelto={winner['C']:.4g}"
                f" mcc_finale={(final_svm['mcc'] if final_svm else None)}"
                f" n_selected={len(winner['selected_names'])}"
                f" max_degree={filter_entry['max_degree']}"
                f" tempo_tot={sum(r['total_wall_time'] for r in rows_tau):.1f}s",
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

    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, n_jobs={n_jobs},"
        f" filter_thresholds={FILTER_THRESHOLDS}, max_degree_cap={max_degree}, NESSUN"
        f" limite di tempo - solo la variante filtro_peso viene calcolata,"
        f" classic/meta_exhaustive riusati da {baseline_path}, beam_B riusato da"
        f" meta_beam_dense_{name}.json solo per il confronto finale (non letto qui)",
        flush=True,
    )

    config = {
        "n_jobs": n_jobs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "lambdas": LAMBDAS,
        "filter_thresholds": FILTER_THRESHOLDS,
        "max_degree_cap": max_degree,
        "time_limits": None,
        "column_scaling": True,
        "compute_svc": False,
        "baseline_json_path": baseline_path,
        "baseline_summary_reference": baseline_data.get("summary"),
        "algorithm_notes": (
            "filtro_peso: ExhaustiveSearch (15) invariato - nessun beam,"
            " ogni fase converge per intero fino al criterio naturale di"
            " arresto. Al confine tra una fase e la successiva, le colonne"
            " selezionate nella fase appena conclusa vengono filtrate in"
            " base al peso assegnato dal modello nell'ultima"
            " ottimizzazione (media sui K_INNER fold del valore assoluto"
            " del peso): sopravvive chi ha peso >= filter_threshold * peso"
            " massimo della fase. Solo le sopravvissute generano il pool"
            " della fase successiva (base x sopravvissute) - le colonne"
            f" scartate dal filtro restano comunque nel modello, mai"
            " rimosse (nessun remove_column). MAX_DEGREE dataset-specifico"
            f" ({MAX_DEGREE}), reintrodotto fin da subito (lezione imparata"
            " dal tentativo senza cap di 16). SVC con trucco del kernel"
            " non calcolata (compute_svc=False, come deciso in 17)."
        ),
        "dataset_notes": DATASET_NOTES.get(name, "nessuna nota specifica per questo dataset"),
    }

    outer_results = []
    checkpoint_path = f"filtro_peso_{name}.json"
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
            run_outer_fold_filter(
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
                config,
                outer_results,
                baseline_fold,
            )
        ]
        save_checkpoint(name, config, outer_results)

    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for tau in FILTER_THRESHOLDS:
            key = f"filtro_{tau:.2f}"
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
                    r[variant]["filtro_peso"][key]["svm"][metric]
                    for r in outer_results
                    if r[variant]["filtro_peso"][key]["svm"] is not None
                ]
                summary[variant][key][f"svm_{metric}_mean"] = (
                    sum(svm_values) / len(svm_values) if svm_values else None
                )
                summary[variant][key][f"svm_{metric}_std"] = (
                    float(np.std(svm_values)) if svm_values else None
                )
            summary[variant][key]["chosen_combos"] = [
                (
                    r[variant]["filtro_peso"][key]["chosen_C"],
                    r[variant]["filtro_peso"][key]["chosen_lambda"],
                )
                for r in outer_results
            ]
            summary[variant][key]["any_fallback"] = any(
                r[variant]["filtro_peso"][key]["fallback"] for r in outer_results
            )
            summary[variant][key]["n_degenerate_outer_folds"] = sum(
                r[variant]["filtro_peso"][key]["degenerate"] for r in outer_results
            )
            selection_times = [
                r[variant]["filtro_peso"][key]["selection_wall_time"] for r in outer_results
            ]
            summary[variant][key]["selection_wall_time_mean"] = sum(
                selection_times
            ) / len(selection_times)
            summary[variant][key]["selection_wall_time_std"] = float(
                np.std(selection_times)
            )

            degrees = [r[variant]["filtro_peso"][key]["max_degree"] for r in outer_results]
            summary[variant][key]["max_degree_mean"] = sum(degrees) / len(degrees)
            summary[variant][key]["max_degree_std"] = float(np.std(degrees))
            summary[variant][key]["n_stopped_by_degree_cap"] = sum(
                1
                for r in outer_results
                if r[variant]["filtro_peso"][key]["winner_full"]["stopped_by_degree_cap"]
            )

            summary[variant][key]["n_combos_failed_total"] = sum(
                r[variant]["filtro_peso"][key]["n_combos_failed"] for r in outer_results
            )
            summary[variant][key]["n_combos_timed_out_total"] = sum(
                r[variant]["filtro_peso"][key]["n_combos_timed_out"] for r in outer_results
            )

    total_run_wall_time = time.time() - run_wall_start
    summary["total_run_wall_time"] = total_run_wall_time

    final_path = f"filtro_peso_{name}.json"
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
