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

# Trentatreesima iterazione: "macchina_perfetta", macchina quasi finale
# della linea meta-kernel. Base = macchina3 (29: screening pre-round +
# filtro sul peso + criterio di stop patience). NIENTE PCA (28, nessun
# beneficio netto), NIENTE rimozione fisica delle colonne (30, costo
# eccessivo, interrotta senza beneficio di qualita' nemmeno nell'assetto
# piu' permissivo), NIENTE feature agglomeration (32, stessa qualita' di
# PCA ma ~9x piu' lenta) - tutte e tre le alternative testate e scartate
# nelle iterazioni precedenti. NIENTE beam al posto della patience (31:
# stessa qualita', 2x piu' rapido, ma a differenza di screening/filtro/
# patience non converge su un pool piccolo condiviso tra i due dataset -
# la patience resta la scelta piu' sicura per un pool fisso).
#
# DUE MODIFICHE rispetto alla 29, entrambe decise dall'utente dopo
# un'analisi Friedman+Nemenyi eseguita sulle 27 combinazioni del pool
# precedente (screening{0.7,0.8,0.9} x filtro{0.1,0.2,0.3} x
# patience{21,34,55}), blocchi = dataset x variante x le altre due
# dimensioni x fold, stesso metodo gia' usato per screening/filtro (27) e
# patience (29):
#
# 1) POOL ULTERIORMENTE RIDOTTI:
#    - screening_percentile: INVARIATO, tutti e 3 i valori {0.7,0.8,0.9}
#      - il test Friedman su questa dimensione NON e' risultato
#      significativo (statistica 5.59, p=0.061): nessun valore
#      chiaramente peggiore degli altri, si sceglie il migliore guardando
#      i risultati finali per fold, come si fa per C.
#    - filter_threshold: SCARTATO 0.3 (rank medio 2.242, differenza dal
#      migliore 0.373 > CD di Nemenyi 0.247 a N=180 - peggiore in modo
#      significativo), tenuti {0.1, 0.2} (rank 1.889 e 1.869
#      rispettivamente, differenza 0.02 << CD - statisticamente pari).
#    - patience: SCARTATO 21 (rank medio 2.189, differenza dal migliore
#      0.322 > CD 0.247 - peggiore in modo significativo), tenuti {34,
#      55} (rank 1.944 e 1.867, differenza 0.077 << CD - statisticamente
#      pari).
#    Risultato: griglia 3 (screening) x 2 (filtro) x 2 (patience) = 12
#    combinazioni, contro le 27 della macchina precedente.
#
#    NOTA su un'interazione verificata esplicitamente PRIMA di questa
#    decisione: la combinazione filtro=0.1 + patience=55 (la piu' lenta
#    in assoluto nella 29, fino a 2161s per singola combo) NON va male in
#    qualita' - anzi ha MCC medio piu' alto del resto del pool (0.6519
#    contro 0.6333) - il problema era solo di tempo (3.1x piu' lenta
#    della media), non di qualita'. Non e' stata quindi esclusa a priori
#    per questo motivo: la si tiene dentro alla griglia 3x2x2 (filtro=0.1
#    e patience=55 sono entrambi ancora nel pool) e si lascia che sia la
#    selezione per fold a decidere se vale il costo.
#
# 2) MAX_DEGREE SENZA CAP PRATICO (vedi costante sotto): questa e' la
#    domanda di ricerca centrale di questa iterazione. In OGNI iterazione
#    precedente della linea meta-kernel e' sempre stato presente un cap
#    pratico sul grado (quasi sempre 10) per evitare la crescita
#    esponenziale del pool quando nessun meccanismo strutturale la
#    limita - la meta_exhaustive pura (15) su `churn` SENZA cap andava
#    avanti per ore a gradi altissimi senza mai convergere (motivo
#    storico per cui il cap fu introdotto). La domanda ora: lo stopping
#    (patience, che interrompe ATTIVAMENTE il loop greedy in base al MCC
#    di validazione, non solo un rollback post-hoc) combinato con
#    screening pre-round e filtro sul peso, basta da solo a tenere la
#    ricerca sotto controllo anche senza un tetto assoluto sul grado, o
#    esplode come la meta_exhaustive pura? MAX_DEGREE resta nel codice
#    come meccanismo di sicurezza (mai rimosso il controllo stesso, solo
#    il suo valore, per evitare loop davvero infiniti in caso di bug
#    futuri) ma e' impostato a un valore sentinella enorme (10**9) che
#    non blocchera' mai la ricerca in pratica - stopped_by_degree_cap
#    dovrebbe risultare quasi certamente sempre False nei dati raccolti,
#    a meno di un vero comportamento patologico.
#
# RISCHIO ESPLICITO DA TENERE PRESENTE PRIMA DEL LANCIO REALE: senza cap,
# alcune combinazioni (specialmente su `churn`, storicamente il dataset
# piu' esposto alla crescita incontrollata del pool) potrebbero impiegare
# tempi molto lunghi o non terminare in tempi pratici se la patience non
# bastasse davvero a fermarle. L'utente ha gia' deciso di eseguire PRIMA
# `orange` e POI `churn` (vedi execute.sh) proprio per questo motivo -
# vedere `orange` completo al piu' presto, mentre `churn` resta il
# rischio maggiore.
#
# Costo per outer fold: 3 (screening) x 2 (filtro) x 2 (patience) x 13 (C)
# x 1 (lambda) x 2 (balance) = 312 job - un settimo della 29 (2106/fold)
# in numero di COMBINAZIONI, ma senza cap il tempo per singolo job non e'
# piu' limitato dall'alto come nelle iterazioni precedenti: il risparmio
# di combinazioni non garantisce un run piu' breve in wall-clock.
#
# Selezione interna contro meta_exhaustive (baseline fissa per
# outer_fold/variante, riletta da final_{name}_motore_migliore.json della
# 15, nessun ricalcolo) - stessa correzione metodologica di 27/28/29.
#
# CHECKPOINT: stesso schema di 27/28/29, scrittura ogni CHECKPOINT_EVERY
# job completati, scrittura atomica (tmp + os.replace), resume che salta
# i job gia' presenti nel checkpoint in corso (identificati per la
# quintupla screening_percentile/filter_threshold/patience/C/lambda).

# Sentinella praticamente illimitata, non math.inf per evitare qualunque
# sorpresa di tipo float in punti del codice che trattano max_degree come
# intero (confronto "degree >= max_degree" funziona identico con un int
# enorme, nessun rischio di mescolare int/float in operazioni successive
# come colonne, indici o serializzazione JSON). Il meccanismo di
# controllo resta nel codice (riga "stopped_by_degree_cap = degree >=
# max_degree" piu' sotto, invariata) per sicurezza - vedi nota in testa
# al file per la motivazione.
MAX_DEGREE = {"churn": 10**9, "orange": 10**9}

SCREENING_RULE = "correlation"  # fissa, vedi nota in testa al file
SCREENING_PERCENTILES = [0.7, 0.8, 0.9]
FILTER_THRESHOLDS = [0.1, 0.2]  # 0.3 scartato, vedi nota in testa al file

STOP_MODE = "patience"  # fisso, vedi nota in testa al file
PATIENCE_VALUES = [34, 55]  # 21 scartato, vedi nota in testa al file

K_OUTER = 5
K_INNER = 5

Cs = [10.0 ** (e / 2) for e in range(-6, 7)]  # griglia piena, 13 valori, 0.001..1000
LAMBDAS = [3]
BALANCES = [False, True]

N_JOBS = int(os.environ.get("N_JOBS", "48"))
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
        " in 05-08 e 15-28. Sbilanciamento ~5.4:1 (495 churn su 3150), il"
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
    """Modello Gurobi persistente per un fold, Method=0 (simplesso
    primale, warm-start) - identico a 09-28."""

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
    14_scelta_motore_fit - identico a 15-28."""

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
    SOPRAVVISSUTE al filtro della fase precedente."""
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
    sul pool di quella fase soltanto. Ritorna gli indici da tenere,
    sempre almeno 1."""
    scores = compute_screening_scores(matrix_by_fold, splits, labels, k)
    n = len(scores)
    if n == 0:
        return list(range(n))

    threshold = np.percentile(scores, (1 - percentile) * 100)
    keep_idx = np.where(scores >= threshold)[0]
    if len(keep_idx) == 0:
        keep_idx = np.array([int(np.argmax(scores))])
    return sorted(keep_idx.tolist())


def run_svm_selection_screening_filtro_stopping(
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
    max_degree,
    log_tag="",
):
    """Screening pre-round + filtro sul peso a fine fase (27) + criterio
    di stop patience (25, rollback al best round) - vedi header del file
    per come si combinano. Il criterio min(gradient)>=0 resta SEMPRE un
    vincolo necessario, patience puo' fermare la selezione PRIMA.
    max_degree qui e' una sentinella praticamente illimitata (33): il
    meccanismo di cap resta invariato, solo il suo valore cambia."""
    full_start = time.time()  # 56: tempo completo, dall'ingresso (pool e primo solve compresi)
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
    mcc_trajectory = []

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
    stopped_by_criterion = False
    wall_start = time.time()
    degree = 2
    prev_layer_survivor_names = None
    prev_layer_survivor_values_by_fold = None

    # Tracking per il rollback al best round (identico a 25): inizializzato
    # con MCC=-1 (peggiore possibile) e lunghezza 0 come "round 0" - se
    # patience scattasse gia' al primissimo round, il rollback torna
    # correttamente a "nessuna colonna aggiunta".
    best_mcc = -1.0
    best_length = 0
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
        this_layer_columns = []  # [(name, col_index_in_w_list), ...]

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

            # Patience: new_mcc e' quello registrato PRIMA della selezione
            # di QUESTO round (blocco "record" sopra, riflette il modello
            # con selected_order com'era all'inizio del round) - la
            # lunghezza associata e' percio' len(selected_order)-1, non
            # len(selected_order) (stesso bug-fix gia' applicato in 25,
            # altrimenti il rollback includerebbe una colonna mai
            # verificata dal proprio MCC).
            new_mcc = data["mcc"][-1]
            mcc_trajectory += [new_mcc]
            length_at_new_mcc = len(selected_order) - 1

            if new_mcc > best_mcc:
                best_mcc = new_mcc
                best_length = length_at_new_mcc
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1
            if rounds_without_improvement >= patience:
                outer_stop = True
                stopped_by_criterion = True
                break

        n_selected_this_layer = len(this_layer_columns)

        if (
            not failed
            and n_selected_this_layer > 0
            and not all(warm_folds[fold_i].ok() for fold_i in range(k))
        ):
            failed = True

        # Filtro a fine fase (27): peso medio assoluto sui K_INNER fold
        # dell'ultima ottimizzazione riuscita - sopravvive chi ha peso >=
        # filter_threshold * peso massimo della fase (soft exclude, mai
        # remove fisico). Eseguito anche se questa fase e' stata
        # interrotta da patience a meta' strada: costo trascurabile
        # (nessuna chiamata Gurobi), survivor_names calcolati ma non
        # verranno usati se outer_stop e' gia' True.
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
            for (name, idx), score, survived in zip(
                this_layer_columns, scores, survived_mask
            ):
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
                for i, (_, survived) in enumerate(
                    zip(this_layer_columns, survived_mask)
                )
                if survived
            ]
            for fold_i in range(k):
                survivor_values_by_fold[fold_i] = current_features_by_fold[fold_i][
                    :, survivor_positions
                ]

        layer_diagnostics += [
            {
                "degree": degree,
                "n_candidates_before_screening": n_candidates_before_screening,
                "n_candidates_after_screening": n_candidates_layer,
                "n_selected": n_selected_this_layer,
                "n_survivors_filtro": len(survivor_names),
                "wall_time": time.time() - layer_wall_start,
                "failed": failed,
                "stopped_here": outer_stop,
            }
        ]
        print(
            f"[MACCHINA-PERFETTA] {log_tag} degree={degree}"
            f" n_candidates_pre_screen={n_candidates_before_screening}"
            f" n_candidates_post_screen={n_candidates_layer}"
            f" n_selected_fase={n_selected_this_layer} n_survivors_filtro={len(survivor_names)}"
            f" n_selected_tot={len(selected_order)}"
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

    # Rollback al best round (identico a 25, sempre applicato qui perche'
    # stop_mode e' sempre "patience" in questa macchina).
    if not failed:
        final_selected_names = selected_order[:best_length]
    else:
        final_selected_names = list(selected_order)

    data["total_wall_time"] = time.time() - full_start
    data["failed"] = failed
    data["timed_out"] = False
    data["selected_names"] = final_selected_names
    data["selected_order_full"] = selected_order
    data["mcc_trajectory"] = mcc_trajectory
    data["best_mcc_at_stop"] = best_mcc
    data["best_length_at_stop"] = best_length
    data["round_diagnostics"] = round_diagnostics
    data["column_scale_diagnostics"] = column_scale_diagnostics
    data["layer_diagnostics"] = layer_diagnostics
    data["column_weight_diagnostics"] = column_weight_diagnostics
    data["max_degree_reached"] = (
        max(column_degree(n) for n in final_selected_names) if final_selected_names else 1
    )
    data["stopped_by_degree_cap"] = stopped_by_degree_cap
    data["stopped_by_criterion"] = stopped_by_criterion
    print(
        f"[MACCHINA-PERFETTA] {log_tag} FATTO max_degree={data['max_degree_reached']}"
        f" n_selected_finale={len(final_selected_names)}"
        f" n_selected_pre_rollback={len(selected_order)}"
        f" tempo_tot={data['total_wall_time']:.1f}s failed={failed}"
        f" stopped_by_criterion={stopped_by_criterion} stopped_by_degree_cap={stopped_by_degree_cap}",
        flush=True,
    )
    return data


def beats(sv, rc, higher_better):
    return sv > rc if higher_better else sv < rc


def survives(svm_row, reference):
    """reference e' un singolo dizionario fisso (meta_exhaustive di quel
    fold/variante) - stessa correzione metodologica di 27/28."""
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
    """4 livelli di fallback, identici a 08-28."""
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
    tutto" (09-28)."""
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
            "n_selected": len(row["selected_names"]),
            "n_selected_pre_rollback": len(row["selected_order_full"]),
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
    """Fit finale - identico a 15-28, ricostruisce le colonne per nome a
    partire dalla base, indipendente dal mix screening/filtro/patience
    che le ha scelte."""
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
    path = f"macchina_perfetta_{name}.json"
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
    gia' completati) - i job gia' fatti (identificati da
    (percentile, tau, patience, balanced, C, lambda)) vengono saltati
    invece di essere ricalcolati."""
    path = f"macchina_perfetta_{name}.json"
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
            done_jobs.add((tag[0], tag[1], tag[2], tag[3], row["C"], row["lambda"]))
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


def run_outer_fold_macchina_perfetta(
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
            (screening_percentile, tau, patience, balanced),
            run_svm_selection_screening_filtro_stopping,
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
            max_degree,
            log_tag=(
                f"fold={outer_fold_index} screen={SCREENING_RULE}@{screening_percentile:.1f}"
                f" filtro_tau={tau:.1f} patience={patience}"
                f" variant={'sbilanciata' if balanced else 'normale'}"
                f" C={C:.4g} lambda={lambda_value}"
            ),
        )
        for screening_percentile in SCREENING_PERCENTILES
        for tau in FILTER_THRESHOLDS
        for patience in PATIENCE_VALUES
        for balanced in BALANCES
        for C in Cs
        for lambda_value in LAMBDAS
        if (screening_percentile, tau, patience, balanced, C, lambda_value) not in done_jobs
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

        variant_result = {"macchina_perfetta": {}}
        for screening_percentile in SCREENING_PERCENTILES:
            for tau in FILTER_THRESHOLDS:
                for patience in PATIENCE_VALUES:
                    rows = buckets.get((screening_percentile, tau, patience, balanced), [])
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
                    key = f"scr{screening_percentile:.1f}_filt{tau:.1f}_pat{patience}"
                    variant_result["macchina_perfetta"][key] = entry
                    print(
                        f"[MACCHINA-PERFETTA] fold={outer_fold_index} variant={variant} {key} FATTO"
                        f" C_scelto={winner['C']:.4g}"
                        f" mcc_finale={(final_svm['mcc'] if final_svm else None)}"
                        f" n_selected={len(winner['selected_names'])} max_degree={entry['max_degree']}"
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
        * len(PATIENCE_VALUES)
        * len(BALANCES)
        * len(Cs)
        * len(LAMBDAS)
    )
    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, n_jobs={n_jobs},"
        f" screening_rule={SCREENING_RULE}, screening_percentiles={SCREENING_PERCENTILES},"
        f" filter_thresholds={FILTER_THRESHOLDS}, stop_mode={STOP_MODE},"
        f" patience_values={PATIENCE_VALUES}, MAX_DEGREE={max_degree},"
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
        "patience_values_pool": PATIENCE_VALUES,
        "max_degree_cap": max_degree,
        "checkpoint_every": CHECKPOINT_EVERY,
        "selection_reference": "meta_exhaustive",
        "baseline_json_path": baseline_path,
        "baseline_summary_reference": baseline_data.get("summary"),
        "algorithm_notes": (
            "macchina_perfetta (33): macchina quasi finale della linea"
            " meta-kernel. Base = macchina3 (29, screening pre-round +"
            " filtro sul peso + patience). NIENTE PCA (28), NIENTE"
            " rimozione fisica delle colonne (30, interrotta per costo"
            " eccessivo), NIENTE feature agglomeration (32, come PCA ma"
            " ~9x piu' lenta), NIENTE beam al posto della patience (31,"
            " stessa qualita' ma nessun pool piccolo condiviso tra"
            " dataset) - tutte scartate nelle iterazioni precedenti."
            " Pool ulteriormente ridotti dopo un test Friedman+Nemenyi"
            " sulle 27 combinazioni precedenti: screening invariato"
            " {0.7,0.8,0.9} (non significativo, p=0.061), filtro"
            " {0.1,0.2} (0.3 scartato, rank significativamente peggiore),"
            " patience {34,55} (21 scartato, rank significativamente"
            " peggiore) - griglia 3x2x2=12 combinazioni invece di 27."
            " MODIFICA CENTRALE di questa iterazione: MAX_DEGREE"
            " impostato a una sentinella praticamente illimitata (10**9,"
            " invece del cap=10 usato in ogni iterazione precedente) per"
            " verificare se screening+filtro+patience, insieme, bastano a"
            " tenere sotto controllo la crescita del pool anche senza un"
            " tetto assoluto sul grado. Selezione interna contro"
            " meta_exhaustive, come 27/28/29."
        ),
        "dataset_notes": DATASET_NOTES.get(
            name, "nessuna nota specifica per questo dataset"
        ),
    }

    outer_results = []
    checkpoint_path = f"macchina_perfetta_{name}.json"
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
            run_outer_fold_macchina_perfetta(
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
        for screening_percentile in SCREENING_PERCENTILES:
            for tau in FILTER_THRESHOLDS:
                for patience in PATIENCE_VALUES:
                    key = f"scr{screening_percentile:.1f}_filt{tau:.1f}_pat{patience}"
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
                            r[variant]["macchina_perfetta"][key]["svm"][metric]
                            for r in outer_results
                            if r[variant]["macchina_perfetta"][key]["svm"] is not None
                        ]
                        summary[variant][key][f"svm_{metric}_mean"] = (
                            sum(svm_values) / len(svm_values) if svm_values else None
                        )
                        summary[variant][key][f"svm_{metric}_std"] = (
                            float(np.std(svm_values, ddof=1)) if svm_values else None
                        )
                    summary[variant][key]["chosen_combos"] = [
                        (
                            r[variant]["macchina_perfetta"][key]["chosen_C"],
                            r[variant]["macchina_perfetta"][key]["chosen_lambda"],
                        )
                        for r in outer_results
                    ]
                    summary[variant][key]["any_fallback"] = any(
                        r[variant]["macchina_perfetta"][key]["fallback"] for r in outer_results
                    )
                    summary[variant][key]["n_degenerate_outer_folds"] = sum(
                        r[variant]["macchina_perfetta"][key]["degenerate"] for r in outer_results
                    )
                    selection_times = [
                        r[variant]["macchina_perfetta"][key]["selection_wall_time"]
                        for r in outer_results
                    ]
                    summary[variant][key]["selection_wall_time_mean"] = sum(
                        selection_times
                    ) / len(selection_times)
                    summary[variant][key]["selection_wall_time_std"] = float(
                        np.std(selection_times, ddof=1)
                    )
                    degrees = [
                        r[variant]["macchina_perfetta"][key]["max_degree"] for r in outer_results
                    ]
                    summary[variant][key]["max_degree_mean"] = sum(degrees) / len(degrees)
                    summary[variant][key]["max_degree_std"] = float(np.std(degrees, ddof=1))
                    summary[variant][key]["n_stopped_by_degree_cap"] = sum(
                        1
                        for r in outer_results
                        if r[variant]["macchina_perfetta"][key]["winner_full"][
                            "stopped_by_degree_cap"
                        ]
                    )
                    summary[variant][key]["n_stopped_by_criterion"] = sum(
                        1
                        for r in outer_results
                        if r[variant]["macchina_perfetta"][key]["winner_full"][
                            "stopped_by_criterion"
                        ]
                    )
                    summary[variant][key]["n_combos_failed_total"] = sum(
                        r[variant]["macchina_perfetta"][key]["n_combos_failed"]
                        for r in outer_results
                    )
                    summary[variant][key]["n_combos_timed_out_total"] = sum(
                        r[variant]["macchina_perfetta"][key]["n_combos_timed_out"]
                        for r in outer_results
                    )

    total_run_wall_time = time.time() - run_wall_start
    summary["total_run_wall_time"] = total_run_wall_time

    final_path = f"macchina_perfetta_{name}.json"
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
