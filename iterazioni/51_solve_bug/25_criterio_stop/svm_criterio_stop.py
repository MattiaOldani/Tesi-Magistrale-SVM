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

# Venticinquesima iterazione: criterio di stop (sesta leva del capitolo,
# prima volta testata) - alternativa al criterio esistente (il ciclo
# greedy si ferma quando min(gradient)>=0, nessun candidato residuo
# migliorerebbe la soluzione del QP di training), applicato PRIMA che
# quella convergenza naturale avvenga, basandosi sull'andamento della
# metrica di VALIDAZIONE (MCC sui K_INNER fold, gia' calcolato gratis a
# ogni round) invece che sul training. Stessa "posizione" del beam nella
# pipeline (agisce round per round, non a fine fase come filtro/screening)
# - beam e criterio di stop sono due alternative per la stessa domanda
# ("quando fermo la selezione"), non cumulabili: qui nessun beam/filtro/
# screening/PCA/rimozione, ExhaustiveSearch pura altrimenti.
#
# IMPORTANTE: il criterio min(gradient)>=0 resta SEMPRE un vincolo
# necessario per continuare a selezionare (aggiungere una colonna con
# gradiente positivo non migliorerebbe comunque il training, non avrebbe
# senso in column generation) - i criteri qui sotto permettono di
# fermarsi PRIMA di quella convergenza naturale, mai dopo.
#
# Tre varianti, sommate nella stessa coda (nessun job usa piu' di una):
#   - patience: ci si ferma se il MCC di validazione non migliora per N
#     round consecutivi. ROLLBACK AL BEST ROUND: il risultato finale usa
#     il prefisso di colonne selezionate al punto di MCC migliore lungo
#     la traiettoria, non l'ultimo round esplorato - i round "di attesa"
#     della patience non hanno aiutato la metrica, si scartano.
#   - miglioramento_minimo: ci si ferma al PRIMO round in cui il
#     miglioramento di MCC rispetto al best-finora scende sotto una
#     soglia assoluta (assoluta perche' MCC e' gia' a scala fissa/
#     normalizzata, -1..1, a differenza di pesi o percentili di pool dove
#     serve relativo - vedi memoria di progetto "soglie relative non
#     assolute", qui non si applica per lo stesso motivo per cui non si
#     applica a un C o a un lambda). Stesso rollback al best round.
#   - gradiente_quasi_zero: la condizione di arresto diventa
#     min(gradient) >= -tau * |worst_gradient_ever| invece di
#     min(gradient) >= 0 (worst_gradient_ever = gradiente piu' negativo
#     mai visto durante l'intera selezione, tipicamente al primo round -
#     soglia RELATIVA, qui il gradiente non ha scala fissa, dipende da
#     C/dataset/colonna). Nessun rollback necessario: e' un criterio
#     preventivo, non fa mai un passo "cattivo" da cui tornare indietro -
#     l'ultima colonna aggiunta prima dello stop aveva comunque un
#     gradiente "abbastanza buono" per lo standard scelto.
STOP_MODES = ["patience", "miglioramento_minimo", "gradiente_quasi_zero"]

# Fibonacci: crescita geometrica-ish (rapporto ~1.618), copre un range
# ampio (1..55) con pochi punti, piu' densa dove ci si aspetta l'azione
# piu' forte (patience bassa = stop aggressivo).
PATIENCE_VALUES = [1, 2, 3, 5, 8, 13, 21, 34, 55]

# Punti di MCC (non percentuale, non relativo - MCC e' gia' su scala
# fissa -1..1): estesa in basso su richiesta esplicita dell'utente
# rispetto alla proposta iniziale (rischio che 0.05..0.01 fermi quasi
# sempre troppo presto, dato che MCC osservato nel progetto e' tipicamente
# ~0.4-0.6 - un salto di 0.05 in un round e' gia' enorme su quella scala).
IMPROVEMENT_THRESHOLDS = [0.05, 0.04, 0.03, 0.02, 0.01, 0.005, 0.004, 0.003, 0.002, 0.001]

# tau relativo al gradiente piu' negativo mai visto nella run - stesso
# stile di soglia gia' usato per filtro/screening/rimozione (passo 0.10),
# 0.02 escluso su richiesta esplicita dell'utente ("mi piace di piu' per
# ora, sistemeremo quando sara' tempo").
GRADIENT_TAUS = [0.50, 0.40, 0.30, 0.20, 0.10, 0.05]

# ABBASSATO da 30 a 10 (vedi 22, stesso fix, stesso motivo - applicato
# QUI PRIMA del lancio, non dopo un run reale come in 22): 25 e' ANCORA
# PIU' esposto di 22 alla stessa patologia, perche' non ha NESSUN
# meccanismo che limiti il pool per fase (zero beam/screening/PCA/filtro,
# ExhaustiveSearch pura al 100%) - il commento originale sotto assumeva
# che "arrivare al cap fosse gia' noto da 22/24" ma il costo REALE di
# arrivarci (misurato su 22: alcuni combo restano ore SENZA mai
# raggiungere il cap, crescita esponenziale del pool per fase) non era
# stato verificato. Ancora peggio qui: i valori piu' permissivi in
# griglia (patience=55, tau=0.50, miglioramento_minimo=0.001) di fatto
# DISATTIVANO lo stop precoce - quei combo si comportano come
# ExhaustiveSearch pura su OGNI C/bilanciamento, non solo su una regola
# come in 22. Cap=10 riporta al valore sicuro originale di 15
# (ExhaustiveSearch senza beam, stesso motivo: nessun bound sul pool).
# TRADE-OFF esplicito, uguale a 22: i combo che si fermerebbero comunque
# presto (crescita lineare) perdono le colonne oltre il grado 10 - va
# validato sull'MCC risultante quando il run e' pronto, non ignorato.
MAX_DEGREE = 10

K_OUTER = 5
K_INNER = 5

Cs = [0.1, 0.3162, 1, 3.162, 10, 31.62]
LAMBDAS = [3]
BALANCES = [False, True]

# SVC con trucco del kernel non calcolata (come 17/19/20/22/23/24) -
# meta_exhaustive resta il riferimento di qualita', classic il riferimento
# di tempo, entrambi riusati da final_{name}_motore_migliore.json (15)
# senza ricalcolo.
COMPUTE_SVC = False

N_JOBS = 32

# Griglia: (9 patience + 10 miglioramento_minimo + 6 gradiente_quasi_zero)
# = 25 combinazioni criterio+soglia, x 2 bilanciamenti x 6 C x 1 lambda =
# 300 job per outer fold, 1500 totali per dataset - checkpoint a ogni job
# completato (come 16-19/22/23), formato "salva tutto" pieno su ogni combo.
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
        " in 05-08 e 15-24. Sbilanciamento ~5.4:1 (495 churn su 3150), il"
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


def record(bucket, weights, bias, objective, gurobi_time, wall_time, test_features, test_labels):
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
    """Identica a 09-24: nessun TimeLimit impostato su Gurobi, il solve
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
    09-24."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def build_cross_kernel_matrix(names_a, values_a, names_b, values_b):
    """Prodotto incrociato bipartito - identico a 17/22: names_a e'
    sempre la base intera (grado 1, mai ristretta), names_b le colonne
    selezionate nella fase precedente."""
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


def run_svm_selection_stop_criterion(
    base_columns,
    raw_base_features,
    labels,
    k,
    C,
    lambda_value,
    balanced,
    rule,
    stop_mode,
    stop_param,
    log_tag="",
):
    """ExhaustiveSearch pura (base intera sempre generatrice, come
    17/20/22) con un criterio di stop alternativo a min(gradient)>=0 - il
    quale resta comunque sempre un vincolo necessario (mai si seleziona
    una colonna con gradiente non negativo). Vedi header del file per le
    tre varianti (patience/miglioramento_minimo/gradiente_quasi_zero)."""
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
        "stop_mode": stop_mode,
        "stop_param": stop_param,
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
    prev_layer_selected_names = None
    prev_layer_selected_values_by_fold = None

    # Tracking per il rollback al best round (patience/miglioramento_minimo
    # soltanto) - inizializzato con MCC=-1 (peggiore possibile) e lunghezza
    # 0 (nessuna colonna selezionata, solo base) come "round 0": se il
    # criterio scattasse gia' al primissimo round, il rollback tornerebbe
    # correttamente a "nessuna colonna aggiunta".
    best_mcc = -1.0
    best_length = 0
    rounds_without_improvement = 0
    worst_gradient_ever = 0.0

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
                    iter_metrics, weights, bias, objective, gtime, wall,
                    test_features, test_labels,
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
            worst_gradient_ever = min(worst_gradient_ever, min_value)

            n_eligible = sum(1 for g in gradient if g < 0)
            round_diagnostics += [
                {"degree": degree, "n_candidates": len(candidate_positions), "n_eligible": n_eligible}
            ]

            # Condizione di arresto del round: min(gradient)>=0 e' SEMPRE
            # valida (nessuna colonna migliorerebbe il training). Per
            # gradiente_quasi_zero, la soglia e' spostata (ci si ferma
            # anche con gradiente ancora negativo, ma gia' troppo debole
            # rispetto al piu' forte mai visto).
            if stop_mode == "gradiente_quasi_zero":
                gradient_floor = -stop_param * abs(worst_gradient_ever)
                if min_value >= gradient_floor:
                    outer_stop = True
                    stopped_by_criterion = True
                    break
            else:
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
                {"name": winning_name, "degree": degree, "max_abs_before_scaling": max_abs_before_scaling}
            ]
            n_selected_this_layer += 1

            # new_mcc = data["mcc"][-1] e' stato registrato PRIMA della
            # selezione/aggiunta della colonna di questo round (righe sopra,
            # nel blocco "record" a inizio while) - riflette quindi il
            # modello con selected_order come era ALL'INIZIO di questo
            # round, non con la colonna appena aggiunta a riga 590. La
            # lunghezza da associare a new_mcc e' percio' len(selected_order)
            # - 1, non len(selected_order): altrimenti il rollback
            # includerebbe una colonna in piu', mai verificata dal proprio
            # MCC (bug corretto durante l'audit pre-lancio della 25).
            new_mcc = data["mcc"][-1]
            mcc_trajectory += [new_mcc]
            length_at_new_mcc = len(selected_order) - 1

            if stop_mode == "patience":
                if new_mcc > best_mcc:
                    best_mcc = new_mcc
                    best_length = length_at_new_mcc
                    rounds_without_improvement = 0
                else:
                    rounds_without_improvement += 1
                if rounds_without_improvement >= stop_param:
                    outer_stop = True
                    stopped_by_criterion = True
                    break
            elif stop_mode == "miglioramento_minimo":
                improvement = new_mcc - best_mcc
                if improvement < stop_param:
                    outer_stop = True
                    stopped_by_criterion = True
                    break
                best_mcc = new_mcc
                best_length = length_at_new_mcc

        layer_diagnostics += [
            {
                "degree": degree,
                "n_candidates": n_candidates_layer,
                "n_selected": n_selected_this_layer,
                "wall_time": time.time() - layer_wall_start,
                "failed": failed,
                "stopped_here": outer_stop,
            }
        ]
        print(
            f"[STOP-CRITERION] {log_tag} degree={degree} n_candidates={n_candidates_layer}"
            f" n_selected_fase={n_selected_this_layer} n_selected_tot={len(selected_order)}"
            f" tempo_fase={time.time() - layer_wall_start:.1f}s"
            f" tempo_tot={time.time() - wall_start:.1f}s",
            flush=True,
        )

        if failed or outer_stop:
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

    # Rollback al best round (solo patience/miglioramento_minimo, mai per
    # gradiente_quasi_zero - vedi header del file). Se non e' mai stato
    # registrato un best (nessuna colonna selezionata, o mai migliorato
    # rispetto a MCC=-1 iniziale - impossibile in pratica ma gestito),
    # best_length resta 0.
    if stop_mode in ("patience", "miglioramento_minimo") and not failed:
        final_selected_names = selected_order[:best_length]
    else:
        final_selected_names = list(selected_order)

    data["total_wall_time"] = time.time() - wall_start
    data["failed"] = failed
    data["timed_out"] = False
    data["selected_names"] = final_selected_names
    data["selected_order_full"] = selected_order
    data["mcc_trajectory"] = mcc_trajectory
    data["best_mcc_at_stop"] = best_mcc if stop_mode != "gradiente_quasi_zero" else None
    data["best_length_at_stop"] = best_length if stop_mode != "gradiente_quasi_zero" else None
    data["worst_gradient_ever"] = worst_gradient_ever
    data["round_diagnostics"] = round_diagnostics
    data["column_scale_diagnostics"] = column_scale_diagnostics
    data["layer_diagnostics"] = layer_diagnostics
    data["max_degree_reached"] = (
        max(column_degree(n) for n in final_selected_names) if final_selected_names else 1
    )
    data["stopped_by_degree_cap"] = stopped_by_degree_cap
    data["stopped_by_criterion"] = stopped_by_criterion
    print(
        f"[STOP-CRITERION] {log_tag} FATTO max_degree={data['max_degree_reached']}"
        f" n_selected_finale={len(final_selected_names)} n_selected_pre_rollback={len(selected_order)}"
        f" tempo_tot={data['total_wall_time']:.1f}s failed={failed}"
        f" stopped_by_criterion={stopped_by_criterion} stopped_by_degree_cap={stopped_by_degree_cap}",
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
    """Identica a 08-24 - vedi li' per i 4 livelli di fallback."""
    survivors = [row for row in svm_rows if survives(row, svc_by_C[row["C"]])]
    if survivors:
        winner = min(survivors, key=lambda row: row["total_wall_time"])
        return survivors, winner, False, False

    candidates = [row for row in svm_rows if not row.get("failed") and not row.get("timed_out")]
    if candidates:
        winner = min(candidates, key=lambda row: total_distance(row, svc_by_C[row["C"]]))
        return survivors, winner, True, False

    dirty_candidates = [row for row in svm_rows if row["mcc"]]
    if dirty_candidates:
        winner = min(dirty_candidates, key=lambda row: total_distance(row, svc_by_C[row["C"]]))
        return survivors, winner, True, True

    winner = min(svm_rows, key=lambda row: (row["C"], row["lambda"]))
    return survivors, winner, True, True


def combo_summary(rows):
    """Una entry per OGNI combinazione C x lambda (6 righe per punto di
    griglia modo/soglia) con dati completi - convenzione standard "salva
    tutto", griglia piccola come 22/23/24, nessuna deviazione necessaria."""
    result = []
    for row in rows:
        degrees = [column_degree(n) for n in row["selected_names"]]
        entry = {
            "C": row["C"],
            "lambda": row["lambda"],
            "stop_mode": row.get("stop_mode"),
            "stop_param": row.get("stop_param"),
            "n_selected": len(row["selected_names"]),
            "n_selected_pre_rollback": len(row["selected_order_full"]),
            "max_degree": max(degrees) if degrees else 1,
            "failed": row["failed"],
            "timed_out": row["timed_out"],
            "total_wall_time": row["total_wall_time"],
            "mcc": row["mcc"][-1] if row["mcc"] else None,
            "selected_names": row["selected_names"],
            "selected_order_full": row["selected_order_full"],
            "mcc_trajectory": row["mcc_trajectory"],
            "best_mcc_at_stop": row.get("best_mcc_at_stop"),
            "best_length_at_stop": row.get("best_length_at_stop"),
            "worst_gradient_ever": row.get("worst_gradient_ever"),
            "stopped_by_degree_cap": row.get("stopped_by_degree_cap"),
            "stopped_by_criterion": row.get("stopped_by_criterion"),
            "metrics_trajectory": {
                metric: row[metric] for metric in ["gurobi_times"] + COMMON_METRICS
            },
            "round_diagnostics": row["round_diagnostics"],
            "column_scale_diagnostics": row["column_scale_diagnostics"],
            "layer_diagnostics": row["layer_diagnostics"],
        }
        result += [entry]
    return result


def final_fit_and_evaluate_exhaustive(
    base_columns, train_raw, train_labels, test_raw, test_labels,
    selected_names_ordered, C, balanced,
):
    """Fit finale - identico a 15-24: riceve la lista ordinata di colonne
    (gia' al netto del rollback per patience/miglioramento_minimo), la
    ricostruisce usando l'intera base."""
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
            train_prev_vals = np.column_stack([train_by_degree[d - 1][n] for n in prev_names])
            test_base_vals = np.column_stack([test_by_degree[1][n] for n in base_names])
            test_prev_vals = np.column_stack([test_by_degree[d - 1][n] for n in prev_names])
            names_pool, train_pool = build_cross_kernel_matrix(
                base_names, train_base_vals, prev_names, train_prev_vals
            )
            _, test_pool = build_cross_kernel_matrix(
                base_names, test_base_vals, prev_names, test_prev_vals
            )

        if name not in names_pool:
            # con il rollback, un nome di grado d potrebbe referenziare
            # (come "prev_names") colonne di grado d-1 che pero' erano
            # state scartate dal rollback stesso (tagliate a un punto
            # intermedio della sequenza cronologica) - non dovrebbe
            # accadere mai in pratica (il rollback tronca un PREFISSO
            # della sequenza, quindi ogni colonna rimasta ha gia' tutte
            # le sue dipendenze di grado precedente anch'esse nel
            # prefisso, essendo state aggiunte PRIMA nel tempo) - gestito
            # comunque esplicitamente invece di un ValueError silenzioso.
            return None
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
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)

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
        "stop_mode": winner.get("stop_mode"),
        "stop_param": winner.get("stop_param"),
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
    16-24."""
    path = f"criterio_stop_{name}.json"
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(
            {"config": config, "outer_folds": outer_results, "in_progress_fold": in_progress, "summary": None, "complete": False},
            f,
        )
    os.replace(tmp_path, path)


def _tagged(tag, fn, *args, **kwargs):
    return tag, fn(*args, **kwargs)


def run_mixed_parallel_checkpointed(n_jobs, tagged_delayed_calls, on_update):
    """Identica a 16-19/22/23 - griglia piccola (300 job/fold), checkpoint
    a ogni singolo completamento."""
    start = time.time()
    buckets = {}
    for tag, row in Parallel(n_jobs=n_jobs, verbose=10, return_as="generator_unordered")(tagged_delayed_calls):
        row["queue_finish_elapsed"] = time.time() - start
        buckets.setdefault(tag, []).append(row)
        on_update(buckets)
    return buckets


def run_outer_fold_stop_criterion(
    base_columns, raw_features, labels, outer_train_idx, outer_test_idx, rule,
    n_jobs, outer_fold_index, name, config, outer_results_so_far, baseline_fold,
):
    train_raw = raw_features[outer_train_idx]
    train_labels = labels[outer_train_idx]
    test_raw = raw_features[outer_test_idx]
    test_labels = labels[outer_test_idx]

    in_progress = {"outer_fold_index": outer_fold_index, "buckets": {}}

    def checkpoint(buckets):
        in_progress["buckets"] = {str(k): v for k, v in buckets.items()}
        save_checkpoint(name, config, outer_results_so_far, in_progress)

    stop_params_by_mode = {
        "patience": PATIENCE_VALUES,
        "miglioramento_minimo": IMPROVEMENT_THRESHOLDS,
        "gradiente_quasi_zero": GRADIENT_TAUS,
    }

    tagged_calls = (
        delayed(_tagged)(
            (stop_mode, stop_param, balanced),
            run_svm_selection_stop_criterion,
            base_columns, train_raw, train_labels, K_INNER, C, lambda_value,
            balanced, rule, stop_mode, stop_param,
            log_tag=(
                f"fold={outer_fold_index} mode={stop_mode}@{stop_param}"
                f" variant={'sbilanciata' if balanced else 'normale'}"
                f" C={C:.4g} lambda={lambda_value}"
            ),
        )
        for stop_mode in STOP_MODES
        for stop_param in stop_params_by_mode[stop_mode]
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

        variant_result = {mode: {} for mode in STOP_MODES}
        for stop_mode in STOP_MODES:
            for stop_param in stop_params_by_mode[stop_mode]:
                rows = buckets.get((stop_mode, stop_param, balanced), [])
                survivors, winner, fallback, degenerate = choose_combo(rows, svc_by_C)
                final_svm = final_fit_and_evaluate_exhaustive(
                    base_columns, train_raw, train_labels, test_raw, test_labels,
                    winner["selected_names"], winner["C"], balanced,
                )
                group_parallel_wall_time = max((r["queue_finish_elapsed"] for r in rows), default=0.0)
                entry = build_new_algo_result(
                    rows, winner, survivors, fallback, degenerate, final_svm, group_parallel_wall_time,
                )
                key = f"{stop_param}"
                variant_result[stop_mode][key] = entry
                print(
                    f"[STOP-CRITERION] fold={outer_fold_index} variant={variant}"
                    f" mode={stop_mode}@{key} FATTO C_scelto={winner['C']:.4g}"
                    f" mcc_finale={(final_svm['mcc'] if final_svm else None)}"
                    f" n_selected={len(winner['selected_names'])}"
                    f" n_pre_rollback={len(winner['selected_order_full'])}"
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

    n_criteria = len(PATIENCE_VALUES) + len(IMPROVEMENT_THRESHOLDS) + len(GRADIENT_TAUS)
    n_jobs_per_fold = n_criteria * len(BALANCES) * len(Cs) * len(LAMBDAS)
    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, n_jobs={n_jobs},"
        f" stop_modes={STOP_MODES}, patience={PATIENCE_VALUES},"
        f" improvement_thresholds={IMPROVEMENT_THRESHOLDS}, gradient_taus={GRADIENT_TAUS},"
        f" MAX_DEGREE={MAX_DEGREE}, ~{n_jobs_per_fold} job per outer fold,"
        f" ~{n_jobs_per_fold * K_OUTER} job totali, NESSUN limite di tempo,"
        f" NESSUN beam/filtro/screening/PCA/rimozione (ExhaustiveSearch +"
        f" criterio di stop) - classic/meta_exhaustive riusati da {baseline_path}",
        flush=True,
    )

    config = {
        "n_jobs": n_jobs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "lambdas": LAMBDAS,
        "stop_modes": STOP_MODES,
        "patience_values": PATIENCE_VALUES,
        "improvement_thresholds": IMPROVEMENT_THRESHOLDS,
        "gradient_taus": GRADIENT_TAUS,
        "max_degree_cap": MAX_DEGREE,
        "time_limits": None,
        "column_scaling": True,
        "compute_svc": COMPUTE_SVC,
        "baseline_json_path": baseline_path,
        "baseline_summary_reference": baseline_data.get("summary"),
        "algorithm_notes": (
            "criterio_stop (25): sesta leva del capitolo, prima volta"
            " testata. Alternativa a min(gradient)>=0 (che resta comunque"
            " un vincolo necessario, mai si seleziona una colonna con"
            " gradiente non negativo) - permette di fermarsi PRIMA della"
            " convergenza naturale del training, sulla base dell'andamento"
            " del MCC di validazione (gia' calcolato gratis a ogni round)."
            " Tre varianti sommate nella stessa coda: patience (stop se il"
            " MCC non migliora per N round consecutivi, rollback al best"
            " round), miglioramento_minimo (stop al primo round in cui il"
            " miglioramento di MCC scende sotto una soglia assoluta in"
            " punti di MCC - assoluta perche' MCC e' gia' a scala fissa"
            " -1..1, a differenza di pesi/percentili di pool - stesso"
            " rollback al best round), gradiente_quasi_zero (soglia"
            " relativa sul gradiente stesso: min(gradient) >= -tau *"
            " |worst_gradient_ever|, nessun rollback necessario, criterio"
            " preventivo). Griglie decise con l'utente: patience Fibonacci"
            " (1..55, 9 valori, densa dove l'effetto e' piu' forte),"
            " miglioramento_minimo 0.05..0.001 (10 valori, estesa in basso"
            " rispetto alla proposta iniziale per non essere troppo"
            " aggressiva su scala MCC tipica ~0.4-0.6), gradiente_quasi_"
            " zero 0.50..0.05 (6 valori, stile soglie gia' visto nel"
            " progetto). MAX_DEGREE=10 (non 30): questo motore e'"
            " ExhaustiveSearch pura senza NESSUN bound sul pool per fase"
            " (a differenza del beam), e i valori piu' permissivi di"
            " ogni criterio di stop (patience=55, tau=0.50,"
            " miglioramento_minimo=0.001) disattivano di fatto lo stop"
            " precoce - misurato su 22 (stesso motore, screening invece"
            " di stop): pool non bounded puo' costare ore per fase senza"
            " mai arrivare a un cap alto. Cap=10 = stesso valore sicuro"
            " di 15 (ExhaustiveSearch originale, no beam)."
        ),
        "dataset_notes": DATASET_NOTES.get(name, "nessuna nota specifica per questo dataset"),
    }

    outer_results = []
    checkpoint_path = f"criterio_stop_{name}.json"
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
            run_outer_fold_stop_criterion(
                base_columns, raw_features, labels, outer_train_idx, outer_test_idx,
                rule, n_jobs, i + 1, name, config, outer_results, baseline_fold,
            )
        ]
        save_checkpoint(name, config, outer_results)

    stop_params_by_mode = {
        "patience": PATIENCE_VALUES,
        "miglioramento_minimo": IMPROVEMENT_THRESHOLDS,
        "gradiente_quasi_zero": GRADIENT_TAUS,
    }

    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for stop_mode in STOP_MODES:
            summary[variant][stop_mode] = {}
            for stop_param in stop_params_by_mode[stop_mode]:
                key = f"{stop_param}"
                summary[variant][stop_mode][key] = {}
                for metric in [
                    "recall", "precision", "accuracy", "FPR", "f1",
                    "balanced_accuracy", "mcc", "total_wall_time",
                ]:
                    svm_values = [
                        r[variant][stop_mode][key]["svm"][metric]
                        for r in outer_results
                        if r[variant][stop_mode][key]["svm"] is not None
                    ]
                    summary[variant][stop_mode][key][f"svm_{metric}_mean"] = (
                        sum(svm_values) / len(svm_values) if svm_values else None
                    )
                    summary[variant][stop_mode][key][f"svm_{metric}_std"] = (
                        float(np.std(svm_values)) if svm_values else None
                    )
                summary[variant][stop_mode][key]["chosen_combos"] = [
                    (r[variant][stop_mode][key]["chosen_C"], r[variant][stop_mode][key]["chosen_lambda"])
                    for r in outer_results
                ]
                summary[variant][stop_mode][key]["any_fallback"] = any(
                    r[variant][stop_mode][key]["fallback"] for r in outer_results
                )
                summary[variant][stop_mode][key]["n_degenerate_outer_folds"] = sum(
                    r[variant][stop_mode][key]["degenerate"] for r in outer_results
                )
                selection_times = [
                    r[variant][stop_mode][key]["selection_wall_time"] for r in outer_results
                ]
                summary[variant][stop_mode][key]["selection_wall_time_mean"] = sum(selection_times) / len(selection_times)
                summary[variant][stop_mode][key]["selection_wall_time_std"] = float(np.std(selection_times))
                degrees = [r[variant][stop_mode][key]["max_degree"] for r in outer_results]
                summary[variant][stop_mode][key]["max_degree_mean"] = sum(degrees) / len(degrees)
                summary[variant][stop_mode][key]["max_degree_std"] = float(np.std(degrees))
                summary[variant][stop_mode][key]["n_combos_failed_total"] = sum(
                    r[variant][stop_mode][key]["n_combos_failed"] for r in outer_results
                )
                summary[variant][stop_mode][key]["n_combos_timed_out_total"] = sum(
                    r[variant][stop_mode][key]["n_combos_timed_out"] for r in outer_results
                )
                n_selected = [r[variant][stop_mode][key]["n_selected_features"] for r in outer_results]
                summary[variant][stop_mode][key]["n_selected_features_mean"] = sum(n_selected) / len(n_selected)
                n_pre = [r[variant][stop_mode][key]["n_selected_pre_rollback"] for r in outer_results]
                summary[variant][stop_mode][key]["n_selected_pre_rollback_mean"] = sum(n_pre) / len(n_pre)

    total_run_wall_time = time.time() - run_wall_start
    summary["total_run_wall_time"] = total_run_wall_time

    final_path = f"criterio_stop_{name}.json"
    final_tmp_path = f"{final_path}.tmp"
    with open(final_tmp_path, "w") as f:
        json.dump({"config": config, "outer_folds": outer_results, "summary": summary, "complete": True}, f)
    os.replace(final_tmp_path, final_path)

    print(f"FATTO in {total_run_wall_time / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
