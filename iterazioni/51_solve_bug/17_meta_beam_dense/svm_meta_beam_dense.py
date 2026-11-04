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

# Diciassettesima iterazione: stessa leva di 16_meta_beam (beam width), ma
# con griglia densa invece che a 4 punti. Nata da una discussione col
# relatore: con poche feature (13 su churn, 15 su orange) ha senso testare
# TUTTI i valori interi di B da 1 (caso degenere: una sola colonna
# sopravvive per fase, la migliore possibile per gradiente) fino a
# n_base - 1, invece di un campionamento rado come [3, 5, 8, 11] - obiettivo
# e' vedere se esiste un punto della curva tempo/qualita' che conviene
# davvero, non solo la forma generale della curva.
#
# Cambio di metodologia deciso nella stessa discussione: la SVC con trucco
# del kernel (SVC_KT) smette di essere il termine di paragone principale a
# partire da qui. Nelle iterazioni pre-meta-kernel (dove sia SVM che SVC
# usavano lo stesso kernel fisso di grado 2) batterla aveva senso come prova
# che l'approccio primale incrementale non perdeva qualita' rispetto al
# duale con kernel trick. Da quando il meta-kernel seleziona gradi diversi
# per colonna, SVC_KT non ha piu' un equivalente diretto da calcolare (non
# esiste un "trucco del kernel" per un kernel che cambia struttura per
# fase) - confrontarla resta un dato di tempo utile ma non piu' l'obiettivo
# di qualita' da battere. Il nuovo termine di paragone per la QUALITA' e'
# meta_exhaustive (ExhaustiveSearch senza beam, 13/14 col motore nuovo di
# 15). SVM classica (pool statico di grado 2, senza selezione) resta come
# riferimento di tempo, riusata da 16 come gia' prima.
#
# SVC_KT: qui NON viene piu' calcolata per niente (COMPUTE_SVC=False sotto),
# su richiesta esplicita dell'utente - costa pochissimo ricalcolarla in un
# secondo momento se il relatore la richiede, quindi non ha senso spendere
# tempo di coda a calcolarla ora che non e' piu' l'obiettivo di qualita'.
# La funzione final_svc_and_evaluate resta definita e pronta all'uso, solo
# non viene piu' chiamata (vedi run_outer_fold_beam). NOTA IMPORTANTE: la
# griglia svc_by_C usata da choose_combo per scegliere la combinazione
# vincente (survives/total_distance) e' un'altra cosa - viene letta dal
# JSON di baseline gia' calcolato in 15 (nessun fit nuovo), quindi non e'
# toccata da questo spegnimento e il meccanismo di scelta resta invariato.
#
# Cap sul grado: alzato da 20 (16_meta_beam) a MAX_DEGREE=30. Motivo
# empirico, non arbitrario: analizzando meta_beam_churn.json di 16, per
# beam_5/8/11 l'ultimo miglioramento di MCC nella traiettoria round-per-
# round cade spesso ESATTAMENTE al grado 20 (il cap) su piu' fold/varianti -
# segno che il taglio troncava la selezione prima della convergenza vera,
# non dopo. Su orange invece il cap non viene mai raggiunto (converge da
# solo tra grado 3 e 11 in tutti i beam testati), quindi alzarlo non cambia
# nulla la' - il margine in piu' serve solo per churn. Il costo per fase
# resta piatto anche a grado alto (beam limita il pool, non il costo per
# candidato), quindi 30 fasi nel caso peggiore osservato restano
# nell'ordine dei minuti per combinazione, non delle ore.
MAX_DEGREE = 30
#
# Griglia densa dei beam width, DIVERSA per dataset perche' n_base e'
# diverso: 1..n_base-1 (n_base incluso non ha senso testarlo, e'
# equivalente a meta_exhaustive - nessun taglio reale, gia' nei dati
# esistenti). churn ha 13 feature base -> B da 1 a 12. orange ne ha 15 -> B
# da 1 a 14.
BEAM_WIDTHS = {
    "churn": list(range(1, 13)),
    "orange": list(range(1, 15)),
}
#
# Riuso dei risultati gia' calcolati in 16_meta_beam per B in
# {3, 5, 8, 11}: NON e' un riuso valido su entrambi i dataset, perche' il
# cap sul grado e' cambiato (20 -> 30). Su churn il cap veniva colpito quasi
# sempre (vedi sopra) e con un cap piu' alto il risultato cambierebbe - va
# RICALCOLATO anche per quei 4 B. Su orange invece il cap non e' MAI stato
# raggiunto nei dati di 16 (converge naturalmente sotto grado 11 << 20),
# quindi il risultato con cap=30 sarebbe identico - riuso sicuro, evita di
# ricalcolare 4 B su 14 per un dataset dove non cambierebbe nulla.
REUSE_BEAM_WIDTHS = {
    "churn": [],
    "orange": [3, 5, 8, 11],
}
REUSE_JSON = {
    "orange": "meta_beam_orange_reuse_16.json",
}
#
# Metodologia di confronto (invariata nel meccanismo rispetto a 16): SVC,
# SVM classica e SVM meta_exhaustive sono GIA' calcolati per entrambi i
# dataset (15_exhaustive_churn). Questo script non li ricalcola: legge il
# JSON gia' pronto (final_{name}_motore_migliore.json, copiato qui per
# restare autosufficiente sul server remoto - solo questa cartella viene
# copiata, non l'intero repo) per la griglia svc_by_C usata da choose_combo
# e per il confronto finale. Il file di riuso beam 16 (meta_beam_{name}
# _reuse_16.json, solo per orange) e' anch'esso copiato qui per lo stesso
# motivo.
#
# Coda "super parallela" (identica a 16): tutta la griglia di un outer fold
# - B x C x lambda x balanced, SOLO per i B non riusati da 16 - viene
# sottomessa in un'unica Parallel per fold.

K_OUTER = 5
K_INNER = 5

Cs = [0.1, 0.3162, 1, 3.162, 10, 31.62]
LAMBDAS = [3]
BALANCES = [False, True]

SVC_MAX_ITER = 1_000_000

# Spento su richiesta esplicita dell'utente (vedi nota in testa al file):
# SVC_KT non e' piu' calcolata nemmeno come dato extra, solo commentata via
# a questo switch - riaccenderla costa un booleano, non una riscrittura.
COMPUTE_SVC = False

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
        " in 05-08 e 15. Sbilanciamento ~5.4:1 (495 churn su 3150), il piu'"
        " marcato tra i dataset usati nel progetto."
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
    """Identica a 09-16: nessun TimeLimit impostato su Gurobi, il solve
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
    09-16."""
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
    feature base, grado 1, MAI tagliate dal beam) e uno da names_b (le
    colonne di grado K-1 selezionate nella fase precedente, gia' tagliate
    a al piu' beam_width dalla fase stessa)."""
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


def run_svm_selection_exhaustive_beam(
    base_columns,
    raw_base_features,
    labels,
    k,
    C,
    lambda_value,
    balanced,
    rule,
    beam_width,
    log_tag="",
):
    """ExhaustiveSearch con beam width greedy: identica a
    16_meta_beam/svm_meta_beam.py (grado 2 = base x base, grado K>=3 = base
    x SOLE colonne di grado K-1 selezionate nella fase precedente, pool
    fisso per fase, scaling per colonna subito dopo la selezione, fase che
    si ferma da sola dopo beam_width colonne scelte). Unica differenza
    rispetto a 16: MAX_DEGREE e' un modulo-livello piu' alto (30 invece di
    20, vedi nota in testa al file) e beam_width puo' scendere fino a 1
    (caso degenere: una sola colonna sopravvive per fase, sempre la
    migliore per gradiente in quel round)."""
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(k_fold_splits(n_negative, n_positive, k))

    scaled_base_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled_base_by_fold += [scaler.transform(raw_base_features)]

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {"C": C, "lambda": lambda_value, "balanced": balanced, "beam_width": beam_width}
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

            if n_selected_this_layer >= beam_width:
                break

        layer_diagnostics += [
            {
                "degree": degree,
                "n_candidates": n_candidates_layer,
                "n_selected": n_selected_this_layer,
                "wall_time": time.time() - layer_wall_start,
                "failed": failed,
                "hit_beam_width": n_selected_this_layer >= beam_width,
            }
        ]
        print(
            f"[META-BEAM-DENSE] {log_tag} degree={degree} n_candidates={n_candidates_layer}"
            f" n_selected_fase={n_selected_this_layer} n_selected_tot={len(selected_order)}"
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
        f"[META-BEAM-DENSE] {log_tag} FATTO max_degree={data['max_degree_reached']}"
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
    """Identica a 08-16 - vedi li' per i 4 livelli di fallback. SVC_KT
    resta usata qui internamente come termine dell'algoritmo di scelta
    esistente (non e' cambiato il meccanismo di scelta della combinazione
    vincente) - il cambio di metodologia riguarda solo cosa viene messo in
    primo piano nell'analisi/plot finali, non questa funzione."""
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
    """Una entry per OGNI combinazione della griglia (C x lambda, per un
    dato B), dati completi - vedi memoria progetto "salva tutto"."""
    result = []
    for row in rows:
        degrees = [column_degree(n) for n in row["selected_names"]]
        entry = {
            "C": row["C"],
            "lambda": row["lambda"],
            "beam_width": row.get("beam_width"),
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
    """Fit finale - stessa costruzione a fasi della selezione, risolto con
    ColdBarrierCrossoverFit. Identica a 16_meta_beam: funziona invariata
    qui perche' riceve semplicemente la lista ordinata di nomi selezionati
    (gia' eventualmente ridotta dal beam), a prescindere da come sono stati
    scelti."""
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


def final_svc_and_evaluate(train_raw, train_labels, test_raw, test_labels, C, balanced):
    """Ancora calcolata (costo marginale quasi nullo, un solo fit) per
    riuso interno di choose_combo e come dato di tempo/qualita' extra - non
    piu' l'asse principale di confronto di questa iterazione, vedi nota in
    testa al file."""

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
        "beam_width": winner.get("beam_width"),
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
        "svc": final_svc,
        "final_margin_vs_svc": (
            metric_margin(final_svm, final_svc)
            if final_svm is not None and final_svc is not None
            else None
        ),
        "reused_from_16": False,
    }
    return result


def save_checkpoint(name, config, outer_results, in_progress=None):
    """Scrittura atomica (file temporaneo + os.replace) - identica a 16,
    vedi li' per il bug di corruzione che questo evita."""
    path = f"meta_beam_dense_{name}.json"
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
    """Identica a 16 - qui la coda unica mescola tutte le combinazioni B x
    C x lambda x balanced di un intero outer fold, escludendo pero' i B
    riusati da 16 (non sottomessi al tutto, vedi run_outer_fold_beam)."""
    start = time.time()
    buckets = {}
    for tag, row in Parallel(n_jobs=n_jobs, verbose=10, return_as="generator_unordered")(
        tagged_delayed_calls
    ):
        row["queue_finish_elapsed"] = time.time() - start
        buckets.setdefault(tag, []).append(row)
        on_update(buckets)
    return buckets


def run_outer_fold_beam(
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
    reuse_fold,
):
    train_raw = raw_features[outer_train_idx]
    train_labels = labels[outer_train_idx]
    test_raw = raw_features[outer_test_idx]
    test_labels = labels[outer_test_idx]

    beam_widths_this_dataset = BEAM_WIDTHS[name]
    reuse_this_dataset = set(REUSE_BEAM_WIDTHS[name])
    compute_widths = [B for B in beam_widths_this_dataset if B not in reuse_this_dataset]

    in_progress = {"outer_fold_index": outer_fold_index, "buckets": {}}

    def checkpoint(buckets):
        in_progress["buckets"] = {str(k): v for k, v in buckets.items()}
        save_checkpoint(name, config, outer_results_so_far, in_progress)

    tagged_calls = (
        delayed(_tagged)(
            (B, balanced),
            run_svm_selection_exhaustive_beam,
            base_columns,
            train_raw,
            train_labels,
            K_INNER,
            C,
            lambda_value,
            balanced,
            rule,
            B,
            log_tag=(
                f"fold={outer_fold_index} B={B}"
                f" variant={'sbilanciata' if balanced else 'normale'}"
                f" C={C:.4g} lambda={lambda_value}"
            ),
        )
        for B in compute_widths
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

        variant_result = {"meta_beam": {}}
        for B in beam_widths_this_dataset:
            if B in reuse_this_dataset:
                # Riuso diretto dal JSON di 16 - stesso outer fold (stesso
                # seed, stesso dataset, split deterministico), risultato
                # gia' completo (winner_full, all_combos, svm, svc) perche'
                # il cap sul grado non veniva mai raggiunto per questo B su
                # questo dataset con cap=20, quindi e' identico a cap=30.
                reused_entry = json.loads(
                    json.dumps(reuse_fold[variant]["meta_beam"][f"beam_{B}"])
                )
                reused_entry["reused_from_16"] = True
                variant_result["meta_beam"][f"beam_{B}"] = reused_entry
                print(
                    f"[META-BEAM-DENSE] fold={outer_fold_index} variant={variant} B={B}"
                    f" RIUSATO da 16_meta_beam (cap mai raggiunto la')",
                    flush=True,
                )
                continue

            rows_B = buckets.get((B, balanced), [])
            survivors, winner, fallback, degenerate = choose_combo(rows_B, svc_by_C)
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
            final_svc = (
                final_svc_and_evaluate(
                    train_raw, train_labels, test_raw, test_labels, winner["C"], balanced
                )
                if COMPUTE_SVC
                else None
            )
            group_parallel_wall_time = max(
                (r["queue_finish_elapsed"] for r in rows_B), default=0.0
            )
            beam_entry = build_new_algo_result(
                rows_B, winner, survivors, fallback, degenerate, final_svm, final_svc,
                group_parallel_wall_time,
            )
            variant_result["meta_beam"][f"beam_{B}"] = beam_entry
            print(
                f"[META-BEAM-DENSE] fold={outer_fold_index} variant={variant} B={B} FATTO"
                f" C_scelto={winner['C']:.4g}"
                f" mcc_finale={(final_svm['mcc'] if final_svm else None)}"
                f" n_selected={len(winner['selected_names'])}"
                f" max_degree={beam_entry['max_degree']}"
                f" tempo_tot={sum(r['total_wall_time'] for r in rows_B):.1f}s",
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

    reuse_data = None
    if REUSE_BEAM_WIDTHS[name]:
        reuse_path = REUSE_JSON[name]
        with open(reuse_path) as f:
            reuse_data = json.load(f)
        if len(reuse_data["outer_folds"]) != K_OUTER:
            raise ValueError(
                f"reuse json {reuse_path} ha {len(reuse_data['outer_folds'])} outer fold,"
                f" attesi {K_OUTER} - split non allineati, non posso riusare i beam da 16"
            )

    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, n_jobs={n_jobs},"
        f" beam_widths={BEAM_WIDTHS[name]}, riusati_da_16={REUSE_BEAM_WIDTHS[name]},"
        f" max_degree_cap={MAX_DEGREE}, NESSUN limite di tempo - svc/classic/"
        f"meta_exhaustive riusati da {baseline_path}",
        flush=True,
    )

    config = {
        "n_jobs": n_jobs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "lambdas": LAMBDAS,
        "beam_widths": BEAM_WIDTHS[name],
        "reused_beam_widths": REUSE_BEAM_WIDTHS[name],
        "reuse_json_path": REUSE_JSON.get(name),
        "max_degree_cap": MAX_DEGREE,
        "time_limits": None,
        "svc_max_iter": SVC_MAX_ITER,
        "column_scaling": True,
        "baseline_json_path": baseline_path,
        "baseline_summary_reference": baseline_data.get("summary"),
        "algorithm_notes": (
            "meta_beam_dense: come 16_meta_beam (ExhaustiveSearch con tetto"
            " B al numero di colonne selezionabili per fase), ma con"
            " griglia B densa (1..n_base-1, tutti gli interi) invece dei 4"
            " punti [3,5,8,11] di 16. Cap sul grado alzato da 20 a"
            f" MAX_DEGREE={MAX_DEGREE}: in 16 su churn l'ultimo"
            " miglioramento di MCC cadeva spesso esattamente al vecchio"
            " cap (20) per B alti, segno di troncamento prima della"
            " convergenza vera; su orange il cap non veniva mai raggiunto."
            " SVC con trucco del kernel non viene piu' calcolata affatto"
            " (COMPUTE_SVC=False, non ha piu' un equivalente diretto per"
            " un meta-kernel a grado variabile ed e' comunque veloce da"
            " ricalcolare se il relatore la richiede) - il confronto di"
            " qualita' principale e' ora con meta_exhaustive. Il"
            " meccanismo di scelta della combinazione vincente"
            " (choose_combo) resta invariato: usa la griglia svc_by_C gia'"
            " presente nel JSON di baseline di 15, nessun fit nuovo."
            " I B riusati da 16 (orange, {3,5,8,11}) portano comunque con"
            " se' la SVC gia' calcolata allora - non viene tolta, resta"
            " come dato extra a costo zero."
        ),
        "dataset_notes": DATASET_NOTES.get(name, "nessuna nota specifica per questo dataset"),
    }

    outer_results = []
    checkpoint_path = f"meta_beam_dense_{name}.json"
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
        reuse_fold = reuse_data["outer_folds"][i] if reuse_data is not None else None
        outer_results += [
            run_outer_fold_beam(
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
                reuse_fold,
            )
        ]
        save_checkpoint(name, config, outer_results)

    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for B in BEAM_WIDTHS[name]:
            key = f"beam_{B}"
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
                    r[variant]["meta_beam"][key]["svm"][metric]
                    for r in outer_results
                    if r[variant]["meta_beam"][key]["svm"] is not None
                ]
                svc_values = [
                    r[variant]["meta_beam"][key]["svc"][metric]
                    for r in outer_results
                    if r[variant]["meta_beam"][key]["svc"] is not None
                ]
                summary[variant][key][f"svm_{metric}_mean"] = (
                    sum(svm_values) / len(svm_values) if svm_values else None
                )
                summary[variant][key][f"svm_{metric}_std"] = (
                    float(np.std(svm_values)) if svm_values else None
                )
                summary[variant][key][f"svc_{metric}_mean"] = (
                    sum(svc_values) / len(svc_values) if svc_values else None
                )
                summary[variant][key][f"svc_{metric}_std"] = (
                    float(np.std(svc_values)) if svc_values else None
                )
            summary[variant][key]["chosen_combos"] = [
                (
                    r[variant]["meta_beam"][key]["chosen_C"],
                    r[variant]["meta_beam"][key]["chosen_lambda"],
                )
                for r in outer_results
            ]
            summary[variant][key]["any_fallback"] = any(
                r[variant]["meta_beam"][key]["fallback"] for r in outer_results
            )
            summary[variant][key]["n_degenerate_outer_folds"] = sum(
                r[variant]["meta_beam"][key]["degenerate"] for r in outer_results
            )
            selection_times = [
                r[variant]["meta_beam"][key]["selection_wall_time"] for r in outer_results
            ]
            summary[variant][key]["selection_wall_time_mean"] = sum(
                selection_times
            ) / len(selection_times)
            summary[variant][key]["selection_wall_time_std"] = float(
                np.std(selection_times)
            )

            degrees = [r[variant]["meta_beam"][key]["max_degree"] for r in outer_results]
            summary[variant][key]["max_degree_mean"] = sum(degrees) / len(degrees)
            summary[variant][key]["max_degree_std"] = float(np.std(degrees))

            summary[variant][key]["n_combos_failed_total"] = sum(
                r[variant]["meta_beam"][key]["n_combos_failed"] for r in outer_results
            )
            summary[variant][key]["n_combos_timed_out_total"] = sum(
                r[variant]["meta_beam"][key]["n_combos_timed_out"] for r in outer_results
            )
            summary[variant][key]["reused_from_16"] = B in REUSE_BEAM_WIDTHS[name]

    total_run_wall_time = time.time() - run_wall_start
    summary["total_run_wall_time"] = total_run_wall_time

    final_path = f"meta_beam_dense_{name}.json"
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
