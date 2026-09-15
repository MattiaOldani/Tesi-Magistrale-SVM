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

# Diciannovesima iterazione, proposta dall'utente dopo aver visto i
# risultati di 17 (beam denso, pool n_base x B) e 18 (filtro sul peso).
# Idea: il beam di 17/18 limita SOLO il lato "sopravvissuti" del prodotto
# incrociato (pool n_base x B, la base intera resta sempre disponibile
# come generatrice, mai tagliata) - qui si taglia ANCHE il lato base.
#
# Meccanismo: al posto di usare tutte le n_base feature raw come lato
# fisso del prodotto incrociato a ogni fase, si sceglie UNA VOLTA PER
# TUTTE (per ogni combinazione fold/C/lambda/bilanciato) un sottoinsieme
# di soli B "generatori" - le B feature di base con il peso assoluto
# medio piu' alto (sui K_INNER fold interni) nel fit LINEARE di grado 1
# sulle sole feature raw. Da qui in poi, grado 2 = generatori x
# generatori (B(B+1)/2 candidati, non n_base(n_base+1)/2), grado K>=3 =
# generatori x sopravvissuti della fase precedente (<=B): il pool di
# ogni fase resta quindi limitato a al piu' B^2, sempre - un tetto piu'
# aggressivo di n_base x B (17/18), perche' anche il lato "base" del
# prodotto e' ora ristretto, non solo il lato "sopravvissuti". Le feature
# scartate dalla cernita iniziale non tornano mai piu' disponibili, a
# nessun grado successivo - a differenza di 17/18, dove la base intera
# resta sempre generatrice.
#
# Nessun solve Gurobi aggiuntivo per scegliere i generatori: il fit
# lineare di grado 1 sulle sole feature raw e' esattamente il primo
# solve che WarmFold gia' esegue nel proprio costruttore (usato finora
# solo per il gradiente di grado 2 via i moltiplicatori duali) - i pesi
# primali di quello stesso solve, mai letti finora, sono il segnale
# usato qui per la cernita. Costo marginale nullo.
#
# Domanda aperta, non risolta a tavolino: restringere anche la base puo'
# abbassare il costo (pool piu' piccolo di 17/18 a parita' di B) ma
# rischia di perdere qualita', perche' una feature raw scartata alla
# cernita iniziale non e' piu' disponibile a NESSUN grado successivo,
# nemmeno se sarebbe risultata utile incrociata con una colonna di grado
# alto. Le due osservazioni di 17 vanno in direzioni opposte: su `churn`
# l'MCC del beam cresce monotono con B fino al tetto testabile, senza
# plateau (piu' accesso alla base sembra aiutare - restringere potrebbe
# quindi peggiorare la' ); su `orange` sbilanciata il gomito netto a B=3
# (peggioramento con B piu' grandi) suggerisce gia' overfitting della
# selezione quando il pool e' largo - restringere anche la base
# potrebbe aiutare proprio li'. Il confronto con 17/18 sull'intera
# griglia densa di B e' il modo per rispondere empiricamente.
#
# Stesso MAX_DEGREE, stessi dataset/fold/C/lambda di 17/19. SVC con trucco
# del kernel non calcolata (COMPUTE_SVC=False, come 17/18/19) -
# meta_exhaustive resta il riferimento di qualita', classic il riferimento
# di tempo, entrambi riusati da final_{name}_motore_migliore.json (15)
# senza ricalcolo.
MAX_DEGREE = 30

# Ventunesima iterazione: recupero di B=n_base per questo beam aggressivo
# B2, rimasto in 19 fermo a 1..n_base-1 come il beam denso di 17 (vedi
# svm_beam_dense_bmax.py, gemello di questo script, per la spiegazione
# completa). A B=n_base la cernita dei generatori sceglie "i top-n_base
# pesi su n_base disponibili", cioe' banalmente TUTTI i generatori, nello
# stesso ordine della base (np.sort in run_svm_selection_beam_b2 riordina
# comunque per posizione originale) - il meccanismo aggressivo collassa
# quindi sull'identico calcolo del beam normale allo stesso B. Un solo
# valore di B per dataset, quello mancante: 13 su churn, 15 su orange.
BEAM_WIDTHS = {
    "churn": [13],
    "orange": [15],
}

K_OUTER = 5
K_INNER = 5

Cs = [0.1, 0.3162, 1, 3.162, 10, 31.62]
LAMBDAS = [3]
BALANCES = [False, True]

SVC_MAX_ITER = 1_000_000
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
    """Identica a 09-18: nessun TimeLimit impostato su Gurobi, il solve
    gira fino a OPTIMAL vero. Il PRIMO solve (nel costruttore, prima di
    qualunque add_column) e' un fit lineare sulle sole feature raw - in
    17/18 veniva usato solo per il gradiente di grado 2 (dual_multiplier);
    qui i pesi primali di quello stesso solve (weights(), letto subito
    dopo la costruzione, prima di aggiungere colonne) sono anche il
    segnale per scegliere i B generatori (vedi run_svm_selection_beam_b2)."""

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
    09-18. Qui riceve pero' SOLO i generatori (al piu' B nomi), non tutta
    la base: la firma non cambia, cambia solo cosa le viene passato."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def build_cross_kernel_matrix(names_a, values_a, names_b, values_b):
    """Prodotto incrociato bipartito - identica a 17/18, ma qui names_a e'
    il sottoinsieme di generatori (al piu' B), non l'intera base: il
    pool risultante e' quindi al piu' B x B = B^2, non n_base x B."""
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


def run_svm_selection_beam_b2(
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
    """Beam width aggressivo: identica a run_svm_selection_exhaustive_beam
    (17/18), tranne per la scelta dei generatori. Qui il lato "base" del
    prodotto incrociato non e' piu' l'intera base (n_base feature), ma i
    soli beam_width generatori con il peso assoluto medio (sui K_INNER
    fold interni) piu' alto nel fit lineare di grado 1 - lo stesso primo
    solve che WarmFold esegue comunque nel proprio costruttore. Pool per
    fase <= beam_width^2 a ogni grado, invece di n_base x beam_width."""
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
    base_names = list(base_columns)
    base_values_by_fold = [scaled_base_by_fold[i] for i in range(k)]

    selected_names = set()
    selected_order = []
    round_diagnostics = []
    column_scale_diagnostics = []
    layer_diagnostics = []

    warm_folds = []
    initial_abs_weights = []
    for i in range(k):
        train_idx, _ = splits[i]
        train_labels_fold = labels[train_idx]
        c_vector = per_row_C(train_labels_fold, C, balanced)
        warm_fold = WarmFold(
            current_features_by_fold[i][train_idx], train_labels_fold, c_vector
        )
        warm_folds += [warm_fold]
        initial_abs_weights += [np.abs(np.array(warm_fold.weights()))]

    # Cernita dei generatori: top-beam_width feature di base per |peso|
    # medio sui K_INNER fold interni, dal fit lineare appena fatto sopra
    # (nessun solve extra). Scelta una volta per tutte per questa
    # combinazione (fold, C, lambda, balanced, beam_width) - da qui in
    # poi i generatori sono fissi, mai piu' rivisti.
    mean_abs_weight = np.mean(initial_abs_weights, axis=0)
    # argsort(-mean_abs_weight) sceglie il TOP-B per peso, ma il risultato
    # e' ordinato per rango di peso, non per posizione originale nella
    # base. build_kernel_matrix/build_cross_kernel_matrix nominano una
    # coppia "A#B" in base all'ORDINE RELATIVO nell'array che ricevono
    # (np.triu_indices), non con una regola canonica - mentre
    # final_fit_and_evaluate_exhaustive ricostruisce sempre usando
    # base_names nell'ordine originale delle colonne (enumerate(
    # base_columns)). Se non si riordina qui, lo stesso nome puo' uscire
    # come "A#B" in selezione e "B#A" in ricostruzione finale (bug reale,
    # crash osservato in log: 'Age#Subscription  Length' is not in
    # list). np.sort riporta gli indici scelti nell'ordine originale
    # (l'insieme dei B generatori non cambia, solo l'ordine in cui sono
    # elencati) per allinearsi alla convenzione di final_fit_and_evaluate_
    # exhaustive.
    generator_positions = np.sort(np.argsort(-mean_abs_weight)[:beam_width])
    generator_names = [base_names[p] for p in generator_positions]
    generator_values_by_fold = [
        base_values_by_fold[i][:, generator_positions] for i in range(k)
    ]
    data["generator_names"] = generator_names
    data["generator_mean_abs_weight"] = mean_abs_weight[generator_positions].tolist()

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
                    generator_names, generator_values_by_fold[fold_i]
                )
        else:
            names_full = None
            matrix_by_fold = [None] * k
            for fold_i in range(k):
                names_full, matrix_by_fold[fold_i] = build_cross_kernel_matrix(
                    generator_names,
                    generator_values_by_fold[fold_i],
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
            f"[BEAM-B2-BMAX] {log_tag} degree={degree} n_candidates={n_candidates_layer}"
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
        f"[BEAM-B2-BMAX] {log_tag} FATTO max_degree={data['max_degree_reached']}"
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
    """Identica a 08-18 - vedi li' per i 4 livelli di fallback."""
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
    dato B), dati completi - vedi memoria progetto "salva tutto". Include
    anche i generatori scelti per questa combinazione (nuovo in 19)."""
    result = []
    for row in rows:
        degrees = [column_degree(n) for n in row["selected_names"]]
        entry = {
            "C": row["C"],
            "lambda": row["lambda"],
            "beam_width": row.get("beam_width"),
            "generator_names": row.get("generator_names"),
            "generator_mean_abs_weight": row.get("generator_mean_abs_weight"),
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
    """Fit finale - identica a 17/18. Riceve solo la lista ordinata di
    nomi selezionati (gia' filtrata dalla cernita dei generatori) e la
    ricostruisce usando l'INTERA base (non serve sapere quali fossero i
    generatori: un nome tipo "col_i#col_j" identifica univocamente le
    feature raw coinvolte, a prescindere da quale sottoinsieme fosse
    disponibile durante la ricerca)."""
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
    """Non calcolata (COMPUTE_SVC=False), definita per coerenza con 17/18
    e pronta all'uso se il relatore la richiede."""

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
        "generator_names": winner.get("generator_names"),
        "generator_mean_abs_weight": winner.get("generator_mean_abs_weight"),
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
    }
    return result


def save_checkpoint(name, config, outer_results, in_progress=None):
    """Scrittura atomica (file temporaneo + os.replace) - identica a
    16-18, vedi li' per il bug di corruzione che questo evita."""
    path = f"meta_beam_b2_bmax_{name}.json"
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
    """Identica a 16-18 - la coda unica mescola tutte le combinazioni B x
    C x lambda x balanced di un intero outer fold."""
    start = time.time()
    buckets = {}
    for tag, row in Parallel(n_jobs=n_jobs, verbose=10, return_as="generator_unordered")(
        tagged_delayed_calls
    ):
        row["queue_finish_elapsed"] = time.time() - start
        buckets.setdefault(tag, []).append(row)
        on_update(buckets)
    return buckets


def run_outer_fold_beam_b2(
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

    tagged_calls = (
        delayed(_tagged)(
            (B, balanced),
            run_svm_selection_beam_b2,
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
        for B in beam_widths_this_dataset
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

        variant_result = {"beam_b2": {}}
        for B in beam_widths_this_dataset:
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
            variant_result["beam_b2"][f"beam_{B}"] = beam_entry
            print(
                f"[BEAM-B2-BMAX] fold={outer_fold_index} variant={variant} B={B} FATTO"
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

    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, n_jobs={n_jobs},"
        f" beam_widths={BEAM_WIDTHS[name]}, max_degree_cap={MAX_DEGREE}, NESSUN limite"
        f" di tempo - classic/meta_exhaustive riusati da {baseline_path}",
        flush=True,
    )

    config = {
        "n_jobs": n_jobs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "lambdas": LAMBDAS,
        "beam_widths": BEAM_WIDTHS[name],
        "max_degree_cap": MAX_DEGREE,
        "time_limits": None,
        "svc_max_iter": SVC_MAX_ITER,
        "column_scaling": True,
        "compute_svc": COMPUTE_SVC,
        "baseline_json_path": baseline_path,
        "baseline_summary_reference": baseline_data.get("summary"),
        "algorithm_notes": (
            "beam_b2_bmax (21, recupero): stesso meccanismo di 19"
            " (svm_beam_b2.py, beam aggressivo che restringe anche i"
            " generatori del prodotto incrociato ai B con peso assoluto"
            " medio piu' alto, pool <= B^2 per fase), calcolato pero' SOLO"
            " per il B mancante nella griglia di 19 (1..n_base-1): B=n_base"
            " stesso. A questo B la cernita dei generatori seleziona i"
            " top-n_base pesi su n_base disponibili, cioe' tutti quanti -"
            " il meccanismo aggressivo collassa quindi sull'identico"
            " calcolo del beam normale allo stesso B (svm_beam_dense_bmax."
            "py). Risultato atteso identico, entry per entry, tra i due -"
            " vedi merge_beam_bmax.py per il confronto empirico. Il file"
            " prodotto (meta_beam_b2_bmax_{name}.json) contiene solo"
            " l'entry beam_{n_base}; va unito al JSON completo di 19 con"
            " merge_beam_bmax.py per ottenere la griglia 1..n_base."
        ),
        "dataset_notes": DATASET_NOTES.get(name, "nessuna nota specifica per questo dataset"),
    }

    outer_results = []
    checkpoint_path = f"meta_beam_b2_bmax_{name}.json"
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
            run_outer_fold_beam_b2(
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
                    r[variant]["beam_b2"][key]["svm"][metric]
                    for r in outer_results
                    if r[variant]["beam_b2"][key]["svm"] is not None
                ]
                svc_values = [
                    r[variant]["beam_b2"][key]["svc"][metric]
                    for r in outer_results
                    if r[variant]["beam_b2"][key]["svc"] is not None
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
                    r[variant]["beam_b2"][key]["chosen_C"],
                    r[variant]["beam_b2"][key]["chosen_lambda"],
                )
                for r in outer_results
            ]
            summary[variant][key]["any_fallback"] = any(
                r[variant]["beam_b2"][key]["fallback"] for r in outer_results
            )
            summary[variant][key]["n_degenerate_outer_folds"] = sum(
                r[variant]["beam_b2"][key]["degenerate"] for r in outer_results
            )
            selection_times = [
                r[variant]["beam_b2"][key]["selection_wall_time"] for r in outer_results
            ]
            summary[variant][key]["selection_wall_time_mean"] = sum(
                selection_times
            ) / len(selection_times)
            summary[variant][key]["selection_wall_time_std"] = float(
                np.std(selection_times)
            )

            degrees = [r[variant]["beam_b2"][key]["max_degree"] for r in outer_results]
            summary[variant][key]["max_degree_mean"] = sum(degrees) / len(degrees)
            summary[variant][key]["max_degree_std"] = float(np.std(degrees))

            summary[variant][key]["n_combos_failed_total"] = sum(
                r[variant]["beam_b2"][key]["n_combos_failed"] for r in outer_results
            )
            summary[variant][key]["n_combos_timed_out_total"] = sum(
                r[variant]["beam_b2"][key]["n_combos_timed_out"] for r in outer_results
            )

    total_run_wall_time = time.time() - run_wall_start
    summary["total_run_wall_time"] = total_run_wall_time

    final_path = f"meta_beam_b2_bmax_{name}.json"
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
