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
from sklearn.cluster import FeatureAgglomeration
from sklearn.preprocessing import StandardScaler

# Trentaduesima iterazione: feature agglomeration a inizio pipeline, come
# alternativa di pre-processing alla PCA (23/28), sopra ExhaustiveSearch
# pura (stesso motore di 22/23 - nessun beam, nessun filtro, nessuno
# screening). Nata da una discussione con l'utente dopo che la PCA (28) non
# ha dato beneficio netto in fase di assemblaggio: si vuole capire se un
# meccanismo di riduzione CONCETTUALMENTE diverso (raggruppa le feature
# base correlate invece di proiettarle su autovettori) si comporta meglio,
# prima di decidere se includere un pre-processing qualunque nella macchina
# finale. Iterazione isolata/esplorativa, stessa posizione strutturale
# della 23 per PCA: NON sopra a screening/filtro/beam/patience/rimozione,
# solo sopra al motore meta_exhaustive puro.
#
# Differenza di fondo rispetto a PCA: la PCA proietta le n_base feature su
# k combinazioni LINEARI di TUTTE le feature (autovettori, nessuna feature
# originale sopravvive isolata) - qui invece FeatureAgglomeration raggruppa
# le n_base feature in k cluster (clustering gerarchico Ward sulle colonne,
# trattate come punti nello spazio dei campioni) e ogni componente
# risultante e' la MEDIA delle feature del suo cluster - meno
# "mescolamento" totale, ogni componente resta tracciabile a un
# sottoinsieme via componenti originali (anche se il nome non lo rende piu'
# interpretabile qui, salviamo i cluster espliciti come diagnostica, vedi
# sotto). Da quel punto in poi TUTTA la pipeline (kernel quadratico, gradi
# successivi, selezione, fit finale) opera sulle k componenti come se
# fossero le nuove "feature base" - stessa logica di 23/28.
#
# Due varianti, sommate nella stessa coda (stessa convenzione di PCA in
# 23/28, nessun job usa entrambe insieme):
#   - agglomeration: FeatureAgglomeration standard (linkage Ward,
#     distanza euclidea) sulle feature di base scalate.
#   - agglomeration_weighted: variante analoga a "pca_weighted" di 23/28 -
#     ogni feature scalata viene pesata per |corr(feature, label)| sul
#     train fold PRIMA del clustering, cosi' la distanza euclidea che Ward
#     usa per decidere quali feature raggruppare enfatizza (in scala, non
#     in forma) le feature piu' legate alla label. Stessa onesta' di 23:
#     non e' un clustering supervisionato vero, e' un trucco a basso costo
#     (riusa la stessa funzione correlation_weights di 23) che si integra
#     nella stessa griglia senza bisogno di un meccanismo di scelta di k
#     diverso - aggiunta per parita' con PCA, non perche' l'effetto sia
#     garantito utile (da verificare con i dati, come per pca_weighted).
#
# Griglia "a la PCA barone": qui si enumerano TUTTI i k possibili da 1 a
# n_base-1, stessa regola esatta di pca_k_grid in 23 (agglomeration_k_grid
# sotto), per PARITA' con la PCA e comparabilita' diretta - non perche' qui
# esista lo stesso problema di soglie duplicate che aveva motivato la
# scelta in 23 (FeatureAgglomeration qui viene sempre chiamata con
# n_clusters=k esplicito, non con una soglia di distanza, quindi non c'e'
# alcun rischio di k duplicati tra soglie diverse - il problema che PCA
# barone risolveva semplicemente non si presenta qui). La regola e' presa
# in prestito per coerenza di confronto tra le due iterazioni, non per
# necessita' tecnica propria.
AGGLOMERATION_MODES = ["agglomeration", "agglomeration_weighted"]


def agglomeration_k_grid(n_base):
    """Ogni k da 1 a n_base-1 (n_base escluso: k=n_base equivarrebbe a
    nessuna riduzione, ogni feature nel proprio cluster - fuori scopo per
    questa iterazione, che testa la riduzione, non la sua assenza). Stessa
    regola di pca_k_grid in 23, vedi nota in testa al file."""
    return list(range(1, n_base))


# MAX_DEGREE=10: stesso valore stabilizzato in 15/22/23/24/25/27/28/29 per
# lo stesso motivo di fondo, qui non riverificato empiricamente da zero
# (il meccanismo di crescita del pool combinatorio per grado non cambia
# rispetto a PCA - la riduzione avviene una sola volta a monte, non impone
# alcun tetto assoluto al pool che cresce comunque con il grado, quindi un
# cap piu' alto non sarebbe sicuro qui piu' di quanto non lo fosse in 23).
MAX_DEGREE = 10

K_OUTER = 5
K_INNER = 5

Cs = [0.1, 0.3162, 1, 3.162, 10, 31.62]
LAMBDAS = [3]
BALANCES = [False, True]

# SVC con trucco del kernel non calcolata (come 17/19/20/22/23) -
# meta_exhaustive resta il riferimento di qualita', classic il riferimento
# di tempo, entrambi riusati da final_{name}_motore_migliore.json (15)
# senza ricalcolo.
COMPUTE_SVC = False

N_JOBS = 16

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
    """Identica a 09-23: nessun TimeLimit impostato su Gurobi, il solve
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
    09-23, qui applicato alle componenti di agglomerazione invece che alle
    feature raw."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def build_cross_kernel_matrix(names_a, values_a, names_b, values_b):
    """Prodotto incrociato bipartito - identico a 17/22/23: un fattore da
    names_a (qui le k componenti di agglomerazione, mai ristrette, restano
    sempre generatrici come la base intera in 17/20) e uno da names_b (le
    colonne di grado K-1 selezionate nella fase precedente)."""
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
    soli valori di train del fold), applicato subito dopo la selezione -
    qui anche subito dopo la trasformazione di agglomerazione, per portare
    ogni componente a media 0/varianza 1 sul train prima di entrare nel
    kernel quadratico (le componenti di agglomerazione hanno scale diverse
    per costruzione - senza questo passo la piu' "grande" dominerebbe il
    prodotto incrociato)."""
    scaler = StandardScaler()
    scaler.fit(column[train_idx].reshape(-1, 1))
    return scaler.transform(column.reshape(-1, 1)).flatten()


def correlation_weights(scaled_features, train_idx, labels):
    """|corr(feature, label)| sul train fold, per ogni feature di base
    gia' scalata - stessa funzione identica a 23, qui usata per pesare le
    feature PRIMA del clustering (agglomeration_weighted) invece che prima
    di PCA."""
    x = scaled_features[train_idx]
    y = labels[train_idx].astype(float)
    x_centered = x - x.mean(axis=0)
    y_centered = y - y.mean()
    num = x_centered.T @ y_centered
    denom = np.sqrt((x_centered ** 2).sum(axis=0)) * np.sqrt((y_centered ** 2).sum())
    denom = np.where(denom == 0, np.inf, denom)
    return np.abs(num / denom)


def fit_agglomeration_fixed_k(weighted_features, train_idx, k):
    """FeatureAgglomeration con n_clusters INTERO fisso k (nessuna ricerca
    di soglia di distanza - stesso principio di enumerazione diretta di
    pca_k in 23, vedi nota in testa al file). Fit SOLO sul train del fold
    (anti-leakage, stesso principio di PCA in 23/28), transform su TUTTE
    le righe (train+test). Ritorna anche le dimensioni dei cluster
    (n_features_per_cluster) come diagnostica - a differenza di PCA, qui
    non esiste un analogo di "varianza spiegata": la dimensione dei
    cluster e' il diagnostico piu' diretto e interpretabile disponibile
    (un cluster con una sola feature = nessuna vera aggregazione avvenuta
    per quella componente)."""
    agglo = FeatureAgglomeration(n_clusters=k, linkage="ward")
    agglo.fit(weighted_features[train_idx])
    values_all = agglo.transform(weighted_features)
    labels_ = agglo.labels_
    cluster_sizes = [int(np.sum(labels_ == c)) for c in range(k)]
    return values_all, cluster_sizes


def run_svm_selection_agglomeration(
    base_columns,
    raw_base_features,
    labels,
    k,
    C,
    lambda_value,
    balanced,
    rule,
    agglomeration_mode,
    agglomeration_k,
    log_tag="",
):
    """ExhaustiveSearch pura (nessun beam_width, nessun filtro sul peso,
    nessuno screening per fase - identica a 22/23 da qui in poi) applicata
    DOPO aver raggruppato le n_base feature raw in agglomeration_k cluster,
    UNA VOLTA SOLA prima del ciclo di selezione (non ripetuta per fase come
    lo screening). Se agglomeration_mode=="agglomeration_weighted", le
    feature scalate vengono pesate per |corr(feature, label)| (train fold)
    prima del clustering - variante analoga a pca_weighted (23/28)."""
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(k_fold_splits(n_negative, n_positive, k))
    weighted = agglomeration_mode == "agglomeration_weighted"

    scaled_base_by_fold = []
    weighted_base_by_fold = []
    weights_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled_all = scaler.transform(raw_base_features)
        scaled_base_by_fold += [scaled_all]
        if weighted:
            w = correlation_weights(scaled_all, train_idx, labels)
            weighted_base_by_fold += [scaled_all * w]
            weights_by_fold += [w.tolist()]
        else:
            weighted_base_by_fold += [scaled_all]
            weights_by_fold += [None]

    degree1_names = [f"AG{j + 1}" for j in range(agglomeration_k)]
    degree1_values_by_fold = []
    cluster_sizes_by_fold = []
    for i in range(k):
        train_idx, _ = splits[i]
        values_all, cluster_sizes = fit_agglomeration_fixed_k(
            weighted_base_by_fold[i], train_idx, agglomeration_k
        )
        scaled_components = np.column_stack(
            [scale_column(values_all[:, j], train_idx) for j in range(agglomeration_k)]
        )
        degree1_values_by_fold += [scaled_components]
        cluster_sizes_by_fold += [cluster_sizes]

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {
        "C": C,
        "lambda": lambda_value,
        "balanced": balanced,
        "agglomeration_mode": agglomeration_mode,
        "agglomeration_k": agglomeration_k,
        "agglomeration_cluster_sizes_per_fold": cluster_sizes_by_fold,
        "agglomeration_correlation_weights_per_fold": weights_by_fold,
    }
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [degree1_values_by_fold[i].copy() for i in range(k)]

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

        # BUG FIX riportato da 20/22/23 (controllo esplicito, vedi li'):
        # l'ultima add_column() della fase potrebbe non essere tornata
        # OPTIMAL senza che nessun round successivo lo intercetti.
        if not failed and n_selected_this_layer > 0 and not all(
            warm_folds[fold_i].ok() for fold_i in range(k)
        ):
            failed = True

        layer_diagnostics += [
            {
                "degree": degree,
                "n_candidates": n_candidates_layer,
                "n_selected": n_selected_this_layer,
                "wall_time": time.time() - layer_wall_start,
                "failed": failed,
            }
        ]
        print(
            f"[AGGLOMERATION] {log_tag} degree={degree} n_candidates={n_candidates_layer}"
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
        f"[AGGLOMERATION] {log_tag} FATTO max_degree={data['max_degree_reached']}"
        f" n_selected_tot={len(selected_order)} tempo_tot={data['total_wall_time']:.1f}s"
        f" failed={failed} stopped_by_degree_cap={stopped_by_degree_cap}"
        f" agglomeration_k={agglomeration_k}",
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
    """Identica a 08-23 - vedi li' per i 4 livelli di fallback."""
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
    griglia mode/k) con dati completi - convenzione standard "salva tutto",
    griglia piccola come 22/23, nessuna deviazione necessaria."""
    result = []
    for row in rows:
        degrees = [column_degree(n) for n in row["selected_names"]]
        entry = {
            "C": row["C"],
            "lambda": row["lambda"],
            "agglomeration_mode": row.get("agglomeration_mode"),
            "agglomeration_k": row.get("agglomeration_k"),
            "agglomeration_cluster_sizes_per_fold": row.get(
                "agglomeration_cluster_sizes_per_fold"
            ),
            "n_selected": len(row["selected_names"]),
            "max_degree": max(degrees) if degrees else 1,
            "failed": row["failed"],
            "timed_out": row["timed_out"],
            "total_wall_time": row["total_wall_time"],
            "mcc": row["mcc"][-1] if row["mcc"] else None,
            "selected_names": row["selected_names"],
            "stopped_by_degree_cap": row.get("stopped_by_degree_cap"),
            "metrics_trajectory": {
                metric: row[metric] for metric in ["gurobi_times"] + COMMON_METRICS
            },
            "round_diagnostics": row["round_diagnostics"],
            "column_scale_diagnostics": row["column_scale_diagnostics"],
            "layer_diagnostics": row["layer_diagnostics"],
        }
        result += [entry]
    return result


def final_fit_and_evaluate_agglomeration(
    train_raw,
    train_labels,
    test_raw,
    test_labels,
    selected_names_ordered,
    C,
    balanced,
    agglomeration_mode,
    agglomeration_k,
):
    """Fit finale: a differenza di 15-22 (che ricostruiscono le colonne
    partendo dalle feature raw con i loro nomi originali), qui si deve
    prima rifare la STESSA agglomerazione (fit sul train outer intero, non
    sugli inner fold) per ottenere le componenti AG1..AGk a cui i nomi
    selezionati fanno riferimento. agglomeration_k fisso (stesso valore
    testato in selezione) - nessuna ricerca di soglia qui."""
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_base = scaler.transform(train_raw)
    test_base = scaler.transform(test_raw)

    if agglomeration_mode == "agglomeration_weighted":
        w = correlation_weights(train_base, np.arange(len(train_labels)), train_labels)
        train_weighted = train_base * w
        test_weighted = test_base * w
    else:
        train_weighted = train_base
        test_weighted = test_base

    agglo = FeatureAgglomeration(n_clusters=agglomeration_k, linkage="ward")
    agglo.fit(train_weighted)
    k_final = int(agglo.n_clusters_)  # == agglomeration_k sempre, k fisso (vedi sopra)
    train_agg = agglo.transform(train_weighted)
    test_agg = agglo.transform(test_weighted)
    cluster_sizes_final = [
        int(np.sum(agglo.labels_ == c)) for c in range(k_final)
    ]

    train_features = np.zeros((train_agg.shape[0], 0))
    test_features = np.zeros((test_agg.shape[0], 0))
    train_by_degree = {1: {}}
    test_by_degree = {1: {}}
    for j in range(k_final):
        c_scaler = StandardScaler()
        c_scaler.fit(train_agg[:, j].reshape(-1, 1))
        tr = c_scaler.transform(train_agg[:, j].reshape(-1, 1)).flatten()
        te = c_scaler.transform(test_agg[:, j].reshape(-1, 1)).flatten()
        name = f"AG{j + 1}"
        train_by_degree[1][name] = tr
        test_by_degree[1][name] = te
        train_features = np.hstack([train_features, tr[:, None]])
        test_features = np.hstack([test_features, te[:, None]])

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

        if name not in names_pool:
            # Con agglomeration_k fisso (stesso intero usato in selezione)
            # AG1..AG{agglomeration_k} esistono sempre qui per costruzione -
            # controllo tenuto per i nomi di grado >=2 (prodotti
            # incrociati), gestiti esplicitamente invece di un KeyError
            # silenzioso in caso di inconsistenza numerica.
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
        "agglomeration_k_final": k_final,
        "agglomeration_cluster_sizes_final": cluster_sizes_final,
    }


def build_new_algo_result(rows, winner, survivors, fallback, degenerate, final_svm, parallel_wall_time):
    degrees = [column_degree(n) for n in winner["selected_names"]]
    n_failed = sum(1 for row in rows if row["failed"])
    n_timed_out = sum(1 for row in rows if row["timed_out"])
    selection_wall_time = sum(row["total_wall_time"] for row in rows)
    result = {
        "agglomeration_mode": winner.get("agglomeration_mode"),
        "agglomeration_k": winner.get("agglomeration_k"),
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
    16-23."""
    path = f"agglomeration_{name}.json"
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
    """Identica a 16-19/22/23 - griglia piccola, checkpoint a ogni singolo
    completamento."""
    start = time.time()
    buckets = {}
    for tag, row in Parallel(n_jobs=n_jobs, verbose=10, return_as="generator_unordered")(
        tagged_delayed_calls
    ):
        row["queue_finish_elapsed"] = time.time() - start
        buckets.setdefault(tag, []).append(row)
        on_update(buckets)
    return buckets


def run_outer_fold_agglomeration(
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
    agglomeration_k_values,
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
            (agglomeration_mode, agglomeration_k, balanced),
            run_svm_selection_agglomeration,
            base_columns,
            train_raw,
            train_labels,
            K_INNER,
            C,
            lambda_value,
            balanced,
            rule,
            agglomeration_mode,
            agglomeration_k,
            log_tag=(
                f"fold={outer_fold_index} mode={agglomeration_mode}@k={agglomeration_k}"
                f" variant={'sbilanciata' if balanced else 'normale'}"
                f" C={C:.4g} lambda={lambda_value}"
            ),
        )
        for agglomeration_mode in AGGLOMERATION_MODES
        for agglomeration_k in agglomeration_k_values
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

        variant_result = {mode: {} for mode in AGGLOMERATION_MODES}
        for agglomeration_mode in AGGLOMERATION_MODES:
            for agglomeration_k in agglomeration_k_values:
                rows = buckets.get((agglomeration_mode, agglomeration_k, balanced), [])
                survivors, winner, fallback, degenerate = choose_combo(rows, svc_by_C)
                final_svm = final_fit_and_evaluate_agglomeration(
                    train_raw, train_labels, test_raw, test_labels,
                    winner["selected_names"], winner["C"], balanced,
                    agglomeration_mode, agglomeration_k,
                )
                group_parallel_wall_time = max(
                    (r["queue_finish_elapsed"] for r in rows), default=0.0
                )
                entry = build_new_algo_result(
                    rows, winner, survivors, fallback, degenerate, final_svm,
                    group_parallel_wall_time,
                )
                key = f"k{agglomeration_k}"
                variant_result[agglomeration_mode][key] = entry
                print(
                    f"[AGGLOMERATION] fold={outer_fold_index} variant={variant}"
                    f" mode={agglomeration_mode}@{key} FATTO C_scelto={winner['C']:.4g}"
                    f" mcc_finale={(final_svm['mcc'] if final_svm else None)}"
                    f" n_selected={len(winner['selected_names'])}"
                    f" max_degree={entry['max_degree']}"
                    f" tempo_tot={sum(r['total_wall_time'] for r in rows):.1f}s",
                    flush=True,
                )
        result[variant] = variant_result

    return result


def build_summary(outer_results, agglomeration_k_values):
    """Estratta da main() (non modificata nella logica) per essere
    riusabile anche da eventuali script di correzione futuri, stesso
    principio di 23 (fix_degree_consistency.py)."""
    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for agglomeration_mode in AGGLOMERATION_MODES:
            summary[variant][agglomeration_mode] = {}
            for agglomeration_k in agglomeration_k_values:
                key = f"k{agglomeration_k}"
                summary[variant][agglomeration_mode][key] = {}
                for metric in [
                    "recall", "precision", "accuracy", "FPR", "f1",
                    "balanced_accuracy", "mcc", "total_wall_time",
                ]:
                    svm_values = [
                        r[variant][agglomeration_mode][key]["svm"][metric]
                        for r in outer_results
                        if r[variant][agglomeration_mode][key]["svm"] is not None
                    ]
                    summary[variant][agglomeration_mode][key][f"svm_{metric}_mean"] = (
                        sum(svm_values) / len(svm_values) if svm_values else None
                    )
                    summary[variant][agglomeration_mode][key][f"svm_{metric}_std"] = (
                        float(np.std(svm_values)) if svm_values else None
                    )
                summary[variant][agglomeration_mode][key]["chosen_combos"] = [
                    (
                        r[variant][agglomeration_mode][key]["chosen_C"],
                        r[variant][agglomeration_mode][key]["chosen_lambda"],
                    )
                    for r in outer_results
                ]
                summary[variant][agglomeration_mode][key]["any_fallback"] = any(
                    r[variant][agglomeration_mode][key]["fallback"] for r in outer_results
                )
                summary[variant][agglomeration_mode][key]["n_degenerate_outer_folds"] = sum(
                    r[variant][agglomeration_mode][key]["degenerate"] for r in outer_results
                )
                selection_times = [
                    r[variant][agglomeration_mode][key]["selection_wall_time"]
                    for r in outer_results
                ]
                summary[variant][agglomeration_mode][key]["selection_wall_time_mean"] = sum(
                    selection_times
                ) / len(selection_times)
                summary[variant][agglomeration_mode][key]["selection_wall_time_std"] = float(
                    np.std(selection_times)
                )
                degrees = [
                    r[variant][agglomeration_mode][key]["max_degree"] for r in outer_results
                ]
                summary[variant][agglomeration_mode][key]["max_degree_mean"] = sum(degrees) / len(degrees)
                summary[variant][agglomeration_mode][key]["max_degree_std"] = float(np.std(degrees))
                summary[variant][agglomeration_mode][key]["n_combos_failed_total"] = sum(
                    r[variant][agglomeration_mode][key]["n_combos_failed"] for r in outer_results
                )
                summary[variant][agglomeration_mode][key]["n_combos_timed_out_total"] = sum(
                    r[variant][agglomeration_mode][key]["n_combos_timed_out"] for r in outer_results
                )
                k_finals = [
                    r[variant][agglomeration_mode][key]["svm"]["agglomeration_k_final"]
                    for r in outer_results
                    if r[variant][agglomeration_mode][key]["svm"] is not None
                ]
                summary[variant][agglomeration_mode][key]["agglomeration_k_final_mean"] = (
                    sum(k_finals) / len(k_finals) if k_finals else None
                )
    return summary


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

    n_base = raw_features.shape[1]
    agglomeration_k_values = agglomeration_k_grid(n_base)
    n_jobs_per_fold = (
        len(AGGLOMERATION_MODES) * len(agglomeration_k_values) * len(BALANCES) * len(Cs) * len(LAMBDAS)
    )
    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, n_jobs={n_jobs},"
        f" agglomeration_modes={AGGLOMERATION_MODES}, n_base={n_base},"
        f" agglomeration_k_values={agglomeration_k_values}, MAX_DEGREE={MAX_DEGREE},"
        f" ~{n_jobs_per_fold} job per outer fold, ~{n_jobs_per_fold * K_OUTER} job"
        f" totali, NESSUN limite di tempo, NESSUN beam/filtro/screening"
        f" (ExhaustiveSearch pura + feature agglomeration) - classic/meta_exhaustive"
        f" riusati da {baseline_path}",
        flush=True,
    )

    config = {
        "n_jobs": n_jobs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "lambdas": LAMBDAS,
        "agglomeration_modes": AGGLOMERATION_MODES,
        "n_base": n_base,
        "agglomeration_k_values": agglomeration_k_values,
        "max_degree_cap": MAX_DEGREE,
        "time_limits": None,
        "column_scaling": True,
        "compute_svc": COMPUTE_SVC,
        "baseline_json_path": baseline_path,
        "baseline_summary_reference": baseline_data.get("summary"),
        "algorithm_notes": (
            "agglomeration (32): pre-processing alternativo alla PCA (23/28)"
            " a inizio pipeline, sopra ExhaustiveSearch pura (nessun"
            " beam/filtro/screening - identica a 22/23 da li' in poi)."
            " Le n_base feature raw scalate vengono raggruppate UNA VOLTA"
            " SOLA (non ripetuto per fase come lo screening) in k cluster"
            " via FeatureAgglomeration (clustering gerarchico Ward), ogni"
            " componente risultante e' la media delle feature del suo"
            " cluster. Da quel punto la pipeline (kernel quadratico, gradi"
            " successivi, selezione, fit finale) opera sulle k componenti"
            " (nomi AG1..AGk), non piu' sulle feature originali. A"
            " differenza della PCA (proiezione su autovettori, mescola"
            " tutte le feature in ogni componente), qui ogni componente"
            " resta tracciabile a un sottoinsieme esplicito delle feature"
            " originali (agglomeration_cluster_sizes_per_fold salvato come"
            " diagnostica) - meno mescolamento totale, motivazione della"
            " scelta di testare questa alternativa dopo che la PCA (28) non"
            " ha dato beneficio netto in fase di assemblaggio. Due"
            " varianti sommate nella stessa coda: agglomeration (standard)"
            " e agglomeration_weighted (feature scalate pesate per"
            " |corr(feature,label)| sul train PRIMA del clustering,"
            " analoga a pca_weighted di 23/28, aggiunta per parita' di"
            " confronto). Griglia k: enumerazione esaustiva di ogni k da 1"
            " a n_base-1 (n_base dipende dal dataset: 13 per churn, 15 per"
            " orange), stessa regola di pca_k_grid in 23 per comparabilita'"
            " diretta - qui non risolve un problema di soglie duplicate"
            " (FeatureAgglomeration viene chiamata sempre con n_clusters=k"
            " esplicito, mai con una soglia di distanza, quindi il problema"
            " che l'enumerazione diretta risolveva in 23 non si presenta"
            " qui per costruzione) ma e' presa in prestito per parita' di"
            " confronto tra le due iterazioni. MAX_DEGREE=10, stesso"
            " valore stabilizzato in 15/22/23/24/25/27/28/29 per lo stesso"
            " motivo di fondo: la riduzione a monte non impone alcun tetto"
            " assoluto al pool combinatorio che cresce comunque con il"
            " grado, quindi un cap alto non sarebbe sicuro qui piu' di"
            " quanto non lo fosse per la PCA."
        ),
        "dataset_notes": DATASET_NOTES.get(name, "nessuna nota specifica per questo dataset"),
    }

    outer_results = []
    checkpoint_path = f"agglomeration_{name}.json"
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
            run_outer_fold_agglomeration(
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
                agglomeration_k_values,
            )
        ]
        save_checkpoint(name, config, outer_results)

    summary = build_summary(outer_results, agglomeration_k_values)
    total_run_wall_time = time.time() - run_wall_start
    summary["total_run_wall_time"] = total_run_wall_time

    final_path = f"agglomeration_{name}.json"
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
