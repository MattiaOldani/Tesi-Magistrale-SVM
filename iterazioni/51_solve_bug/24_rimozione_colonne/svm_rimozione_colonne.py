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

# Ventiquattresima iterazione: rimozione colonne (quinta leva del capitolo,
# prima volta testata). Diversa dal filtro sul peso (18/20): il filtro
# ESCLUDE una colonna scartata solo come generatrice futura, ma la lascia
# per sempre nel modello Gurobi (contribuisce comunque alla soluzione
# finale). Qui la colonna scartata viene rimossa FISICAMENTE dal modello
# (model.remove() su Gurobi) - esce dall'obiettivo, dal numero di
# variabili, dal fit finale. Motivazione: la selezione greedy e' miope,
# una colonna scelta presto puo' diventare ridondante/inutile una volta
# che colonne migliori vengono aggiunte dopo, ma nella pipeline esistente
# resta comunque nel modello per sempre.
#
# Tre varianti, sommate nella stessa coda (nessun job usa piu' di una
# insieme, stessa convenzione di beam/filtro/screening):
#   - fine_fase: come il filtro-peso di 18/20 nel MOMENTO della decisione
#     (dopo che una fase converge, si valutano solo le colonne aggiunte in
#     QUELLA fase), ma la scartata viene rimossa fisicamente da Gurobi, non
#     solo esclusa come generatrice. Il pool del grado successivo si
#     costruisce DOPO lo sfoltimento, sulle sole sopravvissute.
#   - dopo_colonna: dopo OGNI singola colonna aggiunta (dentro il ciclo
#     greedy, non solo a fine fase), si rivalutano i pesi di TUTTE le
#     colonne attualmente vive nel modello (non solo l'ultima - il peso di
#     una colonna piu' vecchia puo' scendere man mano che altre migliori
#     vengono aggiunte) e si rimuovono quelle sotto soglia. Il nome di una
#     colonna rimossa resta comunque in `selected_names` (mai piu'
#     riproponibile come candidato) per evitare cicli add-remove-add sulla
#     stessa colonna.
#   - fine_run: nessuna rimozione durante la selezione (identica a
#     ExhaustiveSearch pura di 22) - un solo pass di sfoltimento sui pesi
#     finali, prima del fit di valutazione. La piu' semplice, nessuna
#     rimozione fisica da Gurobi durante la ricerca (la selezione e' gia'
#     finita), solo un filtro sulla lista di nomi passata al fit finale.
#
# Aggregazione sui fold (decisione tecnica, non lasciata al caso): la
# rimozione e' sempre decisa sul peso MEDIO assoluto sui K_INNER fold (mai
# fold per fold) - stessa aggregazione gia' usata dal filtro-peso di 18/20
# per il gradiente. Necessario perche' il pool candidato deve restare
# IDENTICO su tutti i fold per il gradiente aggregato: se un fold
# rimuovesse una colonna che un altro tiene, l'invariante si romperebbe.
#
# Soglia tau: relativa (mai assoluta - vedi memoria di progetto "soglie
# relative non assolute"), stessa forma del filtro-peso: sopravvive chi ha
# |peso medio| >= tau * peso massimo TRA LE COLONNE VALUTATE in quel
# controllo (this_layer per fine_fase, tutte le vive per dopo_colonna,
# tutte le aggiunte durante l'intera selezione per fine_run). Griglia
# COMPLETA (0.90..0.10, passo 0.10, tau=0.20/0.10 inclusi - esclusi nel
# filtro-18 per costo eccessivo, qui la rimozione fisica dovrebbe tenere
# il modello piu' snello invece di accumulare tutte le colonne per
# sempre, quindi il rischio di costo esplosivo e' atteso minore - da
# verificare empiricamente, non assunto).
REMOVAL_MODES = ["fine_fase", "dopo_colonna", "fine_run"]
REMOVAL_THRESHOLDS = [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10]

# ABBASSATO da 30 a 10 dopo verifica empirica PRIMA del lancio (la nota
# sopra diceva "da verificare empiricamente, non assunto" - verificato,
# risultato sfavorevole). Testato con Gurobi vero su churn, C=0.1,
# bilanciata=True (stesso caso peggiore che ha fatto esplodere
# correlation in 22 e giustificato lo stesso fix in 25):
#   - fine_run (nessuna rimozione durante la selezione, IDENTICA a
#     ExhaustiveSearch pura di 22): degree=5, n_vivi_tot=114, tempo_tot=
#     49.0s, ancora in crescita - stessa firma esponenziale di 22.
#   - dopo_colonna a tau=0.10 (rimozione PIU' permissiva, quella che
#     rimuove meno): degree=4, n_vivi_tot=47, tempo_tot=110.0s, crescita
#     ANCORA PIU' ripida di fine_run (l'overhead di ricontrollare i pesi
#     dopo ogni colonna non compensa una soglia troppo permissiva per
#     tagliare davvero il pool).
# La rimozione fisica NON basta a bounded il pool quando tau e' permissivo
# - stessa esposizione di ExhaustiveSearch pura. Cap=10 riporta al valore
# sicuro di 15/22/25 (stesso motivo: nessun meccanismo affidabile che
# limiti il pool per fase a QUALUNQUE combinazione di parametri). TRADE-
# OFF esplicito per tau alti (rimozione aggressiva, es. 0.90), che
# probabilmente convergono comunque prima di grado 10 - non testato nel
# dettaglio, da confermare sui log del run vero (stesso standard "salva
# tutto e verifica a posteriori" gia' applicato a 22).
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

N_JOBS = 32

# Griglia: 3 modi x 9 soglie x 2 bilanciamenti x 6 C x 1 lambda = 324 RIGHE
# RISULTATO per outer fold, 1620 totali per dataset - non altrettanti job
# paralleli: fine_run condivide un'unica selezione su tutte le 9 soglie
# (vedi run_svm_selection_no_removal_multi_tau), quindi i job paralleli
# sottomessi a joblib sono 228 per outer fold (216 fine_fase/dopo_colonna
# + 12 fine_run), 1140 totali per dataset. Checkpoint a ogni job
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
        " in 05-08 e 15-23. Sbilanciamento ~5.4:1 (495 churn su 3150), il"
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
    """Come 09-23, con un'aggiunta: le colonne oltre la base sono tenute
    in un dizionario nome->Var (self.added_vars) invece che in una lista
    posizionale, per supportare la rimozione per nome (remove_column) -
    le feature di base (self.base_w) non vengono mai rimosse. Nessun
    TimeLimit su Gurobi, il solve gira fino a OPTIMAL vero."""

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
        # nome REALE della colonna (usato per rimozione/tracking) vive
        # solo in self.added_names/self.added_vars, mai passato a Gurobi:
        # a gradi alti i nomi di colonna concatenano "#" ripetutamente e
        # superano facilmente il limite di 255 caratteri di Gurobi.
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
        rimosse) - deve restare coerente con build_current_matrix, che
        costruisce la matrice di feature nello stesso ordine."""
        return [wi.X for wi in self.base_w] + [self.added_vars[n].X for n in self.added_names]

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
    09-23."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def build_cross_kernel_matrix(names_a, values_a, names_b, values_b):
    """Prodotto incrociato bipartito: names_a e' sempre la base intera
    (grado 1, mai ristretta), names_b sono le colonne SOPRAVVISSUTE alla
    fase precedente (dopo eventuale rimozione, per fine_fase/dopo_colonna
    - identiche a this_layer se mode==fine_run, dove nulla viene rimosso
    durante la selezione)."""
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


def build_current_matrix(scaled_base, column_store, live_names):
    """Ricostruisce la matrice di feature 'viva' (base + colonne
    attualmente nel modello, nell'ordine di aggiunta) - MAI un array
    persistente cresciuto in append-only come in 09-23, perche' con la
    rimozione le colonne vive non formano piu' necessariamente un blocco
    contiguo. Costo trascurabile: poche decine di colonne."""
    if not live_names:
        return scaled_base
    return np.column_stack([scaled_base] + [column_store[n] for n in live_names])


def average_abs_weights(warm_folds, names, k):
    """Peso medio assoluto sui K_INNER fold per ciascun nome - la
    rimozione e' SEMPRE decisa su questa media aggregata, mai fold per
    fold (vedi nota in testa al file: il pool deve restare identico tra i
    fold)."""
    return {
        n: float(np.mean([abs(warm_folds[i].added_vars[n].X) for i in range(k)]))
        for n in names
    }


def decide_removals(scores, tau):
    """Chi ha peso medio < tau * peso massimo TRA I VALUTATI in questo
    controllo viene rimosso - soglia relativa, mai assoluta."""
    if not scores:
        return set()
    max_score = max(scores.values())
    if max_score <= 0:
        return set()
    return {n for n, s in scores.items() if s < tau * max_score}


def apply_removals(to_remove, warm_folds, column_store_by_fold, live_names_by_fold, k):
    """Rimuove fisicamente le colonne (da Gurobi, dal column store, dai
    nomi vivi) su TUTTI i fold contemporaneamente - stessa lista di nomi
    ovunque, mai decisioni fold-specifiche."""
    for name in to_remove:
        for i in range(k):
            warm_folds[i].remove_column(name)
            del column_store_by_fold[i][name]
            live_names_by_fold[i].remove(name)


def run_svm_selection_removal(
    base_columns,
    raw_base_features,
    labels,
    k,
    C,
    lambda_value,
    balanced,
    rule,
    removal_mode,
    tau,
    log_tag="",
):
    """ExhaustiveSearch (base intera sempre generatrice, come 17/20/22)
    con rimozione fisica di colonne gia' selezionate ma diventate deboli -
    vedi header del file. Gestisce SOLO fine_fase e dopo_colonna
    (removal_mode in ("fine_fase", "dopo_colonna")): fine_run ha una
    funzione dedicata (run_svm_selection_no_removal_multi_tau) perche' non
    modifica in alcun modo il processo di selezione (tau entra solo nel
    post-filtro finale) - farlo qui, un job per soglia, ripeterebbe 9
    volte (una per soglia della griglia) l'IDENTICA selezione costosa per
    niente. Vedi la funzione dedicata per i dettagli del risparmio."""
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
        "removal_mode": removal_mode,
        "removal_threshold": tau,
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
    removal_diagnostics = []

    warm_folds = []
    for i in range(k):
        train_idx, _ = splits[i]
        train_labels_fold = labels[train_idx]
        c_vector = per_row_C(train_labels_fold, C, balanced)
        warm_folds += [
            WarmFold(
                scaled_base_by_fold[i][train_idx], train_labels_fold, c_vector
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

            n_eligible = sum(1 for g in gradient if g < 0)
            round_diagnostics += [
                {"degree": degree, "n_candidates": len(candidate_positions), "n_eligible": n_eligible}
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
                {"name": winning_name, "degree": degree, "max_abs_before_scaling": max_abs_before_scaling}
            ]

            if removal_mode == "dopo_colonna":
                # controllo ok() PRIMA di leggere i pesi: l'add_column()
                # appena fatta (riga sopra) puo' non essere tornata
                # OPTIMAL (Method=0 a caldo, rischio numerico) - leggere
                # .X su un modello non OPTIMAL crasherebbe o darebbe un
                # peso inattendibile, invece del failed=True pulito atteso.
                if not all(warm_folds[i].ok() for i in range(k)):
                    failed = True
                    break
                scores = average_abs_weights(warm_folds, live_names_by_fold[0], k)
                to_remove = decide_removals(scores, tau)
                if to_remove:
                    apply_removals(to_remove, warm_folds, column_store_by_fold, live_names_by_fold, k)
                    removed_names_log += list(to_remove)
                    removal_diagnostics += [
                        {"degree": degree, "trigger": "dopo_colonna", "removed": sorted(to_remove), "scores": scores}
                    ]
                    if not all(warm_folds[i].ok() for i in range(k)):
                        failed = True
                        break

        if failed:
            layer_diagnostics += [
                {"degree": degree, "n_candidates": n_candidates_layer, "n_selected": len(this_layer_names), "wall_time": time.time() - layer_wall_start, "failed": True}
            ]
            break

        n_selected_this_layer = len(this_layer_names)

        # fine_fase: sfoltimento aggregato SOLO sulle colonne di QUESTA
        # fase, dopo che il ciclo greedy converge - il pool del grado
        # successivo si costruisce DOPO, sulle sole sopravvissute.
        if removal_mode == "fine_fase" and this_layer_names and not all(
            warm_folds[i].ok() for i in range(k)
        ):
            # stesso controllo di dopo_colonna sopra: l'ultima add_column()
            # della fase potrebbe non essere tornata OPTIMAL.
            failed = True
        elif removal_mode == "fine_fase" and this_layer_names:
            live_this_layer = [n for n in this_layer_names if n in live_names_by_fold[0]]
            scores = average_abs_weights(warm_folds, live_this_layer, k)
            to_remove = decide_removals(scores, tau)
            if to_remove:
                apply_removals(to_remove, warm_folds, column_store_by_fold, live_names_by_fold, k)
                removed_names_log += list(to_remove)
                removal_diagnostics += [
                    {"degree": degree, "trigger": "fine_fase", "removed": sorted(to_remove), "scores": scores}
                ]
                if not all(warm_folds[i].ok() for i in range(k)):
                    failed = True

        # BUG FIX riportato da 20/22/23 (controllo esplicito): l'ultima
        # add_column() della fase potrebbe non essere tornata OPTIMAL
        # senza che nessun round successivo lo intercetti.
        if not failed and n_selected_this_layer > 0 and not all(
            warm_folds[i].ok() for i in range(k)
        ):
            failed = True

        survivor_names_this_layer = [n for n in this_layer_names if n in live_names_by_fold[0]]

        layer_diagnostics += [
            {
                "degree": degree,
                "n_candidates": n_candidates_layer,
                "n_selected": n_selected_this_layer,
                "n_survivors": len(survivor_names_this_layer),
                "wall_time": time.time() - layer_wall_start,
                "failed": failed,
            }
        ]
        print(
            f"[RIMOZIONE] {log_tag} degree={degree} n_candidates={n_candidates_layer}"
            f" n_selected_fase={n_selected_this_layer} n_survivors={len(survivor_names_this_layer)}"
            f" n_vivi_tot={len(live_names_by_fold[0])} tempo_fase={time.time() - layer_wall_start:.1f}s"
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
        if not survivor_names_this_layer:
            break

        prev_layer_selected_names = survivor_names_this_layer
        prev_layer_selected_values_by_fold = [
            np.column_stack([column_store_by_fold[fold_i][n] for n in survivor_names_this_layer])
            for fold_i in range(k)
        ]
        degree += 1

    final_selected_names = list(live_names_by_fold[0]) if not failed else []

    data["total_wall_time"] = time.time() - wall_start
    data["failed"] = failed
    data["timed_out"] = False
    # selected_names salvato per il fit finale = colonne ANCORA VIVE (al
    # netto di tutte le rimozioni) - a differenza di 09-23, non e' piu'
    # detto che coincida con l'intera cronologia di selezione.
    data["selected_names"] = final_selected_names
    data["selected_order_full"] = selected_order
    data["removed_names"] = removed_names_log
    data["round_diagnostics"] = round_diagnostics
    data["column_scale_diagnostics"] = column_scale_diagnostics
    data["layer_diagnostics"] = layer_diagnostics
    data["removal_diagnostics"] = removal_diagnostics
    data["max_degree_reached"] = (
        max(column_degree(n) for n in final_selected_names) if final_selected_names else 1
    )
    data["stopped_by_degree_cap"] = stopped_by_degree_cap
    print(
        f"[RIMOZIONE] {log_tag} FATTO max_degree={data['max_degree_reached']}"
        f" n_selected_finale={len(final_selected_names)} n_rimosse_tot={len(removed_names_log)}"
        f" tempo_tot={data['total_wall_time']:.1f}s failed={failed}"
        f" stopped_by_degree_cap={stopped_by_degree_cap}",
        flush=True,
    )
    return data


def run_svm_selection_no_removal_multi_tau(
    base_columns,
    raw_base_features,
    labels,
    k,
    C,
    lambda_value,
    balanced,
    rule,
    taus,
    log_tag="",
):
    """removal_mode=='fine_run': nessuna rimozione durante il ciclo di
    selezione (identica a ExhaustiveSearch pura di 22) - tau entra SOLO
    nel post-filtro finale sui pesi gia' calcolati. La selezione e' quindi
    IDENTICA per qualunque valore di tau: farla una volta sola e applicare
    len(taus) post-filtri (puro calcolo Python su pesi gia' letti, zero
    solve Gurobi aggiuntivi oltre al fit finale, che quello si' cambia
    davvero con la soglia) evita di ripetere len(taus) volte (9, nella
    griglia scelta) l'identica selezione - risparmio di un fattore ~9x su
    quella che e' gia' la modalita' piu' costosa (nessun contenimento del
    pool fino alla fine, stesso costo di ExhaustiveSearch pura). Ritorna
    un dizionario {tau: data} con un risultato per ciascuna soglia."""
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(k_fold_splits(n_negative, n_positive, k))

    scaled_base_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled_base_by_fold += [scaler.transform(raw_base_features)]

    metrics = ["gurobi_times"] + COMMON_METRICS
    shared = {"C": C, "lambda": lambda_value, "balanced": balanced}
    for metric in metrics:
        shared[metric] = []

    degree1_names = list(base_columns)
    degree1_values_by_fold = [scaled_base_by_fold[i] for i in range(k)]

    column_store_by_fold = [{} for _ in range(k)]
    live_names_by_fold = [[] for _ in range(k)]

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
        warm_folds += [WarmFold(scaled_base_by_fold[i][train_idx], train_labels_fold, c_vector)]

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
                    degree1_names, degree1_values_by_fold[fold_i],
                    prev_layer_selected_names, prev_layer_selected_values_by_fold[fold_i],
                )

        n_candidates_layer = len(names_full)
        candidate_positions = [j for j, name in enumerate(names_full) if name not in selected_names]

        layer_wall_start = time.time()
        this_layer_names = []

        while True:
            if not candidate_positions:
                break

            finite_mask_local = np.ones(len(candidate_positions), dtype=bool)
            for fold_i in range(k):
                finite_mask_local &= np.isfinite(matrix_by_fold[fold_i][:, candidate_positions]).all(axis=0)
            candidate_positions = [p for p, ok in zip(candidate_positions, finite_mask_local) if ok]
            if not candidate_positions:
                break

            fold_gradients = [None] * k
            iter_metrics = {metric: [] for metric in metrics}
            iteration_failed = False

            for fold_i, (train_idx, test_idx) in enumerate(splits):
                current_matrix = build_current_matrix(
                    scaled_base_by_fold[fold_i], column_store_by_fold[fold_i], live_names_by_fold[fold_i]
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

                record(iter_metrics, weights, bias, objective, gtime, wall, test_features, test_labels)

                full_gradient = -(train_labels * dual) @ matrix_by_fold[fold_i][train_idx, :]
                fold_gradients[fold_i] = full_gradient[candidate_positions].tolist()

            if iteration_failed:
                failed = True
                break

            for metric in metrics:
                shared[metric] += [sum(iter_metrics[metric]) / k]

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
            round_diagnostics += [{"degree": degree, "n_candidates": len(candidate_positions), "n_eligible": n_eligible}]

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
                max_abs_before_scaling = max(max_abs_before_scaling, float(np.max(np.abs(new_column))))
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
                {"name": winning_name, "degree": degree, "max_abs_before_scaling": max_abs_before_scaling}
            ]

        if failed:
            layer_diagnostics += [
                {"degree": degree, "n_candidates": n_candidates_layer, "n_selected": len(this_layer_names), "wall_time": time.time() - layer_wall_start, "failed": True}
            ]
            break

        n_selected_this_layer = len(this_layer_names)

        # BUG FIX riportato da 20/22/23 (controllo esplicito).
        if n_selected_this_layer > 0 and not all(warm_folds[i].ok() for i in range(k)):
            failed = True

        layer_diagnostics += [
            {
                "degree": degree,
                "n_candidates": n_candidates_layer,
                "n_selected": n_selected_this_layer,
                "n_survivors": n_selected_this_layer,
                "wall_time": time.time() - layer_wall_start,
                "failed": failed,
            }
        ]
        print(
            f"[RIMOZIONE] {log_tag} degree={degree} n_candidates={n_candidates_layer}"
            f" n_selected_fase={n_selected_this_layer} n_vivi_tot={len(live_names_by_fold[0])}"
            f" tempo_fase={time.time() - layer_wall_start:.1f}s tempo_tot={time.time() - wall_start:.1f}s",
            flush=True,
        )

        if failed:
            break
        if n_selected_this_layer == 0:
            break

        stopped_by_degree_cap = degree >= MAX_DEGREE
        if stopped_by_degree_cap:
            break

        prev_layer_selected_names = this_layer_names
        prev_layer_selected_values_by_fold = [
            np.column_stack([column_store_by_fold[fold_i][n] for n in this_layer_names])
            for fold_i in range(k)
        ]
        degree += 1

    shared["total_wall_time"] = time.time() - wall_start
    shared["failed"] = failed
    shared["timed_out"] = False
    shared["round_diagnostics"] = round_diagnostics
    shared["column_scale_diagnostics"] = column_scale_diagnostics
    shared["layer_diagnostics"] = layer_diagnostics
    shared["stopped_by_degree_cap"] = stopped_by_degree_cap
    shared["selected_order_full"] = selected_order

    all_selected = selected_order if not failed else []
    scores = average_abs_weights(warm_folds, all_selected, k) if all_selected else {}

    results_by_tau = {}
    for tau in taus:
        data_tau = dict(shared)
        data_tau["removal_mode"] = "fine_run"
        data_tau["removal_threshold"] = tau
        if failed or not all_selected:
            data_tau["selected_names"] = []
            data_tau["removed_names"] = []
            data_tau["removal_diagnostics"] = []
        else:
            to_remove = decide_removals(scores, tau)
            data_tau["selected_names"] = [n for n in all_selected if n not in to_remove]
            data_tau["removed_names"] = sorted(to_remove)
            data_tau["removal_diagnostics"] = (
                [{"degree": None, "trigger": "fine_run", "removed": sorted(to_remove), "scores": scores}]
                if to_remove else []
            )
        data_tau["max_degree_reached"] = (
            max(column_degree(n) for n in data_tau["selected_names"]) if data_tau["selected_names"] else 1
        )
        results_by_tau[tau] = data_tau

    print(
        f"[RIMOZIONE] {log_tag} FATTO (selezione condivisa per {len(taus)} soglie)"
        f" n_selected_pre_filtro={len(all_selected)} tempo_selezione_condivisa={shared['total_wall_time']:.1f}s"
        f" failed={failed} stopped_by_degree_cap={stopped_by_degree_cap}",
        flush=True,
    )
    return results_by_tau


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
    tutto", griglia piccola come 22/23, nessuna deviazione necessaria."""
    result = []
    for row in rows:
        degrees = [column_degree(n) for n in row["selected_names"]]
        entry = {
            "C": row["C"],
            "lambda": row["lambda"],
            "removal_mode": row.get("removal_mode"),
            "removal_threshold": row.get("removal_threshold"),
            "n_selected": len(row["selected_names"]),
            "n_removed": len(row["removed_names"]),
            "max_degree": max(degrees) if degrees else 1,
            "failed": row["failed"],
            "timed_out": row["timed_out"],
            "total_wall_time": row["total_wall_time"],
            "mcc": row["mcc"][-1] if row["mcc"] else None,
            "selected_names": row["selected_names"],
            "selected_order_full": row["selected_order_full"],
            "removed_names": row["removed_names"],
            "stopped_by_degree_cap": row.get("stopped_by_degree_cap"),
            "metrics_trajectory": {metric: row[metric] for metric in COMMON_METRICS},
            "round_diagnostics": row["round_diagnostics"],
            "column_scale_diagnostics": row["column_scale_diagnostics"],
            "layer_diagnostics": row["layer_diagnostics"],
            "removal_diagnostics": row["removal_diagnostics"],
        }
        result += [entry]
    return result


def final_fit_and_evaluate_exhaustive(
    base_columns, train_raw, train_labels, test_raw, test_labels,
    selected_names_ordered, C, balanced,
):
    """Fit finale - identico a 15-23: riceve la lista ordinata di colonne
    ANCORA VIVE (gia' al netto di tutte le rimozioni), la ricostruisce
    usando l'intera base."""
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
            # get() non [] - se l'intero grado d-1 e' stato rimosso (non
            # solo il singolo nome referenziato), la chiave non esiste
            # affatto nel dict; trattato come lo stesso caso limite gia'
            # gestito sotto ("name not in names_pool" -> return None).
            prev_names = list(train_by_degree.get(d - 1, {}).keys())
            if not prev_names:
                # grado d-1 interamente rimosso (non solo il singolo nome
                # referenziato) - np.column_stack esploderebbe su lista
                # vuota; stesso caso limite di "name not in names_pool"
                # sotto, gestito qui prima di costruire la cross-kernel.
                return None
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
            # una colonna di grado d puo' referenziare, come "prev_names",
            # colonne di grado d-1 che pero' sono state rimosse (vive nel
            # WarmFold della selezione, ma il nome "prev" a cui si
            # agganciava non e' piu' nella base_by_degree ricostruita qui
            # se ANCHE quella e' stata rimossa) - situazione limite,
            # gestita esplicitamente invece di un ValueError silenzioso.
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
        "n_removed_features": len(winner["removed_names"]),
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
    path = f"rimozione_colonne_{name}.json"
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(
            {"config": config, "outer_folds": outer_results, "in_progress_fold": in_progress, "summary": None, "complete": False},
            f,
        )
    os.replace(tmp_path, path)


def _tagged_single(tag, fn, *args, **kwargs):
    """Un job = una riga risultato - usato per fine_fase/dopo_colonna,
    dove tau entra davvero nel processo di selezione (job realmente
    diversi per soglia)."""
    return [(tag, fn(*args, **kwargs))]


def _tagged_fine_run(tags_by_tau, fn, *args, **kwargs):
    """Un job = N righe risultato (fan-out) - usato per fine_run, dove la
    selezione e' condivisa tra tutte le soglie (vedi
    run_svm_selection_no_removal_multi_tau) e un solo job Gurobi produce
    il risultato per tutte le tau in un colpo solo."""
    results_by_tau = fn(*args, **kwargs)
    return [(tags_by_tau[tau], results_by_tau[tau]) for tau in results_by_tau]


def run_mixed_parallel_checkpointed(n_jobs, tagged_delayed_calls, on_update):
    """Come 16-19/22/23, con un adattamento: ogni job puo' produrre PIU' di
    una riga risultato (fan-out di fine_run, vedi _tagged_fine_run) - ogni
    elemento del generatore Parallel e' quindi una LISTA di (tag, row),
    non piu' una singola coppia."""
    start = time.time()
    buckets = {}
    for tag_row_list in Parallel(n_jobs=n_jobs, verbose=10, return_as="generator_unordered")(tagged_delayed_calls):
        for tag, row in tag_row_list:
            row["queue_finish_elapsed"] = time.time() - start
            buckets.setdefault(tag, []).append(row)
        on_update(buckets)
    return buckets


def run_outer_fold_removal(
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

    # fine_fase/dopo_colonna: un job per (modo, soglia, C, lambda,
    # balanced) - tau entra davvero nella selezione, job realmente
    # diversi. fine_run: un solo job per (C, lambda, balanced) che produce
    # TUTTE le soglie in un colpo (selezione condivisa, vedi
    # run_svm_selection_no_removal_multi_tau e _tagged_fine_run).
    inline_removal_calls = (
        delayed(_tagged_single)(
            (removal_mode, tau, balanced),
            run_svm_selection_removal,
            base_columns, train_raw, train_labels, K_INNER, C, lambda_value,
            balanced, rule, removal_mode, tau,
            log_tag=(
                f"fold={outer_fold_index} mode={removal_mode}@{tau:.2f}"
                f" variant={'sbilanciata' if balanced else 'normale'}"
                f" C={C:.4g} lambda={lambda_value}"
            ),
        )
        for removal_mode in ("fine_fase", "dopo_colonna")
        for tau in REMOVAL_THRESHOLDS
        for balanced in BALANCES
        for C in Cs
        for lambda_value in LAMBDAS
    )
    fine_run_calls = (
        delayed(_tagged_fine_run)(
            {tau: ("fine_run", tau, balanced) for tau in REMOVAL_THRESHOLDS},
            run_svm_selection_no_removal_multi_tau,
            base_columns, train_raw, train_labels, K_INNER, C, lambda_value,
            balanced, rule, REMOVAL_THRESHOLDS,
            log_tag=(
                f"fold={outer_fold_index} mode=fine_run(tutte_le_soglie)"
                f" variant={'sbilanciata' if balanced else 'normale'}"
                f" C={C:.4g} lambda={lambda_value}"
            ),
        )
        for balanced in BALANCES
        for C in Cs
        for lambda_value in LAMBDAS
    )
    tagged_calls = itertools.chain(inline_removal_calls, fine_run_calls)

    parallel_start = time.time()
    buckets = run_mixed_parallel_checkpointed(n_jobs, tagged_calls, checkpoint)
    combined_queue_wall_time = time.time() - parallel_start

    result = {"outer_test_size": len(outer_test_idx), "combined_queue_wall_time": combined_queue_wall_time}
    for balanced in BALANCES:
        variant = "sbilanciata" if balanced else "normale"
        svc_by_C = {row["C"]: row for row in baseline_fold[variant]["svc_grid"]}

        variant_result = {mode: {} for mode in REMOVAL_MODES}
        for removal_mode in REMOVAL_MODES:
            for tau in REMOVAL_THRESHOLDS:
                rows = buckets.get((removal_mode, tau, balanced), [])
                survivors, winner, fallback, degenerate = choose_combo(rows, svc_by_C)
                final_svm = final_fit_and_evaluate_exhaustive(
                    base_columns, train_raw, train_labels, test_raw, test_labels,
                    winner["selected_names"], winner["C"], balanced,
                )
                group_parallel_wall_time = max((r["queue_finish_elapsed"] for r in rows), default=0.0)
                entry = build_new_algo_result(
                    rows, winner, survivors, fallback, degenerate, final_svm, group_parallel_wall_time,
                )
                key = f"{tau:.2f}"
                variant_result[removal_mode][key] = entry
                print(
                    f"[RIMOZIONE] fold={outer_fold_index} variant={variant}"
                    f" mode={removal_mode}@{key} FATTO C_scelto={winner['C']:.4g}"
                    f" mcc_finale={(final_svm['mcc'] if final_svm else None)}"
                    f" n_selected={len(winner['selected_names'])} n_removed={len(winner['removed_names'])}"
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

    n_rows_per_fold = len(REMOVAL_MODES) * len(REMOVAL_THRESHOLDS) * len(BALANCES) * len(Cs) * len(LAMBDAS)
    n_inline_modes = 2  # fine_fase, dopo_colonna: un job per soglia
    n_parallel_jobs_per_fold = (
        n_inline_modes * len(REMOVAL_THRESHOLDS) * len(BALANCES) * len(Cs) * len(LAMBDAS)
        + len(BALANCES) * len(Cs) * len(LAMBDAS)  # fine_run: 1 job, tutte le soglie in fan-out
    )
    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, n_jobs={n_jobs},"
        f" removal_modes={REMOVAL_MODES}, removal_thresholds={REMOVAL_THRESHOLDS},"
        f" MAX_DEGREE={MAX_DEGREE}, ~{n_parallel_jobs_per_fold} job paralleli per outer fold"
        f" (~{n_rows_per_fold} righe risultato), ~{n_parallel_jobs_per_fold * K_OUTER} job"
        f" paralleli totali (~{n_rows_per_fold * K_OUTER} righe totali), NESSUN limite di tempo,"
        f" NESSUN beam/filtro/screening/PCA (ExhaustiveSearch + rimozione) -"
        f" classic/meta_exhaustive riusati da {baseline_path}",
        flush=True,
    )

    config = {
        "n_jobs": n_jobs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "lambdas": LAMBDAS,
        "removal_modes": REMOVAL_MODES,
        "removal_thresholds": REMOVAL_THRESHOLDS,
        "max_degree_cap": MAX_DEGREE,
        "time_limits": None,
        "column_scaling": True,
        "compute_svc": COMPUTE_SVC,
        "baseline_json_path": baseline_path,
        "baseline_summary_reference": baseline_data.get("summary"),
        "algorithm_notes": (
            "rimozione_colonne (24): quinta leva del capitolo, prima"
            " volta testata. A differenza del filtro-peso (18/20), che"
            " esclude una colonna solo come generatrice futura ma la"
            " lascia per sempre nel modello, qui la colonna viene"
            " rimossa FISICAMENTE da Gurobi (model.remove) - esce"
            " dall'obiettivo, dal fit finale. Tre varianti sommate nella"
            " stessa coda: fine_fase (sfoltimento aggregato sulle sole"
            " colonne della fase appena convergente, pool successivo"
            " costruito DOPO lo sfoltimento), dopo_colonna (rivalutazione"
            " di TUTTE le colonne vive dopo OGNI singola aggiunta - il"
            " nome di una colonna rimossa resta comunque nell'insieme"
            " 'mai piu' riproponibile' per evitare cicli add-remove-add),"
            " fine_run (nessuna rimozione durante la selezione, un solo"
            " sfoltimento sui pesi finali prima del fit di valutazione)."
            " La decisione di rimozione e' SEMPRE aggregata sui K_INNER"
            " fold (peso medio assoluto), mai fold per fold - necessario"
            " perche' il pool candidato deve restare identico su tutti i"
            " fold per il gradiente aggregato. Soglia tau relativa (mai"
            " assoluta): sopravvive chi ha peso medio >= tau * peso"
            " massimo tra le colonne valutate in quel controllo. Griglia"
            " completa 0.90..0.10 (9 valori, inclusi 0.20/0.10 esclusi"
            " nel filtro-18 per costo). MAX_DEGREE=10 (non 30, vedi"
            " commento alla costante): verificato con Gurobi vero PRIMA"
            " del lancio che la rimozione fisica NON basta a bounded il"
            " pool a tau permissivo (0.10) ne' in fine_run (nessuna"
            " rimozione durante la selezione, identica a ExhaustiveSearch"
            " pura di 22) - stessa crescita esponenziale vista in 22,"
            " cap=10 riporta al valore sicuro di 15."
        ),
        "dataset_notes": DATASET_NOTES.get(name, "nessuna nota specifica per questo dataset"),
    }

    outer_results = []
    checkpoint_path = f"rimozione_colonne_{name}.json"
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
            run_outer_fold_removal(
                base_columns, raw_features, labels, outer_train_idx, outer_test_idx,
                rule, n_jobs, i + 1, name, config, outer_results, baseline_fold,
            )
        ]
        save_checkpoint(name, config, outer_results)

    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for removal_mode in REMOVAL_MODES:
            summary[variant][removal_mode] = {}
            for tau in REMOVAL_THRESHOLDS:
                key = f"{tau:.2f}"
                summary[variant][removal_mode][key] = {}
                for metric in [
                    "recall", "precision", "accuracy", "FPR", "f1",
                    "balanced_accuracy", "mcc", "total_wall_time",
                ]:
                    svm_values = [
                        r[variant][removal_mode][key]["svm"][metric]
                        for r in outer_results
                        if r[variant][removal_mode][key]["svm"] is not None
                    ]
                    summary[variant][removal_mode][key][f"svm_{metric}_mean"] = (
                        sum(svm_values) / len(svm_values) if svm_values else None
                    )
                    summary[variant][removal_mode][key][f"svm_{metric}_std"] = (
                        float(np.std(svm_values)) if svm_values else None
                    )
                summary[variant][removal_mode][key]["chosen_combos"] = [
                    (r[variant][removal_mode][key]["chosen_C"], r[variant][removal_mode][key]["chosen_lambda"])
                    for r in outer_results
                ]
                summary[variant][removal_mode][key]["any_fallback"] = any(
                    r[variant][removal_mode][key]["fallback"] for r in outer_results
                )
                summary[variant][removal_mode][key]["n_degenerate_outer_folds"] = sum(
                    r[variant][removal_mode][key]["degenerate"] for r in outer_results
                )
                selection_times = [
                    r[variant][removal_mode][key]["selection_wall_time"] for r in outer_results
                ]
                summary[variant][removal_mode][key]["selection_wall_time_mean"] = sum(selection_times) / len(selection_times)
                summary[variant][removal_mode][key]["selection_wall_time_std"] = float(np.std(selection_times))
                degrees = [r[variant][removal_mode][key]["max_degree"] for r in outer_results]
                summary[variant][removal_mode][key]["max_degree_mean"] = sum(degrees) / len(degrees)
                summary[variant][removal_mode][key]["max_degree_std"] = float(np.std(degrees))
                summary[variant][removal_mode][key]["n_combos_failed_total"] = sum(
                    r[variant][removal_mode][key]["n_combos_failed"] for r in outer_results
                )
                summary[variant][removal_mode][key]["n_combos_timed_out_total"] = sum(
                    r[variant][removal_mode][key]["n_combos_timed_out"] for r in outer_results
                )
                n_removed = [r[variant][removal_mode][key]["n_removed_features"] for r in outer_results]
                summary[variant][removal_mode][key]["n_removed_features_mean"] = sum(n_removed) / len(n_removed)

    total_run_wall_time = time.time() - run_wall_start
    summary["total_run_wall_time"] = total_run_wall_time

    final_path = f"rimozione_colonne_{name}.json"
    final_tmp_path = f"{final_path}.tmp"
    with open(final_tmp_path, "w") as f:
        json.dump({"config": config, "outer_folds": outer_results, "summary": summary, "complete": True}, f)
    os.replace(final_tmp_path, final_path)

    print(f"FATTO in {total_run_wall_time / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
