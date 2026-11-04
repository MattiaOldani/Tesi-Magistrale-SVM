import json
import math
import os
import sys
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rules import BreadthGradientSR, DepthGradientSR, MeanAndStdGradientSR
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Undicesima iterazione: fix del collasso numerico visto in 09/10. Le
# colonne del meta-kernel non venivano mai riscalate dopo essere state
# generate - un round che riseleziona una colonna gia' selezionata come
# generatore la eleva al quadrato ripetutamente, crescita ESPONENZIALE
# (non lineare) col numero di round che la coinvolgono, fino a superare
# il range di float64 (~1.8e308) e produrre inf/NaN (vedi warning
# "overflow encountered in multiply" / "invalid value encountered in
# matmul" osservati durante la 10). Le feature base sono gia' scalate
# (StandardScaler) prima del grado 2 fisso della CG classica - qui si
# applica la STESSA logica anche alle colonne generate dal meta-kernel:
# appena una colonna viene selezionata, PRIMA di diventare generatore
# del round successivo, si fitta un nuovo StandardScaler (indipendente
# da quello delle feature base - dimensione diversa, dato diverso) sui
# suoi valori di train del fold, e la si trasforma (train e test) con
# quello. Ogni generatore che entra in un round successivo e' quindi
# sempre di scala ~1, il prodotto di due generatori di scala ~1 resta di
# scala ~1 - niente piu' crescita a catena, indipendentemente dal grado
# raggiunto.
#
# Le tre regole di selezione (mean_and_std, gia' vista in 09/10; Depth e
# Breadth, viste in 10) vengono qui rieseguite TUTTE da capo sulle
# colonne scalate: i risultati non scalati di 09/10 non sono piu'
# riusabili (le colonne stesse sono diverse), a differenza di "classic"
# (pool statico grado 2, mai influenzato da questo fix - riusato
# verbatim da 09 come in 10, vedi baseline_09_{name}.json).
#
# Dataset: gli stessi 5 di 09 (cancer incluso stavolta - visto che si
# rimuove l'instabilita' non costa nulla riprovarlo, anche se 04-09 gia'
# mostravano che li' bastano 0-1 feature quadratiche).
#
# Novita' di salvataggio rispetto a 10 (vedi discussione con l'utente):
# 1) "svc_grid": tutti i 13 fit SVC_KT per fold/variante (non solo il
#    valore alla C vincente di ciascun algoritmo, come in 09/10) - la
#    griglia veniva scartata dopo aver costruito svc_by_C, mai
#    persistita, quindi 10 ha dovuto ricalcolarla da zero pur essendo
#    deterministica: qui si salva per intero cosi' una iterazione futura
#    la possa riusare senza rifare gli stessi 13 fit.
# 2) "column_scale_diagnostics" per round del combo vincitore: la
#    magnitudine massima (valore assoluto) della colonna appena generata
#    PRIMA di scalarla - prova diretta, round per round, che senza il
#    fix quel numero sarebbe esploso (utile per il testo dell'analisi,
#    non solo per un grafico).

SOLVE_TIME_LIMIT = 15
FINAL_SOLVE_TIME_LIMIT = 180
SVC_MAX_ITER = 1_000_000
K_OUTER = 5
K_INNER = 5

Cs = [10.0 ** (e / 2) for e in range(-6, 7)]  # 0.001 ... 1000, T=13
LAMBDAS = [0, 1, 2, 3]
BALANCES = [False, True]

TASK_TIME_BUDGET = {
    "cancer": 1 * 60,
    "ttt": 3 * 60,
    "spambase": 5 * 60,
    "eye": 5 * 60,
    "gamma": 5 * 60,
}

# Server condiviso, solo 32 core disponibili per questo processo (a 64,
# su ttt il pool di kernel cresciuto in parallelo su 64 worker ha
# saturato la RAM - SIGKILL, TerminatedWorkerError).
N_JOBS = 32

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
    """Identica a 09/10: stesso random_state=25 e stesso ordinamento per
    label, condizione necessaria perche' k_fold_splits produca gli
    STESSI fold esterni/interni di 09 - senza questo il riuso di
    "classic" da baseline_09_{name}.json non sarebbe valido."""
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
    balanced_accuracy = (recall + (1 - fpr)) / 2

    mcc_denominator = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    mcc = (TP * TN - FP * FN) / mcc_denominator if mcc_denominator else 0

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
    """Identica a 09/10 - vedi li' per i dettagli."""

    def __init__(self, train_features, train_labels, c_vector, time_limit=None):
        self.train_labels = train_labels

        self.model = gp.Model("SVM_warm")
        self.model.setParam("Threads", 1)
        self.model.setParam("OutputFlag", 0)
        self.model.setParam("Method", 0)
        self.model.setParam(
            "TimeLimit", time_limit if time_limit is not None else SOLVE_TIME_LIMIT
        )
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


def column_degree(name):
    return name.count("#") + 1


def scale_column(column, train_idx):
    """StandardScaler indipendente per QUESTA colonna soltanto (fit sui
    soli valori di train del fold) - stessa tecnica delle feature base,
    ma un'istanza per colonna: non ha senso riusare lo scaler delle
    feature base (dimensione/dato diversi). Applicato subito dopo la
    selezione, PRIMA che la colonna diventi generatore del round
    successivo - vedi commento in testa al file per il perche' basta
    farlo una volta per colonna invece che ricalcolare tutto ad ogni
    round."""
    scaler = StandardScaler()
    scaler.fit(column[train_idx].reshape(-1, 1))
    return scaler.transform(column.reshape(-1, 1)).flatten()


def run_svm_selection_meta(
    base_columns,
    raw_base_features,
    labels,
    k,
    C,
    lambda_value,
    balanced,
    rule,
    time_budget,
):
    """CG meta-kernel - identica a 10 (degree/round_diagnostics inclusi),
    con l'aggiunta del fix di scaling (vedi scale_column e commento in
    testa al file) e di "column_scale_diagnostics" (magnitudine massima
    PRIMA di scalare, per round - diagnostica, prova diretta del fix)."""
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(k_fold_splits(n_negative, n_positive, k))

    scaled_base_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled_base_by_fold += [scaler.transform(raw_base_features)]

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {"C": C, "lambda": lambda_value, "balanced": balanced}
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]
    generator_names = list(base_columns)
    selected_names = set()
    selected_order = []
    round_diagnostics = []
    column_scale_diagnostics = []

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
    timed_out = False
    wall_start = time.time()

    while True:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        names_full, matrix_by_fold = None, [None] * k
        for fold_i in range(k):
            names_full, matrix_by_fold[fold_i] = build_kernel_matrix(
                generator_names, current_features_by_fold[fold_i]
            )

        # Un candidato puo' contenere valori non finiti (overflow float64):
        # anche con ogni colonna riscalata a media 0/std 1, una singola riga
        # outlier (estrema su piu' feature base insieme, non raro nei dati
        # reali) puo' restare enorme rispetto al resto della colonna dopo il
        # riscalamento - lo scaling normalizza la dispersione media, non
        # mette un tetto ai valori estremi di una riga sola. Un candidato
        # cosi' produce un gradiente enorme (in valore assoluto) e viene
        # scelto quasi certamente dal criterio "gradiente piu' negativo" -
        # va escluso qui, prima della scelta, non lasciato vincere.
        finite_mask = np.ones(len(names_full), dtype=bool)
        for fold_i in range(k):
            finite_mask &= np.isfinite(matrix_by_fold[fold_i]).all(axis=0)

        candidate_positions = [
            j
            for j, name in enumerate(names_full)
            if name not in selected_names and finite_mask[j]
        ]
        if not candidate_positions:
            break

        fold_gradients = [None] * k
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(splits):
            train_features = current_features_by_fold[fold_i][train_idx]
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

        candidate_degrees = [column_degree(names_full[p]) for p in candidate_positions]

        mean_gradient = [
            float(np.mean([g[i] for g in fold_gradients]))
            for i in range(len(candidate_positions))
        ]
        eligible_degrees = [
            d for mg, d in zip(mean_gradient, candidate_degrees) if mg < 0
        ]
        round_diagnostics += [
            {
                "n_candidates": len(candidate_positions),
                "n_eligible": len(eligible_degrees),
                "min_eligible_degree": min(eligible_degrees) if eligible_degrees else None,
                "max_eligible_degree": max(eligible_degrees) if eligible_degrees else None,
            }
        ]

        gradient = rule.get_best_gradient(
            {
                "gradient": fold_gradients,
                "lambda": lambda_value,
                "degree": candidate_degrees,
                "recall": iter_metrics["recall"],
                "precision": iter_metrics["precision"],
                "accuracy": iter_metrics["accuracy"],
                "FPR": iter_metrics["FPR"],
                "f1": iter_metrics["f1"],
                "objectives": iter_metrics["objectives"],
            }
        )

        min_value = min(gradient)
        if min_value >= 0:
            break

        local_index = gradient.index(min_value)
        full_index = candidate_positions[local_index]
        winning_name = names_full[full_index]

        selected_names.add(winning_name)
        selected_order += [winning_name]
        generator_names = generator_names + [winning_name]

        max_abs_before_scaling = 0.0
        scaling_failed = False
        for fold_i in range(k):
            new_column = matrix_by_fold[fold_i][:, full_index]
            train_idx, _ = splits[fold_i]

            max_abs_before_scaling = max(
                max_abs_before_scaling, float(np.max(np.abs(new_column)))
            )
            # Rete di sicurezza: il filtro sui candidati finiti sopra dovrebbe
            # gia' impedire di arrivare qui con valori non finiti, ma se
            # succede comunque marca il combo failed invece di far esplodere
            # tutto il batch Parallel (vedi commento su finite_mask sopra).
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
            {"name": winning_name, "max_abs_before_scaling": max_abs_before_scaling}
        ]

    data["total_wall_time"] = time.time() - wall_start
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = selected_order
    data["round_diagnostics"] = round_diagnostics
    data["column_scale_diagnostics"] = column_scale_diagnostics
    return data


def run_svc_selection(raw_base_features, labels, k, C, balanced, time_budget):
    def quadratic_kernel(X, Y):
        return (X @ Y.T) ** 2

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    data = {
        "C": C,
        "balanced": balanced,
        "recall": [],
        "precision": [],
        "accuracy": [],
        "FPR": [],
        "f1": [],
        "balanced_accuracy": [],
        "mcc": [],
    }

    wall_start = time.time()
    for train_idx, test_idx in k_fold_splits(n_negative, n_positive, k):
        train_features = raw_base_features[train_idx]
        train_labels = labels[train_idx]
        test_features = raw_base_features[test_idx]
        test_labels = labels[test_idx]

        scaler = StandardScaler()
        train_features = scaler.fit_transform(train_features)
        test_features = scaler.transform(test_features)

        class_weight = class_weights(train_labels) if balanced else None
        model = SVC(
            kernel=quadratic_kernel,
            C=C,
            class_weight=class_weight,
            max_iter=SVC_MAX_ITER,
        )
        model.fit(train_features, train_labels)
        predictions = model.predict(test_features)

        recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(
            test_labels, predictions
        )
        data["recall"] += [recall]
        data["precision"] += [precision]
        data["accuracy"] += [accuracy]
        data["FPR"] += [fpr]
        data["f1"] += [f1]
        data["balanced_accuracy"] += [balanced_accuracy]
        data["mcc"] += [mcc]
    data["total_wall_time"] = time.time() - wall_start
    for metric in (
        "recall",
        "precision",
        "accuracy",
        "FPR",
        "f1",
        "balanced_accuracy",
        "mcc",
    ):
        data[metric] = sum(data[metric]) / k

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
    """Identica a 09/10 - vedi li' per i 4 livelli di fallback e il
    significato di "degenerate"."""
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
    result = []
    for row in rows:
        degrees = [column_degree(n) for n in row["selected_names"]]
        result += [
            {
                "C": row["C"],
                "lambda": row["lambda"],
                "n_selected": len(row["selected_names"]),
                "max_degree": max(degrees) if degrees else 1,
                "failed": row["failed"],
                "timed_out": row["timed_out"],
                "total_wall_time": row["total_wall_time"],
                "mcc": row["mcc"][-1] if row["mcc"] else None,
            }
        ]
    return result


def final_fit_and_evaluate_meta(
    base_columns,
    train_raw,
    train_labels,
    test_raw,
    test_labels,
    selected_names_ordered,
    C,
    balanced,
):
    """Fit finale meta-kernel - identica a 09/10 nella struttura (rigioca
    la sequenza esatta di espansioni), con lo stesso fix di scaling per
    colonna applicato round per round durante la selezione: ogni colonna
    ricostruita va scalata con un NUOVO StandardScaler fit sul solo
    train (di questo singolo split esterno, non i k fold interni) prima
    di diventare generatore della colonna successiva - altrimenti il
    refit finale userebbe colonne di scala diversa da quelle viste
    durante la selezione, risultato sbagliato."""
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_generators = scaler.transform(train_raw)
    test_generators = scaler.transform(test_raw)
    generator_names = list(base_columns)

    for name in selected_names_ordered:
        names_full, train_matrix = build_kernel_matrix(
            generator_names, train_generators
        )
        _, test_matrix = build_kernel_matrix(generator_names, test_generators)
        idx = names_full.index(name)

        # La sequenza vincitrice e' scelta sui fold interni di train; una
        # colonna che li' restava finita puo' comunque sforare float64
        # qui, ricostruita sul test esterno (dati mai visti in
        # selezione) - stesso meccanismo del fix in run_svm_selection_meta,
        # ma qui non c'e' un altro combo su cui ripiegare: si tratta il
        # fit finale come non riuscito (None), stesso esito di un Gurobi
        # che non converge entro il tempo limite.
        if not (
            np.isfinite(train_matrix[:, idx]).all()
            and np.isfinite(test_matrix[:, idx]).all()
        ):
            return None

        column_scaler = StandardScaler()
        column_scaler.fit(train_matrix[:, idx : idx + 1])
        try:
            train_col_scaled = column_scaler.transform(train_matrix[:, idx : idx + 1])
            test_col_scaled = column_scaler.transform(test_matrix[:, idx : idx + 1])
        except ValueError:
            return None

        train_generators = np.hstack([train_generators, train_col_scaled])
        test_generators = np.hstack([test_generators, test_col_scaled])
        generator_names = generator_names + [name]

    train_features = train_generators
    test_features = test_generators

    c_vector = per_row_C(train_labels, C, balanced)
    wall_start = time.time()
    model = WarmFold(
        train_features, train_labels, c_vector, time_limit=FINAL_SOLVE_TIME_LIMIT
    )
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


def build_new_algo_result(rows, winner, survivors, fallback, degenerate, final_svm, final_svc, parallel_wall_time):
    degrees = [column_degree(n) for n in winner["selected_names"]]
    n_failed = sum(1 for row in rows if row["failed"])
    n_timed_out = sum(1 for row in rows if row["timed_out"])
    selection_wall_time = sum(row["total_wall_time"] for row in rows)
    trajectory = {
        metric: winner[metric]
        for metric in ("gurobi_times", "wall_times", "objectives", "mcc")
    }
    return {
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
        "winner_trajectory": trajectory,
        "winner_round_diagnostics": winner["round_diagnostics"],
        "winner_column_scale_diagnostics": winner["column_scale_diagnostics"],
        "all_combos": combo_summary(rows),
        "svm": final_svm,
        "svc": final_svc,
    }


def run_outer_fold(
    base_columns,
    raw_features,
    labels,
    outer_train_idx,
    outer_test_idx,
    baseline_fold,
    mean_std_rule,
    depth_rule,
    breadth_rule,
    time_budget,
    n_jobs,
):
    train_raw = raw_features[outer_train_idx]
    train_labels = labels[outer_train_idx]
    test_raw = raw_features[outer_test_idx]
    test_labels = labels[outer_test_idx]

    result = {}
    for balanced in BALANCES:
        variant = "sbilanciata" if balanced else "normale"

        svc_parallel_start = time.time()
        svc_rows = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(run_svc_selection)(
                train_raw, train_labels, K_INNER, C, balanced, time_budget
            )
            for C in Cs
        )
        svc_parallel_wall_time = time.time() - svc_parallel_start
        svc_by_C = {row["C"]: row for row in svc_rows}

        rule_runs = {}
        for algo_name, rule in (
            ("meta_mean_std", mean_std_rule),
            ("meta_depth", depth_rule),
            ("meta_breadth", breadth_rule),
        ):
            parallel_start = time.time()
            rows = Parallel(n_jobs=n_jobs, verbose=10)(
                delayed(run_svm_selection_meta)(
                    base_columns,
                    train_raw,
                    train_labels,
                    K_INNER,
                    C,
                    lambda_value,
                    balanced,
                    rule,
                    time_budget,
                )
                for C in Cs
                for lambda_value in LAMBDAS
            )
            parallel_wall_time = time.time() - parallel_start

            survivors, winner, fallback, degenerate = choose_combo(rows, svc_by_C)

            final_svm = final_fit_and_evaluate_meta(
                base_columns,
                train_raw,
                train_labels,
                test_raw,
                test_labels,
                winner["selected_names"],
                winner["C"],
                balanced,
            )
            final_svc = final_svc_and_evaluate(
                train_raw, train_labels, test_raw, test_labels, winner["C"], balanced
            )

            rule_runs[algo_name] = build_new_algo_result(
                rows,
                winner,
                survivors,
                fallback,
                degenerate,
                final_svm,
                final_svc,
                parallel_wall_time,
            )

        result[variant] = {
            "outer_test_size": len(outer_test_idx),
            "svc_selection_wall_time": sum(row["total_wall_time"] for row in svc_rows),
            "svc_parallel_wall_time": svc_parallel_wall_time,
            # Griglia SVC intera (13 C) - non salvata da 09/10, qui si'
            # (vedi commento in testa al file): riusabile da iterazioni
            # future senza rifare questi 13 fit.
            "svc_grid": svc_rows,
            # Riusata verbatim da 09 (stesso fold esterno, stesso codice
            # deterministico, mai influenzata da questo fix - pool
            # statico grado 2, non genera mai colonne da colonne).
            "classic": baseline_fold[variant]["classic"],
            "meta_mean_std": rule_runs["meta_mean_std"],
            "meta_depth": rule_runs["meta_depth"],
            "meta_breadth": rule_runs["meta_breadth"],
        }

    return result


ALGOS = ("classic", "meta_mean_std", "meta_depth", "meta_breadth")


def main():
    run_wall_start = time.time()
    name = sys.argv[-1]
    mean_std_rule = MeanAndStdGradientSR("mean_and_std")
    depth_rule = DepthGradientSR("depth")
    breadth_rule = BreadthGradientSR("breadth")
    time_budget = TASK_TIME_BUDGET[name]
    n_jobs = N_JOBS

    with open(f"baseline_09_{name}.json") as f:
        baseline = json.load(f)
    # "complete" manca nei json di 09 prodotti prima che quel flag
    # esistesse (cancer, eye - run comunque arrivati in fondo): un run
    # davvero completo ha SEMPRE "summary" popolato (None solo nei
    # checkpoint parziali - vedi 09/main()), condizione affidabile in
    # entrambi i formati.
    if baseline.get("summary") is None:
        raise RuntimeError(
            f"baseline_09_{name}.json non e' un run completo (summary assente)"
            " - serve 'classic' definitivo da 09 prima di lanciare la 11."
        )
    baseline_folds = baseline["outer_folds"]

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))

    if len(baseline_folds) != len(outer_splits):
        raise RuntimeError(
            f"baseline_09_{name}.json ha {len(baseline_folds)} outer fold, attesi {len(outer_splits)}"
            " - dataset o split diversi da 09, il riuso non e' valido."
        )

    print(
        f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, budget {time_budget / 60:.0f} min/task,"
        f" n_jobs={n_jobs}"
        f" (classic riusato da 09, mean_std/depth/breadth ricalcolati su colonne scalate)",
        flush=True,
    )

    config = {
        "solve_time_limit": SOLVE_TIME_LIMIT,
        "final_solve_time_limit": FINAL_SOLVE_TIME_LIMIT,
        "task_time_budget": time_budget,
        "n_jobs": n_jobs,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "cs": Cs,
        "lambdas": LAMBDAS,
        "max_degree_cap": None,
        "column_scaling": True,
        "algos": list(ALGOS),
        "baseline_source": f"baseline_09_{name}.json (09_meta_kernel, solo 'classic' riusato verbatim)",
    }

    # Resume (51_solve_bug): outer folds already saved in the partial
    # checkpoint are reused, a complete run is not repeated.
    outer_results = []
    if os.path.exists(f"scalato_{name}.json"):
        with open(f"scalato_{name}.json") as f:
            previous = json.load(f)
        if previous.get("complete"):
            print("  gia' completo, salto", flush=True)
            return
        outer_results = previous["outer_folds"]
    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        if i < len(outer_results):
            print(f"  outer fold {i + 1}/{K_OUTER} ripreso dal checkpoint", flush=True)
            continue
        print(f"  outer fold {i + 1}/{K_OUTER}...", flush=True)
        outer_results += [
            run_outer_fold(
                base_columns,
                raw_features,
                labels,
                outer_train_idx,
                outer_test_idx,
                baseline_folds[i],
                mean_std_rule,
                depth_rule,
                breadth_rule,
                time_budget,
                n_jobs,
            )
        ]
        with open(f"scalato_{name}.json", "w") as f:
            json.dump(
                {
                    "config": config,
                    "outer_folds": outer_results,
                    "summary": None,
                    "complete": False,
                },
                f,
            )

    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for algo in ALGOS:
            summary[variant][algo] = {}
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
                    r[variant][algo]["svm"][metric]
                    for r in outer_results
                    if r[variant][algo]["svm"] is not None
                ]
                svc_values = [r[variant][algo]["svc"][metric] for r in outer_results]
                summary[variant][algo][f"svm_{metric}_mean"] = (
                    sum(svm_values) / len(svm_values) if svm_values else None
                )
                summary[variant][algo][f"svm_{metric}_std"] = (
                    float(np.std(svm_values)) if svm_values else None
                )
                summary[variant][algo][f"svc_{metric}_mean"] = (
                    sum(svc_values) / len(svc_values) if svc_values else None
                )
                summary[variant][algo][f"svc_{metric}_std"] = (
                    float(np.std(svc_values)) if svc_values else None
                )
            summary[variant][algo]["chosen_combos"] = [
                (r[variant][algo]["chosen_C"], r[variant][algo]["chosen_lambda"])
                for r in outer_results
            ]
            summary[variant][algo]["any_fallback"] = any(
                r[variant][algo]["fallback"] for r in outer_results
            )
            summary[variant][algo]["n_degenerate_outer_folds"] = sum(
                r[variant][algo]["degenerate"] for r in outer_results
            )
            selection_times = [
                r[variant][algo]["selection_wall_time"] for r in outer_results
            ]
            summary[variant][algo]["selection_wall_time_mean"] = sum(
                selection_times
            ) / len(selection_times)
            summary[variant][algo]["selection_wall_time_std"] = float(
                np.std(selection_times)
            )

            degrees = [r[variant][algo]["max_degree"] for r in outer_results]
            summary[variant][algo]["max_degree_mean"] = sum(degrees) / len(degrees)
            summary[variant][algo]["max_degree_std"] = float(np.std(degrees))

            summary[variant][algo]["n_combos_failed_total"] = sum(
                r[variant][algo]["n_combos_failed"] for r in outer_results
            )
            summary[variant][algo]["n_combos_timed_out_total"] = sum(
                r[variant][algo]["n_combos_timed_out"] for r in outer_results
            )

        svc_selection_times = [
            r[variant]["svc_selection_wall_time"] for r in outer_results
        ]
        summary[variant]["svc_selection_wall_time_mean"] = sum(
            svc_selection_times
        ) / len(svc_selection_times)
        summary[variant]["svc_selection_wall_time_std"] = float(
            np.std(svc_selection_times)
        )

    total_run_wall_time = time.time() - run_wall_start
    summary["total_run_wall_time"] = total_run_wall_time

    with open(f"scalato_{name}.json", "w") as f:
        json.dump(
            {
                "config": config,
                "outer_folds": outer_results,
                "summary": summary,
                "complete": True,
            },
            f,
        )

    print(f"FATTO in {total_run_wall_time / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
