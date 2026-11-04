import json
import math
import os
import pickle
import sys
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rules import MeanAndStdGradientSR
from sklearn.kernel_approximation import PolynomialCountSketch
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Ventiseiesima iterazione: colma il gap sulla parte a kernel fisso (grado 2)
# della tesi. Finora l'unico confronto onesto (nested CV, vedi 08_nested) era
# SVM (column generation incrementale) vs SVC_KT (kernel trick, grado 2 puro).
# Mancavano due cose, chieste esplicitamente dall'utente prima di questa
# iterazione:
#   1) altri due termini di paragone A GRADO 2 (stesso grado della nostra
#      SVM): una SVC PRIMALE nello STESSO spazio esplicito scelto dalla
#      nostra selezione incrementale (nessun kernel trick, "primale come la
#      nostra" - stesse colonne, solver diverso, analogo a
#      quinto_report/SVM_confronto_solver.py ma dentro il protocollo nested
#      attuale), e una SVC con APPROSSIMAZIONE del kernel (PolynomialCountSketch,
#      Tensor Sketch - approssima il feature map del kernel polinomiale senza
#      mai guardarlo tutto, come noi che non usiamo l'intero pool quadratico
#      ma solo le colonne selezionate);
#   2) come si comporta SVC_KT (kernel trick esatto) e SVC approx a GRADI
#      DIVERSI da 2, tenendo la nostra SVM fissa a grado 2 (questa iterazione
#      non tocca la selezione a grado variabile - quella e' la linea
#      meta-kernel, capitoli/meta_kernel.typ - qui si sposta solo il grado
#      del kernel degli avversari).
#
# Il grado massimo testato per SVC_KT/SVC_approx e' 5: oltre, il kernel
# trick esatto resta comunque economico (mai materializza il feature map),
# ma il rischio di condizionamento numerico cresce (nota gia' in
# CLAUDE.md/09_meta_kernel su instabilita' a gradi alti) - 5 e' il tetto
# concordato con l'utente, ragionevole senza inseguire un bordo mobile.
#
# La SVC primale a spazio esplicito resta invece SOLO a grado 2: e' definita
# come "stesso spazio della nostra SVM", cioe' le colonne base + quelle
# selezionate dalla column generation - un concetto di "altro grado" non ha
# senso qui (lo spazio non e' un kernel a grado fisso, e' il risultato di
# una selezione). L'esplosione combinatoria dell'espansione polinomiale
# completa a gradi >2 (es. sonar, 60 feature base: C(62,3)=37820,
# C(63,4)=595665 monomi) e' esattamente il problema che la column
# generation risolve - materializzarla per un baseline sarebbe fuori scopo.
#
# Tutte le nuove baseline (SVC_KT multi-grado, SVC primale, SVC approx) sono
# SOLO valutazione, mai usate per la selezione: la selezione di (C, lambda)
# per la SVM resta guidata unicamente da SVC_KT grado 2 (stesso criterio di
# 08_nested, coerente con la linea a kernel fisso - la nota "SVC_KT non e'
# piu' baseline" vale solo per la linea meta-kernel, non per questa).
#
# OGNI baseline sceglie il PROPRIO C migliore, non eredita quello della SVM
# (correzione esplicita dell'utente: "voglio vedere come vanno le varie
# macchine, se una ha dei meccanismi che la favoriscono con una certa C si
# tiene quella, non quella della mia SVM" - principio generale del progetto,
# non solo di questa iterazione). Per ogni baseline (SVC primale stesso
# spazio, SVC_KT per ogni grado, SVC approx per ogni grado x multiplier) si
# fa una ricerca ONESTA del C migliore sui K_INNER fold di outer_train (mai
# sul test esterno - stesso principio del nested CV gia' in uso), poi si
# valuta UNA VOLTA su outer_test con quel C. Costo pieno accettato
# esplicitamente dall'utente (niente scorciatoie come C condiviso tra
# multiplier o tra grado/baseline).
#
# Salvato per intero, non solo il vincitore: ogni C testato, per ogni
# baseline, ogni grado (e ogni multiplier per l'approx), per ogni fold
# esterno e variante - incluse le griglie C x lambda della SVM e C di
# SVC_KT grado 2 usate per la selezione (principio "salviamo tutto quello
# che generiamo" - vedi memoria progetto; scartarle come nella prima
# versione di questo script era un errore, corretto qui).

SOLVE_TIME_LIMIT = 15  # secondi, per singolo solve Gurobi
SVC_MAX_ITER = 1_000_000
K_OUTER = 5
K_INNER = 5  # non 8: l'utente ha corretto, il protocollo nested attuale usa 5 fold sia esterni sia interni (08_nested andra' risistemato a 5 interni in un secondo momento, fuori scope qui)
DEGREES = [2, 3, 4, 5]  # grado 2 = confronto gia' noto (08_nested), 3-5 = gap nuovo
APPROX_MULTIPLIERS = [1, 2, 5, 10, 20, 50]  # n_components = multiplier * n_selected (relativo, non assoluto - vedi commento sotto)
APPROX_N_COMPONENTS_CAP = 10_000  # tetto assoluto di sicurezza sul costo (FFT/Tensor Sketch cresce con n_components), documentato come taglio per costo, reversibile
APPROX_RANDOM_STATE = 25  # stesso seed usato per lo shuffle del dataset (load_dataset)

Cs = [10.0 ** (e / 2) for e in range(-6, 7)]  # 0.001 ... 1000, T=13
LAMBDAS = [0, 1, 2, 3]  # stessa griglia finale (quarto giro) di 07
BALANCES = [False, True]

TASK_TIME_BUDGET = {
    "cancer": 5 * 60,
    "churn": 5 * 60,
    "german": 15 * 60,
    "ionosphere": 5 * 60,
    "sonar": 15 * 60,
}

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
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


def metrics_dict(recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc):
    return {
        "recall": recall, "precision": precision, "accuracy": accuracy, "FPR": fpr,
        "f1": f1, "balanced_accuracy": balanced_accuracy, "mcc": mcc,
    }


def record(bucket, weights, bias, objective, gurobi_time, wall_time, test_features, test_labels):
    bucket["gurobi_times"] += [gurobi_time]
    bucket["wall_times"] += [wall_time]

    predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)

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
    primale, l'unico con warm-start in Gurobi) - vedi 07/08 per i dettagli."""

    def __init__(self, train_features, train_labels, c_vector):
        self.train_labels = train_labels

        self.model = gp.Model("SVM_warm")
        self.model.setParam("Threads", 1)
        self.model.setParam("OutputFlag", 0)
        self.model.setParam("Method", 0)
        self.model.setParam("TimeLimit", SOLVE_TIME_LIMIT)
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
            + gp.quicksum(float(c_vector[t]) * self.slack[t] for t in range(len(self.constrs))),
            gp.GRB.MINIMIZE,
        )

        wall_start = time.time()
        self.model.optimize()
        self.last_wall_time = time.time() - wall_start

    def add_column(self, values):
        new_w = self.model.addVar(lb=-gp.GRB.INFINITY, name=f"w{len(self.w)}")
        self.model.setObjective(self.model.getObjective() + 0.5 * new_w * new_w, gp.GRB.MINIMIZE)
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
    """Pool quadratico esplicito (grado 2), candidato della column
    generation - MAI usato come baseline a grado alto (vedi nota in testa
    al file sull'esplosione combinatoria)."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def run_svm_selection(base_columns, raw_base_features, labels, k, C, lambda_value, balanced, rule, time_budget):
    """Column generation incrementale grado 2 (identica a 08_nested), usata
    per la selezione interna di (C, lambda) - questa iterazione non cambia
    come la SVM sceglie le colonne, solo cosa la si confronta dopo."""
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(k_fold_splits(n_negative, n_positive, k))

    kernel_names = None
    scaled_base_by_fold = []
    kernel_matrix_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled = scaler.transform(raw_base_features)
        scaled_base_by_fold += [scaled]
        names, matrix = build_kernel_matrix(base_columns, scaled)
        kernel_names = names
        kernel_matrix_by_fold += [matrix]

    n_candidates = len(kernel_names)
    selected = [0 for _ in range(n_candidates)]

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {"C": C, "lambda": lambda_value, "balanced": balanced}
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]

    warm_folds = []
    for i in range(k):
        train_idx, _ = splits[i]
        train_labels_fold = labels[train_idx]
        c_vector = per_row_C(train_labels_fold, C, balanced)
        warm_folds += [WarmFold(current_features_by_fold[i][train_idx], train_labels_fold, c_vector)]

    added = 0
    failed = False
    timed_out = False
    wall_start = time.time()

    while sum(selected) <= len(selected):
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        fold_gradients = [None] * k
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(splits):
            train_features = current_features_by_fold[fold_i][train_idx]
            test_features = current_features_by_fold[fold_i][test_idx]
            test_labels = labels[test_idx]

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

            train_labels_fold = labels[train_idx]
            gradient = -(train_labels_fold * dual) @ kernel_matrix_by_fold[fold_i][train_idx, :]
            fold_gradients[fold_i] = gradient.tolist()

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
        if min_value >= 0:
            break

        index = gradient.index(min_value)
        while selected[index] == 1 and min_value < 0:
            gradient[index] = 0
            min_value = min(gradient)
            index = gradient.index(min_value)

        if min_value >= 0:
            break

        selected[index] = 1
        added += 1

        for fold_i in range(k):
            new_column = kernel_matrix_by_fold[fold_i][:, index]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )
            train_idx, _ = splits[fold_i]
            warm_folds[fold_i].add_column(new_column[train_idx])

    data["total_wall_time"] = time.time() - wall_start
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = [kernel_names[i] for i in range(len(selected)) if selected[i] == 1]
    return data


def run_svc_selection(raw_base_features, labels, k, C, balanced, time_budget):
    """SVC_KT grado 2, usata SOLO per il giro interno di selezione (C, lambda)
    - criterio invariato rispetto a 08_nested."""

    def quadratic_kernel(X, Y):
        return (X @ Y.T) ** 2

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    data = {"C": C, "balanced": balanced, "recall": [], "precision": [], "accuracy": [],
            "FPR": [], "f1": [], "balanced_accuracy": [], "mcc": []}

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
        model = SVC(kernel=quadratic_kernel, C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)
        model.fit(train_features, train_labels)
        predictions = model.predict(test_features)

        recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)
        data["recall"] += [recall]
        data["precision"] += [precision]
        data["accuracy"] += [accuracy]
        data["FPR"] += [fpr]
        data["f1"] += [f1]
        data["balanced_accuracy"] += [balanced_accuracy]
        data["mcc"] += [mcc]
    data["total_wall_time"] = time.time() - wall_start
    for metric in ("recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"):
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
    survivors = [row for row in svm_rows if survives(row, svc_by_C[row["C"]])]
    if survivors:
        winner = min(survivors, key=lambda row: row["total_wall_time"])
        return survivors, winner, False

    winner = min(svm_rows, key=lambda row: total_distance(row, svc_by_C[row["C"]]))
    return survivors, winner, True


def build_selected_features(base_columns, selected_names, train_raw, test_raw):
    """Spazio esplicito scelto dalla nostra SVM (base scalata + colonne
    quadratiche selezionate) - condiviso dal fit finale SVM e dal baseline
    SVC primale allo stesso spazio."""
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_scaled = scaler.transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    names, train_kernel = build_kernel_matrix(base_columns, train_scaled)
    _, test_kernel = build_kernel_matrix(base_columns, test_scaled)
    name_to_idx = {name: i for i, name in enumerate(names)}
    selected_idx = [name_to_idx[name] for name in selected_names]

    train_features = np.hstack([train_scaled, train_kernel[:, selected_idx]]) if selected_idx else train_scaled
    test_features = np.hstack([test_scaled, test_kernel[:, selected_idx]]) if selected_idx else test_scaled
    return train_features, test_features


def final_fit_and_evaluate(train_features, train_labels, test_features, test_labels, C, balanced):
    """Un singolo QP: le colonne (base + selezionate dal giro interno) sono
    gia' decise - niente column generation, niente warm-start, un solo
    solve su TUTTO outer_train, valutato UNA VOLTA su outer_test."""
    c_vector = per_row_C(train_labels, C, balanced)
    wall_start = time.time()
    model = WarmFold(train_features, train_labels, c_vector)
    wall_time = time.time() - wall_start

    if not model.ok():
        return None

    weights = model.weights()
    bias = model.bias()
    predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)

    result = metrics_dict(recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc)
    result["total_wall_time"] = wall_time
    result["n_features"] = train_features.shape[1]
    return result


def fit_evaluate_svc_primal(train_features, train_labels, test_features, test_labels, C, balanced):
    """SVC "primale come la nostra": kernel lineare esplicito sulle STESSE
    colonne gia' scelte dalla SVM (nessun kernel trick, nessuna differenza
    di spazio) - isola l'effetto del solver (Gurobi primale vs SVC duale)
    a parita' di feature, come SVM_confronto_solver.py in quinto_report ma
    dentro il protocollo nested onesto. Usata sia per la ricerca interna
    del C (su inner train/test di outer_train) sia per la valutazione
    finale (su outer_train/outer_test) - stessa funzione, dati diversi."""
    class_weight = class_weights(train_labels) if balanced else None
    wall_start = time.time()
    model = SVC(kernel="linear", C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)
    model.fit(train_features, train_labels)
    wall_time = time.time() - wall_start

    predictions = model.predict(test_features)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)
    result = metrics_dict(recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc)
    result["total_wall_time"] = wall_time
    result["converged"] = model.fit_status_ == 0
    result["n_features"] = train_features.shape[1]
    return result


def fit_evaluate_svc_kt(train_raw, train_labels, test_raw, test_labels, degree, C, balanced):
    """SVC_KT (kernel trick esatto) a un grado fissato - mai materializza il
    feature map, quindi il grado non ha impatto combinatorio come per lo
    spazio esplicito. Grado 2 replica esattamente 08_nested (stesso seed,
    stesso protocollo); 3-5 sono il gap nuovo. Usata sia per la ricerca
    interna del C sia per la valutazione finale."""
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)
    class_weight = class_weights(train_labels) if balanced else None

    def poly_kernel(X, Y, degree=degree):
        return (X @ Y.T) ** degree

    wall_start = time.time()
    model = SVC(kernel=poly_kernel, C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)
    model.fit(train_scaled, train_labels)
    wall_time = time.time() - wall_start

    predictions = model.predict(test_scaled)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)
    result = metrics_dict(recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc)
    result["total_wall_time"] = wall_time
    result["converged"] = model.fit_status_ == 0
    return result


def fit_evaluate_svc_approx(train_raw, train_labels, test_raw, test_labels, degree, n_components, C, balanced):
    """SVC con approssimazione del kernel polinomiale (PolynomialCountSketch,
    Tensor Sketch) a un grado e una dimensione di sketch fissati - come noi,
    non guarda l'intero kernel/pool, ne approssima il feature map con uno
    sketch RANDOM di dimensione n_components: piu' n_components, meglio
    approssima il kernel esatto (in teoria converge a SVC_KT per
    n_components -> infinito), ma cresce il costo computazionale - stesso
    trade-off qualita'/tempo di un tetto sul beam width, non un errore da
    correggere. Usata sia per la ricerca interna del C sia per la
    valutazione finale."""
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)
    class_weight = class_weights(train_labels) if balanced else None

    sketch = PolynomialCountSketch(degree=degree, n_components=n_components, random_state=APPROX_RANDOM_STATE)
    wall_start = time.time()
    train_sketched = sketch.fit_transform(train_scaled)
    test_sketched = sketch.transform(test_scaled)

    model = SVC(kernel="linear", C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)
    model.fit(train_sketched, train_labels)
    wall_time = time.time() - wall_start

    predictions = model.predict(test_sketched)
    recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)
    result = metrics_dict(recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc)
    result["total_wall_time"] = wall_time
    result["converged"] = model.fit_status_ == 0
    result["n_components"] = n_components
    return result


def _svc_primal_C_task(base_columns, selected_names, train_raw, train_labels, k, balanced, C):
    """Un punto della ricerca interna del C per SVC primale (stesso spazio
    della SVM): media su K_INNER fold di outer_train, mai il test esterno."""
    n_negative = int(np.sum(train_labels == -1))
    n_positive = int(np.sum(train_labels == 1))

    fold_metrics = []
    for inner_train_idx, inner_test_idx in k_fold_splits(n_negative, n_positive, k):
        inner_train_feat, inner_test_feat = build_selected_features(
            base_columns, selected_names, train_raw[inner_train_idx], train_raw[inner_test_idx]
        )
        fold_metrics += [
            fit_evaluate_svc_primal(
                inner_train_feat, train_labels[inner_train_idx],
                inner_test_feat, train_labels[inner_test_idx], C, balanced,
            )
        ]

    mcc_mean = sum(m["mcc"] for m in fold_metrics) / k
    return {"C": C, "fold_metrics": fold_metrics, "mcc_mean": mcc_mean}


def _svc_kt_C_task(train_raw, train_labels, k, degree, balanced, C):
    """Un punto della ricerca interna del C per SVC_KT a un grado fissato."""
    n_negative = int(np.sum(train_labels == -1))
    n_positive = int(np.sum(train_labels == 1))

    fold_metrics = []
    for inner_train_idx, inner_test_idx in k_fold_splits(n_negative, n_positive, k):
        fold_metrics += [
            fit_evaluate_svc_kt(
                train_raw[inner_train_idx], train_labels[inner_train_idx],
                train_raw[inner_test_idx], train_labels[inner_test_idx], degree, C, balanced,
            )
        ]

    mcc_mean = sum(m["mcc"] for m in fold_metrics) / k
    return {"degree": degree, "C": C, "fold_metrics": fold_metrics, "mcc_mean": mcc_mean}


def _svc_approx_C_task(train_raw, train_labels, k, degree, n_components, balanced, C):
    """Un punto della ricerca interna del C per SVC approx a un grado e un
    numero di componenti (n_components) fissati."""
    n_negative = int(np.sum(train_labels == -1))
    n_positive = int(np.sum(train_labels == 1))

    fold_metrics = []
    for inner_train_idx, inner_test_idx in k_fold_splits(n_negative, n_positive, k):
        fold_metrics += [
            fit_evaluate_svc_approx(
                train_raw[inner_train_idx], train_labels[inner_train_idx],
                train_raw[inner_test_idx], train_labels[inner_test_idx],
                degree, n_components, C, balanced,
            )
        ]

    mcc_mean = sum(m["mcc"] for m in fold_metrics) / k
    return {"degree": degree, "n_components": n_components, "C": C, "fold_metrics": fold_metrics, "mcc_mean": mcc_mean}


def search_and_finalize_svc_primal(base_columns, selected_names, train_raw, train_labels, test_raw, test_labels, k, balanced):
    """Ricerca completa del C (13 valori, ognuno mediato su K_INNER fold di
    outer_train) per SVC primale stesso spazio, poi valutazione finale su
    outer_test con il C vincente - MCC medio come criterio di scelta (unica
    metrica scalare, coerente con l'uso di MCC come metrica principale nel
    resto della tesi). Griglia intera salvata, non solo il vincitore."""
    grid = Parallel(n_jobs=32)(
        delayed(_svc_primal_C_task)(base_columns, selected_names, train_raw, train_labels, k, balanced, C)
        for C in Cs
    )
    chosen_C = max(grid, key=lambda row: row["mcc_mean"])["C"]

    train_feat, test_feat = build_selected_features(base_columns, selected_names, train_raw, test_raw)
    final = fit_evaluate_svc_primal(train_feat, train_labels, test_feat, test_labels, chosen_C, balanced)
    return {"C_grid": grid, "chosen_C": chosen_C, "final": final}


def search_and_finalize_svc_kt(train_raw, train_labels, test_raw, test_labels, k, balanced):
    """Ricerca completa del C per SVC_KT, indipendente per ogni grado 2..5
    (ogni grado puo' avere un C ottimo diverso - nessuna parita' forzata col
    C della SVM o tra gradi). Un solo Parallel su tutti i (grado, C), poi
    raggruppato per grado."""
    tasks = [(degree, C) for degree in DEGREES for C in Cs]
    flat = Parallel(n_jobs=32)(
        delayed(_svc_kt_C_task)(train_raw, train_labels, k, degree, balanced, C) for degree, C in tasks
    )

    by_degree = {}
    for degree in DEGREES:
        grid_d = [row for row in flat if row["degree"] == degree]
        chosen_C = max(grid_d, key=lambda row: row["mcc_mean"])["C"]
        final = fit_evaluate_svc_kt(train_raw, train_labels, test_raw, test_labels, degree, chosen_C, balanced)
        by_degree[degree] = {"C_grid": grid_d, "chosen_C": chosen_C, "final": final}

    return by_degree


def search_and_finalize_svc_approx(train_raw, train_labels, test_raw, test_labels, k, balanced, n_selected):
    """Ricerca completa del C per SVC approx, indipendente per ogni
    combinazione (grado, multiplier) - n_components e' relativo a
    n_selected (vedi nota su APPROX_MULTIPLIERS), il C e' scelto onestamente
    per ogni combinazione, nessuna condivisione tra multiplier o gradi
    diversi. Un solo Parallel su tutti i (grado, multiplier, C) - griglia
    piu' grande delle altre due baseline, costo pieno accettato
    esplicitamente dall'utente."""
    tasks = []
    for degree in DEGREES:
        for multiplier in APPROX_MULTIPLIERS:
            n_components = min(max(multiplier * n_selected, 1), APPROX_N_COMPONENTS_CAP)
            for C in Cs:
                tasks += [(degree, multiplier, n_components, C)]

    flat = Parallel(n_jobs=32)(
        delayed(_svc_approx_C_task)(train_raw, train_labels, k, degree, n_components, balanced, C)
        for degree, multiplier, n_components, C in tasks
    )
    for (degree, multiplier, n_components, C), row in zip(tasks, flat):
        row["multiplier"] = multiplier

    by_degree = {}
    for degree in DEGREES:
        by_multiplier = {}
        for multiplier in APPROX_MULTIPLIERS:
            grid_dm = [row for row in flat if row["degree"] == degree and row["multiplier"] == multiplier]
            best = max(grid_dm, key=lambda row: row["mcc_mean"])
            chosen_C = best["C"]
            n_components = best["n_components"]
            final = fit_evaluate_svc_approx(
                train_raw, train_labels, test_raw, test_labels, degree, n_components, chosen_C, balanced
            )
            by_multiplier[multiplier] = {
                "C_grid": grid_dm, "chosen_C": chosen_C, "n_components": n_components, "final": final,
            }
        by_degree[degree] = by_multiplier

    return by_degree


def run_outer_fold(base_columns, raw_features, labels, outer_train_idx, outer_test_idx, rule, time_budget):
    train_raw = raw_features[outer_train_idx]
    train_labels = labels[outer_train_idx]
    test_raw = raw_features[outer_test_idx]
    test_labels = labels[outer_test_idx]

    result = {}
    for balanced in BALANCES:
        variant = "sbilanciata" if balanced else "normale"

        svc_rows = Parallel(n_jobs=32)(
            delayed(run_svc_selection)(train_raw, train_labels, K_INNER, C, balanced, time_budget)
            for C in Cs
        )
        svc_by_C = {row["C"]: row for row in svc_rows}

        svm_rows = Parallel(n_jobs=32)(
            delayed(run_svm_selection)(
                base_columns, train_raw, train_labels, K_INNER, C, lambda_value, balanced, rule, time_budget
            )
            for C in Cs
            for lambda_value in LAMBDAS
        )

        survivors, winner, fallback = choose_combo(svm_rows, svc_by_C)
        svm_chosen_C = winner["C"]
        n_selected = len(winner["selected_names"])

        train_svm_features, test_svm_features = build_selected_features(
            base_columns, winner["selected_names"], train_raw, test_raw
        )
        final_svm = final_fit_and_evaluate(
            train_svm_features, train_labels, test_svm_features, test_labels, svm_chosen_C, balanced
        )

        # Ognuna delle tre baseline sceglie il proprio C migliore (ricerca
        # onesta su outer_train, mai sul test) - nessuna eredita svm_chosen_C.
        svc_primal_result = search_and_finalize_svc_primal(
            base_columns, winner["selected_names"], train_raw, train_labels, test_raw, test_labels, K_INNER, balanced
        )
        svc_kt_result = search_and_finalize_svc_kt(
            train_raw, train_labels, test_raw, test_labels, K_INNER, balanced
        )
        svc_approx_result = search_and_finalize_svc_approx(
            train_raw, train_labels, test_raw, test_labels, K_INNER, balanced, n_selected
        )

        result[variant] = {
            "svm_chosen_C": svm_chosen_C,
            "svm_chosen_lambda": winner["lambda"],
            "n_survivors": len(survivors),
            "n_combos": len(svm_rows),
            "fallback": fallback,
            "n_selected_features": n_selected,
            "outer_test_size": len(outer_test_idx),
            "svm_selection_grid": svm_rows,
            "svc_kt_deg2_selection_grid": svc_rows,
            "svm": final_svm,
            "svc_primal_same_space": svc_primal_result,
            "svc_kt_by_degree": svc_kt_result,
            "svc_approx_by_degree": svc_approx_result,
        }

    return result


def main():
    name = sys.argv[-1]
    rule = MeanAndStdGradientSR("mean_and_std")
    time_budget = TASK_TIME_BUDGET[name]

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))

    print(f"{name}: {K_OUTER} fold esterni, {K_INNER} fold interni, gradi {DEGREES}, budget {time_budget/60:.0f} min/task", flush=True)

    # Resume (51_solve_bug): the final json is written only at the end, so
    # its presence means the dataset is done; each finished outer fold is
    # pickled (int keys survive, unlike a json round trip) and reused.
    if os.path.exists(f"baseline_kernel_fisso_{name}.json"):
        print("  gia' completo, salto", flush=True)
        return
    outer_results = []
    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        ckpt = f"_ckpt_outer_{i}.pkl"
        if os.path.exists(ckpt):
            print(f"  outer fold {i+1}/{K_OUTER} ripreso dal checkpoint", flush=True)
            with open(ckpt, "rb") as f:
                outer_results += [pickle.load(f)]
            continue
        print(f"  outer fold {i+1}/{K_OUTER}...", flush=True)
        outer_results += [
            run_outer_fold(base_columns, raw_features, labels, outer_train_idx, outer_test_idx, rule, time_budget)
        ]
        with open(ckpt + ".tmp", "wb") as f:
            pickle.dump(outer_results[-1], f)
        os.replace(ckpt + ".tmp", ckpt)

    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for metric in ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc", "total_wall_time"]:
            svm_values = [r[variant]["svm"][metric] for r in outer_results if r[variant]["svm"] is not None]
            svc_primal_values = [r[variant]["svc_primal_same_space"]["final"][metric] for r in outer_results]
            summary[variant][f"svm_{metric}_mean"] = sum(svm_values) / len(svm_values) if svm_values else None
            summary[variant][f"svm_{metric}_std"] = float(np.std(svm_values)) if svm_values else None
            summary[variant][f"svc_primal_{metric}_mean"] = sum(svc_primal_values) / len(svc_primal_values)
            summary[variant][f"svc_primal_{metric}_std"] = float(np.std(svc_primal_values))
            for degree in DEGREES:
                kt_values = [r[variant]["svc_kt_by_degree"][degree]["final"][metric] for r in outer_results]
                summary[variant][f"svc_kt_deg{degree}_{metric}_mean"] = sum(kt_values) / len(kt_values)
                summary[variant][f"svc_kt_deg{degree}_{metric}_std"] = float(np.std(kt_values))
                for multiplier in APPROX_MULTIPLIERS:
                    approx_values = [
                        r[variant]["svc_approx_by_degree"][degree][multiplier]["final"][metric]
                        for r in outer_results
                    ]
                    key = f"svc_approx_deg{degree}_x{multiplier}_{metric}"
                    summary[variant][f"{key}_mean"] = sum(approx_values) / len(approx_values)
                    summary[variant][f"{key}_std"] = float(np.std(approx_values))
        summary[variant]["svm_chosen_combos"] = [
            (r[variant]["svm_chosen_C"], r[variant]["svm_chosen_lambda"]) for r in outer_results
        ]
        summary[variant]["svc_primal_chosen_Cs"] = [
            r[variant]["svc_primal_same_space"]["chosen_C"] for r in outer_results
        ]
        summary[variant]["svc_kt_chosen_Cs_by_degree"] = {
            degree: [r[variant]["svc_kt_by_degree"][degree]["chosen_C"] for r in outer_results]
            for degree in DEGREES
        }
        summary[variant]["svc_approx_chosen_Cs_by_degree_multiplier"] = {
            degree: {
                multiplier: [
                    r[variant]["svc_approx_by_degree"][degree][multiplier]["chosen_C"] for r in outer_results
                ]
                for multiplier in APPROX_MULTIPLIERS
            }
            for degree in DEGREES
        }
        summary[variant]["any_fallback"] = any(r[variant]["fallback"] for r in outer_results)
        summary[variant]["n_selected_features_by_fold"] = [
            r[variant]["n_selected_features"] for r in outer_results
        ]

    with open(f"baseline_kernel_fisso_{name}.json", "w") as f:
        json.dump(
            {
                "outer_folds": outer_results,
                "summary": summary,
                "degrees": DEGREES,
                "approx_multipliers": APPROX_MULTIPLIERS,
                "approx_n_components_cap": APPROX_N_COMPONENTS_CAP,
            },
            f,
        )

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
