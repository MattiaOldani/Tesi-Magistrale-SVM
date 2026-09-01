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

# Sesta iterazione, seconda meta': il confronto statistico di
# 05_selezione_regole_motori aveva ridotto la combinatoria a 3 regole e 2
# motori; il primo giro di stima di C su quei 3x2 (vedi analisi.typ) ha
# permesso di scegliere anche l'ULTIMA coppia regola/motore - la SVM finale
# ne avra' solo una:
#   - motore: warm_primal, non svc_linear. Su qualita' pareggiavano (05,
#     recall/f1 sempre 28/28 pareggi) e sul tempo erano competitivi, ma
#     svc_linear fallisce sistematicamente (guardia SIGALRM/max_iter) a C
#     alta su german E churn - non solo su german come si pensava all'inizio
#     (vedi analisi.typ di questa iterazione). warm_primal non ha mai
#     prodotto un NaN su nessun dataset/C: e' la scelta "robusta" per una
#     macchina definitiva unica, anche se non sempre la piu' veloce
#     (piu' lenta di svc_linear su sonar).
#   - regola: mean_and_std con lambda=2, la piu' vincente nel ranking
#     Wilcoxon di 05 (14/14 vittorie su f1).
# solve_svc_linear/SIGALRM (motore alternativo) rimossi: non servono piu',
# nessun engine "svc" resta nel loop di run_svm. SVC(kernel="linear") non
# serve piu' nemmeno come import indiretto - resta solo per run_svc
# (SVC_KT, il riferimento, kernel quadratico, sempre presente).
#
# C: la griglia si allarga da T=7 a T=13 (mezza decade invece di una intera,
# 1e-3...1e3) visto che il costo per dataset e' sceso di 6x (1 regola x 1
# motore invece di 3x2) - si puo' spendere il budget risparmiato in
# risoluzione sulla C piuttosto che in piu' regole/motori, ora che quella
# scelta e' chiusa. Stesse 2 varianti di C di prima (normale/sbilanciata),
# stessa formula di bilanciamento, stessa applicata sia ai motori SVM sia
# alla SVC_KT di riferimento.
#
# Totale per dataset: 1 regola x 1 motore x 8 K-fold x 13 C x 2 varianti =
# 208 task SVM, + 8 K-fold x 13 C x 2 varianti = 208 run SVC_KT di
# riferimento (in meno della meta' del giro precedente, nonostante la C piu'
# fitta).
#
# Metriche: aggiunte balanced_accuracy e MCC (Matthews) rispetto al primo
# giro - piu' robuste di f1 da sola sui dataset molto sbilanciati (richiesta
# esplicita, non rimandata a un'iterazione successiva). Il resto (nested CV
# / holdout finale, K-fold ripetuto multi-seed) resta rimandato.

SOLVE_TIME_LIMIT = 15  # secondi, per singolo solve (non per l'intero task)
SVC_MAX_ITER = 1_000_000

# Ereditato cosi' com'e' da TASK_TIME_BUDGET di 04_confronto_SVM_motore_SVC
# (stesso ordine di grandezza di run: CG loop su max ~1830 candidati) - da
# rivedere se con C estremi (1e-3 o 1e3) qualche task lo sfora sistematicamente.
TASK_TIME_BUDGET = {
    "cancer": 5 * 60,
    "churn": 5 * 60,
    "german": 15 * 60,
    "ionosphere": 5 * 60,
    "sonar": 15 * 60,
}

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

ENGINES = {"warm_primal": {"kind": "warm"}}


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
    """{+1: peso, -1: peso} secondo la stessa formula di sklearn
    class_weight="balanced" (n_samples / (n_classes * n_samples_per_class))
    - usata sia per pesare le righe nell'obiettivo primale (Gurobi) sia
    passata esplicitamente a SVC, cosi' le due formulazioni usano
    esattamente gli stessi C+/C-, non solo "equivalenti"."""
    n = len(labels)
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == -1))
    return {1: n / (2 * n_pos), -1: n / (2 * n_neg)}


def per_row_C(train_labels, C, balanced):
    """Vettore C_t per ogni riga di training - C costante se `balanced` e'
    False, altrimenti C*peso_classe(label_t)."""
    if not balanced:
        return np.full(len(train_labels), float(C))
    weights = class_weights(train_labels)
    return np.array([C * weights[label] for label in train_labels])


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

    # specificity = TN/(TN+FP) = 1-fpr; balanced_accuracy media recall e
    # specificity, quindi pesa le due classi allo stesso modo indipendente
    # dalla loro numerosita' - meno ottimista di accuracy sugli sbilanciati
    # (dove predire sempre la classe maggioritaria da' gia' accuracy alta).
    balanced_accuracy = (recall + (1 - fpr)) / 2

    # MCC (Matthews): coefficiente di correlazione tra predizione e verita',
    # in [-1, 1] (0 = casuale) - usa tutte e 4 le celle della confusion
    # matrix in un colpo solo, a differenza di f1 che ignora TN. Denominatore
    # 0 solo se una riga o colonna della confusion matrix e' interamente
    # vuota (es. il modello predice sempre la stessa classe): MCC non e'
    # definito li', 0 e' la convenzione standard (nessuna correlazione
    # rilevabile).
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
    """Modello Gurobi persistente per un fold, Method=0 (simplesso
    primale, l'unico con warm-start in Gurobi). Una nuova colonna
    candidata viene aggiunta come variabile extra via chgCoeff sui
    vincoli esistenti invece di ricostruire il modello, cosi' la base
    resta primale-ammissibile e il re-optimize dopo add_column() e' un
    vero warm start. self.w viene ESTESO in add_column, in accordo con
    current_features_by_fold di run_svm (le nuove colonne sono aggiunte in
    coda, non in testa) - i due devono restare nello stesso ordine perche'
    il vettore dei pesi corrisponda alla matrice delle feature.

    Il vettore c_vector (C_t per ogni riga di training - vedi per_row_C)
    e' fissato una volta all'inizializzazione: pesa lo slack di ogni riga
    nell'obiettivo, non cambia aggiungendo colonne."""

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
    """base_features: (n_rows, n_base), gia' scalate per il fold a cui
    appartiene. Ritorna (names, matrix) con matrix (n_rows, n_candidates),
    colonne in ordine fisso i<=j su base_columns - stesso ordine per ogni
    fold, cosi' l'indice di un candidato indica sempre la stessa coppia di
    feature anche se i valori cambiano fold per fold."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix


def run_svm(configuration):
    name = configuration["name"]
    k = configuration["k"]
    rule = configuration["rule"]
    lambda_value = configuration.get("lambda")
    engine = configuration["engine"]
    C = configuration["C"]
    balanced = configuration["balanced"]
    spec = ENGINES[engine]

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    n_features = len(base_columns)

    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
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

    n_candidates = len(kernel_names)  # type: ignore
    selected = [0 for _ in range(n_candidates)]

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {
        "K_fold": k,
        "engine": engine,
        "rule": rule.get_description(),
        "lambda": lambda_value,
        "C": C,
        "balanced": balanced,
        "feature_initial_number": n_features,
        "kernel_dimension": n_candidates,
        "dataset_dimension": len(dataset),
    }
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]

    warm_folds = None
    if spec["kind"] == "warm":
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

    added = 0
    failed = False
    timed_out = False
    wall_start = time.time()

    while sum(selected) <= len(selected):
        if time.time() - wall_start > TASK_TIME_BUDGET[name]:
            timed_out = True
            break

        fold_gradients = [None] * k
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(splits):
            train_features = current_features_by_fold[fold_i][train_idx]
            train_labels = labels[train_idx]
            test_features = current_features_by_fold[fold_i][test_idx]
            test_labels = labels[test_idx]

            warm_fold = warm_folds[fold_i]  # type: ignore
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

            gradient = (
                -(train_labels * dual) @ kernel_matrix_by_fold[fold_i][train_idx, :]
            )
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

            if spec["kind"] == "warm":
                train_idx, _ = splits[fold_i]
                warm_folds[fold_i].add_column(new_column[train_idx])  # type: ignore
    wall_time = time.time() - wall_start

    data["total_wall_time"] = wall_time
    data["new_feature_number"] = added
    data["final_feature_number"] = n_features + added
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["failed_at_added"] = added if (failed or timed_out) else None
    data["selected"] = [i + 1 for i in range(len(selected)) if selected[i] == 1]
    data["selected_names"] = [
        kernel_names[i]  # type: ignore
        for i in range(len(selected))
        if selected[i] == 1  # type: ignore
    ]

    return data


def run_svc(configuration):
    """SVC_KT: SVC con vero kernel quadratico, nessuna selezione
    incrementale - riferimento fisso, stessa C (e stesso bilanciamento)
    dei motori SVM per lo stesso (K, C, balanced), altrimenti il
    confronto non sarebbe a parita' di condizioni."""
    name = configuration["name"]
    k = configuration["k"]
    C = configuration["C"]
    balanced = configuration["balanced"]

    def quadratic_kernel(X, Y):
        return (X @ Y.T) ** 2

    dataset = load_dataset(name)
    columns = dataset.columns.values
    labels = dataset[columns[-1]].to_numpy()
    features = dataset[columns[:-1]].to_numpy(dtype=float)

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    data = {
        "K_fold": k,
        "C": C,
        "balanced": balanced,
        "recall": [],
        "precision": [],
        "accuracy": [],
        "FPR": [],
        "f1": [],
        "balanced_accuracy": [],
        "mcc": [],
        "converged": [],
    }

    wall_start = time.time()
    for train_idx, test_idx in k_fold_splits(n_negative, n_positive, k):
        train_features = features[train_idx]
        train_labels = labels[train_idx]
        test_features = features[test_idx]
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
        data["converged"] += [model.fit_status_ == 0]
    wall_time = time.time() - wall_start

    data["total_wall_time"] = wall_time
    for metric in ("recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"):
        data[metric] = sum(data[metric]) / k

    return data


def main():
    name = sys.argv[-1]
    ks = list(range(10, 2, -1))
    # mezza decade invece di una intera (T=13 invece di T=7): il costo per
    # dataset e' sceso di 6x (1 regola x 1 motore invece di 3x2), il budget
    # risparmiato va in risoluzione sulla C.
    Cs = [10.0 ** (e / 2) for e in range(-6, 7)]  # 0.001 ... 1000, T=13
    balances = [False, True]

    print("time_budget per dataset (minuti):", flush=True)
    for dataset_name, budget in TASK_TIME_BUDGET.items():
        marker = " <-- questo run" if dataset_name == name else ""
        print(f"  {dataset_name}: {budget / 60:.0f} min{marker}", flush=True)

    svm_tasks = [
        {
            "name": name,
            "k": k,
            "rule": MeanAndStdGradientSR("mean_and_std"),
            "lambda": 2,
            "engine": engine,
            "C": C,
            "balanced": balanced,
        }
        for k in ks
        for C in Cs
        for balanced in balances
        for engine in ENGINES
    ]

    svc_tasks = [
        {"name": name, "k": k, "C": C, "balanced": balanced}
        for k in ks
        for C in Cs
        for balanced in balances
    ]

    svm_results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_svm)(task) for task in svm_tasks
    )
    svc_results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_svc)(task) for task in svc_tasks
    )

    results = {"svm": svm_results, "svc": svc_results}

    with open(f"stima_C_{name}.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
