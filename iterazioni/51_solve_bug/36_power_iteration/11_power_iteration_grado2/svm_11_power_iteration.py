"""Sotto-iterazione 35/11: selezione dei candidati via power iteration
(vedi prossima_iterazione.typ), grado 2, al posto della scansione
esaustiva del pool ad ogni round. Eredita dalla macchina bare (35/03/04/
06/07/08/09, tutte le leve aggiuntive hanno perso): regola mean_and_std
lambda=3, motore warm_primal per la ricerca, stop a gradiente classico,
nessuno screening/rimozione ereditati (hanno perso in 07/09) - MA qui si
testano DUE varianti proprie: con e senza screening (potrebbe essere
ridondante con lo shortlist di M, o no - verificato qui, non ereditato
da 07 dove il contesto era diverso).

Meccanismo: ogni round, per ciascun fold, si stima la direzione dominante
di M = X^T diag(alpha*y) X SENZA costruirla (power iteration, z_(k+1) =
X^T(w*(Xz_k)), 20 passi, mai piu' di cosi'). Le top-K_short coordinate di
|z| per fold (K_short = ceil(sqrt(n_base))) danno una shortlist di feature
per fold; l'unione sulle K fold da' l'insieme di feature su cui si
formano le coppie candidate (compresa la diagonale). Il gradiente ESATTO
viene poi calcolato SOLO su queste coppie (non su tutto il pool) - stesso
pool completo pre-costruito una volta (a questa scala, grado 2, pool
piccolo, non e' quello il collo di bottiglia che si vuole dimostrare;
qui si valida la QUALITA' della shortlist, la scala per cui il risparmio
diventa dominante e' 35/12 e il kernel variabile).

Confronto: contro la macchina bare (scansione esaustiva, riferimento
riusato da 35/03 mean_and_std_3) - stesso C=1, K=2..10, non nested, due
varianti."""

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
from sklearn.preprocessing import StandardScaler

N_JOBS = 32  # server ora ha solo 32 core condivisi con altro utente

SOLVE_TIME_LIMIT = 15
DEGREE = 2
C_FIXED = 1.0
K_VALUES = list(range(2, 11))
BALANCES = [False, True]
RULE_LAMBDA = 3
POWER_ITERATION_STEPS = 20
USE_SCREENING_OPTIONS = [False, True]
SCREENING_TAU = 0.5  # solo se USE_SCREENING: soglia fissa (vedi analisi 07 - non c'e' una soglia gia' vincente da ereditare, si usa un valore medio della griglia)

TASK_TIME_BUDGET = {
    "cancer": 5 * 60,
    "churn": 5 * 60,
    "german": 15 * 60,
    "ionosphere": 5 * 60,
    "sonar": 15 * 60,
}

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
COMMON_METRICS = ["wall_times", "objectives"] + QUALITY_METRICS

REFERENCE_03 = "../../03_scelta_regola_lambda/{name}/scelta_regola_lambda_{name}.json"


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


def build_kernel_names(base_columns):
    """Solo indici (i,j)/nomi delle coppie candidate - NON i valori. I
    valori si costruiscono on demand (build_columns_on_demand), mai il
    pool per intero: e' proprio quello che la power iteration serve ad
    evitare."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, idx_i, idx_j, scale


def build_columns_on_demand(base_features, idx_i, idx_j, scale, indices):
    if len(indices) == 0:
        return np.empty((base_features.shape[0], 0))
    ii, jj, sc = idx_i[indices], idx_j[indices], scale[indices]
    return sc * base_features[:, ii] * base_features[:, jj]


def power_iteration_shortlist(X_train, w, n_base, k_short, steps=POWER_ITERATION_STEPS):
    """X_train: (n_train, n_base) gia' scalato. w = alpha*y (n_train,).
    Ritorna gli indici delle top-k_short feature per |z|, senza mai
    costruire M = X^T diag(w) X esplicitamente."""
    rng = np.random.default_rng(25)
    z = rng.normal(size=n_base)
    z /= np.linalg.norm(z) + 1e-12
    for _ in range(steps):
        Xz = X_train @ z
        z_new = X_train.T @ (w * Xz)
        norm = np.linalg.norm(z_new)
        if norm < 1e-12:
            break
        z = z_new / norm
    order = np.argsort(-np.abs(z))
    return order[:k_short]


def screening_survivors(matrix, idx_screen, labels_screen, tau):
    x = matrix[idx_screen]
    y = labels_screen.astype(float)
    y_c = y - y.mean()
    x_c = x - x.mean(axis=0)
    num = x_c.T @ y_c
    denom = np.sqrt((x_c ** 2).sum(axis=0) * (y_c ** 2).sum())
    denom[denom == 0] = 1.0
    scores = np.abs(num / denom)
    n_keep = max(1, int(np.ceil(tau * len(scores))))
    return set(np.argsort(-scores)[:n_keep].tolist())


class WarmFold:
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
        return np.array([wi.X for wi in self.w])

    def bias(self):
        return self.b.X

    def dual_multiplier(self):
        return np.array([c.Pi for c in self.constrs])


def rule_score(fold_gradients, lambda_value):
    stacked = np.stack(fold_gradients, axis=0)
    return stacked.mean(axis=0) + lambda_value * stacked.std(axis=0, ddof=1)


def run_svm_power_iteration(task):
    name = task["name"]
    k = task["k"]
    C = task["C"]
    balanced = task["balanced"]
    use_screening = task["use_screening"]
    time_budget = task["time_budget"]

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    n_base = len(base_columns)
    k_short = max(1, math.ceil(math.sqrt(n_base)))

    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))

    splits = list(k_fold_splits(n_negative, n_positive, k))

    kernel_names, idx_i, idx_j, scale = build_kernel_names(base_columns)
    scaled_by_fold = []
    c_vector_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled = scaler.transform(raw_base_features)
        scaled_by_fold += [scaled]
        c_vector_by_fold += [per_row_C(labels[train_idx], C, balanced)]

    n_candidates = len(kernel_names)
    selected = np.zeros(n_candidates, dtype=bool)

    metrics = ["gurobi_times"] + COMMON_METRICS
    trajectory = {m: [] for m in metrics}
    current_features_by_fold = [scaled_by_fold[i].copy() for i in range(k)]

    warm_folds = []
    for i, (train_idx, _) in enumerate(splits):
        warm_folds += [
            WarmFold(current_features_by_fold[i][train_idx], labels[train_idx], c_vector_by_fold[i])
        ]

    failed = False
    timed_out = False
    wall_start = time.time()

    while int(selected.sum()) <= n_candidates:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        fold_gradients = []
        fold_feature_shortlists = []
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(splits):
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
            fold_wall = warm_fold.last_wall_time
            dual = warm_fold.dual_multiplier()

            predictions = np.where(test_features @ weights + bias >= 0, 1, -1)
            recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)

            iter_metrics["gurobi_times"] += [gtime]
            iter_metrics["wall_times"] += [fold_wall]
            iter_metrics["objectives"] += [objective]
            iter_metrics["recall"] += [recall]
            iter_metrics["precision"] += [precision]
            iter_metrics["accuracy"] += [accuracy]
            iter_metrics["FPR"] += [fpr]
            iter_metrics["f1"] += [f1]
            iter_metrics["balanced_accuracy"] += [balanced_accuracy]
            iter_metrics["mcc"] += [mcc]

            fold_train_idx, _ = splits[fold_i]
            X_train = scaled_by_fold[fold_i][fold_train_idx]
            w_fold = labels[fold_train_idx] * dual
            shortlist = power_iteration_shortlist(X_train, w_fold, n_base, k_short)
            fold_feature_shortlists.append(set(shortlist.tolist()))

        if iteration_failed:
            failed = True
            break

        for metric in metrics:
            trajectory[metric] += [sum(iter_metrics[metric]) / k]

        # Unione delle shortlist di feature sui K fold -> candidati: SOLO le
        # coppie con ENTRAMBE le feature nell'unione (AND, non OR - con OR
        # basta una feature shortlistata su due per entrare, il che a grado
        # alto fa esplodere i candidati verso quasi l'intero pool; con AND
        # i candidati restano O(K^2) come da teoria in prossima_iterazione.typ).
        feature_union = set()
        for s in fold_feature_shortlists:
            feature_union |= s
        candidate_mask = np.isin(idx_i, list(feature_union)) & np.isin(idx_j, list(feature_union))
        candidate_idx = np.where(candidate_mask & ~selected)[0]

        if use_screening and len(candidate_idx) > 0:
            # screening sulla shortlist stessa (non su tutto il pool) -
            # colonne costruite on demand, applicato sulle sole righe di
            # training del primo fold, per coerenza con la selezione
            # condivisa.
            train_idx0, _ = splits[0]
            sub_matrix0 = build_columns_on_demand(scaled_by_fold[0], idx_i, idx_j, scale, candidate_idx)
            surv = screening_survivors(sub_matrix0, train_idx0, labels[train_idx0], SCREENING_TAU)
            candidate_idx = candidate_idx[[i for i in range(len(candidate_idx)) if i in surv]]

        if len(candidate_idx) == 0:
            break

        exact_gradients = []
        for fold_i, (train_idx, _) in enumerate(splits):
            dual = warm_folds[fold_i].dual_multiplier()
            sub_matrix = build_columns_on_demand(
                scaled_by_fold[fold_i][train_idx], idx_i, idx_j, scale, candidate_idx
            )
            grad = -(labels[train_idx] * dual) @ sub_matrix
            exact_gradients.append(grad)

        score_sub = rule_score(exact_gradients, RULE_LAMBDA)
        min_value = float(score_sub.min())
        if min_value >= 0:
            break

        index = int(candidate_idx[int(score_sub.argmin())])
        selected[index] = True

        for fold_i in range(k):
            new_column = build_columns_on_demand(scaled_by_fold[fold_i], idx_i, idx_j, scale, [index])[:, 0]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )
            train_idx, _ = splits[fold_i]
            warm_folds[fold_i].add_column(new_column[train_idx])

    total_wall_time = time.time() - wall_start

    data = {"K_fold": k, "C": C, "balanced": balanced, "use_screening": use_screening, "k_short": k_short}
    data.update(trajectory)
    data["total_wall_time"] = total_wall_time
    data["new_feature_number"] = int(selected.sum())
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = [kernel_names[i] for i in range(n_candidates) if selected[i]]

    return data


def load_reference_bare(name):
    path = REFERENCE_03.format(name=name)
    with open(path) as f:
        d = json.load(f)
    return [r for r in d["svm"] if r["rule"] == "mean_and_std" and r["lambda"] == RULE_LAMBDA]


def run_cached(fn, task, key):
    """Resume (51_solve_bug): every finished task is pickled in the dataset
    folder; on restart it is loaded instead of being recomputed."""
    path = f"_ckpt_{key}.pkl"
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    result = fn(task)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(result, f)
    os.replace(path + ".tmp", path)
    return result


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]
    if os.path.exists(f"power_iteration_{name}.json"):
        print("  gia' completo, salto", flush=True)
        return

    print(f"{name}: carico riferimento bare da 35/03...", flush=True)
    bare_reference = load_reference_bare(name)

    tasks = [
        {"name": name, "k": k, "C": C_FIXED, "balanced": balanced, "use_screening": us, "time_budget": time_budget}
        for k in K_VALUES
        for balanced in BALANCES
        for us in USE_SCREENING_OPTIONS
    ]
    print(f"{name}: {len(tasks)} task (K={K_VALUES}, screening={USE_SCREENING_OPTIONS}, balanced={BALANCES})", flush=True)

    results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(run_cached)(run_svm_power_iteration, task, f"k{task['k']}_bal{task['balanced']}_scr{task['use_screening']}") for task in tasks)

    with open(f"power_iteration_{name}.json", "w") as f:
        json.dump({"svm_power_iteration": results, "svm_bare_reference": bare_reference}, f)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
