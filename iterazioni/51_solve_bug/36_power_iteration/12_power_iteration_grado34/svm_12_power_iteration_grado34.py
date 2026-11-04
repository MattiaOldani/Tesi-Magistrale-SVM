"""Sotto-iterazione 35/12: power iteration a grado 3/4 (versione
tensoriale, vedi prossima_iterazione.typ). Stessa macchina bare di 35/11
(mean_and_std lambda=3, warm_primal, stop a gradiente, niente
screening/rimozione ereditati), ma qui NON esiste ancora un riferimento
bare a grado 3/4 con questo protocollo (03/04 erano fissi a grado 2) -
va calcolato in questo stesso script, per ogni grado, insieme alla
versione power iteration.

Generalizzazione a grado d: il gradiente di un monomio di grado d e' una
forma d-lineare (tensore, non matrice) - T_(i1...id) = sum_t w_t
prod_j x_(t,ij). La power iteration si generalizza contraendo T contro z
su d-1 assi: [T(z,...,z,.)]_k = sum_t w_t (x_t . z)^(d-1) x_tk, cioe'
z_(nuovo) = X^T (w * (X z)^(d-1)) - stesso costo O(m*n) per passo, si
cambia solo l'esponente. K_short = ceil(n_base^(1/d)) (non sqrt fisso -
quello vale solo per d=2, vedi discussione in chat)."""

import json
import math
import os
import pickle
import sys
import time
from collections import Counter
from itertools import combinations_with_replacement

import gurobipy as gp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

N_JOBS = 32  # server ora ha solo 32 core condivisi con altro utente

SOLVE_TIME_LIMIT = 15
DEGREES = [3, 4]
C_FIXED = 1.0
K_VALUES = list(range(2, 11))
BALANCES = [False, True]
RULE_LAMBDA = 3
POWER_ITERATION_STEPS = 20

TASK_TIME_BUDGET = {
    "cancer": 10 * 60,
    "churn": 10 * 60,
    "german": 20 * 60,
    "ionosphere": 10 * 60,
    "sonar": 20 * 60,
}

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
COMMON_METRICS = ["wall_times", "objectives"] + QUALITY_METRICS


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


def build_kernel_spec(base_columns, degree):
    n_base = len(base_columns)
    combos = list(combinations_with_replacement(range(n_base), degree))
    combo_indices = np.array(combos, dtype=np.intp)

    fact_degree = math.factorial(degree)
    coeffs = np.empty(len(combos))
    names = []
    lookup = {}
    for i, combo in enumerate(combos):
        counts = Counter(combo)
        denom = 1
        for c in counts.values():
            denom *= math.factorial(c)
        coeffs[i] = math.sqrt(fact_degree / denom)
        names.append("#".join(
            base_columns[idx].strip() if counts[idx] == 1 else f"{base_columns[idx].strip()}^{counts[idx]}"
            for idx in sorted(counts)
        ))
        lookup[combo] = i

    return {"degree": degree, "names": names, "combo_indices": combo_indices, "coeffs": coeffs, "lookup": lookup}


def build_kernel_matrix(base_features, kernel_spec):
    """Materializza il pool COMPLETO - usata SOLO dal bare (scansione
    esaustiva, per definizione deve guardare ogni candidato). MAI usata
    dal percorso power iteration, vedi build_columns_on_demand."""
    combo_indices = kernel_spec["combo_indices"]
    matrix = np.ones((base_features.shape[0], combo_indices.shape[0]))
    for k in range(combo_indices.shape[1]):
        matrix *= base_features[:, combo_indices[:, k]]
    matrix *= kernel_spec["coeffs"]
    return matrix


def build_columns_on_demand(base_features, kernel_spec, indices):
    """Costruisce SOLO le colonne richieste (indices nel pool), mai il
    pool per intero - usata dal percorso power iteration: costo
    O(m * len(indices)), non O(m * n_candidati). indices puo' essere
    vuoto (nessuna colonna)."""
    if len(indices) == 0:
        return np.empty((base_features.shape[0], 0))
    combo_indices = kernel_spec["combo_indices"][indices]
    coeffs = kernel_spec["coeffs"][indices]
    matrix = np.ones((base_features.shape[0], len(indices)))
    for k in range(combo_indices.shape[1]):
        matrix *= base_features[:, combo_indices[:, k]]
    matrix *= coeffs
    return matrix


def power_iteration_shortlist(X_train, w, n_base, degree, k_short, steps=POWER_ITERATION_STEPS):
    """Generalizzazione tensoriale: z <- X^T(w*(Xz)^(degree-1)), 20 passi."""
    rng = np.random.default_rng(25)
    z = rng.normal(size=n_base)
    z /= np.linalg.norm(z) + 1e-12
    for _ in range(steps):
        Xz = X_train @ z
        Xz_pow = np.sign(Xz) * (np.abs(Xz) ** (degree - 1)) if degree % 2 == 0 else Xz ** (degree - 1)
        z_new = X_train.T @ (w * Xz_pow)
        norm = np.linalg.norm(z_new)
        if norm < 1e-12:
            break
        z = z_new / norm
    order = np.argsort(-np.abs(z))
    return order[:k_short]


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


def _setup(name, kernel_spec, k, C, balanced, build_full_pool):
    """build_full_pool: SOLO True per il bare (scansione esaustiva, deve
    guardare ogni candidato per definizione). False per power iteration -
    non si costruisce MAI il pool completo, solo scaled_by_fold (le
    feature base scalate) - le colonne candidate vengono costruite on
    demand, poche alla volta, dentro _run_cg."""
    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    splits = list(k_fold_splits(n_negative, n_positive, k))

    scaled_by_fold, kernel_matrix_by_fold, c_vector_by_fold = [], [], []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled = scaler.transform(raw_base_features)
        scaled_by_fold += [scaled]
        kernel_matrix_by_fold += [build_kernel_matrix(scaled, kernel_spec) if build_full_pool else None]
        c_vector_by_fold += [per_row_C(labels[train_idx], C, balanced)]
    return labels, splits, scaled_by_fold, kernel_matrix_by_fold, c_vector_by_fold


def _run_cg(name, kernel_spec, k, C, balanced, time_budget, use_power_iteration, n_base, degree):
    labels, splits, scaled_by_fold, kernel_matrix_by_fold, c_vector_by_fold = _setup(
        name, kernel_spec, k, C, balanced, build_full_pool=not use_power_iteration
    )
    kernel_names = kernel_spec["names"]
    n_candidates = len(kernel_names)
    selected = np.zeros(n_candidates, dtype=bool)
    k_short = max(1, math.ceil(n_base ** (1.0 / degree)))

    metrics = ["gurobi_times"] + COMMON_METRICS
    trajectory = {m: [] for m in metrics}
    current_features_by_fold = [scaled_by_fold[i].copy() for i in range(k)]

    warm_folds = [
        WarmFold(current_features_by_fold[i][splits[i][0]], labels[splits[i][0]], c_vector_by_fold[i])
        for i in range(k)
    ]

    failed = False
    timed_out = False
    wall_start = time.time()

    while int(selected.sum()) <= n_candidates:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False
        fold_duals = []
        fold_feature_shortlists = []

        for fold_i, (train_idx, test_idx) in enumerate(splits):
            test_features = current_features_by_fold[fold_i][test_idx]
            test_labels = labels[test_idx]

            warm_fold = warm_folds[fold_i]
            if not warm_fold.ok():
                iteration_failed = True
                break
            weights, bias = warm_fold.weights(), warm_fold.bias()
            objective, gtime = warm_fold.model.ObjVal, warm_fold.model.Runtime
            fold_wall, dual = warm_fold.last_wall_time, warm_fold.dual_multiplier()
            fold_duals.append(dual)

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

            if use_power_iteration:
                fold_train_idx, _ = splits[fold_i]
                X_train = scaled_by_fold[fold_i][fold_train_idx]
                w_fold = labels[fold_train_idx] * dual
                shortlist = power_iteration_shortlist(X_train, w_fold, n_base, degree, k_short)
                fold_feature_shortlists.append(set(shortlist.tolist()))

        if iteration_failed:
            failed = True
            break

        for metric in metrics:
            trajectory[metric] += [sum(iter_metrics[metric]) / k]

        if use_power_iteration:
            feature_union = set()
            for s in fold_feature_shortlists:
                feature_union |= s
            combo_indices = kernel_spec["combo_indices"]
            # AND, non OR: un monomio entra tra i candidati solo se TUTTI i
            # suoi indici sono nell'unione delle shortlist (O(K^d) candidati,
            # come da teoria in prossima_iterazione.typ). Con OR (una feature
            # su d qualsiasi) i candidati esplodevano verso quasi l'intero
            # pool a grado alto, vanificando il vantaggio della power
            # iteration (bug scoperto e sistemato dopo il primo run "fix").
            candidate_mask = np.all(np.isin(combo_indices, list(feature_union)), axis=1)
            candidate_idx = np.where(candidate_mask & ~selected)[0]
            if len(candidate_idx) == 0:
                break
        else:
            candidate_idx = np.where(~selected)[0]

        exact_gradients = []
        for fold_i, (train_idx, _) in enumerate(splits):
            if use_power_iteration:
                # SOLO le colonne candidate, costruite on demand - mai il
                # pool per intero (kernel_matrix_by_fold e' None qui).
                sub_matrix = build_columns_on_demand(
                    scaled_by_fold[fold_i][train_idx], kernel_spec, candidate_idx
                )
            else:
                sub_matrix = kernel_matrix_by_fold[fold_i][train_idx][:, candidate_idx]
            grad = -(labels[train_idx] * fold_duals[fold_i]) @ sub_matrix
            exact_gradients.append(grad)

        score_sub = rule_score(exact_gradients, RULE_LAMBDA)
        min_value = float(score_sub.min())
        if min_value >= 0:
            break

        index = int(candidate_idx[int(score_sub.argmin())])
        selected[index] = True

        for fold_i in range(k):
            if use_power_iteration:
                new_column = build_columns_on_demand(scaled_by_fold[fold_i], kernel_spec, [index])[:, 0]
            else:
                new_column = kernel_matrix_by_fold[fold_i][:, index]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )
            train_idx, _ = splits[fold_i]
            warm_folds[fold_i].add_column(new_column[train_idx])

    total_wall_time = time.time() - wall_start
    data = {"K_fold": k, "C": C, "balanced": balanced, "degree": degree, "use_power_iteration": use_power_iteration}
    if use_power_iteration:
        data["k_short"] = k_short
    data.update(trajectory)
    data["total_wall_time"] = total_wall_time
    data["new_feature_number"] = int(selected.sum())
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_names"] = [kernel_names[i] for i in range(n_candidates) if selected[i]]
    return data


def run_task(task):
    return _run_cg(
        task["name"], task["kernel_spec"], task["k"], task["C"], task["balanced"],
        task["time_budget"], task["use_power_iteration"], task["n_base"], task["degree"],
    )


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
    if os.path.exists(f"power_iteration_grado34_{name}.json"):
        print("  gia' completo, salto", flush=True)
        return

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    n_base = len(base_columns)

    all_results = {}
    for degree in DEGREES:
        print(f"{name}: precalcolo pool grado {degree}...", flush=True)
        kernel_spec = build_kernel_spec(base_columns, degree)
        print(f"{name}: grado {degree}, {len(kernel_spec['names'])} candidati", flush=True)

        tasks = [
            {"name": name, "kernel_spec": kernel_spec, "k": k, "C": C_FIXED, "balanced": balanced,
             "time_budget": time_budget, "use_power_iteration": upi, "n_base": n_base, "degree": degree}
            for k in K_VALUES
            for balanced in BALANCES
            for upi in (False, True)
        ]
        print(f"{name} grado {degree}: {len(tasks)} task", flush=True)
        results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(run_cached)(run_task, task, f"deg{task['degree']}_k{task['k']}_bal{task['balanced']}_pi{task['use_power_iteration']}") for task in tasks)
        all_results[degree] = results

    with open(f"power_iteration_grado34_{name}.json", "w") as f:
        json.dump({"by_degree": all_results, "degrees": DEGREES}, f)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
