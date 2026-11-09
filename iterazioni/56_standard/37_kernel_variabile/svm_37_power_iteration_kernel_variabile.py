"""37: power iteration sul kernel variabile (versione rettangolare/SVD,
vedi prossima_iterazione.typ sezione "Generalizzazione a grado alto").

Nel kernel variabile il pool a fase g (grado g>=3) e' base(n) x
sopravvissuti-fase-precedente(B) - una matrice RETTANGOLARE, non
quadrata come nel kernel fisso. Qui si applica l'"orthogonal iteration"
(power iteration bipartita): si alternano due vettori u (su base, n-dim)
e v (su sopravvissuti, B-dim), ciascun passo un prodotto matrice-vettore
in forma fattorizzata (mai la matrice n x B esplicita):
    u <- X_base^T (w * (Y_sopravv v))     costo O(m*(n+B))
    v <- Y_sopravv^T (w * (X_base u))     costo O(m*(n+B))
20 cicli (stesso c di 36/11-12). Shortlist: top-K1=ceil(sqrt(n_base)) su
|u|, top-K2=ceil(sqrt(B)) su |v| (min 1, mai piu' di B). Candidati esatti
= cross K1 x K2 (AND naturale - le due shortlist sono insiemi diversi
per costruzione, base vs sopravvissuti, nessuna ambiguita' OR/AND come
nel caso "stesso insieme" del kernel fisso).

A grado 2 (base x base, insieme unico) si riusa invece la power
iteration a singolo autovettore di 36/11 (z <- X^T(w*(Xz))), shortlist
K=ceil(sqrt(n_base)), candidati = combinazioni AND tra la shortlist.

Struttura a fasi identica a 35/10-14 (ExhaustiveSearch pura: nessun
filtro/beam/screening/stopping sommato sopra - isolare SOLO il
contributo della power iteration), K=2..10 non nested, C=1, due
varianti, motore nuovo della 14. Bare e PI calcolati nello STESSO
script (stesso protocollo, stesso run) per un confronto di velocita'
diretto e onesto - non contro la baseline nested vecchia (quella,
"meta_exhaustive" da 24_rimozione_colonne, resta solo come riferimento
di QUALITA' assoluta, embeddata cosi' com'e', non ricalcolata).

Limite onesto (dal documento): la power iteration da' una shortlist, non
l'argmin esatto garantito - specialmente qui, dove la direzione dominante
puo' mescolare basi/sopravvissuti da coppie diverse se non c'e' un
singolo valore singolare dominante netto."""

import json
import math
import os
import sys
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

N_JOBS = int(os.environ.get("N_JOBS", "32"))  # aggiornato a runtime in base al carico server (soglie in task_motore.typ)

MAX_DEGREE = 10
C_FIXED = 1.0
K_VALUES = list(range(2, 11))
BALANCES = [False, True]
RULE_LAMBDA = 3
POWER_ITERATION_STEPS = 20

TASK_TIME_BUDGET = {"churn": 30 * 60, "orange": 30 * 60}

BASELINE_JSON = "../../24_rimozione_colonne/{name}/final_{name}_motore_migliore.json"

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
COMMON_METRICS = ["wall_times", "objectives"] + QUALITY_METRICS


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

    denom = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    mcc = ((TP * TN) - (FP * FN)) / denom if denom else 0

    return recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc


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
    """Pool completo grado 2 (base x base) - SOLO per il bare."""
    idx_i, idx_j = np.triu_indices(len(base_columns))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    matrix = scale * base_features[:, idx_i] * base_features[:, idx_j]
    names = [
        f"{base_columns[i].strip()}#{base_columns[j].strip()}"
        for i, j in zip(idx_i.tolist(), idx_j.tolist())
    ]
    return names, matrix, idx_i, idx_j


def build_cross_kernel_matrix(names_a, values_a, names_b, values_b):
    """Pool completo base x sopravvissuti - SOLO per il bare."""
    n_a, n_b = len(names_a), len(names_b)
    names = [
        f"{names_a[i].strip()}#{names_b[j].strip()}" for i in range(n_a) for j in range(n_b)
    ]
    matrix = math.sqrt(2) * (values_a[:, :, None] * values_b[:, None, :]).reshape(
        values_a.shape[0], n_a * n_b
    )
    return names, matrix


def build_pairs_on_demand_degree2(base_features, idx_i, idx_j):
    """Costruisce SOLO le colonne (i,j) richieste del pool base x base
    (triu, i<=j) - mai il pool per intero. idx_i/idx_j sono array di pari
    lunghezza, gia' filtrati sui candidati voluti."""
    if len(idx_i) == 0:
        return np.empty((base_features.shape[0], 0))
    scale = np.where(idx_i == idx_j, 1.0, math.sqrt(2))
    return scale * base_features[:, idx_i] * base_features[:, idx_j]


def build_pairs_on_demand_cross(base_features, survivor_values, idx_i, idx_j):
    """Costruisce SOLO le colonne (i,j) richieste del pool base x
    sopravvissuti (bipartito, nessuna diagonale) - mai il pool per
    intero. idx_i indicizza base_features, idx_j indicizza
    survivor_values."""
    if len(idx_i) == 0:
        return np.empty((base_features.shape[0], 0))
    return math.sqrt(2) * base_features[:, idx_i] * survivor_values[:, idx_j]


def column_degree(name):
    return name.count("#") + 1


def scale_column(column, train_idx):
    scaler = StandardScaler()
    scaler.fit(column[train_idx].reshape(-1, 1))
    return scaler.transform(column.reshape(-1, 1)).flatten()


def power_iteration_single(X_train, w, k_short, steps=POWER_ITERATION_STEPS):
    """Grado 2: singolo autovettore dominante su un insieme unico (base),
    identica a 36/11. z <- X^T(w*(Xz))."""
    n = X_train.shape[1]
    rng = np.random.default_rng(25)
    z = rng.normal(size=n)
    z /= np.linalg.norm(z) + 1e-12
    for _ in range(steps):
        Xz = X_train @ z
        z_new = X_train.T @ (w * Xz)
        norm = np.linalg.norm(z_new)
        if norm < 1e-12:
            break
        z = z_new / norm
    return np.argsort(-np.abs(z))[:k_short]


def power_iteration_bipartite(X_base_train, Y_surv_train, w, k1_short, k2_short, steps=POWER_ITERATION_STEPS):
    """Grado >=3: vettori singolari dominanti (sinistro su base, destro
    su sopravvissuti) della matrice implicita G = -X_base^T diag(w)
    Y_surv (n x B), MAI materializzata - solo prodotti matrice-vettore
    fattorizzati (vedi prossima_iterazione.typ, sezione rettangolare).
    Alternanza u/v (orthogonal iteration), `steps` cicli completi."""
    n, B = X_base_train.shape[1], Y_surv_train.shape[1]
    rng = np.random.default_rng(25)
    v = rng.normal(size=B)
    v /= np.linalg.norm(v) + 1e-12
    u = np.zeros(n)
    for _ in range(steps):
        Yv = Y_surv_train @ v
        u_new = X_base_train.T @ (w * Yv)
        norm_u = np.linalg.norm(u_new)
        if norm_u < 1e-12:
            break
        u = u_new / norm_u

        Xu = X_base_train @ u
        v_new = Y_surv_train.T @ (w * Xu)
        norm_v = np.linalg.norm(v_new)
        if norm_v < 1e-12:
            break
        v = v_new / norm_v

    base_shortlist = np.argsort(-np.abs(u))[:k1_short]
    surv_shortlist = np.argsort(-np.abs(v))[:k2_short]
    return base_shortlist, surv_shortlist


def run_svm_selection_kernel_variabile(base_columns, raw_base_features, labels, k, C, balanced,
                                        use_power_iteration, time_budget, log_tag=""):
    full_start = time.time()  # 56: tempo completo, dall'ingresso (pool e primo solve compresi)
    n_base = len(base_columns)
    splits = list(k_fold_splits(int(np.sum(labels == -1)), int(np.sum(labels == 1)), k))
    k1_short = max(1, math.ceil(math.sqrt(n_base)))

    scaled_base_by_fold = []
    for train_idx, _ in splits:
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_idx])
        scaled_base_by_fold += [scaler.transform(raw_base_features)]

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {"K_fold": k, "C": C, "balanced": balanced, "use_power_iteration": use_power_iteration}
    if use_power_iteration:
        data["k1_short"] = k1_short
    for metric in metrics:
        data[metric] = []

    current_features_by_fold = [scaled_base_by_fold[i].copy() for i in range(k)]
    degree1_names = list(base_columns)
    degree1_values_by_fold = [scaled_base_by_fold[i] for i in range(k)]

    selected_names = set()
    selected_order = []
    layer_diagnostics = []

    warm_folds = []
    for i in range(k):
        train_idx, _ = splits[i]
        train_labels_fold = labels[train_idx]
        c_vector = per_row_C(train_labels_fold, C, balanced)
        warm_folds += [WarmFold(current_features_by_fold[i][train_idx], train_labels_fold, c_vector)]

    failed = False
    timed_out = False
    stopped_by_degree_cap = False
    wall_start = time.time()
    degree = 2
    prev_layer_selected_names = None
    prev_layer_selected_values_by_fold = None

    while True:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        if degree == 2:
            names_full = idx_i = idx_j = None
            full_matrix_by_fold = [None] * k
            if not use_power_iteration:
                for fold_i in range(k):
                    names_full, full_matrix_by_fold[fold_i], idx_i, idx_j = build_kernel_matrix(
                        degree1_names, degree1_values_by_fold[fold_i]
                    )
            else:
                _, _, idx_i, idx_j = build_kernel_matrix(degree1_names, degree1_values_by_fold[0])
                names_full = [
                    f"{degree1_names[i].strip()}#{degree1_names[j].strip()}"
                    for i, j in zip(idx_i.tolist(), idx_j.tolist())
                ]
            n_candidates_layer = len(names_full)
        else:
            survivor_names = prev_layer_selected_names
            B = len(survivor_names)
            names_full = [
                f"{degree1_names[i].strip()}#{survivor_names[j].strip()}"
                for i in range(n_base) for j in range(B)
            ]
            n_candidates_layer = len(names_full)
            full_matrix_by_fold = [None] * k
            if not use_power_iteration:
                for fold_i in range(k):
                    _, full_matrix_by_fold[fold_i] = build_cross_kernel_matrix(
                        degree1_names, degree1_values_by_fold[fold_i],
                        survivor_names, prev_layer_selected_values_by_fold[fold_i],
                    )

        layer_wall_start = time.time()
        n_selected_this_layer = 0
        pair_to_position = {name: pos for pos, name in enumerate(names_full)}

        while True:
            if n_candidates_layer == 0:
                break
            if time.time() - wall_start > time_budget:
                timed_out = True
                break

            fold_gradients = [None] * k
            fold_candidate_pairs = None  # lista di (i,j) comune a tutti i fold in questo round
            iter_metrics = {metric: [] for metric in metrics}
            iteration_failed = False

            # --- shortlist (solo PI) calcolata una volta per round, prima
            # del giro sui fold, unendo le shortlist di ciascun fold ---
            base_union, surv_union = set(), set()
            duals_by_fold = [None] * k
            if use_power_iteration:
                for fold_i, (train_idx, _) in enumerate(splits):
                    warm_fold = warm_folds[fold_i]
                    if not warm_fold.ok():
                        iteration_failed = True
                        break
                    dual = warm_fold.dual_multiplier()
                    duals_by_fold[fold_i] = dual
                    w_fold = labels[train_idx] * dual
                    X_base_train = degree1_values_by_fold[fold_i][train_idx]
                    if degree == 2:
                        shortlist = power_iteration_single(X_base_train, w_fold, k1_short)
                        base_union |= set(shortlist.tolist())
                    else:
                        Y_surv_train = prev_layer_selected_values_by_fold[fold_i][train_idx]
                        B = Y_surv_train.shape[1]
                        k2_short = max(1, min(B, math.ceil(math.sqrt(B))))
                        base_sl, surv_sl = power_iteration_bipartite(
                            X_base_train, Y_surv_train, w_fold, k1_short, k2_short
                        )
                        base_union |= set(base_sl.tolist())
                        surv_union |= set(surv_sl.tolist())
                if iteration_failed:
                    failed = True
                    break

                if degree == 2:
                    base_list = sorted(base_union)
                    keep_mask = np.isin(idx_i, base_list) & np.isin(idx_j, base_list)
                    keep_positions = np.where(keep_mask)[0]
                else:
                    base_list = sorted(base_union)
                    surv_list = sorted(surv_union)
                    keep_positions = np.array([
                        i * len(prev_layer_selected_names) + j
                        for i in base_list for j in surv_list
                    ], dtype=np.intp)
            else:
                keep_positions = np.arange(n_candidates_layer)

            candidate_positions = [
                p for p in keep_positions.tolist() if names_full[p] not in selected_names
            ]
            if not candidate_positions:
                break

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
                dual = duals_by_fold[fold_i] if duals_by_fold[fold_i] is not None else warm_fold.dual_multiplier()

                record(iter_metrics, weights, bias, objective, gtime, wall, test_features, test_labels)

                if use_power_iteration:
                    if degree == 2:
                        cand_i = idx_i[candidate_positions]
                        cand_j = idx_j[candidate_positions]
                        sub_matrix = build_pairs_on_demand_degree2(
                            degree1_values_by_fold[fold_i][train_idx], cand_i, cand_j
                        )
                    else:
                        B = len(prev_layer_selected_names)
                        cand_i = np.array([p // B for p in candidate_positions], dtype=np.intp)
                        cand_j = np.array([p % B for p in candidate_positions], dtype=np.intp)
                        sub_matrix = build_pairs_on_demand_cross(
                            degree1_values_by_fold[fold_i][train_idx],
                            prev_layer_selected_values_by_fold[fold_i][train_idx],
                            cand_i, cand_j,
                        )
                else:
                    sub_matrix = full_matrix_by_fold[fold_i][train_idx][:, candidate_positions]

                full_gradient = -(train_labels * dual) @ sub_matrix
                fold_gradients[fold_i] = full_gradient.tolist()

            if iteration_failed:
                failed = True
                break

            for metric in metrics:
                data[metric] += [sum(iter_metrics[metric]) / k]

            stacked = np.stack([np.array(g) for g in fold_gradients], axis=0)
            score = stacked.mean(axis=0) + RULE_LAMBDA * stacked.std(axis=0, ddof=1)
            min_value = float(score.min())
            if min_value >= 0:
                break

            local_index = int(score.argmin())
            full_position = candidate_positions[local_index]
            winning_name = names_full[full_position]

            selected_names.add(winning_name)
            selected_order += [winning_name]

            scaling_failed = False
            for fold_i in range(k):
                if use_power_iteration:
                    if degree == 2:
                        i, j = int(idx_i[full_position]), int(idx_j[full_position])
                        new_column = build_pairs_on_demand_degree2(
                            degree1_values_by_fold[fold_i], np.array([i]), np.array([j])
                        )[:, 0]
                    else:
                        B = len(prev_layer_selected_names)
                        i, j = full_position // B, full_position % B
                        new_column = build_pairs_on_demand_cross(
                            degree1_values_by_fold[fold_i],
                            prev_layer_selected_values_by_fold[fold_i],
                            np.array([i]), np.array([j]),
                        )[:, 0]
                else:
                    new_column = full_matrix_by_fold[fold_i][:, full_position]

                train_idx, _ = splits[fold_i]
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

            n_selected_this_layer += 1

        layer_diagnostics += [{
            "degree": degree, "n_candidates": n_candidates_layer,
            "n_selected": n_selected_this_layer, "wall_time": time.time() - layer_wall_start,
        }]
        print(
            f"[37_PI_KV] {log_tag} degree={degree} n_candidates={n_candidates_layer}"
            f" n_selected_fase={n_selected_this_layer} n_selected_tot={len(selected_order)}"
            f" tempo_tot={time.time() - wall_start:.1f}s",
            flush=True,
        )

        if failed or timed_out:
            break
        if n_selected_this_layer == 0:
            break

        stopped_by_degree_cap = degree >= MAX_DEGREE
        if stopped_by_degree_cap:
            break

        this_layer_names = [name for name in selected_order if column_degree(name) == degree]
        prev_layer_selected_names = this_layer_names
        prev_layer_selected_values_by_fold = [
            current_features_by_fold[fold_i][:, -n_selected_this_layer:] for fold_i in range(k)
        ]
        degree += 1

    data["total_wall_time"] = time.time() - full_start
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["new_feature_number"] = len(selected_order)
    data["selected_names"] = selected_order
    data["layer_diagnostics"] = layer_diagnostics
    data["max_degree_reached"] = max((column_degree(n) for n in selected_order), default=1)
    data["stopped_by_degree_cap"] = stopped_by_degree_cap
    print(
        f"[37_PI_KV] {log_tag} FATTO max_degree={data['max_degree_reached']}"
        f" n_selected_tot={len(selected_order)} tempo_tot={data['total_wall_time']:.1f}s"
        f" failed={failed} timed_out={timed_out} stopped_by_degree_cap={stopped_by_degree_cap}"
        f" use_power_iteration={use_power_iteration}",
        flush=True,
    )
    return data


def run_task(task):
    name = task["name"]
    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    log_tag = f"{name} K={task['k']} balanced={task['balanced']} PI={task['use_power_iteration']}"
    return run_svm_selection_kernel_variabile(
        base_columns, raw_base_features, labels, task["k"], task["C"], task["balanced"],
        task["use_power_iteration"], task["time_budget"], log_tag=log_tag,
    )


def load_baseline_summary(name):
    path = BASELINE_JSON.format(name=name)
    with open(path) as f:
        d = json.load(f)
    return d["summary"]


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]

    print(f"{name}: carico riferimento baseline meta_exhaustive (24_rimozione_colonne)...", flush=True)
    baseline_summary = load_baseline_summary(name)
    print(f"{name}: baseline caricata", flush=True)

    tasks = [
        {"name": name, "k": k, "C": C_FIXED, "balanced": balanced, "use_power_iteration": pi, "time_budget": time_budget}
        for k in K_VALUES
        for balanced in BALANCES
        for pi in (False, True)
    ]
    print(f"{name}: {len(tasks)} task (K={K_VALUES}, PI={[False, True]}, balanced={BALANCES})", flush=True)

    results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(run_task)(task) for task in tasks)

    with open(f"power_iteration_kernel_variabile_{name}.json", "w") as f:
        json.dump({
            "svm_results": results,
            "baseline_summary_reference": baseline_summary,
        }, f)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
