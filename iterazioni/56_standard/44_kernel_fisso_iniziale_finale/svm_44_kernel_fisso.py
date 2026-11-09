"""44: kernel fisso, versione INIZIALE nested + analisi finale della versione
MIGLIORATA con la regola di scelta di C simmetrica.

Decisione di protocollo (25 settembre 2026): TUTTI i metodi - SVM inclusa -
scelgono il C con lo stesso criterio, l'MCC medio piu' alto sui fold interni
(a parita' vince il C piu' piccolo, come `max()` sulle baseline). Il vecchio
criterio di "sopravvivenza" rispetto a SVC_KT allo stesso C non si usa piu'.

Il script fa due cose, in un'unica coda parallela per dataset:

FASE A - versione INIZIALE (nested 5+5, gradi 2-4, normale/sbilanciata).
  Macchina: regola mean_and_std con lambda=0 (solo la media del gradiente
  tra i 5 fold interni, una sola sequenza di colonne condivisa) e motore
  a freddo cold_barrier (Method=2, Crossover=0, modello ricostruito da zero
  a ogni colonna aggiunta), cioe' la macchina di partenza dei miglioramenti
  di 35/03 (regola) e 35/04 (motore). Per OGNI valore di C si salva anche
  il fit finale sul train esterno, valutato sul test esterno: la scelta di
  C si puo' quindi rifare offline con qualunque criterio, senza rilanciare.

FASE B - versione MIGLIORATA (35/05: lambda=3, warm_primal) rianalizzata con
  la regola simmetrica. La griglia interna di 35/05 e' riletta: dove il
  nuovo C* coincide con quello vecchio il risultato e' copiato tale e quale;
  dove cambia si rifa il fit finale sulle colonne di quel C* e si
  ricalcolano SVC_L e SVC_A (dipendono dalle colonne scelte dalla SVM).

SVC_KT non dipende dalle colonne della SVM: e' copiata dal JSON di 35/05
(che a sua volta la riusa da 35/02), fold per fold.

Le baseline SVC_L (kernel lineare sulle stesse colonne, senza kernel trick) e
SVC_A (Tensor Sketch, n_components = multiplo delle colonne scelte) scelgono
il proprio C con lo stesso criterio (MCC interno massimo); per ogni valore
di C si salva anche il fit finale sul test esterno.

Uso: python3 ../svm_44_kernel_fisso.py <dataset>  (da dentro la cartella del
dataset, dove c'e' <dataset>.csv). Riprende da solo dal checkpoint
ckpt_<dataset>.pkl se interrotto.

Variabili d'ambiente: N_JOBS (default 64), SMOKE=1 (prova leggera: grado 2,
1 outer fold, 2 valori di C, 2 moltiplicatori, 2 job)."""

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
from sklearn.kernel_approximation import PolynomialCountSketch
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SMOKE = os.environ.get("SMOKE") == "1"

N_JOBS = int(os.environ.get("N_JOBS", "2" if SMOKE else "64"))
MEMORY_BUDGET_GB = 300

SOLVE_TIME_LIMIT = 15
SVC_MAX_ITER = 1_000_000
K_OUTER = 5
K_INNER = 5
DEGREES = [2] if SMOKE else [2, 3, 4]
APPROX_MULTIPLIERS = [1, 2] if SMOKE else [1, 2, 5, 10, 20, 50]
APPROX_N_COMPONENTS_CAP = 10_000
APPROX_RANDOM_STATE = 25

Cs = [10.0 ** (e / 2) for e in range(-6, 7)]
if SMOKE:
    Cs = [0.1, 1.0]
BALANCES = [False, True]

INITIAL_LAMBDA = 0  # solo la media del gradiente tra i fold
INITIAL_ENGINE = "cold_barrier"

TASK_TIME_BUDGET = {
    "cancer": 5 * 60,
    "churn": 5 * 60,
    "german": 15 * 60,
    "ionosphere": 5 * 60,
    "sonar": 15 * 60,
}
if SMOKE:
    TASK_TIME_BUDGET = {name: 60 for name in TASK_TIME_BUDGET}

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
COMMON_METRICS = ["wall_times", "objectives"] + QUALITY_METRICS

REFERENCE_05 = "../../35_sistemazione_tesi/05_validazione_finale/{name}/validazione_finale_{name}.json"

CHECKPOINT_EVERY = 25


# ----------------------------------------------------------------------------
# dati, metriche, split
# ----------------------------------------------------------------------------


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


def worst_case(metric):
    return 1.0 if metric == "FPR" else 0.0


def final_value(value, metric=None):
    if isinstance(value, list):
        if not value:
            return worst_case(metric) if metric is not None else 0.0
        return value[-1]
    return value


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


# ----------------------------------------------------------------------------
# pool di monomi (identico a 35/02 e 35/05)
# ----------------------------------------------------------------------------


def build_kernel_spec(base_columns, degree):
    n_base = len(base_columns)
    combos = list(combinations_with_replacement(range(n_base), degree))
    combo_indices = np.array(combos, dtype=np.intp)

    fact_degree = math.factorial(degree)
    coeffs = np.empty(len(combos))
    names = []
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

    return {"degree": degree, "names": names, "combo_indices": combo_indices, "coeffs": coeffs}


def build_kernel_matrix(base_features, combo_indices, coeffs):
    matrix = np.ones((base_features.shape[0], combo_indices.shape[0]))
    for k in range(combo_indices.shape[1]):
        matrix *= base_features[:, combo_indices[:, k]]
    matrix *= coeffs
    return matrix


def build_selected_features(sel_combo, sel_coeffs, train_raw, test_raw):
    """Feature base standardizzate (scaler adattato sul solo train) piu' le
    colonne scelte, costruite dai monomi: stessa procedura di 35/05, ma con
    la specifica compatta delle sole colonne scelte (piccola da passare ai
    worker)."""
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_scaled = scaler.transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    if len(sel_combo):
        train_features = np.hstack([train_scaled, build_kernel_matrix(train_scaled, sel_combo, sel_coeffs)])
        test_features = np.hstack([test_scaled, build_kernel_matrix(test_scaled, sel_combo, sel_coeffs)])
    else:
        train_features, test_features = train_scaled, test_scaled
    return train_features, test_features


def safe_n_jobs(n_train, max_candidates):
    per_call_gb = n_train * K_INNER * max_candidates * 8 * 1.5 / 1e9
    if per_call_gb <= 0:
        return N_JOBS
    return max(1, min(N_JOBS, int(MEMORY_BUDGET_GB / per_call_gb)))


# ----------------------------------------------------------------------------
# motore a freddo e regola (macchina iniziale)
# ----------------------------------------------------------------------------


def solve_primal(train_features, train_labels, c_vector):
    """Un solo solve a freddo (Method=2, Crossover=0) - motore cold_barrier
    di 35/04, e fit finale one-shot sulle colonne scelte."""
    model = gp.Model("SVM_cold_barrier")
    model.setParam("Threads", 1)
    model.setParam("OutputFlag", 0)
    model.setParam("Method", 2)
    model.setParam("Crossover", 0)
    model.setParam("TimeLimit", SOLVE_TIME_LIMIT)
    model.setParam("LogFile", os.devnull)

    n_rows, n = train_features.shape
    vars_all = model.addMVar(n + 1, lb=-gp.GRB.INFINITY, name="wb")
    w = vars_all[:n]
    slack = model.addMVar(n_rows, lb=0.0, name="slack")

    coeff_matrix = train_labels[:, None] * np.hstack([train_features, np.ones((n_rows, 1))])
    constr = model.addConstr(coeff_matrix @ vars_all >= 1 - slack, name="hyperplane")
    model.setObjective(0.5 * (w @ w) + c_vector @ slack, gp.GRB.MINIMIZE)
    model.optimize()

    if model.Status != gp.GRB.OPTIMAL:
        return None, None, None, model.Runtime, None

    weights = vars_all.X[:n]
    bias = vars_all.X[n]
    dual_multiplier = constr.Pi
    return weights, bias, model.ObjVal, model.Runtime, dual_multiplier


def rule_score(fold_gradients, lambda_value):
    """mean_and_std: media piu' lambda volte la deviazione standard del
    gradiente tra i fold. Con lambda=0 e' la sola media (std non usata)."""
    stacked = np.stack(fold_gradients, axis=0)
    score = stacked.mean(axis=0)
    if lambda_value:
        score = score + lambda_value * stacked.std(axis=0, ddof=1)
    return score


def fit_final_svm(train_raw, train_labels, test_raw, test_labels, sel_combo, sel_coeffs, C, balanced):
    """Fit finale one-shot sulle colonne scelte: un solo QP sul train
    esterno, valutato una volta sul test esterno."""
    train_feat, test_feat = build_selected_features(sel_combo, sel_coeffs, train_raw, test_raw)
    c_vector = per_row_C(train_labels, C, balanced)
    wall_start = time.time()
    weights, bias, objective, gtime, _ = solve_primal(train_feat, train_labels, c_vector)
    wall_time = time.time() - wall_start

    if weights is None:
        final = {"failed": True, "total_wall_time": wall_time, "gurobi_time": gtime}
        for metric in QUALITY_METRICS:
            final[f"{metric}_final"] = worst_case(metric)
        return final

    predictions = np.where(test_feat @ weights + bias >= 0, 1, -1)
    metrics_final = metrics_dict(*evaluate(test_labels, predictions))
    final = {"failed": False, "total_wall_time": wall_time, "gurobi_time": gtime, "objective": objective}
    for metric in QUALITY_METRICS:
        final[f"{metric}_final"] = metrics_final[metric]
    return final


def run_svm_initial(train_raw, train_labels, test_raw, test_labels, combo_indices, coeffs,
                    inner_splits, C, balanced, time_budget):
    """Macchina INIZIALE: mean_and_std lambda=0 (sola media) sui 5 fold
    interni condivisi (una selezione di colonna per round, valida per tutti
    i fold), motore cold_barrier. Ritorna un dict per questo C (mediato sui
    fold interni) piu' il fit finale sul train esterno con le colonne
    scelte da questo C."""
    full_start = time.time()  # 56: tempo completo, dall'ingresso (pool e primo solve compresi)
    k = len(inner_splits)
    scaled_by_fold = []
    kernel_matrix_by_fold = []
    c_vector_by_fold = []
    for train_idx, _ in inner_splits:
        scaler = StandardScaler()
        scaler.fit(train_raw[train_idx])
        scaled = scaler.transform(train_raw)
        scaled_by_fold += [scaled]
        kernel_matrix_by_fold += [build_kernel_matrix(scaled, combo_indices, coeffs)]
        c_vector_by_fold += [per_row_C(train_labels[train_idx], C, balanced)]

    n_candidates = combo_indices.shape[0]
    selected = np.zeros(n_candidates, dtype=bool)
    selected_order = []

    metrics = ["gurobi_times"] + COMMON_METRICS
    data = {"C": C}
    for metric in metrics:
        data[metric] = []
    data["per_fold_mcc"] = []
    data["min_score"] = []

    current_features_by_fold = [scaled_by_fold[i].copy() for i in range(k)]

    failed = False
    timed_out = False
    last_round = None
    wall_start = time.time()

    while int(selected.sum()) <= n_candidates:
        if time.time() - wall_start > time_budget:
            timed_out = True
            break

        fold_gradients = []
        iter_metrics = {metric: [] for metric in metrics}
        iteration_failed = False

        for fold_i, (train_idx, test_idx) in enumerate(inner_splits):
            fold_train_labels = train_labels[train_idx]
            fold_test_labels = train_labels[test_idx]

            fold_wall_start = time.time()
            weights, bias, objective, gtime, dual = solve_primal(
                current_features_by_fold[fold_i][train_idx], fold_train_labels, c_vector_by_fold[fold_i]
            )
            fold_wall = time.time() - fold_wall_start
            if weights is None:
                iteration_failed = True
                break

            predictions = np.where(current_features_by_fold[fold_i][test_idx] @ weights + bias >= 0, 1, -1)
            recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(fold_test_labels, predictions)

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

            gradient = -(fold_train_labels * dual) @ kernel_matrix_by_fold[fold_i][train_idx, :]
            fold_gradients += [gradient]

        if iteration_failed:
            failed = True
            break

        for metric in metrics:
            data[metric] += [sum(iter_metrics[metric]) / k]
        data["per_fold_mcc"] += [list(iter_metrics["mcc"])]
        last_round = {metric: list(values) for metric, values in iter_metrics.items()}

        score = rule_score(fold_gradients, INITIAL_LAMBDA)
        score[selected] = np.inf

        min_value = float(score.min())
        data["min_score"] += [min_value]
        if min_value >= 0:
            break

        index = int(score.argmin())
        selected[index] = True
        selected_order += [index]

        for fold_i in range(k):
            new_column = kernel_matrix_by_fold[fold_i][:, index]
            current_features_by_fold[fold_i] = np.hstack(
                [current_features_by_fold[fold_i], new_column[:, None]]
            )

    data["total_wall_time"] = time.time() - full_start
    data["per_fold_last_round"] = last_round  # metriche di ogni fold interno all'ultimo round completato
    data["new_feature_number"] = len(selected_order)
    data["failed"] = failed
    data["timed_out"] = timed_out
    data["selected_order"] = [int(i) for i in selected_order]
    data["selected_idx"] = [int(i) for i in np.flatnonzero(selected)]

    # Fit finale su TUTTO il train esterno con le colonne di questo C, per
    # ogni C (anche non vincente): la scelta di C si puo' rifare offline.
    if failed:
        data["final"] = None
    else:
        idx = np.flatnonzero(selected)
        data["final"] = fit_final_svm(
            train_raw, train_labels, test_raw, test_labels, combo_indices[idx], coeffs[idx], C, balanced
        )
    return data


# ----------------------------------------------------------------------------
# scelta di C: MCC medio interno massimo, uguale per tutti
# ----------------------------------------------------------------------------


def row_mcc(row):
    value = row.get("mcc")
    if isinstance(value, list):
        return value[-1] if value else None
    return value


def choose_C_by_mcc(rows):
    """Ritorna (riga vincente, livello di fallback):
    0: tra le righe pulite (ne' fallite ne' scadute) il massimo MCC interno;
    1: nessuna pulita, si prende il massimo tra quelle non fallite (scadute
       per limite di tempo, modello troncato: dato censurato);
    2: tutte fallite, si prende la prima riga (C piu' piccolo).
    A parita' di MCC vince la prima riga in ordine di griglia (C piu' piccolo),
    come max() sulle baseline."""
    clean = [r for r in rows if not r.get("failed") and not r.get("timed_out") and row_mcc(r) is not None]
    if clean:
        return max(clean, key=row_mcc), 0
    partial = [r for r in rows if not r.get("failed") and row_mcc(r) is not None]
    if partial:
        return max(partial, key=row_mcc), 1
    return rows[0], 2


# ----------------------------------------------------------------------------
# baseline SVC dipendenti dalle colonne della SVM
# ----------------------------------------------------------------------------


def fit_evaluate_svc_primal(train_features, train_labels, test_features, test_labels, C, balanced):
    class_weight = class_weights(train_labels) if balanced else None
    wall_start = time.time()
    model = SVC(kernel="linear", C=C, class_weight=class_weight, max_iter=SVC_MAX_ITER)
    model.fit(train_features, train_labels)
    wall_time = time.time() - wall_start

    predictions = model.predict(test_features)
    result = metrics_dict(*evaluate(test_labels, predictions))
    result["total_wall_time"] = wall_time
    result["converged"] = model.fit_status_ == 0
    result["n_features"] = train_features.shape[1]
    return result


def fit_evaluate_svc_approx(train_raw, train_labels, test_raw, test_labels, degree, n_components, C, balanced):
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
    result = metrics_dict(*evaluate(test_labels, predictions))
    result["total_wall_time"] = wall_time
    result["converged"] = model.fit_status_ == 0
    result["n_components"] = n_components
    return result


def svc_l_task(train_raw, train_labels, test_raw, test_labels, sel_combo, sel_coeffs, C, balanced):
    """Un punto (C) di SVC_L: MCC medio sui K_INNER fold interni (per la
    scelta di C) e fit finale sul test esterno a questo C."""
    n_negative = int(np.sum(train_labels == -1))
    n_positive = int(np.sum(train_labels == 1))

    fold_metrics = []
    for inner_train_idx, inner_test_idx in k_fold_splits(n_negative, n_positive, K_INNER):
        tr, te = build_selected_features(sel_combo, sel_coeffs, train_raw[inner_train_idx], train_raw[inner_test_idx])
        fold_metrics += [
            fit_evaluate_svc_primal(tr, train_labels[inner_train_idx], te, train_labels[inner_test_idx], C, balanced)
        ]
    mcc_mean = sum(m["mcc"] for m in fold_metrics) / K_INNER

    tr, te = build_selected_features(sel_combo, sel_coeffs, train_raw, test_raw)
    final = fit_evaluate_svc_primal(tr, train_labels, te, test_labels, C, balanced)
    return {"C": C, "fold_metrics": fold_metrics, "mcc_mean": mcc_mean, "final": final}


def svc_a_task(train_raw, train_labels, test_raw, test_labels, degree, n_components, C, balanced):
    """Un punto (moltiplicatore, C) di SVC_A: MCC interno e fit finale."""
    n_negative = int(np.sum(train_labels == -1))
    n_positive = int(np.sum(train_labels == 1))

    fold_metrics = []
    for inner_train_idx, inner_test_idx in k_fold_splits(n_negative, n_positive, K_INNER):
        fold_metrics += [
            fit_evaluate_svc_approx(
                train_raw[inner_train_idx], train_labels[inner_train_idx],
                train_raw[inner_test_idx], train_labels[inner_test_idx],
                degree, n_components, C, balanced,
            )
        ]
    mcc_mean = sum(m["mcc"] for m in fold_metrics) / K_INNER

    final = fit_evaluate_svc_approx(train_raw, train_labels, test_raw, test_labels, degree, n_components, C, balanced)
    return {"n_components": n_components, "C": C, "fold_metrics": fold_metrics, "mcc_mean": mcc_mean, "final": final}


def svm_final_task(train_raw, train_labels, test_raw, test_labels, sel_combo, sel_coeffs, C, balanced):
    return fit_final_svm(train_raw, train_labels, test_raw, test_labels, sel_combo, sel_coeffs, C, balanced)


# ----------------------------------------------------------------------------
# coda parallela con checkpoint
# ----------------------------------------------------------------------------


def _tagged(key, fn, args):
    try:
        return key, fn(*args)
    except Exception as error:  # un task che crasha non deve fermare la coda
        return key, {"error": repr(error), "failed": True}


def save_checkpoint(path, store):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(store, f)
    os.replace(tmp, path)


def run_queue(label, tasks, store, ckpt_path, n_jobs):
    """tasks: lista di (key, fn, args). Salta le chiavi gia' nello store
    (ripresa). Esegue in un'unica coda, aggiorna lo store, checkpoint
    periodico."""
    pending = [t for t in tasks if t[0] not in store]
    print(f"=== {label}: {len(pending)} task da eseguire ({len(tasks) - len(pending)} gia' nel checkpoint, "
          f"resume), {n_jobs} job", flush=True)
    if not pending:
        return

    start = time.time()
    done = 0
    errors = 0
    results = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
        delayed(_tagged)(key, fn, args) for key, fn, args in pending
    )
    for key, result in results:
        store[key] = result
        done += 1
        if isinstance(result, dict) and "error" in result:
            errors += 1
            print(f"!!! errore in {key}: {result['error']}", flush=True)
        if done % 10 == 0 or done == len(pending):
            print(f"{label}: {done}/{len(pending)} task, elapsed {(time.time() - start) / 60:.1f} min, "
                  f"errori {errors}", flush=True)
        if done % CHECKPOINT_EVERY == 0:
            save_checkpoint(ckpt_path, store)
    save_checkpoint(ckpt_path, store)
    print(f"{label}: FATTO in {(time.time() - start) / 60:.1f} min (errori {errors})", flush=True)


# ----------------------------------------------------------------------------
# assemblaggio
# ----------------------------------------------------------------------------


def assemble_svc_l(store, prefix, cs):
    grid = [store[prefix + (C,)] for C in cs]
    best = max(grid, key=lambda row: row["mcc_mean"])
    return {"C_grid": grid, "chosen_C": best["C"], "final": best["final"]}


def assemble_svc_a(store, prefix, cs, multipliers, n_selected):
    by_multiplier = {}
    for multiplier in multipliers:
        n_components = min(max(multiplier * n_selected, 1), APPROX_N_COMPONENTS_CAP)
        grid = [store[prefix + (multiplier, C)] for C in cs]
        best = max(grid, key=lambda row: row["mcc_mean"])
        by_multiplier[multiplier] = {
            "C_grid": grid, "chosen_C": best["C"], "n_components": n_components, "final": best["final"],
        }
    return by_multiplier


def compute_summary(outer_results):
    summary = {}
    for variant in ("normale", "sbilanciata"):
        summary[variant] = {}
        for metric in QUALITY_METRICS + ["total_wall_time"]:
            for degree in DEGREES:
                svm_key = f"{metric}_final" if metric != "total_wall_time" else "total_wall_time"
                svm_values = [
                    r[variant]["by_degree"][degree]["svm"][svm_key]
                    for r in outer_results if not r[variant]["by_degree"][degree]["svm"].get("failed")
                ]
                summary[variant][f"svm_deg{degree}_{metric}_mean"] = sum(svm_values) / len(svm_values) if svm_values else None
                summary[variant][f"svm_deg{degree}_{metric}_std"] = float(np.std(svm_values, ddof=1)) if svm_values else None

                l_values = [r[variant]["by_degree"][degree]["svc_primal_same_space"]["final"][metric] for r in outer_results]
                summary[variant][f"svc_primal_deg{degree}_{metric}_mean"] = sum(l_values) / len(l_values)
                summary[variant][f"svc_primal_deg{degree}_{metric}_std"] = float(np.std(l_values, ddof=1))

                kt_values = [r[variant]["svc_kt_by_degree"][str(degree)]["final"][metric] for r in outer_results]
                summary[variant][f"svc_kt_deg{degree}_{metric}_mean"] = sum(kt_values) / len(kt_values)
                summary[variant][f"svc_kt_deg{degree}_{metric}_std"] = float(np.std(kt_values, ddof=1))

                for multiplier in APPROX_MULTIPLIERS:
                    a_values = [
                        r[variant]["by_degree"][degree]["svc_approx_by_multiplier"][multiplier]["final"][metric]
                        for r in outer_results
                    ]
                    key = f"svc_approx_deg{degree}_x{multiplier}_{metric}"
                    summary[variant][f"{key}_mean"] = sum(a_values) / len(a_values)
                    summary[variant][f"{key}_std"] = float(np.std(a_values, ddof=1))

        summary[variant]["svm_chosen_Cs_by_degree"] = {
            degree: [r[variant]["by_degree"][degree]["svm_chosen_C"] for r in outer_results] for degree in DEGREES
        }
        summary[variant]["svc_primal_chosen_Cs_by_degree"] = {
            degree: [r[variant]["by_degree"][degree]["svc_primal_same_space"]["chosen_C"] for r in outer_results]
            for degree in DEGREES
        }
        summary[variant]["svc_kt_chosen_Cs_by_degree"] = {
            degree: [r[variant]["svc_kt_by_degree"][str(degree)]["chosen_C"] for r in outer_results]
            for degree in DEGREES
        }
        summary[variant]["n_selected_features_by_fold_by_degree"] = {
            degree: [r[variant]["by_degree"][degree]["n_selected_features"] for r in outer_results]
            for degree in DEGREES
        }
    return summary


def to_jsonable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"non serializzabile: {type(obj)}")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------


def main():
    name = sys.argv[-1]
    time_budget = TASK_TIME_BUDGET[name]
    ckpt_path = f"ckpt_{name}.pkl"

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))
    n_outer = 1 if SMOKE else K_OUTER

    print(f"=== {name}: precalcolo pool per grado {DEGREES}", flush=True)
    kernel_specs = {degree: build_kernel_spec(base_columns, degree) for degree in DEGREES}
    name_to_idx = {
        degree: {n: i for i, n in enumerate(spec["names"])} for degree, spec in kernel_specs.items()
    }
    for degree in DEGREES:
        print(f"  grado {degree}: {len(kernel_specs[degree]['names'])} candidati", flush=True)

    print(f"=== {name}: carico 35/05 (SVC_KT e griglia della versione migliorata)", flush=True)
    with open(REFERENCE_05.format(name=name)) as f:
        ref_outer = json.load(f)["outer_folds"]
    if len(ref_outer) != K_OUTER:
        raise RuntimeError(f"{name}: 35/05 ha {len(ref_outer)} outer fold, atteso {K_OUTER}")

    store = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            store = pickle.load(f)
        print(f"=== {name}: resume dal checkpoint ({len(store)} risultati)", flush=True)

    def outer_data(i):
        outer_train_idx, outer_test_idx = outer_splits[i]
        if ref_outer[i]["normale"]["outer_test_size"] != len(outer_test_idx):
            raise RuntimeError(f"{name}: outer fold {i} disallineato con 35/05")
        return (raw_features[outer_train_idx], labels[outer_train_idx],
                raw_features[outer_test_idx], labels[outer_test_idx])

    def compact_spec(degree, indices):
        idx = np.asarray(indices, dtype=np.intp)
        spec = kernel_specs[degree]
        return spec["combo_indices"][idx], spec["coeffs"][idx]

    # ------------------------------------------------------------------
    # coda 1: selezioni della fase A (iniziale) + task della fase B
    # (celle della versione migliorata in cui il C cambia)
    # ------------------------------------------------------------------
    queue1 = []
    b_cells = {}  # (i, variant, degree) -> info sulla riga vincente nuova
    for i in range(n_outer):
        train_raw, train_labels, test_raw, test_labels = outer_data(i)
        inner_splits = list(k_fold_splits(
            int(np.sum(train_labels == -1)), int(np.sum(train_labels == 1)), K_INNER
        ))
        for balanced in BALANCES:
            variant = "sbilanciata" if balanced else "normale"
            for degree in DEGREES:
                spec = kernel_specs[degree]
                for C in Cs:
                    queue1 += [(
                        ("A1", i, variant, degree, C), run_svm_initial,
                        (train_raw, train_labels, test_raw, test_labels, spec["combo_indices"], spec["coeffs"],
                         inner_splits, C, balanced, time_budget),
                    )]

                # fase B: la griglia interna di 35/05, C* con la regola simmetrica
                old_cell = ref_outer[i][variant]["by_degree"][str(degree)]
                new_row, level = choose_C_by_mcc(old_cell["svm_selection_grid"])
                changed = abs(new_row["C"] - old_cell["svm_chosen_C"]) > 1e-12
                b_cells[(i, variant, degree)] = {"row": new_row, "level": level, "changed": changed,
                                                 "old_C": old_cell["svm_chosen_C"]}
                if not changed:
                    continue
                sel_combo, sel_coeffs = compact_spec(
                    degree, [name_to_idx[degree][n] for n in new_row["selected_names"]]
                )
                n_selected = len(new_row["selected_names"])
                queue1 += [(
                    ("B_svm", i, variant, degree), svm_final_task,
                    (train_raw, train_labels, test_raw, test_labels, sel_combo, sel_coeffs, new_row["C"], balanced),
                )]
                for C in Cs:
                    queue1 += [(
                        ("B_l", i, variant, degree, C), svc_l_task,
                        (train_raw, train_labels, test_raw, test_labels, sel_combo, sel_coeffs, C, balanced),
                    )]
                for multiplier in APPROX_MULTIPLIERS:
                    n_components = min(max(multiplier * n_selected, 1), APPROX_N_COMPONENTS_CAP)
                    for C in Cs:
                        queue1 += [(
                            ("B_a", i, variant, degree, multiplier, C), svc_a_task,
                            (train_raw, train_labels, test_raw, test_labels, degree, n_components, C, balanced),
                        )]

    # i task pesanti (grado alto, selezione) per primi: meno coda finale
    def cost_rank(task):
        key = task[0]
        return (0 if key[0] == "A1" else 1, -key[3])

    queue1.sort(key=cost_rank)
    max_candidates = max(len(s["names"]) for s in kernel_specs.values())
    n_jobs1 = safe_n_jobs(int(len(raw_features) * (K_OUTER - 1) / K_OUTER), max_candidates)
    run_queue(f"{name} coda 1 (selezioni iniziali + rifacimenti B)", queue1, store, ckpt_path, n_jobs1)

    # ------------------------------------------------------------------
    # coda 2: baseline SVC_L e SVC_A della fase A, sulle colonne scelte
    # ------------------------------------------------------------------
    a_choice = {}
    queue2 = []
    for i in range(n_outer):
        train_raw, train_labels, test_raw, test_labels = outer_data(i)
        for balanced in BALANCES:
            variant = "sbilanciata" if balanced else "normale"
            for degree in DEGREES:
                rows = [store[("A1", i, variant, degree, C)] for C in Cs]
                winner, level = choose_C_by_mcc(rows)
                a_choice[(i, variant, degree)] = (winner, level)
                sel_combo, sel_coeffs = compact_spec(degree, winner.get("selected_idx", []))
                n_selected = len(winner.get("selected_idx", []))
                for C in Cs:
                    queue2 += [(
                        ("A_l", i, variant, degree, C), svc_l_task,
                        (train_raw, train_labels, test_raw, test_labels, sel_combo, sel_coeffs, C, balanced),
                    )]
                for multiplier in APPROX_MULTIPLIERS:
                    n_components = min(max(multiplier * n_selected, 1), APPROX_N_COMPONENTS_CAP)
                    for C in Cs:
                        queue2 += [(
                            ("A_a", i, variant, degree, multiplier, C), svc_a_task,
                            (train_raw, train_labels, test_raw, test_labels, degree, n_components, C, balanced),
                        )]
    run_queue(f"{name} coda 2 (SVC_L e SVC_A della versione iniziale)", queue2, store, ckpt_path, N_JOBS)

    # ------------------------------------------------------------------
    # assemblaggio: due JSON-blocchi, iniziale e finale
    # ------------------------------------------------------------------
    initial_results = []
    final_results = []
    for i in range(n_outer):
        initial_fold = {}
        final_fold = {}
        for balanced in BALANCES:
            variant = "sbilanciata" if balanced else "normale"
            svc_kt_ref = ref_outer[i][variant]["svc_kt_by_degree"]
            initial_by_degree = {}
            final_by_degree = {}
            for degree in DEGREES:
                # ---- fase A
                rows = [store[("A1", i, variant, degree, C)] for C in Cs]
                for row in rows:
                    row["selected_names"] = [kernel_specs[degree]["names"][j] for j in row.get("selected_idx", [])]
                winner, level = a_choice[(i, variant, degree)]
                final_svm = dict(winner["final"]) if winner.get("final") else {"failed": True}
                for metric in QUALITY_METRICS:
                    final_svm.setdefault(f"{metric}_final", worst_case(metric))
                final_svm["n_selected_features"] = len(winner.get("selected_names", []))
                final_svm["selected_names"] = winner.get("selected_names", [])
                final_svm["chosen_C"] = winner.get("C", Cs[0])
                n_selected_a = len(winner.get("selected_names", []))
                initial_by_degree[degree] = {
                    "svm_chosen_C": winner.get("C", Cs[0]),
                    "fallback_level": level,
                    "n_selected_features": n_selected_a,
                    "svm_selection_grid": rows,
                    "svm": final_svm,
                    "svc_primal_same_space": assemble_svc_l(store, ("A_l", i, variant, degree), Cs),
                    "svc_approx_by_multiplier": assemble_svc_a(
                        store, ("A_a", i, variant, degree), Cs, APPROX_MULTIPLIERS, n_selected_a),
                    "rule": f"mean_and_std_{INITIAL_LAMBDA}",
                    "engine": INITIAL_ENGINE,
                }

                # ---- fase B
                old_cell = ref_outer[i][variant]["by_degree"][str(degree)]
                info = b_cells[(i, variant, degree)]
                if not info["changed"]:
                    new_cell = dict(old_cell)
                    new_cell["svc_approx_by_multiplier"] = {
                        int(m): v for m, v in old_cell["svc_approx_by_multiplier"].items()
                    }
                    new_cell["recomputed"] = False
                else:
                    new_row = info["row"]
                    n_selected_b = len(new_row["selected_names"])
                    svm_final = dict(store[("B_svm", i, variant, degree)])
                    svm_final["n_selected_features"] = n_selected_b
                    svm_final["selected_names"] = new_row["selected_names"]
                    svm_final["chosen_C"] = new_row["C"]
                    new_cell = dict(old_cell)
                    new_cell["svm_chosen_C"] = new_row["C"]
                    new_cell["n_selected_features"] = n_selected_b
                    new_cell["svm"] = svm_final
                    new_cell["svc_primal_same_space"] = assemble_svc_l(store, ("B_l", i, variant, degree), Cs)
                    new_cell["svc_approx_by_multiplier"] = assemble_svc_a(
                        store, ("B_a", i, variant, degree), Cs, APPROX_MULTIPLIERS, n_selected_b)
                    new_cell["recomputed"] = True
                new_cell["previous_selection"] = {
                    "chosen_C": info["old_C"],
                    "n_survivors": old_cell.get("n_survivors"),
                    "n_combos": old_cell.get("n_combos"),
                    "fallback": old_cell.get("fallback"),
                    "svm": old_cell["svm"],
                    "svc_primal_same_space_final": old_cell["svc_primal_same_space"]["final"],
                }
                new_cell["fallback_level"] = info["level"]
                new_cell.pop("n_survivors", None)
                new_cell.pop("fallback", None)
                new_cell["rule"] = "mean_and_std_3"
                new_cell["engine"] = "warm_primal"
                final_by_degree[degree] = new_cell

            outer_test_size = ref_outer[i][variant]["outer_test_size"]
            initial_fold[variant] = {"outer_test_size": outer_test_size, "svc_kt_by_degree": svc_kt_ref,
                                     "by_degree": initial_by_degree}
            final_fold[variant] = {"outer_test_size": outer_test_size, "svc_kt_by_degree": svc_kt_ref,
                                   "by_degree": final_by_degree}
        initial_results += [initial_fold]
        final_results += [final_fold]

    output = {
        "iniziale": {"outer_folds": initial_results, "summary": compute_summary(initial_results),
                     "rule": f"mean_and_std_{INITIAL_LAMBDA}", "engine": INITIAL_ENGINE},
        "finale": {"outer_folds": final_results, "summary": compute_summary(final_results),
                   "rule": "mean_and_std_3", "engine": "warm_primal"},
        "c_selection": "MCC medio interno massimo, uguale per SVM e baseline (a parita' il C piu' piccolo)",
        "degrees": DEGREES,
        "Cs": Cs,
        "approx_multipliers": APPROX_MULTIPLIERS,
        "approx_n_components_cap": APPROX_N_COMPONENTS_CAP,
        "task_time_budget_seconds": time_budget,
        "k_outer": K_OUTER,
        "k_inner": K_INNER,
        "n_outer_completed": n_outer,
        "smoke": SMOKE,
        "complete": not SMOKE,
    }
    out_path = f"kernel_fisso_{name}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, default=to_jsonable)
    print(f"{name}: scritto {out_path}", flush=True)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
