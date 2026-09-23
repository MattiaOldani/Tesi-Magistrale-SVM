"""Sotto-iterazione 35/06: motore per il FIT FINALE (non per la column
generation - quella e' gia' decisa, warm_primal, 35/04). Le colonne sono
gia' scelte (da 35/05, la macchina tunata) - qui e' un solo re-fit per
combinazione (outer fold x balanced x grado), non un CG: costo trascurabile
rispetto a rifare la selezione.

Motivazione (capitoli/meta_kernel.typ, sezione "Il motore giusto per il
fit finale"): nel fit finale (colonne ricostruite tutte insieme, non
scalate incrementalmente come durante la ricerca) il simplesso primale a
freddo aveva un tasso di successo del 75% - passare al barrier con
crossover lo portava al 100% senza alterare le soluzioni gia' corrette.
Qui si verifica se lo stesso vale sul fit finale della linea kernel fisso.

Solo 3 motori Gurobi (niente SVC/solver esterni - il progetto e' primale
incrementale via Gurobi, non un confronto con librerie esterne per questo
step): cold_barrier (Method=2, Crossover=0 - il default usato finora),
cold_barrier_crossover (Method=2, Crossover=1), cold_dual (Method=1).

Dati presi da 35/05 (../05_validazione_finale/{name}/validazione_finale_
{name}.json) - selected_names e chosen_C per ogni (outer fold, balanced,
grado). Gli split outer sono rigenerati identicamente (stesso codice,
stesso seed) e verificati contro outer_test_size del riferimento, stessa
convenzione usata da 35/05 per riusare i dati di 35/02."""

import json
import math
import os
import sys
import time
from collections import Counter
from itertools import combinations_with_replacement

import gurobipy as gp
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

N_JOBS = 32  # server condiviso - vedi memoria server-32-core-condiviso

SOLVE_TIME_LIMIT = 15
K_OUTER = 5
DEGREES = [2, 3, 4]
BALANCES = [False, True]

ENGINES = {
    "cold_barrier": {"method": 2, "crossover": 0},
    "cold_barrier_crossover": {"method": 2, "crossover": 1},
    "cold_dual": {"method": 1, "crossover": None},
}

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]

REFERENCE_05 = "../../05_validazione_finale/{name}/validazione_finale_{name}.json"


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


def build_selected_columns(base_features, kernel_spec, selected_idx):
    combo_indices = kernel_spec["combo_indices"][selected_idx]
    coeffs = kernel_spec["coeffs"][selected_idx]
    matrix = np.ones((base_features.shape[0], len(selected_idx)))
    for k in range(combo_indices.shape[1]):
        matrix *= base_features[:, combo_indices[:, k]]
    matrix *= coeffs
    return matrix


def build_selected_features(kernel_spec, selected_names, train_raw, test_raw):
    scaler = StandardScaler()
    scaler.fit(train_raw)
    train_scaled = scaler.transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    name_to_idx = {name: i for i, name in enumerate(kernel_spec["names"])}
    selected_idx = [name_to_idx[name] for name in selected_names]

    if selected_idx:
        train_selected = build_selected_columns(train_scaled, kernel_spec, selected_idx)
        test_selected = build_selected_columns(test_scaled, kernel_spec, selected_idx)
        train_features = np.hstack([train_scaled, train_selected])
        test_features = np.hstack([test_scaled, test_selected])
    else:
        train_features, test_features = train_scaled, test_scaled
    return train_features, test_features


def solve_engine(train_features, train_labels, c_vector, method, crossover):
    model = gp.Model("SVM_fit_finale")
    model.setParam("Threads", 1)
    model.setParam("OutputFlag", 0)
    model.setParam("Method", method)
    if crossover is not None:
        model.setParam("Crossover", crossover)
    model.setParam("TimeLimit", SOLVE_TIME_LIMIT)
    model.setParam("LogFile", os.devnull)

    n_rows, n = train_features.shape
    vars_all = model.addMVar(n + 1, lb=-gp.GRB.INFINITY, name="wb")
    w = vars_all[:n]
    slack = model.addMVar(n_rows, lb=0.0, name="slack")

    coeff_matrix = train_labels[:, None] * np.hstack([train_features, np.ones((n_rows, 1))])
    constr = model.addConstr(coeff_matrix @ vars_all >= 1 - slack, name="hyperplane")
    model.setObjective(0.5 * (w @ w) + c_vector @ slack, gp.GRB.MINIMIZE)

    wall_start = time.time()
    model.optimize()
    wall_time = time.time() - wall_start

    converged = model.Status == gp.GRB.OPTIMAL
    if not converged:
        return {
            "converged": False, "status": model.Status, "wall_time": wall_time,
            "gurobi_time": model.Runtime, "objective": None,
        }

    weights = vars_all.X[:n]
    bias = vars_all.X[n]
    return {
        "converged": True, "status": model.Status, "wall_time": wall_time,
        "gurobi_time": model.Runtime, "objective": model.ObjVal,
        "weights": weights, "bias": bias,
    }


def run_task(task):
    name = task["name"]
    outer_fold = task["outer_fold"]
    balanced = task["balanced"]
    degree = task["degree"]
    engine = task["engine"]
    selected_names = task["selected_names"]
    chosen_C = task["chosen_C"]
    kernel_spec = task["kernel_spec"]
    train_raw = task["train_raw"]
    train_labels = task["train_labels"]
    test_raw = task["test_raw"]
    test_labels = task["test_labels"]

    spec = ENGINES[engine]
    train_feat, test_feat = build_selected_features(kernel_spec, selected_names, train_raw, test_raw)
    c_vector = per_row_C(train_labels, chosen_C, balanced)

    result = solve_engine(train_feat, train_labels, c_vector, spec["method"], spec["crossover"])

    data = {
        "outer_fold": outer_fold, "balanced": balanced, "degree": degree, "engine": engine,
        "chosen_C": chosen_C, "n_selected_features": len(selected_names),
        "converged": result["converged"], "status": result["status"],
        "wall_time": result["wall_time"], "gurobi_time": result["gurobi_time"],
        "objective": result["objective"],
    }

    if result["converged"]:
        predictions = np.where(test_feat @ result["weights"] + result["bias"] >= 0, 1, -1)
        recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc = evaluate(test_labels, predictions)
        data.update(metrics_dict(recall, precision, accuracy, fpr, f1, balanced_accuracy, mcc))
        data["weights_norm"] = float(np.linalg.norm(result["weights"]))
    else:
        for metric in QUALITY_METRICS:
            data[metric] = None
        data["weights_norm"] = None

    return data


def load_reference_05(name):
    path = REFERENCE_05.format(name=name)
    with open(path) as f:
        return json.load(f)["outer_folds"]


def main():
    name = sys.argv[-1]

    dataset = load_dataset(name)
    columns = dataset.columns.values
    base_columns = columns[:-1]
    raw_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()

    print(f"{name}: precalcolo pool candidati per grado {DEGREES}...", flush=True)
    kernel_specs = {degree: build_kernel_spec(base_columns, degree) for degree in DEGREES}

    print(f"{name}: carico riferimento da 35/05...", flush=True)
    ref_outer_folds = load_reference_05(name)
    if len(ref_outer_folds) != K_OUTER:
        raise RuntimeError(f"{name}: 35/05 ha {len(ref_outer_folds)} outer fold, atteso {K_OUTER}")

    n_negative = int(np.sum(labels == -1))
    n_positive = int(np.sum(labels == 1))
    outer_splits = list(k_fold_splits(n_negative, n_positive, K_OUTER))

    tasks = []
    for i, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
        ref_fold = ref_outer_folds[i]
        train_raw = raw_features[outer_train_idx]
        train_labels = labels[outer_train_idx]
        test_raw = raw_features[outer_test_idx]
        test_labels = labels[outer_test_idx]

        for balanced in BALANCES:
            variant = "sbilanciata" if balanced else "normale"
            ref_variant = ref_fold[variant]
            if ref_variant["outer_test_size"] != len(outer_test_idx):
                raise RuntimeError(
                    f"{name}: outer fold {i} disallineato con 35/05 "
                    f"({ref_variant['outer_test_size']} vs {len(outer_test_idx)})"
                )

            for degree in DEGREES:
                svm_ref = ref_variant["by_degree"][str(degree)]["svm"]
                selected_names = svm_ref["selected_names"]
                chosen_C = svm_ref["chosen_C"]

                for engine in ENGINES:
                    tasks += [{
                        "name": name, "outer_fold": i, "balanced": balanced, "degree": degree,
                        "engine": engine, "selected_names": selected_names, "chosen_C": chosen_C,
                        "kernel_spec": kernel_specs[degree],
                        "train_raw": train_raw, "train_labels": train_labels,
                        "test_raw": test_raw, "test_labels": test_labels,
                    }]

    print(f"{name}: {len(tasks)} task ({K_OUTER} outer x {len(BALANCES)} balanced x "
          f"{len(DEGREES)} gradi x {len(ENGINES)} motori)", flush=True)

    from joblib import Parallel, delayed
    results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(run_task)(task) for task in tasks)

    with open(f"motore_fit_finale_{name}.json", "w") as f:
        json.dump({"engines": list(ENGINES), "degrees": DEGREES, "results": results}, f)

    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
