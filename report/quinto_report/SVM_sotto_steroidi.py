import json
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rules import (
    BetterMinimizeNegativeFeaturesSR,
    MaximizeMetricSR,
    MeanAndStdGradientSR,
    MedianGradientSR,
    MinimizeMetricSR,
    MinimizeNegativeFeaturesSR,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from SVM_confronto_cg_d import evaluate, run_svc_experiment
from SVM_K_fold_regole_parallelo import build_kernel
from SVM_K_fold_regole_parallelo import run_experiment as run_experiment_svm


def run_experiment_hybrid(configuration):
    """Same incremental algorithm as SVM_K_fold_regole_parallelo.run_experiment
    (fit-train-only scaling, quadratic candidate pool, gradient-driven feature
    selection), but every solve is done by SVC(kernel="linear") instead of
    Gurobi. Linear kernel because the feature space here is already the
    explicit quadratic pool built by build_kernel: a quadratic kernel on top
    of that would square it again (degree 4), which is wrong. The gradient
    that drives selection comes from SVC's dual_coef_ (y*alpha per support
    vector, 0 otherwise) instead of Gurobi's constraint .Pi - same quantity,
    same role, since both are the KKT multiplier on the margin constraint of
    the same soft-margin dual."""

    name = sys.argv[-1]
    dataset = pd.read_csv(f"{name}.csv")

    dataset = dataset.sample(frac=1, random_state=25).reset_index(drop=True)
    dataset.sort_values(by=dataset.columns.values[-1], inplace=True)

    columns = dataset.columns.values
    base_columns = columns[:-1]

    raw_base_features = dataset[base_columns].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    labels = np.where(labels == labels.min(), -1, 1)

    add_initial = configuration.get("add_initial", False)
    k = configuration["k"]
    rule = configuration["rule"]
    is_total = configuration["is_total"]
    lambda_value = configuration.get("lambda", None)

    n_negative = int(-sum(x for x in labels if x == -1))
    neg_chunks = np.array_split(np.arange(n_negative), k)
    pos_chunks = np.array_split(np.arange(n_negative, len(labels)), k)
    fold_of_row = np.empty(len(labels), dtype=int)
    for t in range(k):
        fold_of_row[neg_chunks[t]] = t
        fold_of_row[pos_chunks[t]] = t

    scaled_base_by_fold = []
    for i in range(k):
        train_mask = fold_of_row != i
        scaler = StandardScaler()
        scaler.fit(raw_base_features[train_mask])
        scaled_base_by_fold += [scaler.transform(raw_base_features)]

    kernel_by_fold = [
        build_kernel(base_columns, scaled_base_by_fold[i], add_initial)
        for i in range(k)
    ]

    data = {
        "K_fold": k,
        "lambda": lambda_value,
        "rule": rule.get_description(),
        "is_total": is_total,
        "add_initial": add_initial,
        "feature_initial_number": raw_base_features.shape[1] - 1,
        "kernel_dimension": len(kernel_by_fold[0]),
        "dataset_dimension": raw_base_features.shape[0],
        "execution_times": [],
        "iterations": [],
        "objectives": [],
        "recall": [],
        "precision": [],
        "accuracy": [],
        "FPR": [],
        "f1": [],
        "weights": [],
        "converged": [],
    }

    def optimize(
        datasets, labels, selected, k, skip, rule, data, kernel_by_fold, fold_of_row
    ):
        database = {
            "execution_times": [],
            "iterations": [],
            "objectives": [],
            "recall": [],
            "precision": [],
            "accuracy": [],
            "FPR": [],
            "f1": [],
            "weights": [],
            "converged": [],
            "gradient": [],
            "lambda": data.get("lambda", None),
        }

        for i in range(k):
            df = datasets[i]
            train_row_indices = np.where(fold_of_row != i)[0]
            test_row_indices = np.where(fold_of_row == i)[0]

            train_features = df.iloc[train_row_indices].to_numpy(dtype=float)
            train_labels = labels[train_row_indices]
            test_features = df.iloc[test_row_indices].to_numpy(dtype=float)
            test_labels = labels[test_row_indices]

            start = time.time()
            model = SVC(kernel="linear", C=1.0, max_iter=200_000_000)
            model.fit(train_features, train_labels)
            predictions = model.predict(test_features)
            end = time.time()

            w = model.coef_[0]
            b = model.intercept_[0]
            margin = train_labels * (train_features @ w + b)
            slack = np.clip(1 - margin, a_min=0, a_max=None)
            objective = 0.5 * float(np.sum(w**2)) + float(np.sum(slack))

            recall, precision, accuracy, fpr, f1 = evaluate(test_labels, predictions)

            database["execution_times"] += [end - start]
            database["iterations"] += [int(np.sum(model.n_iter_))]
            database["objectives"] += [objective]
            database["recall"] += [recall]
            database["precision"] += [precision]
            database["accuracy"] += [accuracy]
            database["FPR"] += [fpr]
            database["f1"] += [f1]
            database["weights"] += [w.tolist()]
            database["converged"] += [model.fit_status_ == 0]

            if not skip:
                # Dual multiplier from SVC: alpha_t = y_t * dual_coef_ on
                # support vectors, 0 otherwise - same role as Gurobi's .Pi
                # on the hyperplane constraint.
                alpha = np.zeros(len(train_features))
                alpha[model.support_] = (
                    train_labels[model.support_] * model.dual_coef_[0]
                )

                kernel = kernel_by_fold[i]
                gradient = [
                    -sum(
                        train_labels[t]
                        * alpha[t]
                        * kernel[c][1][int(train_row_indices[t])]
                        for t in range(len(train_features))
                    )
                    for c in range(len(kernel))
                ]

                database["gradient"] += [gradient]

        data["weights"] += [
            [
                sum(w[t] for w in database["weights"]) / k
                for t in range(len(database["weights"][0]))
            ]
        ]

        data["objectives"] += [sum(database["objectives"]) / k]
        data["execution_times"] += [sum(database["execution_times"]) / k]
        data["iterations"] += [sum(database["iterations"]) / k]
        data["recall"] += [sum(database["recall"]) / k]
        data["precision"] += [sum(database["precision"]) / k]
        data["accuracy"] += [sum(database["accuracy"]) / k]
        data["FPR"] += [sum(database["FPR"]) / k]
        data["f1"] += [sum(database["f1"]) / k]
        data["converged"] += [all(database["converged"])]

        if skip:
            return True, -1

        gradient = rule.get_best_gradient(database)
        if min(gradient) >= 0:
            return True, -1

        min_value = min(gradient)
        index = gradient.index(min_value)
        while selected[index] == 1 and min_value < 0:
            gradient[index] = 0
            min_value = min(gradient)
            index = gradient.index(min_value)

        if min_value >= 0:
            return True, -1

        selected[index] = 1
        return False, index

    if is_total:
        datasets = [
            pd.DataFrame({name: values for name, values in kernel_by_fold[i]})
            for i in range(k)
        ]

        start = time.time()
        optimize(
            datasets, labels, None, k, True, None, data, kernel_by_fold, fold_of_row
        )
        end = time.time()

        data["total_execution_time"] = end - start
        return data

    added = 0
    selected = [0 for _ in range(len(kernel_by_fold[0]))]
    datasets = [
        pd.DataFrame(scaled_base_by_fold[i], columns=base_columns) for i in range(k)
    ]

    start = time.time()
    while sum(selected) <= len(selected):
        is_optimal, index = optimize(
            datasets,
            labels,
            selected,
            k,
            is_total,
            rule,
            data,
            kernel_by_fold,
            fold_of_row,
        )

        if is_optimal:
            break

        added += 1
        col_name = kernel_by_fold[0][index][0]
        for i in range(k):
            datasets[i] = datasets[i].copy()
            datasets[i].insert(0, col_name, kernel_by_fold[i][index][1])

    end = time.time()

    data["total_execution_time"] = end - start
    data["new_feature_number"] = added
    data["final_feature_number"] = data["feature_initial_number"] + added
    data["selected"] = [i + 1 for i in range(len(selected)) if selected[i] == 1]

    return data


def main() -> None:
    rules = [
        BetterMinimizeNegativeFeaturesSR("minimize_negatives_better"),
        MedianGradientSR("median"),
        MinimizeNegativeFeaturesSR("minimize_negatives"),
        MaximizeMetricSR("maximize_recall", metric="recall"),
        MaximizeMetricSR("maximize_accuracy", metric="accuracy"),
        MaximizeMetricSR("maximize_precision", metric="precision"),
        MaximizeMetricSR("maximize_f1", metric="f1"),
        MinimizeMetricSR("minimize_FPR", metric="FPR"),
        MinimizeMetricSR("minimize_objective", metric="objectives"),
    ]

    tasks = []
    for k in range(10, 2, -1):
        for rule in rules:
            tasks += [{"rule": rule, "k": k, "is_total": False}]

        for lambda_value in [0, 0.5, 1, 2]:
            tasks += [
                {
                    "rule": MeanAndStdGradientSR("mean_and_std"),
                    "k": k,
                    "lambda": lambda_value,
                    "is_total": False,
                },
            ]

    # SVC baseline depends only on k, computed once per k (same dedup as
    # SVM_confronto_cg_d.py).
    ks = list(range(10, 2, -1))
    svc_results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_svc_experiment)({"k": k}) for k in ks
    )

    svm_results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_experiment_svm)(task) for task in tasks
    )

    hybrid_results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_experiment_hybrid)(task) for task in tasks
    )

    for row in svm_results:
        row["type"] = "svm"  # type: ignore
    for row in svc_results:
        row["type"] = "svc"  # type: ignore
    for row in hybrid_results:
        row["type"] = "hybrid"  # type: ignore

    results = svm_results + svc_results + hybrid_results  # type: ignore

    name = sys.argv[-1]
    with open(f"steroidi_{name}.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
