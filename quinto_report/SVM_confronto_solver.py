import json
import math
import os
import sys
import time

import gurobipy as gp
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
    SelectionRule,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_kernel(base_columns, base_features, add_initial):
    kernel = []
    for i in range(len(base_columns)):
        if add_initial:
            kernel_name = base_columns[i]
            kernel += [
                (kernel_name, [base_features[t][i] for t in range(len(base_features))])
            ]

        for j in range(i, len(base_columns)):
            m = 1 if i == j else math.sqrt(2)

            kernel_name = f"{base_columns[i].strip()}#{base_columns[j].strip()}"
            kernel += [
                (
                    kernel_name,
                    [
                        m * base_features[t][i] * base_features[t][j]
                        for t in range(len(base_features))
                    ],
                )
            ]

    return kernel


def evaluate_dual(y_true, y_prediction):
    y_true = np.array(y_true)
    y_prediction = np.array(y_prediction)

    TP = int(np.sum((y_prediction == 1) & (y_true == 1)))
    FP = int(np.sum((y_prediction == 1) & (y_true == -1)))
    TN = int(np.sum((y_prediction == -1) & (y_true == -1)))
    FN = int(np.sum((y_prediction == -1) & (y_true == 1)))

    recall = TP / (TP + FN) if (TP + FN) else 0
    precision = TP / (TP + FP) if (TP + FP) else 0
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    fpr = FP / (FP + TN) if (FP + TN) else 1
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0

    return recall, precision, accuracy, fpr, f1


def fit_dual(train_features, train_labels, test_features, test_labels):
    """Solve the exact same soft-margin problem in the dual (SVC/libsvm,
    kernel='linear', so no kernel trick and no re-derivation of the feature
    space: it sees precisely the explicit columns the primal model sees).
    C=1.0 matches the primal objective 0.5*||w||^2 + sum(slack)."""

    train_X = np.array(train_features)
    train_y = np.array(train_labels)
    test_X = np.array(test_features)

    start = time.time()
    model = SVC(kernel="linear", C=1.0, max_iter=200_000_000)
    model.fit(train_X, train_y)
    predictions = model.predict(test_X)
    end = time.time()

    w = model.coef_[0]
    b = model.intercept_[0]
    margin = train_y * (train_X @ w + b)
    slack = np.clip(1 - margin, a_min=0, a_max=None)
    objective = 0.5 * float(np.sum(w**2)) + float(np.sum(slack))

    recall, precision, accuracy, fpr, f1 = evaluate_dual(test_labels, predictions)

    return {
        "execution_time": end - start,
        "iterations": int(np.sum(model.n_iter_)),
        "converged": model.fit_status_ == 0,
        "objective": objective,
        "recall": recall,
        "precision": precision,
        "accuracy": accuracy,
        "FPR": fpr,
        "f1": f1,
        "weights": w.tolist(),
        "predictions": predictions.tolist(),
    }


def avg_pair(pairs, k):
    return (
        sum(p for p, _ in pairs) / k,
        sum(d for _, d in pairs) / k,
    )


def run_experiment(configuration):
    # Setup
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

    # Fold membership: same partition logic as SVM_K_fold_regole_parallelo.py
    n_negative = int(-sum(x for x in labels if x == -1))
    neg_chunks = np.array_split(np.arange(n_negative), k)
    pos_chunks = np.array_split(np.arange(n_negative, len(labels)), k)
    fold_of_row = np.empty(len(labels), dtype=int)
    for t in range(k):
        fold_of_row[neg_chunks[t]] = t
        fold_of_row[pos_chunks[t]] = t

    # Fit-train-only scaling, one scaler per fold (same as SVM_K_fold_regole_parallelo.py).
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
        "converged_dual": [],
        "weight_distance": [],
        "cosine_similarity": [],
        "prediction_agreement": [],
    }

    def ML_things(model, to_test: list[tuple]):
        weights = [var.X for var in model.getVars() if var.VarName.startswith("w")]
        b = next(var.X for var in model.getVars() if var.VarName.startswith("b"))

        predictions = []
        TP, FP, TN, FN = 0, 0, 0, 0

        for x, label in to_test:
            culo = sum(x[i] * weights[i] for i in range(len(x))) + b
            results = 1 if culo >= 0 else -1
            predictions += [results]
            match [results, label]:
                case [1, 1]:
                    TP += 1
                case [1, -1]:
                    FP += 1
                case [-1, 1]:
                    FN += 1
                case [-1, -1]:
                    TN += 1

        try:
            recall = TP / (TP + FN)
        except ZeroDivisionError:
            recall = 0
        try:
            precision = TP / (TP + FP)
        except ZeroDivisionError:
            precision = 0
        accuracy = (TP + TN) / (TP + TN + FP + FN)
        try:
            false_positive_rate = FP / (FP + TN)
        except ZeroDivisionError:
            false_positive_rate = 1
        try:
            f1 = (2 * precision * recall) / (precision + recall)
        except ZeroDivisionError:
            f1 = 0

        return recall, precision, accuracy, false_positive_rate, f1, predictions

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
            "converged_dual": [],
            "weight_distance": [],
            "cosine_similarity": [],
            "prediction_agreement": [],
            "gradient": [],
            "lambda": data.get("lambda", None),
        }

        for i in range(k):
            df = datasets[i]
            train_row_indices = np.where(fold_of_row != i)[0]
            test_row_indices = np.where(fold_of_row == i)[0]

            train_features = df.iloc[train_row_indices].to_numpy(dtype=float).tolist()
            train_labels = labels[train_row_indices].tolist()

            test_features = df.iloc[test_row_indices].to_numpy(dtype=float).tolist()
            test_labels = labels[test_row_indices].tolist()

            to_test = list(zip(test_features, test_labels))

            # Primal: Gurobi, same explicit feature matrix
            model = gp.Model("SVM_confronto_solver")
            model.setParam("Threads", 1)
            model.setParam("OutputFlag", 0)
            model.setParam("Method", 2)
            model.setParam("Crossover", 0)
            model.setParam("LogFile", os.devnull)

            w = model.addVars(len(train_features[0]), lb=-gp.GRB.INFINITY, name="w")
            b = model.addVar(name="b")
            slack = model.addVars(len(train_features), lb=0.0, name="slack")

            for t, (feature, label) in enumerate(zip(train_features, train_labels)):
                model.addConstr(
                    label * (gp.quicksum(w[j] * feature[j] for j in range(len(w))) + b)
                    >= 1 - slack[t],
                    name=f"hyperplane_{t}",
                )

            model.setObjective(
                0.5 * gp.quicksum(wi * wi for wi in w.values()) + slack.sum(),
                gp.GRB.MINIMIZE,
            )

            model.optimize()

            primal_weights = [
                var.X for var in model.getVars() if var.VarName.startswith("w")
            ]

            (
                primal_recall,
                primal_precision,
                primal_accuracy,
                primal_fpr,
                primal_f1,
                primal_predictions,
            ) = ML_things(model, to_test)  # type: ignore

            # Dual: SVC, same explicit feature matrix, no kernel trick
            dual = fit_dual(train_features, train_labels, test_features, test_labels)

            primal_w_arr = np.array(primal_weights)
            dual_w_arr = np.array(dual["weights"])
            norm_product = np.linalg.norm(primal_w_arr) * np.linalg.norm(dual_w_arr)

            weight_distance = float(np.linalg.norm(primal_w_arr - dual_w_arr))
            cosine_similarity = (
                float(np.dot(primal_w_arr, dual_w_arr) / norm_product)
                if norm_product
                else 0.0
            )
            prediction_agreement = float(
                np.mean(np.array(primal_predictions) == np.array(dual["predictions"]))
            )

            database["execution_times"] += [(model.Runtime, dual["execution_time"])]
            database["iterations"] += [(model.BarIterCount, dual["iterations"])]
            database["objectives"] += [(model.ObjVal, dual["objective"])]
            database["recall"] += [(primal_recall, dual["recall"])]
            database["precision"] += [(primal_precision, dual["precision"])]
            database["accuracy"] += [(primal_accuracy, dual["accuracy"])]
            database["FPR"] += [(primal_fpr, dual["FPR"])]
            database["f1"] += [(primal_f1, dual["f1"])]
            database["weights"] += [(primal_weights, dual["weights"])]
            database["converged_dual"] += [dual["converged"]]
            database["weight_distance"] += [weight_distance]
            database["cosine_similarity"] += [cosine_similarity]
            database["prediction_agreement"] += [prediction_agreement]

            if not skip:
                # Selection stays driven only by the primal model, same as
                # SVM_K_fold_regole_parallelo.py: the dual run here is only
                # an evaluation on the same space, it never picks features.
                dual_multiplier = [
                    model.getConstrByName(f"hyperplane_{t}").Pi  # type: ignore
                    for t in range(len(train_features))
                ]

                kernel = kernel_by_fold[i]
                gradient = [
                    -sum(
                        train_labels[t]
                        * dual_multiplier[t]
                        * kernel[c][1][int(train_row_indices[t])]
                        for t in range(len(train_features))
                    )
                    for c in range(len(kernel))
                ]

                database["gradient"] += [gradient]

        data["weights"] += [
            (
                [
                    sum(w[0][t] for w in database["weights"]) / k
                    for t in range(len(database["weights"][0][0]))
                ],
                [
                    sum(w[1][t] for w in database["weights"]) / k
                    for t in range(len(database["weights"][0][1]))
                ],
            )
        ]

        data["objectives"] += [avg_pair(database["objectives"], k)]
        data["execution_times"] += [avg_pair(database["execution_times"], k)]
        data["iterations"] += [avg_pair(database["iterations"], k)]
        data["recall"] += [avg_pair(database["recall"], k)]
        data["precision"] += [avg_pair(database["precision"], k)]
        data["accuracy"] += [avg_pair(database["accuracy"], k)]
        data["FPR"] += [avg_pair(database["FPR"], k)]
        data["f1"] += [avg_pair(database["f1"], k)]
        data["converged_dual"] += [all(database["converged_dual"])]
        data["weight_distance"] += [sum(database["weight_distance"]) / k]
        data["cosine_similarity"] += [sum(database["cosine_similarity"]) / k]
        data["prediction_agreement"] += [sum(database["prediction_agreement"]) / k]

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

    # Execution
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
    tasks = []
    for k in range(10, 2, -1):
        tasks += [
            {
                "rule": BetterMinimizeNegativeFeaturesSR("minimize_negatives_better"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MedianGradientSR("median"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MinimizeNegativeFeaturesSR("minimize_negatives"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MaximizeMetricSR("maximize_recall", metric="recall"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MaximizeMetricSR("maximize_accuracy", metric="accuracy"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MaximizeMetricSR("maximize_precision", metric="precision"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MaximizeMetricSR("maximize_f1", metric="f1"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MinimizeMetricSR("minimize_FPR", metric="FPR"),
                "k": k,
                "is_total": False,
            },
            {
                "rule": MinimizeMetricSR("minimize_objective", metric="objectives"),
                "k": k,
                "is_total": False,
            },
        ]

        for lambda_value in [0, 0.5, 1, 2]:
            tasks += [
                {
                    "rule": MeanAndStdGradientSR("mean_and_std"),
                    "k": k,
                    "lambda": lambda_value,
                    "is_total": False,
                },
            ]

        tasks += [
            {
                "rule": SelectionRule("no_rule"),
                "k": k,
                "is_total": True,
            },
            {
                "rule": SelectionRule("no_rule"),
                "k": k,
                "is_total": True,
                "add_initial": True,
            },
        ]

    data = Parallel(n_jobs=32, verbose=10)(
        delayed(run_experiment)(task) for task in tasks
    )

    name = sys.argv[-1]
    with open(f"solver_{name}.json", "w") as f:
        json.dump(data, f)


if __name__ == "__main__":
    main()
