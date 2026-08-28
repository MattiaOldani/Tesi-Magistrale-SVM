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
from SVM_K_fold_regole_parallelo import run_experiment


def quadratic_kernel(X, Y):
    return (X @ Y.T) ** 2


def load_dataset():
    name = sys.argv[-1]
    dataset = pd.read_csv(f"{name}.csv")
    dataset = dataset.sample(frac=1, random_state=25).reset_index(drop=True)
    dataset.sort_values(by=dataset.columns.values[-1], inplace=True)

    columns = dataset.columns.values
    features = dataset[columns[:-1]].to_numpy(dtype=float)
    labels = dataset[columns[-1]].to_numpy()
    labels = np.where(labels == labels.min(), -1, 1)

    return features, labels


def k_fold_splits(features, labels, k):
    n_negative = int(-sum(x for x in labels if x == -1))

    negative_features = np.array_split(features[:n_negative], k)
    positive_features = np.array_split(features[n_negative:], k)
    negative_labels = np.array_split(labels[:n_negative], k)
    positive_labels = np.array_split(labels[n_negative:], k)

    for i in range(k):
        test_X = np.concatenate([negative_features[i], positive_features[i]])
        test_y = np.concatenate([negative_labels[i], positive_labels[i]])

        train_X = np.concatenate(
            [negative_features[t] for t in range(k) if t != i]
            + [positive_features[t] for t in range(k) if t != i]
        )
        train_y = np.concatenate(
            [negative_labels[t] for t in range(k) if t != i]
            + [positive_labels[t] for t in range(k) if t != i]
        )

        yield train_X, train_y, test_X, test_y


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

    return recall, precision, accuracy, fpr, f1


def run_svc_experiment(configuration):
    k = configuration["k"]

    features, labels = load_dataset()

    data = {
        "K_fold": k,
        "kernel": "quadratic",
        "feature_initial_number": features.shape[1],
        "dataset_dimension": features.shape[0],
        "recall": [],
        "precision": [],
        "accuracy": [],
        "FPR": [],
        "f1": [],
        "converged": [],
    }

    start = time.time()
    for train_X, train_y, test_X, test_y in k_fold_splits(features, labels, k):
        scaler = StandardScaler()
        train_X = scaler.fit_transform(train_X)
        test_X = scaler.transform(test_X)

        model = SVC(kernel=quadratic_kernel, C=1.0, max_iter=200_000_000)
        model.fit(train_X, train_y)
        predictions = model.predict(test_X)

        recall, precision, accuracy, fpr, f1 = evaluate(test_y, predictions)

        data["recall"] += [recall]
        data["precision"] += [precision]
        data["accuracy"] += [accuracy]
        data["FPR"] += [fpr]
        data["f1"] += [f1]
        data["converged"] += [model.fit_status_ == 0]
    end = time.time()

    data["total_execution_time"] = end - start

    for metric in ("recall", "precision", "accuracy", "FPR", "f1"):
        data[metric] = sum(data[metric]) / k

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

    svm_tasks = []
    for k in range(10, 2, -1):
        for rule in rules:
            svm_tasks += [{"rule": rule, "k": k, "is_total": False}]

        for lambda_value in [0, 0.5, 1, 2]:
            svm_tasks += [
                {
                    "rule": MeanAndStdGradientSR("mean_and_std"),
                    "k": k,
                    "lambda": lambda_value,
                    "is_total": False,
                },
            ]

    # SVC result depends only on k, not on rule/lambda: compute once per k
    # instead of once per svm task (13x fewer, otherwise identical fits).
    ks = list(range(10, 2, -1))
    svc_results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_svc_experiment)({"k": k}) for k in ks
    )

    svm_results = Parallel(n_jobs=32, verbose=10)(
        delayed(run_experiment)(task) for task in svm_tasks
    )

    for svm in svm_results:
        svm["type"] = "svm"  # type: ignore
    for svc in svc_results:
        svc["type"] = "svc"  # type: ignore

    results = svm_results + svc_results  # type: ignore

    name = sys.argv[-1]
    with open(f"confronto_{name}.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
