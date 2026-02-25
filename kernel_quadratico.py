import numpy as np
import pandas as pd

# from math import sqrt
from sklearn.preprocessing import PolynomialFeatures


# Initial data
dataset = pd.read_csv("features.csv")

features = dataset[[f"f{str(n).zfill(2)}" for n in range(1, 11)]].values
labels = dataset["label"].values

features_index = dataset[[f"f{str(n).zfill(2)}" for n in range(1, 11)]].columns.values

# Hand kernel data
kernel_features_index = [f"{index}^2" for index in features_index]
for i, f1 in enumerate(features_index):
    for f2 in features_index[i + 1 :]:
        kernel_features_index += [f"{f1}{f2}"]

assert (
    len(kernel_features_index) == (len(features_index) ** 2 + len(features_index)) / 2
)

kernel_features = []
for i, feature in enumerate(features):
    row = []
    for s, f1 in enumerate(feature):
        row += [f1**2]
        for f2 in feature[s + 1 :]:
            row += [f1 * f2]
            # row += [sqrt(2) * f1 * f2]

    kernel_features += [row]

kernel_features = pd.DataFrame(kernel_features, columns=kernel_features_index)

assert len(kernel_features) == len(features)

# Sklearn kernel data
kernel = PolynomialFeatures(degree=(2, 2), include_bias=False)
s_kernel_features = pd.DataFrame(
    kernel.fit_transform(features), columns=kernel_features_index
)

assert len(s_kernel_features) == len(features)
assert len(s_kernel_features) == len(kernel_features)

# Checks
difference = kernel_features - s_kernel_features

print(np.linalg.norm(difference.values, ord="fro"))
