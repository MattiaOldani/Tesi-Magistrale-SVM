"""Check of the 59 columns (run by hand: python3 test_59_monomi.py).

exact: summing phi_m(x) phi_m(z) over ALL monomials of degree d gives the
polynomial kernel (x.z)^d. rbf: summing over degrees 0..D (degree 0 and 1
from initial_features, the others from monomial_columns) approaches the
Gaussian kernel exp(-gamma ||x - z||^2) as D grows. exact_pool: degree-3 pool
built from all degree-2 monomials has no duplicates and equals all multisets."""

import itertools
import math
import os
import sys

import numpy as np

os.environ["SMOKE"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "57_selezione_multipla"))
import svm_57_batch_variabile as v  # noqa: E402

rng = np.random.default_rng(0)
x = rng.normal(size=(2, 4)) * 0.7
p = x.shape[1]


def all_combos(d):
    return list(itertools.combinations_with_replacement(range(p), d))


v.KERNEL = "exact"
for d in (2, 3, 4):
    cols = v.monomial_columns(x, all_combos(d), None)
    assert np.isclose(cols[0] @ cols[1], (x[0] @ x[1]) ** d), d

v.KERNEL = "rbf"
for g in (0.1, 1.0):
    gamma = g / p
    feats = [v.initial_features(x, g)] + [v.monomial_columns(x, all_combos(d), g) for d in range(2, 12)]
    phi = np.hstack(feats)
    target = math.exp(-gamma * np.sum((x[0] - x[1]) ** 2))
    assert np.isclose(phi[0] @ phi[1], target, rtol=1e-9), (g, phi[0] @ phi[1], target)

v.KERNEL = "exact"
combos, _ = v.exact_pool(3, p, [x], all_combos(2), None)
assert combos == sorted(set(combos)) == all_combos(3)
combos2, _ = v.exact_pool(2, p, [x], None, None)
assert combos2 == all_combos(2)
print("ok")
