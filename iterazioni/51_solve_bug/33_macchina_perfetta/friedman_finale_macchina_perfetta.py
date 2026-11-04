"""Test di Friedman + post-hoc di Nemenyi su screening_percentile (3
livelli) e test di Wilcoxon appaiato su filter_threshold e patience (2
livelli ciascuno, gia' ridotti dall'analisi sulla 29) sui dati della 33
(macchina_perfetta, 12 combo, MAX_DEGREE senza cap pratico).

Obiettivo: fissare UN SOLO valore per ciascuno dei tre iperparametri
(screening, filtro, patience), uguale per entrambi i dataset (principio
dataset-agnostic esteso anche al valore finale, non solo alla regola di
generazione della griglia), cosi' che l'unico vero target di nested-CV
resti C.

Dati: churn/macchina_perfetta_churn.json, orange/macchina_perfetta_orange.json
- 12 combo (screening 3 x filtro 2 x patience 2) x 2 dataset x 2 varianti x
5 outer fold.
"""

import json
from itertools import product

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

SCREENING_PERCENTILES = [0.7, 0.8, 0.9]
FILTER_THRESHOLDS = [0.1, 0.2]
PATIENCE_VALUES = [34, 55]
DATASETS = ["churn", "orange"]
VARIANTS = ["normale", "sbilanciata"]
N_FOLDS = 5

NEMENYI_Q005 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
    7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
}


def load(name):
    with open(f"{name}/macchina_perfetta_{name}.json") as f:
        return json.load(f)


def extract_all():
    """dict[(dataset, variant, fold, screening, filter, patience)] -> mcc"""
    extracted = {}
    for ds in DATASETS:
        d = load(ds)
        for fold_i, fold in enumerate(d["outer_folds"]):
            for variant in VARIANTS:
                for p in SCREENING_PERCENTILES:
                    for tau in FILTER_THRESHOLDS:
                        for pat in PATIENCE_VALUES:
                            key = f"scr{p:.1f}_filt{tau:.1f}_pat{pat}"
                            entry = fold[variant]["macchina_perfetta"][key]
                            mcc = entry["svm"]["mcc"] if entry["svm"] is not None else np.nan
                            extracted[(ds, variant, fold_i, p, tau, pat)] = mcc
    return extracted


def build_blocks_screening(extracted, datasets):
    blocks = list(product(datasets, VARIANTS, FILTER_THRESHOLDS, PATIENCE_VALUES, range(N_FOLDS)))
    matrix = np.zeros((len(blocks), len(SCREENING_PERCENTILES)))
    for bi, (ds, variant, tau, pat, fold_i) in enumerate(blocks):
        for pi, p in enumerate(SCREENING_PERCENTILES):
            matrix[bi, pi] = extracted[(ds, variant, fold_i, p, tau, pat)]
    return matrix


def build_blocks_filter(extracted, datasets):
    blocks = list(product(datasets, VARIANTS, SCREENING_PERCENTILES, PATIENCE_VALUES, range(N_FOLDS)))
    matrix = np.zeros((len(blocks), len(FILTER_THRESHOLDS)))
    for bi, (ds, variant, p, pat, fold_i) in enumerate(blocks):
        for ti, tau in enumerate(FILTER_THRESHOLDS):
            matrix[bi, ti] = extracted[(ds, variant, fold_i, p, tau, pat)]
    return matrix


def build_blocks_patience(extracted, datasets):
    blocks = list(product(datasets, VARIANTS, SCREENING_PERCENTILES, FILTER_THRESHOLDS, range(N_FOLDS)))
    matrix = np.zeros((len(blocks), len(PATIENCE_VALUES)))
    for bi, (ds, variant, p, tau, fold_i) in enumerate(blocks):
        for pati, pat in enumerate(PATIENCE_VALUES):
            matrix[bi, pati] = extracted[(ds, variant, fold_i, p, tau, pat)]
    return matrix


def friedman_and_nemenyi(matrix, treatment_labels, name):
    n_blocks, k = matrix.shape
    stat, pvalue = friedmanchisquare(*[matrix[:, j] for j in range(k)])

    ranks = np.zeros_like(matrix)
    for bi in range(n_blocks):
        order = np.argsort(-matrix[bi, :])
        r = np.empty(k)
        r[order] = np.arange(1, k + 1)
        ranks[bi, :] = r
    mean_ranks = ranks.mean(axis=0)

    q_alpha = NEMENYI_Q005[k]
    cd = q_alpha * np.sqrt(k * (k + 1) / (6.0 * n_blocks))

    order = np.argsort(mean_ranks)
    best_idx = order[0]
    best_rank = mean_ranks[best_idx]
    pool_idx = [i for i in range(k) if mean_ranks[i] - best_rank < cd]
    pool_labels = [treatment_labels[i] for i in pool_idx]

    print(f"\n=== {name} ===")
    print(f"n_blocks={n_blocks}, k={k}")
    print(f"Friedman: statistic={stat:.4f}, p-value={pvalue:.3e}")
    print(f"Nemenyi CD (alpha=0.05, q={q_alpha}): {cd:.4f}")
    ranking = sorted(zip(treatment_labels, mean_ranks), key=lambda x: x[1])
    for label, r in ranking:
        marker = " *" if label in pool_labels else ""
        print(f"  {label}: rank medio = {r:.3f}{marker}")
    print(f"Vincitore singolo (rank piu' basso): {treatment_labels[best_idx]}")
    print(f"Pool entro CD dal migliore: {pool_labels}")


def wilcoxon_pair(matrix, treatment_labels, name):
    n_blocks, k = matrix.shape
    assert k == 2
    a, b = matrix[:, 0], matrix[:, 1]
    stat, pvalue = wilcoxon(a, b)
    mean_a, mean_b = a.mean(), b.mean()
    print(f"\n=== {name} ===")
    print(f"n_blocks={n_blocks}")
    print(f"Wilcoxon appaiato: statistic={stat:.4f}, p-value={pvalue:.3e}")
    print(f"  {treatment_labels[0]}: mcc medio = {mean_a:.4f}")
    print(f"  {treatment_labels[1]}: mcc medio = {mean_b:.4f}")
    winner = treatment_labels[0] if mean_a >= mean_b else treatment_labels[1]
    significant = pvalue < 0.05
    print(f"Differenza significativa: {significant}")
    print(f"Vincitore (mcc medio piu' alto): {winner}{' (non significativo, quasi equivalenti)' if not significant else ''}")


def main():
    extracted = extract_all()

    print("############ SCREENING_PERCENTILE ############")
    friedman_and_nemenyi(
        build_blocks_screening(extracted, DATASETS), SCREENING_PERCENTILES,
        "screening - aggregato (churn+orange)"
    )
    for ds in DATASETS:
        friedman_and_nemenyi(
            build_blocks_screening(extracted, [ds]), SCREENING_PERCENTILES,
            f"screening - solo {ds}"
        )

    print("\n############ FILTER_THRESHOLD ############")
    wilcoxon_pair(
        build_blocks_filter(extracted, DATASETS), FILTER_THRESHOLDS,
        "filtro - aggregato (churn+orange)"
    )
    for ds in DATASETS:
        wilcoxon_pair(
            build_blocks_filter(extracted, [ds]), FILTER_THRESHOLDS,
            f"filtro - solo {ds}"
        )

    print("\n############ PATIENCE ############")
    wilcoxon_pair(
        build_blocks_patience(extracted, DATASETS), PATIENCE_VALUES,
        "patience - aggregato (churn+orange)"
    )
    for ds in DATASETS:
        wilcoxon_pair(
            build_blocks_patience(extracted, [ds]), PATIENCE_VALUES,
            f"patience - solo {ds}"
        )


if __name__ == "__main__":
    main()
