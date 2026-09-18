import pickle
from itertools import product

import numpy as np
from scipy.stats import friedmanchisquare

# Test di Friedman + post-hoc di Nemenyi sulla dimensione "patience", stesso
# metodo gia' usato in 27 per screening_percentile/filter_threshold (vedi
# friedman_screening_filtro.py li'). Obiettivo: derivare un pool ridotto di
# valori di patience da fissare come default nella macchina 4 (30,
# rimozione colonne), coerente col principio "l'unico iperparametro da
# stimare via nested CV resta C".
#
# Dati: iterazione 29 (29_macchina3_stopping), griglia screening_percentile
# (3) x filter_threshold (3) x patience (9) = 81 combo, 2 dataset (churn,
# orange) x 2 varianti (normale, sbilanciata) x 5 outer fold. Blocchi =
# (dataset, variante, screening_percentile, filter_threshold, fold) per
# isolare l'effetto marginale della patience tenendo tutto il resto fisso -
# qui i "parametri altri" sono DUE (screening e filtro), a differenza della
# 27 dove ce n'era uno solo, quindi i blocchi sono piu' numerosi (180 invece
# di 90 per dataset singolo, 2*2*3*3*5=180 aggregato... vedi sotto).

SCREENING_PERCENTILES = [0.7, 0.8, 0.9]
FILTER_THRESHOLDS = [0.1, 0.2, 0.3]
PATIENCE_VALUES = [1, 2, 3, 5, 8, 13, 21, 34, 55]
DATASETS = ["churn", "orange"]
VARIANTS = ["normale", "sbilanciata"]
N_FOLDS = 5

# Valore critico q_alpha di Nemenyi (Demsar 2006, tabella standard) per
# alpha=0.05, indicizzato per numero di trattamenti k. k=9 qui (9 valori di
# patience), stesso valore gia' usato in 27 per screening_percentile.
NEMENYI_Q005 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
    7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
}


def load_extracted():
    with open("/tmp/extracted_mcc_29.pkl", "rb") as f:
        return pickle.load(f)


def build_blocks(extracted, datasets):
    """Blocchi = (dataset, variant, screening_percentile, filter_threshold,
    fold); trattamenti = patience."""
    blocks = list(
        product(datasets, VARIANTS, SCREENING_PERCENTILES, FILTER_THRESHOLDS, range(N_FOLDS))
    )
    matrix = np.zeros((len(blocks), len(PATIENCE_VALUES)))
    for bi, (ds, variant, p, t, fold_i) in enumerate(blocks):
        for pati, pat in enumerate(PATIENCE_VALUES):
            matrix[bi, pati] = extracted[(ds, variant, fold_i, p, t, pat)]
    return matrix


def friedman_and_nemenyi(matrix, treatment_labels, name):
    """matrix: (n_blocks, k_treatments). Rank piu' basso = MCC migliore in
    quel blocco (rank 1 = il migliore)."""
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
    pool_labels = sorted(treatment_labels[i] for i in pool_idx)

    print(f"\n=== {name} ===")
    print(f"n_blocks={n_blocks}, k={k}")
    print(f"Friedman: statistic={stat:.4f}, p-value={pvalue:.3e}")
    print(f"Nemenyi CD (alpha=0.05, q={q_alpha}): {cd:.4f}")
    ranking = sorted(zip(treatment_labels, mean_ranks), key=lambda x: x[1])
    for label, r in ranking:
        marker = " *" if label in pool_labels else ""
        print(f"  {label:>5}: rank medio = {r:.3f}{marker}")
    print(f"Pool vincitore (entro CD dal migliore): {pool_labels}")

    return {
        "stat": stat,
        "pvalue": pvalue,
        "cd": cd,
        "mean_ranks": dict(zip(treatment_labels, mean_ranks.tolist())),
        "pool": pool_labels,
        "n_blocks": n_blocks,
    }


def main():
    extracted = load_extracted()
    results = {}

    print("############ PATIENCE ############")
    m_agg = build_blocks(extracted, DATASETS)
    results["patience_aggregato"] = friedman_and_nemenyi(
        m_agg, PATIENCE_VALUES, "patience - aggregato (churn+orange)"
    )
    for ds in DATASETS:
        m_ds = build_blocks(extracted, [ds])
        results[f"patience_{ds}"] = friedman_and_nemenyi(
            m_ds, PATIENCE_VALUES, f"patience - solo {ds}"
        )

    with open("risultati_macchina3_stopping/friedman_nemenyi_results.pkl", "wb") as f:
        pickle.dump(results, f)

    return results


if __name__ == "__main__":
    main()
