import pickle
from itertools import product

import numpy as np
from scipy.stats import friedmanchisquare

# Test di Friedman + post-hoc di Nemenyi per capire se esiste un valore (o un
# piccolo pool) di screening_percentile e filter_threshold da fissare come
# default per le macchine di assemblaggio 28+, cosi' come gia' fatto per
# lambda=3 e screening_rule="correlation" - se anche questi due si fissano,
# l'unico iperparametro rimasto da stimare via nested CV e' C.
#
# Dati: iterazione 27 (27_macchina1_screening_filtro), griglia 9x9 su
# screening_percentile x filter_threshold, 2 dataset (churn, orange) x 2
# varianti (normale, sbilanciata) x 5 outer fold. Le osservazioni sono
# l'MCC del fit finale sull'outer fold, per la combo scr/filt con la C
# scelta migliore su quel fold specifico (non l'MCC medio sui 5 fold, qui
# serve il dettaglio per-fold per appaiare correttamente le osservazioni).

PERCENTILES = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
THRESHOLDS = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
DATASETS = ["churn", "orange"]
VARIANTS = ["normale", "sbilanciata"]
N_FOLDS = 5

# Valore critico q_alpha di Nemenyi (Demsar 2006, tabella standard) per
# alpha=0.05, indicizzato per numero di trattamenti k.
NEMENYI_Q005 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
    7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
}


def load_extracted():
    with open("/tmp/extracted_mcc.pkl", "rb") as f:
        return pickle.load(f)


def build_blocks_for_screening(extracted, datasets):
    """Blocchi = (dataset, variant, filter_threshold, fold); trattamenti = screening_percentile."""
    blocks = list(product(datasets, VARIANTS, THRESHOLDS, range(N_FOLDS)))
    matrix = np.zeros((len(blocks), len(PERCENTILES)))
    for bi, (ds, variant, t, fold_i) in enumerate(blocks):
        for pi, p in enumerate(PERCENTILES):
            matrix[bi, pi] = extracted[(ds, variant, fold_i, p, t)]
    return matrix


def build_blocks_for_filter(extracted, datasets):
    """Blocchi = (dataset, variant, screening_percentile, fold); trattamenti = filter_threshold."""
    blocks = list(product(datasets, VARIANTS, PERCENTILES, range(N_FOLDS)))
    matrix = np.zeros((len(blocks), len(THRESHOLDS)))
    for bi, (ds, variant, p, fold_i) in enumerate(blocks):
        for ti, t in enumerate(THRESHOLDS):
            matrix[bi, ti] = extracted[(ds, variant, fold_i, p, t)]
    return matrix


def friedman_and_nemenyi(matrix, treatment_labels, name):
    """matrix: (n_blocks, k_treatments). Righe = blocchi, colonne = trattamenti.
    Rank piu' basso = MCC migliore in quel blocco (rank 1 = il migliore)."""
    n_blocks, k = matrix.shape
    stat, pvalue = friedmanchisquare(*[matrix[:, j] for j in range(k)])

    # Rank per blocco: MCC piu' alto -> rank piu' basso (1 = migliore).
    ranks = np.zeros_like(matrix)
    for bi in range(n_blocks):
        order = np.argsort(-matrix[bi, :])  # indice del migliore per primo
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

    print("############ SCREENING_PERCENTILE ############")
    m_agg = build_blocks_for_screening(extracted, DATASETS)
    results["screening_aggregato"] = friedman_and_nemenyi(m_agg, PERCENTILES, "screening_percentile - aggregato (churn+orange)")
    for ds in DATASETS:
        m_ds = build_blocks_for_screening(extracted, [ds])
        results[f"screening_{ds}"] = friedman_and_nemenyi(m_ds, PERCENTILES, f"screening_percentile - solo {ds}")

    print("\n############ FILTER_THRESHOLD ############")
    m_agg_f = build_blocks_for_filter(extracted, DATASETS)
    results["filtro_aggregato"] = friedman_and_nemenyi(m_agg_f, THRESHOLDS, "filter_threshold - aggregato (churn+orange)")
    for ds in DATASETS:
        m_ds_f = build_blocks_for_filter(extracted, [ds])
        results[f"filtro_{ds}"] = friedman_and_nemenyi(m_ds_f, THRESHOLDS, f"filter_threshold - solo {ds}")

    with open("risultati_macchina1_screening_filtro/friedman_nemenyi_results.pkl", "wb") as f:
        pickle.dump(results, f)

    return results


if __name__ == "__main__":
    main()
