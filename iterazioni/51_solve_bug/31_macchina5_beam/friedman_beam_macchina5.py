"""Test di Friedman + post-hoc di Nemenyi sul beam_width, iterazione 31.

A differenza di screening/filtro/patience (stesso pool di trattamenti su
entrambi i dataset), il beam_width ha un range diverso per dataset
(1..n_base, 13 su churn, 15 su orange) - non ha senso un test aggregato
unico sui due insiemi di trattamenti diversi, quindi il test va fatto
SEPARATAMENTE per dataset (blocchi = variante x screening_percentile x
filter_threshold x fold, trattamenti = beam_width).
"""
import json
from itertools import product

import numpy as np
from scipy.stats import friedmanchisquare

SCREENING = [0.7, 0.8, 0.9]
FILTRO = [0.1, 0.2, 0.3]
VARIANTS = ["normale", "sbilanciata"]
N_FOLDS = 5

# Demsar 2006, tabella q_alpha=0.05 per k trattamenti (Nemenyi post-hoc).
NEMENYI_Q005 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
    7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
    12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391,
}


def load(ds):
    with open(f"{ds}/macchina5_beam_{ds}.json") as f:
        return json.load(f)


def extract_mcc(d, variant, scr, filt, beam, fold_i):
    key = f"scr{scr:.1f}_filt{filt:.1f}_beam{beam}"
    return d["outer_folds"][fold_i][variant]["macchina5"][key]["svm"]["mcc"]


def run_for_dataset(ds, n_base):
    d = load(ds)
    beams = list(range(1, n_base + 1))
    k = len(beams)
    blocks = list(product(VARIANTS, SCREENING, FILTRO, range(N_FOLDS)))
    N = len(blocks)
    matrix = np.zeros((N, k))
    for bi, (variant, scr, filt, fold_i) in enumerate(blocks):
        for ti, beam in enumerate(beams):
            matrix[bi, ti] = extract_mcc(d, variant, scr, filt, beam, fold_i)

    stat, p = friedmanchisquare(*[matrix[:, ti] for ti in range(k)])
    print(f"\n=== {ds} (n_base={n_base}, k={k} trattamenti, N={N} blocchi) ===")
    print(f"Friedman: statistica={stat:.2f}, p={p:.3e}")

    # ranghi per blocco (1 = migliore, MCC piu' alto -> rango piu' basso)
    ranks = np.zeros_like(matrix)
    for bi in range(N):
        order = np.argsort(-matrix[bi])
        r = np.empty(k)
        r[order] = np.arange(1, k + 1)
        ranks[bi] = r
    avg_rank = ranks.mean(axis=0)

    q = NEMENYI_Q005[k]
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    best_i = np.argmin(avg_rank)
    best_beam = beams[best_i]
    pool = [beams[i] for i in range(k) if abs(avg_rank[i] - avg_rank[best_i]) <= cd]
    print(f"CD={cd:.3f}, rank-1: beam={best_beam} (rank medio {avg_rank[best_i]:.2f})")
    print("Rank medi:", {beams[i]: round(avg_rank[i], 2) for i in range(k)})
    print(f"Pool non distinguibile dal migliore (CD={cd:.3f}): {sorted(pool)}")
    return stat, p, best_beam, pool, avg_rank, beams


def plot_cd(ds, n_base, stat, p, avg_rank, beams, cd, best_i):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.5))
    colors = ["#d62728" if i == best_i else "#1f77b4" for i in range(len(beams))]
    ax.bar([str(b) for b in beams], avg_rank, color=colors)
    ax.axhline(avg_rank[best_i] + cd, color="grey", linestyle="--", linewidth=1, label=f"CD={cd:.2f} dal migliore")
    ax.set_xlabel("beam_width")
    ax.set_ylabel("rango medio (1=migliore)")
    ax.set_title(f"{ds}: rango medio Friedman per beam_width")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{ds}/risultati_macchina5_beam/friedman_cd_beam_{ds}.svg")
    plt.close(fig)


if __name__ == "__main__":
    for ds, n_base in [("churn", 13), ("orange", 15)]:
        stat, p, best_beam, pool, avg_rank, beams = run_for_dataset(ds, n_base)
        best_i = beams.index(best_beam)
        k = len(beams)
        N = 90
        q = NEMENYI_Q005[k]
        cd = q * np.sqrt(k * (k + 1) / (6 * N))
        plot_cd(ds, n_base, stat, p, avg_rank, beams, cd, best_i)
