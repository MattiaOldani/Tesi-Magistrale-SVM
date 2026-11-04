"""Critical difference diagram (Demsar 2006) per i risultati del test di
Friedman + post-hoc di Nemenyi su screening_percentile e filter_threshold
(vedi friedman_screening_filtro.py, va eseguito prima di questo script).

Uso: `python3 plot_friedman_cd.py` (nessun argomento, lavora sui risultati
gia' salvati in risultati_macchina1_screening_filtro/friedman_nemenyi_results.pkl).
"""

import pickle

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

RESULTS_DIR = "risultati_macchina1_screening_filtro"


def draw_cd_panel(ax, result, title):
    mean_ranks = result["mean_ranks"]
    cd = result["cd"]
    items = sorted(mean_ranks.items(), key=lambda kv: kv[1])
    labels = [lbl for lbl, _ in items]
    ranks = [r for _, r in items]
    k = len(labels)

    best_rank = ranks[0]
    pool = set(result["pool"])

    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-0.5, 1.6)
    ax.axhline(1.0, color="black", linewidth=0.8)

    for i, (lbl, r) in enumerate(zip(labels, ranks)):
        color = "#c0392b" if lbl in pool else "#7f8c8d"
        ax.plot([r, r], [1.0, 1.0 + 0.08 * (i % 4 + 1)], color=color, linewidth=1.0)
        ax.plot(r, 1.0, "o", color=color, markersize=5)
        ax.text(
            r,
            1.0 + 0.08 * (i % 4 + 1) + 0.03,
            f"{lbl}\n({r:.2f})",
            ha="center",
            va="bottom",
            fontsize=7,
            color=color,
        )

    # Barra della differenza critica: segmento che unisce i trattamenti
    # entro CD dal migliore (non distinguibili statisticamente).
    cd_end = best_rank + cd
    ax.plot([best_rank, cd_end], [0.55, 0.55], color="#2980b9", linewidth=3, alpha=0.7)
    ax.text(
        (best_rank + cd_end) / 2,
        0.42,
        f"CD = {cd:.3f}",
        ha="center",
        va="top",
        fontsize=7,
        color="#2980b9",
    )

    ax.set_yticks([])
    ax.set_xlabel("rank medio (1 = migliore)")
    ax.set_title(title, fontsize=9)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)


def make_figure(results, keys, titles, out_path):
    fig, axes = plt.subplots(1, len(keys), figsize=(5.5 * len(keys), 4.2))
    if len(keys) == 1:
        axes = [axes]
    for ax, key, title in zip(axes, keys, titles):
        draw_cd_panel(ax, results[key], title)
    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print("salvato", out_path)


def main():
    with open(f"{RESULTS_DIR}/friedman_nemenyi_results.pkl", "rb") as f:
        results = f and pickle.load(f)

    make_figure(
        results,
        ["screening_aggregato", "screening_churn", "screening_orange"],
        ["screening_percentile - aggregato", "screening_percentile - churn", "screening_percentile - orange"],
        f"{RESULTS_DIR}/friedman_cd_screening.svg",
    )
    make_figure(
        results,
        ["filtro_aggregato", "filtro_churn", "filtro_orange"],
        ["filter_threshold - aggregato", "filter_threshold - churn", "filter_threshold - orange"],
        f"{RESULTS_DIR}/friedman_cd_filtro.svg",
    )


if __name__ == "__main__":
    main()
