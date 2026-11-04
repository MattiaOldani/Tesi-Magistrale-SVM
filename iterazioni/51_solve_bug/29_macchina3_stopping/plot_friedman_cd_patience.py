"""Critical difference diagram (Demsar 2006) per il test di Friedman +
post-hoc di Nemenyi sulla patience (vedi friedman_patience_macchina3.py, va
eseguito prima di questo script).

Uso: `python3 plot_friedman_cd_patience.py` (nessun argomento, lavora sui
risultati gia' salvati in
risultati_macchina3_stopping/friedman_nemenyi_results.pkl).
"""

import pickle

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

RESULTS_DIR = "risultati_macchina3_stopping"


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
        results = pickle.load(f)

    make_figure(
        results,
        ["patience_aggregato", "patience_churn", "patience_orange"],
        ["patience - aggregato", "patience - churn", "patience - orange"],
        f"{RESULTS_DIR}/friedman_cd_patience.svg",
    )


if __name__ == "__main__":
    main()
