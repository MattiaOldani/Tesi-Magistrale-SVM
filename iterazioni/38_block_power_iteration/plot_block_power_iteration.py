"""Plot riassuntivi dell'iterazione 38 (power iteration a blocco, rango
r). Tre grafici: grado 2 (kernel fisso), grado 3/4 (kernel fisso,
tensoriale), bipartito (kernel variabile). Ogni grafico ha due pannelli:
hit-rate vs r (diagnostica) e MCC/speedup vs r (pipeline reale). Uso:
dalla cartella 38_block_power_iteration, `python3
plot_block_power_iteration.py`."""

import json
from collections import defaultdict
import glob
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "risultati_block_power_iteration"
COLOR_PI = "tab:blue"
COLOR_BARE = "tab:gray"
R_GRID = [1, 2, 3, 4, 5]


def final_value(v):
    return v[-1] if isinstance(v, list) else v


def plot_grado2():
    # --- hit-rate ---
    agg_hr = defaultdict(list)
    for name in ("cancer", "churn", "german", "ionosphere", "sonar"):
        d = json.load(open(f"hitrate_grado2/{name}/hitrate_rango_r_{name}.json"))
        for res in d["results"]:
            if res["failed"]:
                continue
            for r, s in res["per_r"].items():
                if s["hit_rate"] is not None:
                    agg_hr[int(r)].append(s["hit_rate"])
    hr = [sum(agg_hr[r]) / len(agg_hr[r]) for r in R_GRID]

    # --- pipeline ---
    agg_mcc = defaultdict(list)
    agg_wt = defaultdict(list)
    for name in ("cancer", "churn", "german", "ionosphere", "sonar"):
        d = json.load(open(f"pipeline_grado2/{name}/pipeline_grado2_{name}.json"))
        for res in d["svm_results"]:
            if res.get("failed"):
                continue
            agg_mcc[res["variant"]].append(final_value(res["mcc"]))
            agg_wt[res["variant"]].append(res["total_wall_time"])
    bare_wt = sum(agg_wt["bare"])
    bare_mcc = sum(agg_mcc["bare"]) / len(agg_mcc["bare"])
    speedup = [bare_wt / sum(agg_wt[f"pi_r{r}"]) for r in R_GRID]
    mcc_pi = [sum(agg_mcc[f"pi_r{r}"]) / len(agg_mcc[f"pi_r{r}"]) for r in R_GRID]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(R_GRID, hr, "o-", color=COLOR_PI)
    ax1.set_xlabel("rango r")
    ax1.set_ylabel("hit-rate medio")
    ax1.set_title("Grado 2: hit-rate vs rango")
    ax1.set_xticks(R_GRID)
    ax1.set_ylim(0, 1)

    ax2.plot(R_GRID, mcc_pi, "o-", color=COLOR_PI, label="MCC power iteration")
    ax2.axhline(bare_mcc, color=COLOR_BARE, linestyle="--", label="MCC bare")
    ax2.set_xlabel("rango r")
    ax2.set_ylabel("MCC medio")
    ax2.set_title("Grado 2: qualita' vs rango")
    ax2.set_xticks(R_GRID)
    ax2.legend()
    for xi, s in zip(R_GRID, speedup):
        ax2.annotate(f"{s:.1f}x", (xi, mcc_pi[xi - 1]), textcoords="offset points", xytext=(0, 8), fontsize=8, ha="center")

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(f"{OUT_DIR}/rango_r_grado2.svg")
    plt.close(fig)
    print("rango_r_grado2.svg salvato")


def plot_grado34():
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for col, degree in enumerate((3, 4)):
        agg_hr = defaultdict(list)
        for name in ("cancer", "churn", "german", "ionosphere", "sonar"):
            d = json.load(open(f"hitrate_grado34/{name}/hitrate_grado34_rango_r_{name}.json"))
            for res in d["by_degree"][str(degree)]:
                if res["failed"]:
                    continue
                for r, s in res["per_r"].items():
                    if s["hit_rate"] is not None:
                        agg_hr[int(r)].append(s["hit_rate"])
        hr = [sum(agg_hr[r]) / len(agg_hr[r]) for r in R_GRID]

        agg_mcc = defaultdict(list)
        agg_wt = defaultdict(list)
        for name in ("cancer", "churn", "german", "ionosphere", "sonar"):
            d = json.load(open(f"pipeline_grado34/{name}/pipeline_grado34_{name}.json"))
            for res in d["by_degree"][str(degree)]:
                if res.get("failed"):
                    continue
                v = final_value(res["mcc"]) if res["mcc"] else None
                if v is not None:
                    agg_mcc[res["variant"]].append(v)
                agg_wt[res["variant"]].append(res["total_wall_time"])
        bare_wt = sum(agg_wt["bare"])
        bare_mcc = sum(agg_mcc["bare"]) / len(agg_mcc["bare"])
        speedup = [bare_wt / sum(agg_wt[f"pi_r{r}"]) for r in R_GRID]
        mcc_pi = [sum(agg_mcc[f"pi_r{r}"]) / len(agg_mcc[f"pi_r{r}"]) for r in R_GRID]

        ax1, ax2 = axes[0, col], axes[1, col]
        ax1.plot(R_GRID, hr, "o-", color=COLOR_PI)
        ax1.set_xlabel("rango r")
        ax1.set_ylabel("hit-rate medio")
        ax1.set_title(f"Grado {degree}: hit-rate vs rango")
        ax1.set_xticks(R_GRID)
        ax1.set_ylim(0, max(hr) * 1.3 if hr else 1)

        ax2.plot(R_GRID, mcc_pi, "o-", color=COLOR_PI, label="MCC power iteration")
        ax2.axhline(bare_mcc, color=COLOR_BARE, linestyle="--", label="MCC bare")
        ax2.set_xlabel("rango r")
        ax2.set_ylabel("MCC medio")
        ax2.set_title(f"Grado {degree}: qualita' e speedup vs rango")
        ax2.set_xticks(R_GRID)
        ax2.legend()
        for xi, s in zip(R_GRID, speedup):
            ax2.annotate(f"{s:.1f}x", (xi, mcc_pi[xi - 1]), textcoords="offset points", xytext=(0, 8), fontsize=8, ha="center")

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(f"{OUT_DIR}/rango_r_grado34.svg")
    plt.close(fig)
    print("rango_r_grado34.svg salvato")


def plot_bipartito():
    # --- hit-rate aggregata (grado2 vs grado>=3) ---
    agg_hr2 = defaultdict(list)
    agg_hr3plus = defaultdict(list)
    for name in ("churn", "orange"):
        d = json.load(open(f"hitrate_bipartito/{name}/hitrate_bipartito_rango_r_{name}.json"))
        for res in d["results"]:
            if res["failed"]:
                continue
            for degree_str, s in res["stats_by_degree"].items():
                target = agg_hr2 if int(degree_str) == 2 else agg_hr3plus
                for r, v in s["per_r"].items():
                    if v["hit_rate"] is not None:
                        target[int(r)].append(v["hit_rate"])
    hr2 = [sum(agg_hr2[r]) / len(agg_hr2[r]) for r in R_GRID]
    hr3plus = [sum(agg_hr3plus[r]) / len(agg_hr3plus[r]) for r in R_GRID]

    # --- pipeline per dataset (separati: churn ha fallimenti noti) ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax1 = axes[0, 0]
    ax1.plot(R_GRID, hr2, "o-", color=COLOR_PI, label="grado 2 (matrice quadrata)")
    ax1.plot(R_GRID, hr3plus, "s-", color="tab:orange", label="grado >=3 (bipartito)")
    ax1.set_xlabel("rango r")
    ax1.set_ylabel("hit-rate medio")
    ax1.set_title("Kernel variabile: hit-rate vs rango")
    ax1.set_xticks(R_GRID)
    ax1.set_ylim(0, 1)
    ax1.legend()

    for ax, name in zip([axes[0, 1], axes[1, 0]], ("orange", "churn")):
        d = json.load(open(f"pipeline_bipartito/{name}/pipeline_bipartito_{name}.json"))
        agg_mcc = defaultdict(list)
        agg_wt = defaultdict(list)
        for res in d["svm_results"]:
            if res.get("failed"):
                continue
            v = final_value(res["mcc"]) if res["mcc"] else None
            if v is not None:
                agg_mcc[res["variant"]].append(v)
            agg_wt[res["variant"]].append(res["total_wall_time"])
        bare_wt = sum(agg_wt["bare"])
        bare_mcc = sum(agg_mcc["bare"]) / len(agg_mcc["bare"])
        speedup = [bare_wt / sum(agg_wt[f"pi_r{r}"]) for r in R_GRID]
        mcc_pi = [sum(agg_mcc[f"pi_r{r}"]) / len(agg_mcc[f"pi_r{r}"]) for r in R_GRID]

        ax.plot(R_GRID, mcc_pi, "o-", color=COLOR_PI, label="MCC power iteration")
        ax.axhline(bare_mcc, color=COLOR_BARE, linestyle="--", label="MCC bare")
        ax.set_xlabel("rango r")
        ax.set_ylabel("MCC medio")
        suffix = " (fragilita' numerica nota su alcuni K/balanced)" if name == "churn" else ""
        ax.set_title(f"{name}: qualita' e speedup vs rango{suffix}")
        ax.set_xticks(R_GRID)
        ax.legend(fontsize=8)
        for xi, s in zip(R_GRID, speedup):
            ax.annotate(f"{s:.1f}x", (xi, mcc_pi[xi - 1]), textcoords="offset points", xytext=(0, 8), fontsize=8, ha="center")

    axes[1, 1].axis("off")

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(f"{OUT_DIR}/rango_r_bipartito.svg")
    plt.close(fig)
    print("rango_r_bipartito.svg salvato")


def main():
    plot_grado2()
    plot_grado34()
    plot_bipartito()
    print(f"Fatto: grafici salvati in {OUT_DIR}/")


if __name__ == "__main__":
    main()
