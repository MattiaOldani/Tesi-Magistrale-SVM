"""Plot riassuntivi della linea power iteration (kernel fisso, 36/11 grado 2
e 36/12 grado 3/4, piu' la diagnostica hit-rate di 36/11_hitrate). Aggrega
sui 5 dataset (cancer/churn/german/ionosphere/sonar). Uso: dalla cartella
36_power_iteration, `python3 plot_power_iteration.py`."""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "risultati_power_iteration"
COLOR_PI = "tab:blue"
COLOR_BARE = "tab:gray"


def final_value(v):
    return v[-1] if isinstance(v, list) else v


def load_grado2():
    by_screening = {False: {}, True: {}}
    bare = {}
    for path in sorted(glob.glob("11_power_iteration_grado2/*/power_iteration_*.json")):
        dataset = os.path.basename(os.path.dirname(path))
        d = json.load(open(path))
        for row in d["svm_power_iteration"]:
            if row.get("failed"):
                continue
            key = (dataset, row["K_fold"], row["balanced"])
            by_screening[row["use_screening"]][key] = row
        for row in d["svm_bare_reference"]:
            key = (dataset, row["K_fold"], row["balanced"])
            bare[key] = row
    return by_screening[False], bare


def load_grado34():
    by_degree = {3: {False: {}, True: {}}, 4: {False: {}, True: {}}}
    for path in sorted(glob.glob("12_power_iteration_grado34/*/power_iteration_grado34_*.json")):
        if path.endswith("_fix.json"):
            continue
        dataset = os.path.basename(os.path.dirname(path))
        d = json.load(open(path))
        for degree_str, rows in d["by_degree"].items():
            degree = int(degree_str)
            for row in rows:
                if row.get("failed"):
                    continue
                key = (dataset, row["K_fold"], row["balanced"])
                by_degree[degree][row["use_power_iteration"]][key] = row
    return by_degree


def speedup_and_mcc(pi_rows, bare_rows, balanced):
    wt_pi, wt_bare, mcc_pi, mcc_bare = [], [], [], []
    for key, row in pi_rows.items():
        if key[2] != balanced or key not in bare_rows:
            continue
        b = bare_rows[key]
        wt_pi.append(final_value(row["total_wall_time"]))
        wt_bare.append(final_value(b["total_wall_time"]))
        mcc_pi.append(final_value(row["mcc"]))
        mcc_bare.append(final_value(b["mcc"]))
    speedup = sum(wt_bare) / sum(wt_pi) if wt_pi else None
    return speedup, sum(mcc_pi) / len(mcc_pi), sum(mcc_bare) / len(mcc_bare)


def plot_speedup_and_quality():
    g2_pi, g2_bare = load_grado2()
    g34 = load_grado34()

    labels, speedups, mcc_pi_vals, mcc_bare_vals = [], [], [], []
    for degree, pi_rows, bare_rows in [
        (2, g2_pi, g2_bare),
        (3, g34[3][True], g34[3][False]),
        (4, g34[4][True], g34[4][False]),
    ]:
        for balanced in (False, True):
            variant = "sbil." if balanced else "norm."
            sp, mp, mb = speedup_and_mcc(pi_rows, bare_rows, balanced)
            labels.append(f"grado {degree}\n{variant}")
            speedups.append(sp)
            mcc_pi_vals.append(mp)
            mcc_bare_vals.append(mb)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    x = np.arange(len(labels))
    ax1.bar(x, speedups, color=COLOR_PI)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("speedup (bare / power iteration)")
    ax1.set_title("Velocità: power iteration vs bare")
    ax1.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    for xi, s in zip(x, speedups):
        ax1.text(xi, s, f"{s:.1f}x", ha="center", va="bottom", fontsize=9)

    width = 0.35
    ax2.bar(x - width / 2, mcc_bare_vals, width, label="bare", color=COLOR_BARE)
    ax2.bar(x + width / 2, mcc_pi_vals, width, label="power iteration", color=COLOR_PI)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("MCC medio")
    ax2.set_title("Qualità: power iteration vs bare")
    ax2.legend()

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(f"{OUT_DIR}/speedup_qualita.svg")
    plt.close(fig)
    print("speedup_qualita.svg salvato")


def plot_hitrate():
    per_dataset = {}
    for path in sorted(glob.glob("11_power_iteration_grado2_hitrate/*/hitrate_*.json")):
        dataset = os.path.basename(os.path.dirname(path))
        d = json.load(open(path))
        hits, rounds = 0, 0
        for r in d["results"]:
            if r.get("failed"):
                continue
            hits += r["hits"]
            rounds += r["total_rounds"]
        per_dataset[dataset] = hits / rounds if rounds else 0

    datasets = sorted(per_dataset, key=lambda k: -per_dataset[k])
    values = [per_dataset[k] for k in datasets]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(datasets, values, color=COLOR_PI)
    ax.set_ylabel("hit rate (shortlist contiene il vero argmin)")
    ax.set_title("Diagnostica: quanto spesso la shortlist trova il vero migliore")
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.1%}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(f"{OUT_DIR}/hitrate.svg")
    plt.close(fig)
    print("hitrate.svg salvato")


def main():
    plot_speedup_and_quality()
    plot_hitrate()
    print(f"Fatto: grafici salvati in {OUT_DIR}/")


if __name__ == "__main__":
    main()
