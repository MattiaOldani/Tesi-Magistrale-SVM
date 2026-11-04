"""Plot riassuntivo di 37 (power iteration bipartita sul kernel
variabile). Aggrega su churn+orange. Uso: dalla cartella
37_kernel_variabile, `python3 plot_power_iteration_kernel_variabile.py`."""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "risultati_power_iteration_kernel_variabile"
COLOR_PI = "tab:blue"
COLOR_BARE = "tab:gray"


def final_value(v):
    return v[-1] if isinstance(v, list) else v


def load(name):
    d = json.load(open(f"{name}/power_iteration_kernel_variabile_{name}.json"))
    bare = {(r["K_fold"], r["balanced"]): r for r in d["svm_results"] if not r["use_power_iteration"]}
    pi = {(r["K_fold"], r["balanced"]): r for r in d["svm_results"] if r["use_power_iteration"]}
    return bare, pi


def main():
    labels, speedups, mcc_pi_vals, mcc_bare_vals = [], [], [], []
    for name in ("churn", "orange"):
        bare, pi = load(name)
        common = sorted(set(bare) & set(pi))
        for balanced in (False, True):
            keys = [k for k in common if k[1] == balanced]
            wt_bare = [bare[k]["total_wall_time"] for k in keys]
            wt_pi = [pi[k]["total_wall_time"] for k in keys]
            mcc_pi = [final_value(pi[k]["mcc"]) for k in keys]
            mcc_bare = [final_value(bare[k]["mcc"]) for k in keys]
            variant = "sbil." if balanced else "norm."
            labels.append(f"{name}\n{variant}")
            speedups.append(sum(wt_bare) / sum(wt_pi))
            mcc_pi_vals.append(sum(mcc_pi) / len(mcc_pi))
            mcc_bare_vals.append(sum(mcc_bare) / len(mcc_bare))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    x = np.arange(len(labels))

    ax1.bar(x, speedups, color=COLOR_PI)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("speedup (bare / power iteration)")
    ax1.set_title("Velocità: PI bipartita vs bare")
    for xi, s in zip(x, speedups):
        ax1.text(xi, s, f"{s:.1f}x", ha="center", va="bottom", fontsize=9)

    width = 0.35
    ax2.bar(x - width / 2, mcc_bare_vals, width, label="bare", color=COLOR_BARE)
    ax2.bar(x + width / 2, mcc_pi_vals, width, label="power iteration", color=COLOR_PI)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("MCC medio")
    ax2.set_title("Qualità: PI bipartita vs bare")
    ax2.legend()

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(f"{OUT_DIR}/speedup_qualita.svg")
    plt.close(fig)
    print("speedup_qualita.svg salvato")


if __name__ == "__main__":
    main()
