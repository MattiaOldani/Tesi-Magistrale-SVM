import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "INSERISCI_PERCORSO_GRAFICI"

DATASETS = [("churn", True, "churn (sbilanciata)"), ("cancer", False, "cancer (normale)")]

GRAY = "#9A9A9A"
COLOR_INITIAL = "#E69F00"
COLOR_CHOSEN = "#0072B2"

RULE_INITIAL = "mean_and_std_0"
RULE_CHOSEN = "mean_and_std_3"
ENGINE_INITIAL = "cold_barrier"
ENGINE_CHOSEN = "warm_primal"

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})


def final_value(value):
    return value[-1] if isinstance(value, list) and value else None


def rule_label(row):
    if row["rule"] == "mean_and_std":
        return f"mean_and_std_{row['lambda']}"
    return row["rule"]


def collect(path, label_of, balanced):
    with open(path) as f:
        rows = json.load(f)["svm"]
    out = {}
    for row in rows:
        if row["balanced"] != balanced:
            continue
        entry = out.setdefault(label_of(row), {"mcc": [], "time": [], "excluded": 0})
        mcc = final_value(row.get("mcc"))
        if row.get("failed") or row.get("timed_out") or mcc is None:
            entry["excluded"] += 1
            continue
        entry["mcc"].append(mcc)
        entry["time"].append(row["total_wall_time"])
    return out


def dots(order, data, key, colors, ylabel, title, out_name, log, width, initial, chosen):
    x = np.arange(len(order))
    mean = np.array([np.mean(data[l][key]) if data[l][key] else np.nan for l in order])
    std = np.array([np.std(data[l][key], ddof=1) if data[l][key] else 0.0 for l in order])

    fig, ax = plt.subplots(figsize=(width, 4.4))
    if log:
        lower = np.minimum(std, mean * 0.999)
        yerr = [lower, std]
    else:
        yerr = std
    ax.errorbar(x, mean, yerr=yerr, fmt="none", ecolor="#555555", elinewidth=1.0, capsize=2.5, zorder=2)
    ax.scatter(x, mean, c=colors, s=70, zorder=3, edgecolors="white", linewidths=0.7)
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=55, ha="right", fontsize=9)
    ax.grid(axis="y", alpha=0.25, which="major")
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.04)
    ax.set_title(title, pad=26)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=COLOR_INITIAL, label=f"iniziale ({initial})"),
        plt.Line2D([], [], marker="o", ls="", color=COLOR_CHOSEN, label=f"scelta ({chosen})"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, out_name)
    fig.savefig(out)
    plt.close(fig)
    print("scritto", out)


def color_of(label, initial, chosen):
    return COLOR_INITIAL if label == initial else COLOR_CHOSEN if label == chosen else GRAY


def main():
    for name, balanced, title in DATASETS:
        data = collect(f"INSERISCI_PERCORSO_RISULTATI/{name}/scelta_regola_lambda_{name}.json", rule_label, balanced)
        mean_mcc = {l: np.mean(v["mcc"]) if v["mcc"] else -1 for l, v in data.items()}
        mean_time = {l: np.mean(v["time"]) if v["time"] else 0 for l, v in data.items()}
        order = sorted(data, key=lambda l: (round(mean_mcc[l], 6), -mean_time[l]))
        colors = [color_of(l, RULE_INITIAL, RULE_CHOSEN) for l in order]
        dots(order, data, "mcc", colors, "MCC medio", f"Regole di selezione, {title}",
             f"regole_mcc_{name}.svg", False, 8.4, RULE_INITIAL, RULE_CHOSEN)
        dots(order, data, "time", colors, "Tempo medio (s)", f"Regole di selezione, {title}",
             f"regole_tempo_{name}.svg", True, 8.4, RULE_INITIAL, RULE_CHOSEN)

        data = collect(f"INSERISCI_PERCORSO_RISULTATI/{name}/scelta_motore_{name}.json", lambda r: r["engine"], balanced)
        mean_time = {l: np.mean(v["time"]) if v["time"] else 0 for l, v in data.items()}
        order = sorted(data, key=lambda l: -mean_time[l])
        colors = [color_of(l, ENGINE_INITIAL, ENGINE_CHOSEN) for l in order]
        dots(order, data, "time", colors, "Tempo medio (s)", f"Motori, {title}",
             f"motori_tempo_{name}.svg", True, 6.2, ENGINE_INITIAL, ENGINE_CHOSEN)


if __name__ == "__main__":
    main()
