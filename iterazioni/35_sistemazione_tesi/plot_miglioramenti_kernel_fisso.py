"""Grafici del Capitolo 4, sezione "Miglioramenti": le 17 regole di selezione
(35/03) e i 7 motori (35/04), solo SVM. Un file SVG per ogni grafico, cosi'
si compongono da Typst (grid).

Dati: prove dirette (K-fold, K=2..10, C=1, grado 2), nessun calcolo nuovo.
Dataset: `churn` in modalita' sbilanciata e `cancer` in modalita' normale
(scelta a priori, vedi il capitolo). Per ogni regola/motore: media su
K=2..10 e barre di errore sulla deviazione standard (ddof=1) tra i K.

File prodotti (cartella di output, default ../../img), per dataset D in
{churn, cancer}:
  04_regole_mcc_D.svg     MCC medio delle 17 regole
  04_regole_tempo_D.svg   tempo medio delle 17 regole (stesso ordine)
  04_motori_tempo_D.svg   tempo medio dei 7 motori (l'MCC e' identico)

Ordine: dal peggiore al migliore da sinistra a destra. Regole: secondo
l'MCC medio (a parita' il piu' lento a sinistra), lo stesso ordine per i
due grafici del dataset. Motori: dal piu' lento al piu' veloce.

Uso: python3 plot_miglioramenti_kernel_fisso.py [cartella_output]"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join("..", "..", "img")

DATASETS = [("churn", True, "churn (sbilanciata)"), ("cancer", False, "cancer (normale)")]

GRAY = "#9A9A9A"
COLOR_INITIAL = "#E69F00"  # versione iniziale (mean_and_std_0 / cold_barrier)
COLOR_CHOSEN = "#0072B2"  # scelta finale (mean_and_std_3 / warm_primal)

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
    """label -> {'mcc': [per K], 'time': [per K], 'excluded': n}"""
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
    """Un grafico a punti con barre di errore: un punto per alternativa."""
    x = np.arange(len(order))
    mean = np.array([np.mean(data[l][key]) if data[l][key] else np.nan for l in order])
    std = np.array([np.std(data[l][key], ddof=1) if data[l][key] else 0.0 for l in order])

    fig, ax = plt.subplots(figsize=(width, 4.4))
    if log:
        lower = np.minimum(std, mean * 0.999)  # asse logaritmico: il limite inferiore resta positivo
        yerr = [lower, std]
    else:
        yerr = std
    # punti e non barre: l'asse Y non parte da zero e le barre farebbero
    # sembrare grandi differenze minime
    ax.errorbar(x, mean, yerr=yerr, fmt="none", ecolor="#555555", elinewidth=1.0, capsize=2.5, zorder=2)
    ax.scatter(x, mean, c=colors, s=70, zorder=3, edgecolors="white", linewidths=0.7)
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    labels = [f"{l} ({data[l]['excluded']} esclusi)" if data[l]["excluded"] else l for l in order]
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=9)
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
        # ---- regole
        data = collect(f"03_scelta_regola_lambda/{name}/scelta_regola_lambda_{name}.json", rule_label, balanced)
        mean_mcc = {l: np.mean(v["mcc"]) if v["mcc"] else -1 for l, v in data.items()}
        mean_time = {l: np.mean(v["time"]) if v["time"] else 0 for l, v in data.items()}
        order = sorted(data, key=lambda l: (round(mean_mcc[l], 6), -mean_time[l]))
        colors = [color_of(l, RULE_INITIAL, RULE_CHOSEN) for l in order]
        dots(order, data, "mcc", colors, "MCC medio", f"Regole di selezione, {title}",
             f"04_regole_mcc_{name}.svg", False, 8.4, RULE_INITIAL, RULE_CHOSEN)
        dots(order, data, "time", colors, "Tempo medio (s)", f"Regole di selezione, {title}",
             f"04_regole_tempo_{name}.svg", True, 8.4, RULE_INITIAL, RULE_CHOSEN)

        # ---- motori: solo il tempo (l'MCC e' identico per tutti)
        data = collect(f"04_scelta_motore/{name}/scelta_motore_{name}.json", lambda r: r["engine"], balanced)
        mean_time = {l: np.mean(v["time"]) if v["time"] else 0 for l, v in data.items()}
        order = sorted(data, key=lambda l: -mean_time[l])
        colors = [color_of(l, ENGINE_INITIAL, ENGINE_CHOSEN) for l in order]
        dots(order, data, "time", colors, "Tempo medio (s)", f"Motori, {title}",
             f"04_motori_tempo_{name}.svg", True, 6.2, ENGINE_INITIAL, ENGINE_CHOSEN)


if __name__ == "__main__":
    main()
