"""Grafici del Capitolo 6, sezioni "Scelta dell'ordine r" (kernel fisso e
kernel variabile), dai dati di analisi_46_scelta_r.py (protocollo diretto e non
nested di 38: K = 2..10, C = 1, due modalita').

Un SVG per pannello, da comporre in Typst con `grid`:
  06_hitrate_fisso.svg              hit-rate contro r, gradi 2, 3, 4 (5 dataset)
  06_scelta_r_fisso_g{2,3,4}.svg    MCC contro r con il bare tratteggiato e lo
                                    speedup annotato; r scelto evidenziato
  06_hitrate_variabile.svg          hit-rate contro r, fase di grado 2 e fasi di
                                    grado >= 3, churn e orange
  06_scelta_r_variabile_{churn,orange}.svg   come sopra, sui task accoppiati

MCC e speedup sono calcolati sui soli task in cui il bare e le cinque varianti
della PI sono tutti riusciti e non scaduti (medie accoppiate; il numero di
task e' nel titolo). Speedup = tempo totale del bare / tempo totale della PI
sugli stessi task.

Uso: python3 plot_46_scelta_r.py [cartella_output]   (dopo analisi_46_scelta_r.py)"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "img")
R_GRID = [1, 2, 3, 4, 5]
CHOSEN = {"fisso": {"2": 3, "3": 4, "4": 4}, "variabile": {"churn": 4, "orange": 4}}

BLUE, GRAY, ORANGE = "#0072B2", "#777777", "#D55E00"
DEGREE_COLORS = {"2": "#0072B2", "3": "#D55E00", "4": "#009E73"}


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out)
    plt.close(fig)
    print("scritto", os.path.normpath(out))


def style(ax, xlabel="Ordine r", ylabel=None):
    ax.set_xticks(R_GRID)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def quality_panel(title, mcc, speedup, chosen, name):
    """MCC contro r (linea), bare tratteggiato, speedup annotato sopra ogni punto."""
    fig, ax = plt.subplots(figsize=(5.0, 4.3))
    values = [mcc[f"pi_r{r}"] for r in R_GRID]
    ax.axhline(mcc["bare"], color=GRAY, linestyle="--", label="scansione esaustiva")
    ax.plot(R_GRID, values, "o-", color=BLUE, label="power iteration")
    ax.plot([chosen], [mcc[f"pi_r{chosen}"]], "o", markersize=13, markerfacecolor="none",
            markeredgecolor=ORANGE, markeredgewidth=2, label=f"r scelto ({chosen})")
    for r in R_GRID:
        ax.annotate(f"{speedup[r]:.1f}×" if speedup[r] < 100 else f"{speedup[r]:.0f}×",
                    (r, mcc[f"pi_r{r}"]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5)
    lo = min(values + [mcc["bare"]])
    hi = max(values + [mcc["bare"]])
    pad = (hi - lo) * 0.25 + 0.005
    bottom, top = lo - pad, hi + pad * 1.6
    if top - bottom < 0.12:  # intervallo minimo, per non ingrandire differenze nel rumore
        mid = (top + bottom) / 2
        bottom, top = mid - 0.06, mid + 0.06
    ax.set_ylim(bottom, top)
    ax.set_title(title, fontsize=10.5)
    style(ax, ylabel="MCC medio")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, name)


def main():
    with open(os.path.join(HERE, "analisi_46_scelta_r.json")) as f:
        data = json.load(f)

    # ---- kernel fisso
    fig, ax = plt.subplots(figsize=(5.0, 4.3))
    for degree in ("2", "3", "4"):
        agg = data["fisso"][degree]["_aggregato"]["hit_rate_mean"]
        ax.plot(R_GRID, [agg[str(r)] for r in R_GRID], "o-", color=DEGREE_COLORS[degree], label=f"grado {degree}")
    ax.set_ylim(0, 1)
    ax.set_title("Kernel fisso: hit-rate contro ordine", fontsize=10.5)
    style(ax, ylabel="Hit-rate medio")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "06_hitrate_fisso.svg")

    for degree in ("2", "3", "4"):
        agg = data["fisso"][degree]["_aggregato"]
        quality_panel(
            f"Kernel fisso, grado {degree}\n({agg['n_task_accoppiati']} task accoppiati su {agg['n_task_totali']})",
            agg["mcc_mean"], {int(r): v for r, v in agg["speedup"].items()},
            CHOSEN["fisso"][degree], f"06_scelta_r_fisso_g{degree}.svg",
        )

    # ---- kernel variabile
    fig, ax = plt.subplots(figsize=(5.0, 4.3))
    styles = {("churn", "grado2"): ("#0072B2", "o", "-"), ("churn", "grado_geq3"): ("#0072B2", "s", "--"),
              ("orange", "grado2"): ("#D55E00", "o", "-"), ("orange", "grado_geq3"): ("#D55E00", "s", "--")}
    labels = {"grado2": "fase di grado 2", "grado_geq3": "fasi di grado $\\geq$ 3"}
    for (name, kind), (color, marker, ls) in styles.items():
        hr = data["variabile"][name]["hitrate"][kind]
        ax.plot(R_GRID, [hr[str(r)] for r in R_GRID], marker=marker, linestyle=ls, color=color,
                label=f"{name}, {labels[kind]}")
    ax.set_ylim(0, 1)
    ax.set_title("Kernel variabile: hit-rate contro ordine", fontsize=10.5)
    style(ax, ylabel="Hit-rate medio")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "06_hitrate_variabile.svg")

    for name in ("churn", "orange"):
        pipe = data["variabile"][name]["pipeline"]
        pv = pipe["per_variante"]
        mcc = {v: pv[v]["mcc_mean"] for v in pv}
        speedup = {r: pv[f"pi_r{r}"]["speedup_vs_bare"] for r in R_GRID}
        quality_panel(
            f"Kernel variabile, {name}\n({pipe['n_task_accoppiati']} task accoppiati su {pipe['n_task_totali']})",
            mcc, speedup, CHOSEN["variabile"][name], f"06_scelta_r_variabile_{name}.svg",
        )


if __name__ == "__main__":
    main()
