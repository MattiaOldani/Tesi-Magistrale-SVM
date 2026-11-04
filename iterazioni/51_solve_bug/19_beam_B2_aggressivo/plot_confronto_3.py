"""Confronto a tre: beam denso (17, n_base x B), beam aggressivo (19, B^2) e
filtro sul peso (18), tutti contro classic e meta_exhaustive, sugli stessi
due dataset/varianti/fold. Un solo grafico tempo-vs-qualita' per dataset x
variante, con le tre tecniche distinte per forma di marker (beam17=cerchio,
beam19=quadrato, filtro=triangolo) e colore continuo per il rispettivo
iperparametro (B o tau, colormap diversa per tecnica cosi' non si confondono
a vista); classic/meta_exhaustive fissi con marker a stella.

Uso: da dentro iterazioni/19_beam_B2_aggressivo/, `python3 plot_confronto_3.py`
(nessun argomento - legge tutti e quattro i dataset x varianti in un colpo,
i JSON sorgente vivono in cartelle diverse)."""

import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

RESULTS_DIRNAME = "risultati_confronto_3"

CMAP_BEAM17 = matplotlib.colormaps["viridis"]
CMAP_BEAM19 = matplotlib.colormaps["plasma"]
CMAP_FILTRO = matplotlib.colormaps["cool"]


def load(name):
    base = json.load(open(f"../17_meta_beam_dense/{name}/final_{name}_motore_migliore.json"))
    b17 = json.load(open(f"../17_meta_beam_dense/{name}/meta_beam_dense_{name}.json"))
    b19 = json.load(open(f"{name}/meta_beam_b2_{name}.json"))
    filt = json.load(open(f"../18_confronto_filtro_beam_dense/{name}/filtro_peso_{name}.json"))
    return base, b17, b19, filt


def mcc_time(summary, key):
    if key not in summary:
        return None, None, None
    e = summary[key]
    return e.get("svm_mcc_mean"), e.get("svm_mcc_std"), e.get("selection_wall_time_mean")


def plot_dataset_variant(root, name, variant, base, b17, b19, filt):
    fig, ax = plt.subplots(figsize=(9, 6.5))

    bs = base["summary"][variant]
    for algo, color, label in (("classic", "tab:blue", "classica"), ("meta_exhaustive", "tab:red", "meta_exhaustive")):
        mcc, std, t = mcc_time(bs, algo)
        if mcc is None:
            continue
        ax.errorbar([t], [mcc], yerr=[std], marker="*", markersize=18, color=color, capsize=3, label=label, zorder=5)

    widths17 = b17["config"]["beam_widths"]
    norm17 = mcolors.Normalize(vmin=min(widths17), vmax=max(widths17))
    s17 = b17["summary"][variant]
    for b in widths17:
        mcc, std, t = mcc_time(s17, f"beam_{b}")
        if mcc is None:
            continue
        ax.errorbar([t], [mcc], yerr=[std], marker="o", markersize=9, color=CMAP_BEAM17(norm17(b)), capsize=2, alpha=0.85, zorder=3)

    widths19 = b19["config"]["beam_widths"]
    norm19 = mcolors.Normalize(vmin=min(widths19), vmax=max(widths19))
    s19 = b19["summary"][variant]
    for b in widths19:
        mcc, std, t = mcc_time(s19, f"beam_{b}")
        if mcc is None:
            continue
        ax.errorbar([t], [mcc], yerr=[std], marker="s", markersize=9, color=CMAP_BEAM19(norm19(b)), capsize=2, alpha=0.85, zorder=3)

    taus = sorted([float(k.split("_")[1]) for k in filt["summary"][variant].keys()])
    norm_f = mcolors.Normalize(vmin=min(taus), vmax=max(taus))
    sf = filt["summary"][variant]
    for tau in taus:
        key = f"filtro_{tau:.2f}"
        mcc, std, t = mcc_time(sf, key)
        if mcc is None:
            continue
        ax.errorbar([t], [mcc], yerr=[std], marker="^", markersize=10, color=CMAP_FILTRO(1 - norm_f(tau)), capsize=2, alpha=0.85, zorder=3)

    ax.set_xscale("log")
    ax.set_xlabel("tempo di selezione medio (s, scala log)")
    ax.set_ylabel("MCC finale (media +- std sui 5 fold)")
    ax.set_title(f"{name} ({variant}) - beam denso (o) vs beam^2 (quadrato) vs filtro (triangolo)", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")

    sm17 = cm.ScalarMappable(norm=norm17, cmap=CMAP_BEAM17)
    sm17.set_array([])
    sm19 = cm.ScalarMappable(norm=norm19, cmap=CMAP_BEAM19)
    sm19.set_array([])
    fig.colorbar(sm17, ax=ax, label="B (beam denso, cerchio)", pad=0.01)
    fig.colorbar(sm19, ax=ax, label="B (beam^2, quadrato)", pad=0.08)

    plt.tight_layout()
    plt.savefig(f"{root}/confronto_3_{name}_{variant}.svg")
    plt.close()


def main():
    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)
    for name in ("churn", "orange"):
        base, b17, b19, filt = load(name)
        for variant in ("normale", "sbilanciata"):
            plot_dataset_variant(root, name, variant, base, b17, b19, filt)
            print(f"{name} ({variant}) fatto", flush=True)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
