"""Confronto finale: per ciascuna famiglia (beam, filtro) un pannello con
la curva senza screening (17/18, connessa per B/tau crescente) contro la
NUVOLA di tutti i punti con screening (20, colorati per regola -
variance/correlation/redundancy - cosi' si vede a occhio se/quanto lo
screening sposta la nuvola sopra o a sinistra della curva base), piu'
classic e meta_exhaustive come riferimento fisso (stelle).

Uso: da dentro iterazioni/20_screening/, `python3 plot_confronto_finale.py`
(nessun argomento, fa entrambi i dataset in un colpo - i JSON di
riferimento 17/18 vivono gia' copiati dentro ogni cartella dataset)."""

import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

RESULTS_DIRNAME = "risultati_confronto_finale"

RULE_COLORS = {"variance": "tab:orange", "correlation": "tab:green", "redundancy": "tab:purple"}
SCREENING_RULES = ["variance", "correlation", "redundancy"]
SCREENING_PERCENTILES = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]


def load(name):
    base = json.load(open(f"{name}/final_{name}_motore_migliore.json"))
    b17 = json.load(open(f"{name}/meta_beam_dense_{name}.json"))
    f18 = json.load(open(f"{name}/filtro_peso_{name}.json"))
    s20 = json.load(open(f"{name}/screening_{name}.json"))
    return base, b17, f18, s20


def mcc_time(entry):
    if entry is None:
        return None, None
    return entry.get("svm_mcc_mean"), entry.get("selection_wall_time_mean")


def plot_family(ax, title, base_values, base_summary, base_key_fn, screening_summary, screening_key_prefix, is_beam):
    xs, ys = [], []
    for v in base_values:
        mcc, t = mcc_time(base_summary.get(base_key_fn(v)))
        if mcc is not None and t is not None:
            xs += [t]
            ys += [mcc]
    ax.plot(xs, ys, marker="o", color="tab:blue", alpha=0.85, label="senza screening", zorder=3, linewidth=1.5)

    for rule in SCREENING_RULES:
        rxs, rys = [], []
        for v in base_values:
            for pct in SCREENING_PERCENTILES:
                key = f"{screening_key_prefix}{v}_{rule}_{pct:.1f}" if is_beam else f"{screening_key_prefix}{v:.2f}_{rule}_{pct:.1f}"
                mcc, t = mcc_time(screening_summary.get(key))
                if mcc is not None and t is not None:
                    rxs += [t]
                    rys += [mcc]
        ax.scatter(rxs, rys, s=12, alpha=0.45, color=RULE_COLORS[rule], label=f"screening: {rule}", zorder=2)

    ax.set_xscale("log")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("tempo di selezione (s, log)")
    ax.set_ylabel("MCC")


def plot_dataset_variant(root, name, variant, base, b17, f18, s20):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)

    bs = base["summary"][variant]
    classic_mcc, classic_t = mcc_time(bs.get("classic"))
    meta_mcc, meta_t = mcc_time(bs.get("meta_exhaustive"))

    beam_widths = b17["config"]["beam_widths"]
    taus = f18["config"]["filter_thresholds"]

    plot_family(
        axes[0], f"beam - {name} ({variant})", beam_widths, b17["summary"][variant],
        lambda b: f"beam_{b}", s20["summary"][variant]["beam_screening"], "beam_", True,
    )
    plot_family(
        axes[1], f"filtro - {name} ({variant})", taus, f18["summary"][variant],
        lambda t: f"filtro_{t:.2f}", s20["summary"][variant]["filtro_screening"], "filtro_", False,
    )

    for ax in axes:
        if classic_mcc is not None:
            ax.scatter([classic_t], [classic_mcc], marker="*", s=260, color="tab:cyan", edgecolor="black", zorder=5, label="classic")
        if meta_mcc is not None:
            ax.scatter([meta_t], [meta_mcc], marker="*", s=260, color="tab:red", edgecolor="black", zorder=5, label="meta_exhaustive")
        ax.legend(fontsize=7, loc="lower right")

    fig.suptitle(f"{name} ({variant}) - tempo vs qualita': baseline, screening (per regola), classic, meta_exhaustive", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{root}/confronto_finale_{name}_{variant}.svg")
    plt.close()


def main():
    root = RESULTS_DIRNAME
    os.makedirs(root, exist_ok=True)
    for name in ("churn", "orange"):
        base, b17, f18, s20 = load(name)
        for variant in ("normale", "sbilanciata"):
            plot_dataset_variant(root, name, variant, base, b17, f18, s20)
            print(f"{name} ({variant}) fatto", flush=True)
    print("FATTO", flush=True)


if __name__ == "__main__":
    main()
