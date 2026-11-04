"""Analisi dell'iterazione 42 (effetto isolato della patience sulla PI a
grado 3, kernel fisso). Per ogni dataset e variante confronta, sul test
esterno (5 outer fold), la PI di 40 (senza patience), la PI con patience
(per ogni P fissato e con (C, P) scelti congiuntamente) e la SVC con trucco
del kernel di riferimento. Uso: dalla cartella 42_patience_grado3,
`python3 analisi_42.py`. Scrive tabelle su stdout, il riassunto in
`risultati_patience/riassunto_42.json` e due grafici."""

import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "risultati_patience"
DATASETS = ["cancer", "churn", "german", "ionosphere", "sonar"]
VARIANTS = ["normale", "sbilanciata"]
PATIENCE_VALUES = [1, 2, 3, 5, 8, 13, 21, 34, 55]
COLOR_PI = "tab:blue"
COLOR_PAT = "tab:red"
COLOR_KT = "tab:gray"


def load(name):
    with open(f"{name}/patience_grado3_{name}.json") as f:
        return json.load(f)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {}
    table = {}
    for name in DATASETS:
        d = load(name)
        summary[name] = {}
        for variant in VARIANTS:
            folds = [f[variant] for f in d["outer_folds"]]
            kt = np.array([f["svc_kt_final"]["mcc"] for f in folds])
            pi40 = np.array([f["pi_40_final_svm"]["mcc_final"] for f in folds])
            ctrl = d["outer_folds"]
            reprod = sum(f[variant]["control_vs_40"]["stesse_colonne_di_40"] for f in ctrl)
            reprod_n = sum(f[variant]["control_vs_40"]["n_C"] for f in ctrl)
            res = {
                "svc_kt": float(kt.mean()), "pi_40": float(pi40.mean()),
                "riproduzione_40_colonne_uguali": f"{reprod}/{reprod_n}",
            }
            for mode in ["senza_patience"] + [f"P={p}" for p in PATIENCE_VALUES] + ["congiunta"]:
                blocks = [f["modes"][mode] for f in folds]
                mcc = np.array([b["final_svm"]["mcc_final"] for b in blocks])
                res[mode] = {
                    "mcc_mean": float(mcc.mean()), "mcc_std": float(mcc.std()),
                    "mcc_per_fold": mcc.tolist(),
                    "n_colonne_medio": float(np.mean([b["final_svm"]["n_selected_features"] for b in blocks])),
                    "tempo_selezione_medio": float(np.mean([
                        np.mean([r["total_wall_time"] for r in b["selection_grid"]]) for b in blocks])),
                    "fallback": int(sum(bool(b["fallback"]) for b in blocks)),
                    "vs_kt_wins": int((mcc > kt + 1e-9).sum()), "vs_kt_losses": int((mcc < kt - 1e-9).sum()),
                }
            summary[name][variant] = res
            table[(name, variant)] = res

    print("##### MCC test esterno, grado 3, kernel fisso (media sui 5 outer fold) #####")
    print("dataset/variante: SVC_KT | PI 40 | senza_patience (riprodotta) | congiunta | migliore P fisso")
    for (name, variant), res in table.items():
        best_p = max([f"P={p}" for p in PATIENCE_VALUES], key=lambda m: res[m]["mcc_mean"])
        print(
            f"  {name:<11} {variant:<11}: KT {res['svc_kt']:.4f} | 40 {res['pi_40']:.4f} | "
            f"senza {res['senza_patience']['mcc_mean']:.4f} (colonne uguali a 40: {res['riproduzione_40_colonne_uguali']}) | "
            f"congiunta {res['congiunta']['mcc_mean']:.4f} (col. {res['congiunta']['n_colonne_medio']:.0f} vs "
            f"{res['senza_patience']['n_colonne_medio']:.0f}) | {best_p} {res[best_p]['mcc_mean']:.4f}"
        )

    print("\n-- aggregato sui 5 dataset (media dei dataset), delta MCC rispetto alla PI senza patience e alla SVC_KT")
    agg = {}
    for variant in VARIANTS:
        for mode in ["senza_patience"] + [f"P={p}" for p in PATIENCE_VALUES] + ["congiunta"]:
            vals = [summary[n][variant][mode]["mcc_mean"] for n in DATASETS]
            base = [summary[n][variant]["senza_patience"]["mcc_mean"] for n in DATASETS]
            kt = [summary[n][variant]["svc_kt"] for n in DATASETS]
            wins = sum(summary[n][variant][mode]["vs_kt_wins"] for n in DATASETS)
            losses = sum(summary[n][variant][mode]["vs_kt_losses"] for n in DATASETS)
            agg[f"{variant}/{mode}"] = {
                "mcc_medio": float(np.mean(vals)),
                "delta_vs_senza_patience": float(np.mean(np.array(vals) - np.array(base))),
                "delta_vs_kt": float(np.mean(np.array(vals) - np.array(kt))),
                "vs_kt_wins": wins, "vs_kt_losses": losses,
            }
            print(f"  {variant:<11} {mode:<15}: MCC {np.mean(vals):.4f} | vs senza_patience {agg[f'{variant}/{mode}']['delta_vs_senza_patience']:+.4f}"
                  f" | vs SVC_KT {agg[f'{variant}/{mode}']['delta_vs_kt']:+.4f} (fold {wins} vinti / {losses} persi su 25)")
    summary["aggregato"] = agg

    with open(f"{OUT_DIR}/riassunto_42.json", "w") as f:
        json.dump(summary, f, indent=1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, variant in zip(axes, VARIANTS):
        x = np.arange(len(DATASETS))
        ax.bar(x - 0.27, [summary[n][variant]["svc_kt"] for n in DATASETS], 0.27, color=COLOR_KT, label="SVC_KT")
        ax.bar(x, [summary[n][variant]["senza_patience"]["mcc_mean"] for n in DATASETS], 0.27, color=COLOR_PI,
               label="PI senza patience (40)")
        ax.bar(x + 0.27, [summary[n][variant]["congiunta"]["mcc_mean"] for n in DATASETS], 0.27, color=COLOR_PAT,
               label="PI con patience (C, P congiunti)")
        ax.set_xticks(x)
        ax.set_xticklabels(DATASETS)
        ax.set_title(f"grado 3, kernel fisso, {variant}")
        ax.set_ylabel("MCC test esterno")
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/patience_grado3_mcc.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, variant in zip(axes, VARIANTS):
        for name in DATASETS:
            ys = [summary[name][variant][f"P={p}"]["mcc_mean"] for p in PATIENCE_VALUES]
            ax.plot(range(len(PATIENCE_VALUES)), ys, "o-", alpha=0.7, label=name)
        ax.set_xticks(range(len(PATIENCE_VALUES)))
        ax.set_xticklabels([str(p) for p in PATIENCE_VALUES])
        ax.set_xlabel("patience")
        ax.set_ylabel("MCC test esterno")
        ax.set_title(f"effetto della patience, {variant}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/patience_grado3_curva_P.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
