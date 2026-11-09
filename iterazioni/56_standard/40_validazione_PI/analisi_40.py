"""Analisi dell'iterazione 40 (validazione nested K_outer=5/K_inner=5 della
PI a rango r contro le baseline). Kernel fisso: PI (`svm_deg{d}`) contro SVC
con trucco del kernel, SVC primale nello stesso spazio e SVC approssimata,
gradi 2-4. Kernel variabile: PI a rango singolo r=4 (`pi_singler`) contro
`meta_exhaustive` (24, stessi fold esterni). Tutte le metriche sono sul test
esterno, mai visto dalla selezione. Uso: dalla cartella 40_validazione_PI,
`python3 analisi_40.py`. Scrive tabelle su stdout, il riassunto in
`risultati_validazione_PI/riassunto_40.json` e due grafici."""

import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "risultati_validazione_PI"
FIXED = ["cancer", "churn", "german", "ionosphere", "sonar"]
VARIABLE = ["churn", "orange"]
VARIANTS = ["normale", "sbilanciata"]
DEGREES = ["2", "3", "4"]
METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]
COLOR_PI = "tab:blue"
COLOR_KT = "tab:gray"
COLOR_PRIMAL = "tab:orange"
COLOR_META = "tab:green"


def final_value(v):
    return v[-1] if isinstance(v, list) else v


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1))


def fixed_dataset(name):
    with open(f"kernel_fisso/{name}/validazione_finale_pi_{name}.json") as f:
        d = json.load(f)
    out = {}
    for variant in VARIANTS:
        for deg in DEGREES:
            pi, kt, primal, approx_best = [], [], [], []
            t_pi, t_kt, t_sel = [], [], []
            for fold in d["outer_folds"]:
                f = fold[variant]
                pi_row = f["by_degree"][deg]["svm"]
                pi.append(pi_row["mcc_final"])
                t_pi.append(pi_row["total_wall_time"])
                t_sel.append(sum(r["total_wall_time"] for r in f["by_degree"][deg]["svm_selection_grid"]))
                kt_row = f["svc_kt_by_degree"][deg]["final"]
                kt.append(kt_row["mcc"])
                t_kt.append(kt_row["total_wall_time"])
                primal.append(f["by_degree"][deg]["svc_primal_same_space"]["final"]["mcc"])
                approx = f["by_degree"][deg]["svc_approx_by_multiplier"]
                approx_best.append(max(v["final"]["mcc"] for v in approx.values()))
            pi_a, kt_a = np.array(pi), np.array(kt)
            diff = pi_a - kt_a
            out[(variant, deg)] = {
                "mcc_pi": mean_std(pi), "mcc_kt": mean_std(kt), "mcc_primal": mean_std(primal),
                "mcc_approx_best_per_fold": mean_std(approx_best),
                "delta_pi_kt": float(diff.mean()),
                "pi_wins": int((diff > 1e-9).sum()), "kt_wins": int((diff < -1e-9).sum()),
                "ties": int((np.abs(diff) <= 1e-9).sum()),
                "time_pi_final": float(np.mean(t_pi)), "time_kt_final": float(np.mean(t_kt)),
                "time_pi_selection_grid": float(np.mean(t_sel)),
                "n_features_pi": float(np.mean([fold[variant]["by_degree"][deg]["n_selected_features"] for fold in d["outer_folds"]])),
                "n_folds": len(d["outer_folds"]),
            }
    return out


def variable_dataset(name):
    with open(f"kernel_variabile/{name}/validazione_finale_pi_{name}.json") as f:
        d = json.load(f)
    with open(f"kernel_variabile/{name}/final_{name}_motore_migliore.json") as f:
        base = json.load(f)
    out = {}
    for variant in VARIANTS:
        pi, me, cl, t_sel_pi, t_sel_me, n_pi, n_me, deg_pi, deg_me = [], [], [], [], [], [], [], [], []
        fb_pi = 0
        for i, fold in enumerate(d["outer_folds"]):
            row = fold[variant]["pi_singler"]
            pi.append(row["final_svm"]["mcc"])
            n_pi.append(row["final_svm"]["n_features"])
            deg_pi.append(row["winner_max_degree"])
            fb_pi += bool(row["fallback"])
            t_sel_pi.append(sum(r["total_wall_time"] for r in row["svm_selection_grid"]))
            bf = base["outer_folds"][i][variant]
            me.append(bf["meta_exhaustive"]["svm"]["mcc"])
            cl.append(bf["classic"]["svm"]["mcc"])
            t_sel_me.append(bf["meta_exhaustive"]["selection_wall_time"])
            n_me.append(bf["meta_exhaustive"]["n_selected_features"])
            deg_me.append(bf["meta_exhaustive"]["max_degree"])
        diff = np.array(pi) - np.array(me)
        out[variant] = {
            "mcc_pi": mean_std(pi), "mcc_meta_exhaustive": mean_std(me), "mcc_classic": mean_std(cl),
            "delta_pi_meta": float(diff.mean()),
            "pi_wins": int((diff > 1e-9).sum()), "meta_wins": int((diff < -1e-9).sum()),
            "ties": int((np.abs(diff) <= 1e-9).sum()),
            "pi_per_fold": pi, "meta_per_fold": me,
            "time_selection_pi_sum_C": float(np.mean(t_sel_pi)),
            "time_selection_meta": float(np.mean(t_sel_me)),
            "n_features_pi": float(np.mean(n_pi)), "n_features_meta": float(np.mean(n_me)),
            "max_degree_pi": float(np.mean(deg_pi)), "max_degree_meta": float(np.mean(deg_me)),
            "fallback_pi": fb_pi,
            "queue": d.get("queue"),
        }
        s = base["summary"][variant]["meta_exhaustive"]
        out[variant]["svc_kt_baseline_mcc"] = [s["svc_mcc_mean"], s["svc_mcc_std"]]
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {"kernel_fisso": {}, "kernel_variabile": {}}

    print("##### KERNEL FISSO (test esterno, 5 outer fold, MCC media +- std) #####")
    for name in FIXED:
        res = fixed_dataset(name)
        summary["kernel_fisso"][name] = {f"{v}/deg{d}": x for (v, d), x in res.items()}
        print(f"\n== {name}")
        for (variant, deg), x in res.items():
            print(
                f"  {variant:<11} grado {deg}: PI {x['mcc_pi'][0]:.4f}+-{x['mcc_pi'][1]:.3f} | "
                f"SVC_KT {x['mcc_kt'][0]:.4f}+-{x['mcc_kt'][1]:.3f} | primale {x['mcc_primal'][0]:.4f} | "
                f"approx(best) {x['mcc_approx_best_per_fold'][0]:.4f} | d(PI-KT)={x['delta_pi_kt']:+.4f} "
                f"(PI {x['pi_wins']}/KT {x['kt_wins']}/pari {x['ties']}) | "
                f"fit finale PI {x['time_pi_final']:.2f}s KT {x['time_kt_final']:.2f}s | "
                f"selezione PI (somma C) {x['time_pi_selection_grid']:.1f}s | feat {x['n_features_pi']:.0f}"
            )
    print("\n-- aggregato kernel fisso: delta MCC medio (PI - SVC_KT) e vittorie per fold")
    fixed_agg = {}
    for variant in VARIANTS:
        for deg in DEGREES:
            xs = [summary["kernel_fisso"][n][f"{variant}/deg{deg}"] for n in FIXED]
            dm = float(np.mean([x["delta_pi_kt"] for x in xs]))
            w = sum(x["pi_wins"] for x in xs)
            l = sum(x["kt_wins"] for x in xs)
            t = sum(x["ties"] for x in xs)
            fixed_agg[f"{variant}/deg{deg}"] = {"delta_mcc_medio": dm, "pi_wins": w, "kt_wins": l, "ties": t}
            print(f"  {variant:<11} grado {deg}: d={dm:+.4f}  PI {w} / KT {l} / pari {t}")
    summary["kernel_fisso"]["aggregato"] = fixed_agg

    print("\n##### KERNEL VARIABILE (test esterno, 5 outer fold) #####")
    for name in VARIABLE:
        res = variable_dataset(name)
        summary["kernel_variabile"][name] = res
        print(f"\n== {name}")
        for variant, x in res.items():
            print(
                f"  {variant:<11}: PI(r=4) {x['mcc_pi'][0]:.4f}+-{x['mcc_pi'][1]:.3f} | meta_exhaustive "
                f"{x['mcc_meta_exhaustive'][0]:.4f}+-{x['mcc_meta_exhaustive'][1]:.3f} | classic "
                f"{x['mcc_classic'][0]:.4f} | d(PI-meta)="
                f"{x['delta_pi_meta']:+.4f} (PI {x['pi_wins']}/meta {x['meta_wins']}/pari {x['ties']})"
            )
            print(
                f"     selezione: PI somma su 13 C {x['time_selection_pi_sum_C']:.0f}s | meta_exhaustive "
                f"{x['time_selection_meta']:.0f}s | feature PI {x['n_features_pi']:.0f} vs {x['n_features_meta']:.0f} "
                f"| grado max PI {x['max_degree_pi']:.1f} vs {x['max_degree_meta']:.1f} | fallback PI {x['fallback_pi']}"
            )
            print(f"     coda: {x['queue']}")

    with open(f"{OUT_DIR}/riassunto_40.json", "w") as f:
        json.dump(summary, f, indent=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, variant in zip(axes, VARIANTS):
        x = np.arange(len(FIXED))
        width = 0.25
        for j, deg in enumerate(DEGREES):
            pi = [summary["kernel_fisso"][n][f"{variant}/deg{deg}"]["mcc_pi"][0] for n in FIXED]
            kt = [summary["kernel_fisso"][n][f"{variant}/deg{deg}"]["mcc_kt"][0] for n in FIXED]
            ax.bar(x + (j - 1) * width * 0.9 - width * 0.22, pi, width * 0.42, color=COLOR_PI, alpha=0.4 + 0.2 * j,
                   label="PI" if j == 0 else None)
            ax.bar(x + (j - 1) * width * 0.9 + width * 0.22, kt, width * 0.42, color=COLOR_KT, alpha=0.4 + 0.2 * j,
                   label="SVC_KT" if j == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels(FIXED)
        ax.set_title(f"kernel fisso, {variant} (per dataset: gradi 2, 3, 4)")
        ax.set_ylabel("MCC test esterno")
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/kernel_fisso_pi_vs_kt.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    labels, pi, me = [], [], []
    for name in VARIABLE:
        for variant in VARIANTS:
            x = summary["kernel_variabile"][name][variant]
            labels.append(f"{name}\n{variant}")
            pi.append(x["mcc_pi"][0])
            me.append(x["mcc_meta_exhaustive"][0])
    xs = np.arange(len(labels))
    ax.bar(xs - 0.2, pi, 0.4, color=COLOR_PI, label="PI r=4")
    ax.bar(xs + 0.2, me, 0.4, color=COLOR_META, label="meta_exhaustive")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("MCC test esterno")
    ax.set_title("kernel variabile: PI contro meta_exhaustive")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/kernel_variabile_pi_vs_meta.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
