"""Analisi dell'iterazione 41 (Lanczos/Golub-Kahan contro power iteration a
blocco, a parita' di budget m = r x s prodotti matrice-vettore). Per ogni
pipeline (grado 2, bipartito) e dataset confronta, task per task, la variante
Lanczos `lz_r{r}_m{m}` con la PI `pi_r{r}_s{s}` (m = r*s) sulle stesse
coppie (K, balanced), escludendo i task falliti o chiusi dal limite di tempo
in una delle due. Uso: dalla cartella 41_lanczos_krylov, `python3
analisi_41.py`. Scrive le tabelle su stdout e un riassunto in
`risultati_lanczos/riassunto_41.json` piu' due grafici."""

import json
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

OUT_DIR = "risultati_lanczos"
PIPELINES = {
    "grado2": ("pipeline_grado2", "lanczos_grado2_{}.json",
               ["cancer", "churn", "german", "ionosphere", "sonar"]),
    "bipartito": ("pipeline_bipartito", "lanczos_bipartito_{}.json",
                  ["churn", "orange"]),
}
COLOR_PI = "tab:blue"
COLOR_LZ = "tab:red"
COLOR_BARE = "tab:gray"


def final_value(v):
    return v[-1] if isinstance(v, list) else v


def key_of(row):
    return (row["K_fold"], bool(row["balanced"]))


def load(pipeline, name):
    folder, pattern, _ = PIPELINES[pipeline]
    with open(f"{folder}/{name}/{pattern.format(name)}") as f:
        return json.load(f)


def pairs_of(variants):
    """Coppie (pi, lz) a parita' di budget: r uguale, m = r * s."""
    pi = {}
    for v in variants:
        m = re.fullmatch(r"pi_r(\d+)_s(\d+)", v)
        if m:
            pi[(int(m[1]), int(m[2]))] = v
    out = []
    for v in variants:
        m = re.fullmatch(r"lz_r(\d+)_m(\d+)", v)
        if m:
            r, budget = int(m[1]), int(m[2])
            if budget % r == 0 and (r, budget // r) in pi:
                out.append((r, budget, pi[(r, budget // r)], v))
    return out


def ok(row):
    return not row.get("failed") and not row.get("timed_out")


def compare(pipeline, name):
    d = load(pipeline, name)
    by_variant = defaultdict(dict)
    for row in d["svm_results"]:
        by_variant[row["variant"]][key_of(row)] = row
    res = {}
    for r, budget, pi_v, lz_v in pairs_of(d["variants"]):
        common = [
            k for k in by_variant[pi_v]
            if k in by_variant[lz_v] and ok(by_variant[pi_v][k]) and ok(by_variant[lz_v][k])
        ]
        if not common:
            res[(r, budget)] = None
            continue
        pi_mcc = np.array([final_value(by_variant[pi_v][k]["mcc"]) for k in common])
        lz_mcc = np.array([final_value(by_variant[lz_v][k]["mcc"]) for k in common])
        pi_t = np.array([by_variant[pi_v][k]["total_wall_time"] for k in common])
        lz_t = np.array([by_variant[lz_v][k]["total_wall_time"] for k in common])
        pi_s = np.array([by_variant[pi_v][k].get("search_time_total", np.nan) for k in common])
        lz_s = np.array([by_variant[lz_v][k].get("search_time_total", np.nan) for k in common])
        diff = lz_mcc - pi_mcc
        tol = 1e-9
        wins, losses = int((diff > tol).sum()), int((diff < -tol).sum())
        try:
            p = float(wilcoxon(lz_mcc, pi_mcc).pvalue) if (diff != 0).any() else 1.0
        except ValueError:
            p = 1.0
        res[(r, budget)] = {
            "pi": pi_v, "lz": lz_v, "n": len(common),
            "mcc_pi": float(pi_mcc.mean()), "mcc_lz": float(lz_mcc.mean()),
            "delta_mcc": float(diff.mean()),
            "lz_wins": wins, "pi_wins": losses, "ties": len(common) - wins - losses,
            "wilcoxon_p": p,
            "time_pi": float(pi_t.mean()), "time_lz": float(lz_t.mean()),
            "search_time_pi": float(np.nanmean(pi_s)), "search_time_lz": float(np.nanmean(lz_s)),
            "n_selected_pi": float(np.mean([len(by_variant[pi_v][k]["selected_names"]) for k in common])),
            "n_selected_lz": float(np.mean([len(by_variant[lz_v][k]["selected_names"]) for k in common])),
        }
    stats = {}
    for v in d["variants"]:
        rows = list(by_variant[v].values())
        good = [x for x in rows if ok(x)]
        stats[v] = {
            "n": len(rows), "n_failed": sum(bool(x.get("failed")) for x in rows),
            "n_timed_out": sum(bool(x.get("timed_out")) for x in rows),
            "mcc": float(np.mean([final_value(x["mcc"]) for x in good])) if good else None,
            "time": float(np.mean([x["total_wall_time"] for x in good])) if good else None,
        }
    return res, stats


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {}
    for pipeline, (_, _, datasets) in PIPELINES.items():
        print(f"\n##### {pipeline} #####")
        agg = defaultdict(list)
        for name in datasets:
            res, stats = compare(pipeline, name)
            summary[f"{pipeline}/{name}"] = {
                "paired": {f"r{r}_m{m}": v for (r, m), v in res.items()},
                "per_variant": stats,
            }
            bare = stats.get("bare", {})
            print(f"\n== {name}: bare mcc={bare.get('mcc')} time={bare.get('time')} "
                  f"(failed={bare.get('n_failed')}, timeout={bare.get('n_timed_out')}, n={bare.get('n')})")
            for (r, m), v in sorted(res.items()):
                if v is None:
                    print(f"  r={r} m={m}: nessun task confrontabile")
                    continue
                agg[(r, m)].append(v)
                print(
                    f"  r={r} m={m:>3}: n={v['n']:>2} mcc PI={v['mcc_pi']:.4f} LZ={v['mcc_lz']:.4f} "
                    f"d={v['delta_mcc']:+.4f} (LZ {v['lz_wins']}/PI {v['pi_wins']}/pari {v['ties']}, "
                    f"p={v['wilcoxon_p']:.3f}) | tempo PI={v['time_pi']:.1f}s LZ={v['time_lz']:.1f}s "
                    f"| ricerca PI={v['search_time_pi']:.2f}s LZ={v['search_time_lz']:.2f}s"
                )
        print(f"\n-- {pipeline}: aggregato sui dataset (media dei delta)")
        rows = []
        for (r, m), vs in sorted(agg.items()):
            dm = float(np.mean([x["delta_mcc"] for x in vs]))
            tot_w = sum(x["lz_wins"] for x in vs)
            tot_l = sum(x["pi_wins"] for x in vs)
            tot_t = sum(x["ties"] for x in vs)
            tr = float(np.sum([x["time_lz"] for x in vs]) / np.sum([x["time_pi"] for x in vs]))
            print(f"  r={r} m={m:>3}: delta_mcc medio={dm:+.4f}  LZ {tot_w} / PI {tot_l} / pari {tot_t}  "
                  f"tempo LZ/PI={tr:.2f}")
            rows.append((r, m, dm, tot_w, tot_l, tot_t, tr))
        summary[f"{pipeline}/aggregato"] = [
            {"r": r, "m": m, "delta_mcc_medio": dm, "lz_wins": w, "pi_wins": l, "ties": t, "tempo_lz_su_pi": tr}
            for r, m, dm, w, l, t, tr in rows
        ]
        if rows:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            labels = [f"r={r}\nm={m}" for r, m, *_ in rows]
            x = np.arange(len(rows))
            ax1.bar(x, [row[2] for row in rows], color=COLOR_LZ, alpha=0.8)
            ax1.axhline(0, color="k", lw=0.8)
            ax1.set_xticks(x)
            ax1.set_xticklabels(labels)
            ax1.set_ylabel("delta MCC medio (Lanczos - PI)")
            ax1.set_title(f"{pipeline}: qualita' a parita' di budget")
            ax2.bar(x, [row[6] for row in rows], color=COLOR_PI, alpha=0.8)
            ax2.axhline(1, color="k", lw=0.8)
            ax2.set_xticks(x)
            ax2.set_xticklabels(labels)
            ax2.set_ylabel("tempo totale Lanczos / PI")
            ax2.set_title(f"{pipeline}: tempo a parita' di budget")
            fig.tight_layout()
            fig.savefig(f"{OUT_DIR}/lanczos_vs_pi_{pipeline}.svg")
            plt.close(fig)
    with open(f"{OUT_DIR}/riassunto_41.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
