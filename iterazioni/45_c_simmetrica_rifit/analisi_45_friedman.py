"""Test di Friedman con post-hoc di Nemenyi sui tre parametri della macchina
(screening, filtro, patience), rifatto con la regola SIMMETRICA di C (45).

Per ogni parametro i trattamenti sono i suoi livelli; i blocchi sono
(dataset, modalita', livelli degli altri due parametri, fold esterno);
la risposta e' l'MCC sul test esterno al C scelto dalla regola simmetrica
(griglia di 13 C). Uso: python3 analisi_45_friedman.py churn orange"""

import itertools
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["normale", "sbilanciata"]


def pick_mcc(cell):
    for rec in cell["per_C"]:
        if rec["final_ok"]:
            return rec["final"]["mcc"]
    return None


def parse(key):
    s, f, p = key.split("_")
    return float(s[3:]), float(f[4:]), int(p[3:])


def main():
    datasets = [a for a in sys.argv[1:] if a in ("churn", "orange")]
    data = {}  # (ds, variant, fold, s, f, p) -> mcc
    for name in datasets:
        d = json.load(open(os.path.join(HERE, name, f"rifit_c_simmetrica_{name}.json")))
        for i in range(5):
            for v in VARIANTS:
                for key, cell in d["results"]["macchina"][i][v].items():
                    s, f, p = parse(key)
                    data[(name, v, i, s, f, p)] = pick_mcc(cell)
    levels = [sorted({k[3 + j] for k in data}) for j in range(3)]
    names = ["screening", "filtro", "patience"]
    out = {}
    for j, pname in enumerate(names):
        others = [k for k in range(3) if k != j]
        blocks = []
        for name in datasets:
            for v in VARIANTS:
                for i in range(5):
                    for ov in itertools.product(*[levels[k] for k in others]):
                        row = []
                        for lv in levels[j]:
                            idx = [None] * 3
                            idx[j] = lv
                            for k, val in zip(others, ov):
                                idx[k] = val
                            row.append(data[(name, v, i, *idx)])
                        blocks.append(row)
        arr = np.array(blocks, dtype=float)
        n, k = arr.shape
        if k == 2:
            # due soli livelli: Wilcoxon appaiato bilaterale
            stat, pval = stats.wilcoxon(arr[:, 0], arr[:, 1])
            ranks2 = np.array([stats.rankdata(-row) for row in arr])
            out[pname] = {
                "livelli": levels[j], "n_blocchi": n, "test": "wilcoxon", "statistica": float(stat),
                "p": float(pval), "rango_medio": ranks2.mean(axis=0).tolist(),
                "mcc_medio": arr.mean(axis=0).tolist(),
                "n_vittorie": [int((arr[:, 0] > arr[:, 1]).sum()), int((arr[:, 1] > arr[:, 0]).sum())],
            }
            print(pname, {k2: (np.round(v2, 4).tolist() if isinstance(v2, list) else v2) for k2, v2 in out[pname].items()})
            continue
        stat, pval = stats.friedmanchisquare(*[arr[:, c] for c in range(k)])
        ranks = np.array([stats.rankdata(-row) for row in arr])  # rango 1 = MCC piu' alto
        mean_rank = ranks.mean(axis=0)
        cd = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
        best = mean_rank.min()
        out[pname] = {
            "livelli": levels[j], "n_blocchi": n, "friedman": float(stat), "p": float(pval),
            "rango_medio": mean_rank.tolist(), "CD_nemenyi": float(cd),
            "indistinguibili_dal_migliore": [lv for lv, r in zip(levels[j], mean_rank) if r - best <= cd],
            "mcc_medio": arr.mean(axis=0).tolist(),
        }
        print(pname, {k2: (np.round(v2, 4).tolist() if isinstance(v2, list) else v2) for k2, v2 in out[pname].items()})
    with open(os.path.join(HERE, "analisi_45_friedman_" + "_".join(datasets) + ".json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
