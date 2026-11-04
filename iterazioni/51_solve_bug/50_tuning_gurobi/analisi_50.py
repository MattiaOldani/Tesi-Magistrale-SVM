"""Analisi della diagnosi per solve della 50 (fase 0). Legge
<dataset>/solves_<modo>_<dataset>.npz e stampa, per cella (modo, dataset,
grado del fisso; normale e sbilanciata insieme):
  * quota del Runtime nei solve a freddo e in quelli warm;
  * warm: iterazioni (media, mediana, p90, max), ms per solve, us per
    iterazione, Work medio;
  * cold: iterazioni e ms per solve;
  * andamento delle iterazioni warm con il numero di colonne (correlazione di
    Spearman fra n_cols e iters, e media per terzili di n_cols);
  * potenziale dello shrinking: quota media di righe con margine > 1 stretto
    e di righe con Pi ~ 0, e quota di righe con slack > 0 (Pi ~ C_i);
  * solve non ottimi (TimeLimit).
Uso: python3 analisi_50.py  (dalla cartella della 50)"""

import os

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = ["cancer", "ionosphere", "churn", "orange", "german", "sonar"]


def cells(mode, name):
    path = os.path.join(HERE, name, f"solves_{mode}_{name}.npz")
    if not os.path.exists(path):
        return []
    z = np.load(path)
    if mode == "variabile":
        return [("-", z, np.ones(len(z["warm"]), dtype=bool))]
    degree_of_task = np.array([t.split("/")[2] for t in z["tasks"]])
    degree = degree_of_task[z["task"]]
    return [(d, z, degree == d) for d in sorted(set(degree_of_task))]


def describe(mode, name, degree, z, mask):
    warm = mask & (z["warm"] == 1)
    cold = mask & (z["warm"] == 0)
    rt = z["runtime"]
    total = rt[mask].sum()
    iters_w = z["iters"][warm]
    ncols_w = z["n_cols"][warm]
    rho = spearmanr(ncols_w, iters_w).statistic if len(set(ncols_w)) > 1 else float("nan")
    terc = np.quantile(ncols_w, [1 / 3, 2 / 3]) if len(ncols_w) else [0, 0]
    by_terc = [iters_w[ncols_w <= terc[0]], iters_w[(ncols_w > terc[0]) & (ncols_w <= terc[1])],
               iters_w[ncols_w > terc[1]]]
    ok = mask & (z["n_inactive"] >= 0)
    rows = z["n_rows"][ok]
    return {
        "cella": f"{mode:9s} {name:10s} {degree}",
        "solve": int(mask.sum()),
        "tot_s": total,
        "cold%": 100 * rt[cold].sum() / total,
        "w_it_mean": iters_w.mean(),
        "w_it_med": np.median(iters_w),
        "w_it_p90": np.quantile(iters_w, 0.9),
        "w_it_max": iters_w.max(),
        "w_ms": 1e3 * rt[warm].mean(),
        "w_us/it": 1e6 * rt[warm].sum() / max(iters_w.sum(), 1),
        "w_work": z["work"][warm].mean(),
        "c_it": z["iters"][cold].mean(),
        "c_ms": 1e3 * rt[cold].mean(),
        "rho": rho,
        "it_terz": "/".join(f"{b.mean():.0f}" if len(b) else "-" for b in by_terc),
        "strict%": 100 * np.mean(z["n_strict"][ok] / rows),
        "pi0%": 100 * np.mean(z["n_inactive"][ok] / rows),
        "bound%": 100 * np.mean(z["n_bounded"][ok] / rows),
        "non_ott": int((z["status"][mask] != 2).sum()),
    }


def main():
    rows = []
    for mode in ("fisso", "variabile"):
        for name in DATASETS:
            for degree, z, mask in cells(mode, name):
                rows += [describe(mode, name, degree, z, mask)]
    if not rows:
        raise SystemExit("nessun npz trovato")
    fmt = {"solve": "{:d}", "w_it_max": "{:.0f}", "non_ott": "{:d}", "it_terz": "{}", "cella": "{}",
           "tot_s": "{:.0f}", "w_work": "{:.4f}", "rho": "{:.2f}"}
    keys = list(rows[0])
    widths = {k: max(len(k), *(len(fmt.get(k, "{:.1f}").format(r[k])) for r in rows)) for k in keys}
    print("  ".join(k.rjust(widths[k]) for k in keys))
    for r in rows:
        print("  ".join(fmt.get(k, "{:.1f}").format(r[k]).rjust(widths[k]) for k in keys))


if __name__ == "__main__":
    main()
