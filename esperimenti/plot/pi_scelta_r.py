import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D38 = "INSERISCI_PERCORSO_RISULTATI"
R_GRID = [1, 2, 3, 4, 5]
FIXED_DATASETS = ["cancer", "churn", "german", "ionosphere", "sonar"]
VAR_DATASETS = ["churn", "orange"]


def load(path):
    with open(os.path.join(D38, path)) as f:
        return json.load(f)


def last(value):
    if isinstance(value, list):
        return value[-1] if value else None
    return value


def task_key(res):
    return (res["K_fold"], res["balanced"])


def hitrate_block(entries, per_r_getter):
    by_r = defaultdict(list)
    n_tasks = 0
    for res in entries:
        if res.get("failed"):
            continue
        n_tasks += 1
        for r, stats in per_r_getter(res).items():
            if stats.get("hit_rate") is not None:
                by_r[int(r)].append(stats["hit_rate"])
    return {
        "n_tasks_validi": n_tasks,
        "hit_rate_mean": {r: float(np.mean(by_r[r])) if by_r[r] else None for r in R_GRID},
        "hit_rate_n": {r: len(by_r[r]) for r in R_GRID},
        "hit_rate_task": {r: by_r[r] for r in R_GRID},
    }


def pipeline_block(entries):
    by_variant = defaultdict(dict)
    n_total, n_failed, n_timeout = defaultdict(int), defaultdict(int), defaultdict(int)
    for res in entries:
        v = res["variant"]
        n_total[v] += 1
        n_failed[v] += bool(res.get("failed"))
        n_timeout[v] += bool(res.get("timed_out"))
        by_variant[v][task_key(res)] = res
    variants = ["bare"] + [f"pi_r{r}" for r in R_GRID]
    keys = set(by_variant["bare"])
    for v in variants:
        keys &= {
            k for k, res in by_variant[v].items()
            if not res.get("failed") and not res.get("timed_out") and last(res.get("mcc")) is not None
        }
    keys = sorted(keys)
    out = {"n_task_totali": n_total["bare"], "n_task_accoppiati": len(keys), "per_variante": {}}
    for v in variants:
        rows = [by_variant[v][k] for k in keys]
        mcc = [last(r["mcc"]) for r in rows]
        time_s = [r["total_wall_time"] for r in rows]
        n_sel = [r.get("new_feature_number") for r in rows]
        out["per_variante"][v] = {
            "mcc_mean": float(np.mean(mcc)) if mcc else None,
            "mcc_std_ddof1": float(np.std(mcc, ddof=1)) if len(mcc) > 1 else None,
            "time_sum": float(np.sum(time_s)) if time_s else None,
            "time_mean": float(np.mean(time_s)) if time_s else None,
            "n_selected_mean": float(np.mean([n for n in n_sel if n is not None])) if n_sel else None,
            "n_task_falliti_totali": n_failed[v],
            "n_task_scaduti_totali": n_timeout[v],
        }
    bare_time = out["per_variante"]["bare"]["time_sum"]
    for r in R_GRID:
        pv = out["per_variante"][f"pi_r{r}"]
        pv["speedup_vs_bare"] = (bare_time / pv["time_sum"]) if pv["time_sum"] else None
    return out


def main():
    out = {"fisso": {}, "variabile": {}}

    for name in FIXED_DATASETS:
        h = load(f"hitrate_grado2/{name}/hitrate_rango_r_{name}.json")
        p = load(f"pipeline_grado2/{name}/pipeline_grado2_{name}.json")
        out["fisso"].setdefault("2", {})[name] = {
            "hitrate": hitrate_block(h["results"], lambda res: res["per_r"]),
            "pipeline": pipeline_block(p["svm_results"]),
        }
    for name in FIXED_DATASETS:
        h = load(f"hitrate_grado34/{name}/hitrate_grado34_rango_r_{name}.json")
        p = load(f"pipeline_grado34/{name}/pipeline_grado34_{name}.json")
        for degree in (3, 4):
            out["fisso"].setdefault(str(degree), {})[name] = {
                "hitrate": hitrate_block(h["by_degree"][str(degree)], lambda res: res["per_r"]),
                "pipeline": pipeline_block(p["by_degree"][str(degree)]),
            }
    for name in VAR_DATASETS:
        h = load(f"hitrate_bipartito/{name}/hitrate_bipartito_rango_r_{name}.json")
        p = load(f"pipeline_bipartito/{name}/pipeline_bipartito_{name}.json")
        by_r2, by_r3 = defaultdict(list), defaultdict(list)
        n_tasks = 0
        for res in h["results"]:
            if res.get("failed"):
                continue
            n_tasks += 1
            for degree, stats in res["stats_by_degree"].items():
                target = by_r2 if int(degree) == 2 else by_r3
                for r, v in stats["per_r"].items():
                    if v.get("hit_rate") is not None:
                        target[int(r)].append(v["hit_rate"])
        out["variabile"][name] = {
            "hitrate": {
                "n_tasks_validi": n_tasks,
                "grado2": {r: float(np.mean(by_r2[r])) if by_r2[r] else None for r in R_GRID},
                "grado_geq3": {r: float(np.mean(by_r3[r])) if by_r3[r] else None for r in R_GRID},
                "n_fasi_grado2": {r: len(by_r2[r]) for r in R_GRID},
                "n_fasi_geq3": {r: len(by_r3[r]) for r in R_GRID},
            },
            "pipeline": pipeline_block(p["svm_results"]),
        }

    for degree, blocks in out["fisso"].items():
        pooled = {
            r: [v for b in blocks.values() for v in b["hitrate"]["hit_rate_task"][r]] for r in R_GRID
        }
        pipes = [b["pipeline"] for name, b in blocks.items() if name != "_aggregato"]
        pv_all = [p["per_variante"] for p in pipes if p["n_task_accoppiati"]]
        blocks["_aggregato"] = {
            "hit_rate_mean": {r: float(np.mean(pooled[r])) for r in R_GRID},
            "n_task": len(pooled[1]),
            "mcc_mean": {v: float(np.mean([pv[v]["mcc_mean"] for pv in pv_all]))
                         for v in ["bare"] + [f"pi_r{r}" for r in R_GRID]},
            "speedup": {r: float(sum(pv["bare"]["time_sum"] for pv in pv_all)
                                 / sum(pv[f"pi_r{r}"]["time_sum"] for pv in pv_all)) for r in R_GRID},
            "n_task_accoppiati": sum(p["n_task_accoppiati"] for p in pipes),
            "n_task_totali": sum(p["n_task_totali"] for p in pipes),
        }
    for b in out["variabile"].values():
        pass

    with open(os.path.join(HERE, "analisi_46_scelta_r.json"), "w") as f:
        json.dump(out, f, indent=1)

    for degree, blocks in out["fisso"].items():
        print(f"\n== fisso grado {degree}")
        a = blocks["_aggregato"]
        print("aggregato MCC:", " ".join(f"{a['mcc_mean'][v]:.3f}" for v in ["bare"] + [f"pi_r{r}" for r in R_GRID]),
              "| speedup", " ".join(f"{a['speedup'][r]:.2f}" for r in R_GRID), f"| accoppiati {a['n_task_accoppiati']}/{a['n_task_totali']}")
        print("aggregato hit-rate:", " ".join(f"{blocks['_aggregato']['hit_rate_mean'][r]:.3f}" for r in R_GRID),
              f"(task {blocks['_aggregato']['n_task']})")
        for name, b in blocks.items():
            if name == "_aggregato":
                continue
            hr = b["hitrate"]["hit_rate_mean"]
            pv = b["pipeline"]["per_variante"]
            if not b["pipeline"]["n_task_accoppiati"]:
                print(f"{name:11s} n_acc=0/{b['pipeline']['n_task_totali']} HR " + " ".join(f"{hr[r]:.3f}" for r in R_GRID))
                continue
            print(f"{name:11s} n_acc={b['pipeline']['n_task_accoppiati']}/{b['pipeline']['n_task_totali']} "
                  f"HR " + " ".join(f"{hr[r]:.3f}" for r in R_GRID)
                  + f" | MCC bare {pv['bare']['mcc_mean']:.3f} PI "
                  + " ".join(f"{pv[f'pi_r{r}']['mcc_mean']:.3f}" for r in R_GRID)
                  + " | speed " + " ".join(f"{pv[f'pi_r{r}']['speedup_vs_bare']:.2f}" for r in R_GRID))
    for name, b in out["variabile"].items():
        print(f"\n== variabile {name}: task validi hit-rate {b['hitrate']['n_tasks_validi']}")
        print("HR g2   ", " ".join(f"{b['hitrate']['grado2'][r]:.3f}" for r in R_GRID))
        print("HR g>=3 ", " ".join(f"{b['hitrate']['grado_geq3'][r]:.3f}" for r in R_GRID))
        pv = b["pipeline"]["per_variante"]
        print(f"pipeline accoppiati {b['pipeline']['n_task_accoppiati']}/{b['pipeline']['n_task_totali']}")
        if b["pipeline"]["n_task_accoppiati"]:
            print(f"MCC bare {pv['bare']['mcc_mean']:.3f} PI "
                  + " ".join(f"{pv[f'pi_r{r}']['mcc_mean']:.3f}" for r in R_GRID)
                  + " | speed " + " ".join(f"{pv[f'pi_r{r}']['speedup_vs_bare']:.2f}" for r in R_GRID))


if __name__ == "__main__":
    main()
