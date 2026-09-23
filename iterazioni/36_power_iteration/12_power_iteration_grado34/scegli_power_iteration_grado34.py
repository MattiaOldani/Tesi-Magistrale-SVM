"""Check di 35/12: la selezione via power iteration (grado 3/4, shortlist
K=ceil(sqrt(n_base)), candidati = combinazioni AND-esclusive sulla
shortlist) mantiene la qualita' della scansione esaustiva? Aggregato sui
5 dataset, per grado."""

import glob
import json
import os

from wilcoxon import final_value, higher_is_better

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]


def load_all():
    by_degree = {3: {False: {}, True: {}}, 4: {False: {}, True: {}}}
    for path in sorted(glob.glob("*/power_iteration_grado34_*.json")):
        if path.endswith("_fix.json"):
            continue
        dataset = os.path.basename(os.path.dirname(path))
        d = json.load(open(path))
        for degree_str, rows in d["by_degree"].items():
            degree = int(degree_str)
            for row in rows:
                if row.get("failed"):
                    continue
                key = (dataset, row["K_fold"], row["balanced"])
                by_degree[degree][row["use_power_iteration"]][key] = row
    return by_degree


def beats(sv, rc, higher_better):
    return sv > rc if higher_better else sv < rc


def beats_fraction(pi_rows, bare_rows, balanced):
    per_metric = {}
    for metric in QUALITY_METRICS:
        wins, total = 0, 0
        for key, row in pi_rows.items():
            if key[2] != balanced or key not in bare_rows:
                continue
            b = bare_rows[key]
            total += 1
            if beats(final_value(row[metric]), final_value(b[metric]), higher_is_better(metric)):
                wins += 1
        per_metric[metric] = (wins, total)
    return per_metric


def mean_wt(rows, balanced):
    vals = [final_value(r["total_wall_time"]) for k, r in rows.items() if k[2] == balanced]
    return sum(vals) / len(vals) if vals else None


def mean_nfeat(rows, balanced):
    vals = [r["new_feature_number"] for k, r in rows.items() if k[2] == balanced]
    return sum(vals) / len(vals) if vals else None


def main():
    by_degree = load_all()

    for degree in (3, 4):
        bare_rows = by_degree[degree][False]
        pi_rows = by_degree[degree][True]
        print(f"##### grado {degree} #####")
        for balanced in (False, True):
            variant = "sbilanciata" if balanced else "normale"
            print(f"=== power iteration ({variant}) ===")
            frac = beats_fraction(pi_rows, bare_rows, balanced)
            fractions = [f"{w}/{tot}" for w, tot in frac.values()]
            wt = mean_wt(pi_rows, balanced)
            wt_bare = mean_wt(bare_rows, balanced)
            nf = mean_nfeat(pi_rows, balanced)
            nf_bare = mean_nfeat(bare_rows, balanced)
            speedup = wt_bare / wt if wt else None
            print(" ".join(f"{m}:{f}" for m, f in zip(QUALITY_METRICS, fractions))
                  + f" | wall_time={wt:.4f} (bare={wt_bare:.4f}, speedup={speedup:.2f}x)"
                  + f" | n_feat_medio={nf:.1f} (bare={nf_bare:.1f})")
        print()


if __name__ == "__main__":
    main()
