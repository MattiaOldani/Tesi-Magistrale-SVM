"""Check di 35/11: la selezione via power iteration (con/senza screening)
mantiene la qualita' della scansione esaustiva (riferimento riusato da
35/03)? Aggregato sui 5 dataset."""

import glob
import json
import os

from wilcoxon import final_value, higher_is_better

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]


def load_all():
    by_screening = {False: {}, True: {}}
    bare = {}
    for path in sorted(glob.glob("*/power_iteration_*.json")):
        dataset = os.path.basename(os.path.dirname(path))
        d = json.load(open(path))
        for row in d["svm_power_iteration"]:
            if row.get("failed"):
                continue
            key = (dataset, row["K_fold"], row["balanced"])
            by_screening[row["use_screening"]][key] = row
        for row in d["svm_bare_reference"]:
            key = (dataset, row["K_fold"], row["balanced"])
            bare[key] = row
    return by_screening, bare


def beats(sv, rc, higher_better):
    return sv > rc if higher_better else sv < rc


def beats_fraction(rows, bare, balanced):
    per_metric = {}
    for metric in QUALITY_METRICS:
        wins, total = 0, 0
        for key, row in rows.items():
            if key[2] != balanced or key not in bare:
                continue
            b = bare[key]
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
    by_screening, bare = load_all()

    for balanced in (False, True):
        variant = "sbilanciata" if balanced else "normale"
        print(f"=== power iteration ({variant}) ===")
        for us in (False, True):
            rows = by_screening[us]
            frac = beats_fraction(rows, bare, balanced)
            fractions = [f"{w}/{tot}" for w, tot in frac.values()]
            wt = mean_wt(rows, balanced)
            wt_bare = mean_wt(bare, balanced)
            nf = mean_nfeat(rows, balanced)
            print(f"screening={us!s:5s} " + " ".join(f"{m}:{f}" for m, f in zip(QUALITY_METRICS, fractions))
                  + f" | wall_time={wt:.4f} (bare={wt_bare:.4f}) | n_feat_medio={nf:.1f}")
        print()


if __name__ == "__main__":
    main()
