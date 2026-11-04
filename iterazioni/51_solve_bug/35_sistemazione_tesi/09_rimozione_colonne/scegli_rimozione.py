"""Check di 35/09: la rimozione colonne (per modalita' x soglia) batte la
macchina bare (riferimento riusato da 35/04)? Aggregato sui 5 dataset,
come 07 (stessa griglia tau su tutti i dataset)."""

import glob
import json
import os

from wilcoxon import count_pareggi, final_value, higher_is_better, pairwise_wilcoxon, print_ranking

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]


def load_all():
    by_combo = {}
    bare = {}
    for path in sorted(glob.glob("*/rimozione_*.json")):
        dataset = os.path.basename(os.path.dirname(path))
        d = json.load(open(path))
        for row in d["svm_removal"]:
            if row.get("failed"):
                continue
            key = (dataset, row["K_fold"], row["balanced"])
            by_combo.setdefault((row["mode"], row["tau"]), {})[key] = row
        for row in d["svm_bare_reference"]:
            key = (dataset, row["K_fold"], row["balanced"])
            bare[key] = row
    return by_combo, bare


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


def survives(rows, bare, balanced):
    frac = beats_fraction(rows, bare, balanced)
    return all(total > 0 and wins > total / 2 for wins, total in frac.values())


def mean_wall_time(rows, balanced):
    vals = [final_value(r["total_wall_time"]) for k, r in rows.items() if k[2] == balanced]
    return sum(vals) / len(vals) if vals else None


def main():
    by_combo, bare = load_all()
    combos = sorted(by_combo)

    for balanced in (False, True):
        variant = "sbilanciata" if balanced else "normale"
        print(f"=== rimozione colonne ({variant}) ===")

        survivors = [c for c in combos if survives(by_combo[c], bare, balanced)]
        print(f"Sopravvissute: {len(survivors)} su {len(combos)} combinazioni (mode, tau)")

        if not survivors:
            print("!!! NESSUNA combinazione batte il bare - rimozione colonne NON vale la pena. !!!\n")
        else:
            ranked = sorted(survivors, key=lambda c: mean_wall_time(by_combo[c], balanced))
            print(f"Top (per velocita'): {ranked[:3]}\n")

        header = f"{'mode':>14s} {'tau':>6s} " + " ".join(f"{m:>10s}" for m in QUALITY_METRICS) + f" {'wall_time':>10s}"
        print(header)
        for c in combos:
            frac = beats_fraction(by_combo[c], bare, balanced)
            fractions = [f"{w}/{tot}" for w, tot in frac.values()]
            wt = mean_wall_time(by_combo[c], balanced)
            wt_str = f"{wt:.4f}" if wt is not None else "n/d"
            print(f"{c[0]:>14s} {c[1]:6.1f} " + " ".join(f"{f:>10s}" for f in fractions) + f" {wt_str:>10s}")
        print()


if __name__ == "__main__":
    main()
