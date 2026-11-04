"""Check di 35/08: patience batte gradiente (riferimento riusato da
35/03)? Per dataset (i valori di Fibonacci differiscono per dataset,
niente aggregazione diretta tra dataset come per 07) - sopravvive un
patience se batte il gradiente su tutte le 7 metriche insieme, maggioranza
dei K; tra le sopravvissute vince la piu' veloce."""

import glob
import json

from wilcoxon import final_value, higher_is_better

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]


def beats(sv, rc, higher_better):
    return sv > rc if higher_better else sv < rc


def beats_fraction(rows_by_key, gradient_by_key, balanced):
    per_metric = {}
    for metric in QUALITY_METRICS:
        wins, total = 0, 0
        for key, row in rows_by_key.items():
            if key[1] != balanced or key not in gradient_by_key:
                continue
            g = gradient_by_key[key]
            sv, rc = final_value(row[metric]), final_value(g[metric])
            total += 1
            if beats(sv, rc, higher_is_better(metric)):
                wins += 1
        per_metric[metric] = (wins, total)
    return per_metric


def survives(rows_by_key, gradient_by_key, balanced):
    frac = beats_fraction(rows_by_key, gradient_by_key, balanced)
    return all(total > 0 and wins > total / 2 for wins, total in frac.values())


def main():
    overall_patience_wins = 0
    overall_cells = 0
    winners = []

    for path in sorted(glob.glob("*/stopping_*.json")):
        name = path.split("/")[0]
        d = json.load(open(path))
        patience_values = d["patience_values"]
        pool_size = d["pool_size"]

        by_patience = {}
        for row in d["svm_patience"]:
            if row.get("failed"):
                continue
            by_patience.setdefault(row["patience"], {})[(row["K_fold"], row["balanced"])] = row

        gradient_by_key = {}
        for row in d["svm_gradient_reference"]:
            gradient_by_key[(row["K_fold"], row["balanced"])] = row

        for balanced in (False, True):
            variant = "sbilanciata" if balanced else "normale"
            survivors = [p for p in patience_values if p in by_patience and survives(by_patience[p], gradient_by_key, balanced)]
            overall_cells += 1
            if survivors:
                overall_patience_wins += 1

                def mean_wt(p):
                    vals = [final_value(r["total_wall_time"]) for k, r in by_patience[p].items() if k[1] == balanced]
                    return sum(vals) / len(vals) if vals else 1e18

                best = min(survivors, key=mean_wt)
                winners.append((name, variant, best, pool_size))
                print(f"{name:12s} {variant:12s} PATIENCE vince - sopravvissute: {survivors}, migliore (veloce): {best} (pool={pool_size}, frazione={best/pool_size:.3f})")
            else:
                print(f"{name:12s} {variant:12s} GRADIENTE vince - nessun patience batte il riferimento")

    print(f"\n=== Riepilogo: patience vince in {overall_patience_wins}/{overall_cells} celle dataset/variante ===")
    if winners:
        fracs = [w[2] / w[3] for w in winners]
        print(f"Frazione patience/pool tra le vincenti: min={min(fracs):.3f} max={max(fracs):.3f} media={sum(fracs)/len(fracs):.3f}")


if __name__ == "__main__":
    main()
