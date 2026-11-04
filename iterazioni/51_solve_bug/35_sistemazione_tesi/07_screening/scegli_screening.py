"""Check di 35/07: lo screening (per soglia tau) batte la macchina bare
(nessuno screening, riferimento riusato da 35/04)? E quale tau (max 3)
tenere? Stessa logica project-standard: sopravvive chi batte il bare sulla
maggioranza dei K, su tutte le 7 metriche insieme; tra le sopravvissute
vince la piu' veloce. Aggregato su tutti e 5 i dataset."""

import glob
import json
import os

from wilcoxon import count_pareggi, final_value, higher_is_better, pairwise_wilcoxon, print_ranking

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]


def load_all():
    screened_by_tau = {}
    bare = {}
    for path in sorted(glob.glob("*/screening_*.json")):
        dataset = os.path.basename(os.path.dirname(path))
        d = json.load(open(path))
        for row in d["svm_screened"]:
            if row.get("failed"):
                continue
            key = (dataset, row["K_fold"], row["balanced"])
            screened_by_tau.setdefault(row["tau"], {})[key] = row
        for row in d["svm_bare_reference"]:
            key = (dataset, row["K_fold"], row["balanced"])
            bare[key] = row
    return screened_by_tau, bare


def beats(sv, rc, higher_better):
    return sv > rc if higher_better else sv < rc


def beats_fraction(rows, bare, balanced):
    per_metric_frac = {}
    for metric in QUALITY_METRICS:
        wins, total = 0, 0
        for key, row in rows.items():
            if key[2] != balanced or key not in bare:
                continue
            b = bare[key]
            sv = final_value(row[metric])
            rc = final_value(b[metric])
            total += 1
            if beats(sv, rc, higher_is_better(metric)):
                wins += 1
        per_metric_frac[metric] = (wins, total)
    return per_metric_frac


def survives(rows, bare, balanced):
    frac = beats_fraction(rows, bare, balanced)
    for metric, (wins, total) in frac.items():
        if total == 0 or wins <= total / 2:
            return False
    return True


def mean_wall_time(rows, balanced):
    vals = [final_value(r["total_wall_time"]) for k, r in rows.items() if k[2] == balanced]
    return sum(vals) / len(vals) if vals else None


def main():
    screened_by_tau, bare = load_all()
    taus = sorted(screened_by_tau)

    for balanced in (False, True):
        variant = "sbilanciata" if balanced else "normale"
        print(f"=== screening ({variant}) ===")

        survivors = [t for t in taus if survives(screened_by_tau[t], bare, balanced)]
        print(f"Sopravvissute (battono il bare su tutte le 7 metriche, maggioranza dei punti): "
              f"{len(survivors)} su {len(taus)} soglie")

        if not survivors:
            print("!!! NESSUNA soglia batte il bare - screening NON vale la pena su questa macchina. !!!\n")
        else:
            ranked = sorted(survivors, key=lambda t: mean_wall_time(screened_by_tau[t], balanced))
            top3 = ranked[:3]
            print(f"Top {len(top3)} soglie (tra le sopravvissute, per velocita'): {top3}\n")

        header = f"{'tau':>6s} " + " ".join(f"{m:>10s}" for m in QUALITY_METRICS) + f" {'wall_time':>10s}"
        print(header)
        for t in taus:
            frac = beats_fraction(screened_by_tau[t], bare, balanced)
            fractions = [f"{w}/{tot}" for w, tot in frac.values()]
            wt = mean_wall_time(screened_by_tau[t], balanced)
            wt_str = f"{wt:.4f}" if wt is not None else "n/d"
            print(f"{t:6.1f} " + " ".join(f"{f:>10s}" for f in fractions) + f" {wt_str:>10s}")
        print()

        if len(survivors) >= 2:
            values_by_tau = {}
            for t in survivors:
                for key, row in screened_by_tau[t].items():
                    if key[2] != balanced:
                        continue
                    values_by_tau.setdefault(f"tau={t}", {})[(key[0], key[1])] = final_value(row["mcc"])
            wres = pairwise_wilcoxon(values_by_tau, higher_is_better("mcc"))
            n_pareggi, n_validi = count_pareggi(wres)
            print(f"Wilcoxon su MCC tra le {len(survivors)} sopravvissute:")
            print_ranking(values_by_tau, wres)
            print(f"Pareggi: {n_pareggi}/{n_validi}\n")


if __name__ == "__main__":
    main()
