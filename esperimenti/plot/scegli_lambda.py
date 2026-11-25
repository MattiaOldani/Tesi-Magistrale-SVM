import json
import sys

from wilcoxon import count_pareggi, final_value, higher_is_better, pairwise_wilcoxon, print_ranking

QUALITY_METRICS = ["recall", "precision", "accuracy", "FPR", "f1", "balanced_accuracy", "mcc"]


def has_result(row, metric):
    value = row[metric]
    return not isinstance(value, list) or len(value) > 0


def svm_value(svm_results, k, C, lambda_value, balanced, metric):
    rows = [
        r
        for r in svm_results
        if r["K_fold"] == k
        and r["C"] == C
        and r["lambda"] == lambda_value
        and r["balanced"] == balanced
    ]
    rows = [
        r
        for r in rows
        if has_result(r, metric) and not r.get("failed", False) and not r.get("timed_out", False)
    ]
    if not rows:
        return None
    return final_value(rows[0][metric])


def svc_value(svc_results, k, C, balanced, metric):
    row = next(
        (r for r in svc_results if r["K_fold"] == k and r["C"] == C and r["balanced"] == balanced),
        None,
    )
    if row is None or metric not in row:
        return None
    return final_value(row[metric])


def mean_metric(svm_results, C, lambda_value, balanced, metric):
    ks = sorted({row["K_fold"] for row in svm_results})
    values = [svm_value(svm_results, k, C, lambda_value, balanced, metric) for k in ks]
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def mean_metric_svc(svc_results, C, balanced, metric):
    ks = sorted({row["K_fold"] for row in svc_results})
    values = [svc_value(svc_results, k, C, balanced, metric) for k in ks]
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def beats(sv, rc, higher_better):
    return sv > rc if higher_better else sv < rc


def beats_baseline_fraction(svm_results, svc_results, C, lambda_value, balanced, metric):
    higher_better = higher_is_better(metric)
    ks = sorted({row["K_fold"] for row in svm_results})
    wins, total = 0, 0
    for k in ks:
        sv = svm_value(svm_results, k, C, lambda_value, balanced, metric)
        rc = svc_value(svc_results, k, C, balanced, metric)
        if sv is None or rc is None:
            continue
        total += 1
        if beats(sv, rc, higher_better):
            wins += 1
    return wins, total


def survives(svm_results, svc_results, C, lambda_value, balanced):
    for metric in QUALITY_METRICS:
        wins, total = beats_baseline_fraction(svm_results, svc_results, C, lambda_value, balanced, metric)
        if total == 0 or wins <= total / 2:
            return False
    return True


def total_distance(svm_results, svc_results, C, lambda_value, balanced):
    total = 0.0
    for metric in QUALITY_METRICS:
        higher_better = higher_is_better(metric)
        sv = mean_metric(svm_results, C, lambda_value, balanced, metric)
        rc = mean_metric_svc(svc_results, C, balanced, metric)
        if sv is None or rc is None:
            continue
        total += (rc - sv) if higher_better else (sv - rc)
    return total


def choose_lambda(svm_results, svc_results, balanced):
    combos = sorted({(row["C"], row["lambda"]) for row in svm_results})
    survivors = [(C, l) for C, l in combos if survives(svm_results, svc_results, C, l, balanced)]
    if survivors:
        winner = min(
            survivors,
            key=lambda cl: mean_metric(svm_results, cl[0], cl[1], balanced, "total_wall_time"),
        )
        return survivors, winner, False

    winner = min(
        combos, key=lambda cl: total_distance(svm_results, svc_results, cl[0], cl[1], balanced)
    )
    return survivors, winner, True


def main():
    name = sys.argv[-1]
    with open(f"stima_lambda_{name}.json") as f:
        results = json.load(f)
    svm_results, svc_results = results["svm"], results["svc"]

    for balanced in (False, True):
        variant = "sbilanciata" if balanced else "normale"
        print(f"=== {name} ({variant}) ===")

        survivors, winner, fallback = choose_lambda(svm_results, svc_results, balanced)
        print(
            f"Sopravvissute (battono SVC_KT su tutte le {len(QUALITY_METRICS)} metriche, "
            f"maggioranza dei K): {len(survivors)} su "
            f"{len({(r['C'], r['lambda']) for r in svm_results})} coppie (C, lambda)"
        )
        if fallback:
            print(
                f"!!! ATTENZIONE: nessuna (C, lambda) batte SVC_KT su tutte le metriche insieme - "
                f"'{name}' ({variant}) NON e' un caso in cui la nostra SVM e' effettivamente "
                f"migliore del riferimento. Scelta comunque C={winner[0]:g}, lambda={winner[1]}, "
                f"quella che minimizza la distanza totale (somma degli scarti) dal riferimento, "
                f"per avere una macchina anche su questo dataset. !!!\n"
            )
            report_set = sorted({(r["C"], r["lambda"]) for r in svm_results})
        else:
            print(f"Vincitrice (piu' veloce tra le sopravvissute): C={winner[0]:g}, lambda={winner[1]}\n")
            report_set = survivors

        header = f"{'C':>10s} {'lambda':>7s} " + " ".join(f"{m:>10s}" for m in QUALITY_METRICS) + f" {'wall_time':>10s}"
        print(header)
        for C, lambda_value in report_set:
            fractions = [
                f"{w}/{t}"
                for w, t in (
                    beats_baseline_fraction(svm_results, svc_results, C, lambda_value, balanced, m)
                    for m in QUALITY_METRICS
                )
            ]
            wt = mean_metric(svm_results, C, lambda_value, balanced, "total_wall_time")
            wt_str = f"{wt:.3f}" if wt is not None else "n/d"
            print(f"{C:10g} {lambda_value:7d} " + " ".join(f"{f:>10s}" for f in fractions) + f" {wt_str:>10s}")
        print()

        if len(survivors) >= 2:
            values_by_combo = {}
            ks = sorted({row["K_fold"] for row in svm_results})
            for C, lambda_value in survivors:
                for k in ks:
                    v = svm_value(svm_results, k, C, lambda_value, balanced, "mcc")
                    if v is not None:
                        values_by_combo.setdefault(f"C={C:g},lambda={lambda_value}", {})[k] = v
            wres = pairwise_wilcoxon(values_by_combo, higher_is_better("mcc"))
            n_pareggi, n_validi = count_pareggi(wres)
            print(f"Wilcoxon su MCC tra le {len(survivors)} sopravvissute ({len(wres)} coppie):")
            print_ranking(values_by_combo, wres)
            print(f"Pareggi: {n_pareggi}/{n_validi}\n")
        else:
            print("Meno di 2 sopravvissute: Wilcoxon non applicabile.\n")


if __name__ == "__main__":
    main()
