import json
import pandas as pd


with open("better_results.json", "r") as f:
    results = json.load(f)

types = ["incremental", "total"]
for tp in types:
    message = f"Analisi {tp}"
    print("#" * len(message))
    print(f"Analisi {tp}")
    print("#" * len(message) + "\n")

    metrics = ["recall", "precision", "accuracy", "false_positive_rate", "f1"]
    for k in range(3, 11):
        print(f"Esecuzione con {k} fold")
        execution = results[f"{tp}_execution_with_{k}_fold"]

        for metric in metrics:
            max_variance = 0
            iterations = execution[f"{tp}_SVM_{metric}"]

            if tp == "total":
                iterations = [iterations]

            all_values = []
            for iteration in iterations:
                all_values += iteration
                iteration = pd.DataFrame(iteration)
                variance = iteration.var().values[0]
                max_variance = max(variance, max_variance)

            print(f"Metrica sotto esame: {metric.upper()}")
            print(
                f"Massima varianza registrata in {len(iterations)} iterazioni: {max_variance:.4f}"
            )

            total_variance = pd.DataFrame(all_values).values.var()
            print(
                f"Varianza registrata considerando tutti i valori delle iterazioni: {total_variance:.4f}"
            )

        print()
