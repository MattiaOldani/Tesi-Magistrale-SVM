import pandas as pd

# Ottava iterazione: nested CV. Stessa regola vincente delle iterazioni
# precedenti (mean_and_std, mai cambiata dal confronto statistico di
# 05_selezione_regole_motori) - qui usata sia nel giro interno di
# selezione (con lambda variabile) sia implicitamente nel fit finale
# (dove, con un solo training set, std=0 e la regola degenera nel puro
# gradiente medio - vedi commento in svm_nested.py).


class SelectionRule:
    def __init__(self, description: str, metric: str = "") -> None:
        self.description = description
        self.metric = metric

    def get_best_gradient(self, database: dict) -> list[float]:
        return []

    def get_description(self) -> str:
        return self.description


class MeanAndStdGradientSR(SelectionRule):
    def __init__(self, description: str, metric: str = "") -> None:
        super().__init__(description, metric)

    def get_best_gradient(self, database: dict) -> list[float]:
        gradient = database["gradient"]
        lambda_value = database["lambda"]

        gradient = [
            pd.DataFrame([g[i] for g in gradient]) for i in range(len(gradient[0]))
        ]

        return [
            float(g.values.mean() + lambda_value * g.values.std()) for g in gradient
        ]
