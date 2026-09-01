import pandas as pd

# Sottoinsieme di iterazioni/04_confronto_SVM_motore_SVC/rules.py - solo
# MeanAndStdGradientSR (lambda=2), la regola vincente del confronto
# statistico di 05_selezione_regole_motori (14/14 vittorie su f1) e
# confermata dal primo giro di stima di C in questa iterazione. Le altre
# 2 regole (min_across_folds, mean_and_std lambda=1) erano candidate
# valide ma non piu' necessarie ora che la macchina finale ne usa una sola.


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
