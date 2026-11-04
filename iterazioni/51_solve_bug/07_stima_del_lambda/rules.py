import pandas as pd

# Settima iterazione: stima del lambda della regola MeanAndStdGradientSR.
# Sottoinsieme di iterazioni/06_stima_del_C/rules.py - solo questa regola,
# la vincente del confronto statistico di 05_selezione_regole_motori
# (14/14 vittorie su f1). In 06 lambda era fissato a 2 (il valore vincente
# del primo giro grezzo [0, 0.5, 1, 2] fatto in 03/04); qui si affina la
# stima con una griglia intera piu' fitta attorno a quel picco.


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
