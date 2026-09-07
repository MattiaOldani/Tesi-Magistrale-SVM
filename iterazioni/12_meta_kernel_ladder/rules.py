import pandas as pd

# Dodicesima iterazione: nessuna regola nuova qui - Ladder non sceglie
# tra piu' politiche di preferenza sul grado (quello era Depth/Breadth,
# 10_meta_depth_breadth), cambia invece la GENERAZIONE del pool di
# candidati (vedi svm_meta_ladder.py). Dentro ogni fase di grado, il
# criterio di selezione resta lo stesso mean_and_std di tutte le
# iterazioni precedenti (media + lambda * deviazione standard del
# gradiente sui fold interni, minimo assoluto vince) - qui si tiene solo
# questa classe, Depth/Breadth di 10 non servono a Ladder.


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
