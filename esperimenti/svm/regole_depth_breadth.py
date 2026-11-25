import numpy as np
import pandas as pd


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


class DegreeExtremeGradientSR(SelectionRule):
    TIEBREAK_SPAN = 0.9

    def _degree_score(self, degree: int) -> float:
        raise NotImplementedError

    def _tiebreak_scale(self, degree: int) -> float:
        return 1.0

    def get_best_gradient(self, database: dict) -> list[float]:
        gradient = database["gradient"]
        degree = database["degree"]
        n = len(gradient[0])

        mean_gradient = [float(np.mean([g[i] for g in gradient])) for i in range(n)]
        scores = list(mean_gradient)

        eligible_idx = [i for i in range(n) if mean_gradient[i] < 0]
        groups: dict[int, list[int]] = {}
        for i in eligible_idx:
            groups.setdefault(degree[i], []).append(i)

        for deg, idxs in groups.items():
            idxs_sorted = sorted(idxs, key=lambda i: mean_gradient[i])
            count = len(idxs_sorted)
            base = self._degree_score(deg)
            scale = self._tiebreak_scale(deg)
            for rank, i in enumerate(idxs_sorted):
                tiebreak = (
                    0.0
                    if count == 1
                    else (rank / (count - 1) - 0.5) * self.TIEBREAK_SPAN * scale
                )
                scores[i] = base + tiebreak

        return scores


class DepthGradientSR(DegreeExtremeGradientSR):
    def _degree_score(self, degree: int) -> float:
        return -float(degree)


class BreadthGradientSR(DegreeExtremeGradientSR):
    def _degree_score(self, degree: int) -> float:
        return -1.0 / float(degree)

    def _tiebreak_scale(self, degree: int) -> float:
        return 1.0 / (degree * (degree + 1))
