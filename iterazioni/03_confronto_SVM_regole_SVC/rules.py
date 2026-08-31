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


class MinimizeNegativeFeaturesSR(SelectionRule):
    def __init__(self, description: str, metric: str = "") -> None:
        super().__init__(description, metric)

    def get_best_gradient(self, database: dict) -> list[float]:
        gradient = database["gradient"]

        negatives = []
        for g in gradient:
            count = 0
            for element in g:
                if element < 0:
                    count += 1
            negatives += [count]

        max_negatives = max(negatives)
        return gradient[negatives.index(max_negatives)]


class BetterMinimizeNegativeFeaturesSR(SelectionRule):
    def __init__(self, description: str, metric: str = "") -> None:
        super().__init__(description, metric)

    def get_best_gradient(self, database: dict) -> list[float]:
        gradient = database["gradient"]

        negatives = []
        for g in gradient:
            count = 0
            for element in g:
                if element < 0:
                    count += 1
            negatives += [count]

        max_negatives = max(negatives)

        if max_negatives == 0:
            return gradient[0]

        if negatives.count(max_negatives) == 1:
            return gradient[negatives.index(max_negatives)]

        gradients = [
            gradient[i] for i in range(len(gradient)) if negatives[i] == max_negatives
        ]

        min_values = [min(g) for g in gradients]
        min_value = min(min_values)
        return gradients[min_values.index(min_value)]


class MedianGradientSR(SelectionRule):
    def __init__(self, description: str, metric: str = "") -> None:
        super().__init__(description, metric)

    def get_best_gradient(self, database: dict) -> list[float]:
        gradient = database["gradient"]

        def get_median(ll: list[float]) -> float:
            ll = sorted(ll)
            if len(ll) % 2 == 1:
                return ll[len(ll) // 2]

            return (ll[len(ll) // 2] + ll[len(ll) // 2 - 1]) / 2

        return [get_median([g[i] for g in gradient]) for i in range(len(gradient[0]))]


class MinAcrossFoldsSR(SelectionRule):
    """Per candidate, take the worst (least negative) value across folds -
    a candidate only looks good if every fold agrees. Minimax/consensus:
    conservative, robust to a single fold's noise."""

    def __init__(self, description: str, metric: str = "") -> None:
        super().__init__(description, metric)

    def get_best_gradient(self, database: dict) -> list[float]:
        gradient = database["gradient"]
        return [max(g[i] for g in gradient) for i in range(len(gradient[0]))]


class MaxAcrossFoldsSR(SelectionRule):
    """Per candidate, take the best (most negative) value across folds - a
    single enthusiastic fold is enough to justify the candidate. Optimistic
    counterpart to MinAcrossFoldsSR: more prone to chasing one fold's noise."""

    def __init__(self, description: str, metric: str = "") -> None:
        super().__init__(description, metric)

    def get_best_gradient(self, database: dict) -> list[float]:
        gradient = database["gradient"]
        return [min(g[i] for g in gradient) for i in range(len(gradient[0]))]


class MinimizeMetricSR(SelectionRule):
    def __init__(self, description: str, metric: str = "") -> None:
        super().__init__(description, metric)

    def get_best_gradient(self, database: dict) -> list[float]:
        gradient = database["gradient"]
        metric_values = database[self.metric]

        min_objective = min(metric_values)
        return gradient[metric_values.index(min_objective)]


class MaximizeMetricSR(SelectionRule):
    def __init__(self, description: str, metric: str = "") -> None:
        super().__init__(description, metric)

    def get_best_gradient(self, database: dict) -> list[float]:
        gradient = database["gradient"]
        metric_values = database[self.metric]

        max_metric = max(metric_values)
        return gradient[metric_values.index(max_metric)]
