import numpy as np
import pandas as pd

# Decima iterazione: due nuove regole di selezione, richieste dal
# relatore per capire quanto il meta-kernel (09) e' disposto a spingersi
# in grado quando la spinta e' sempre quella dominante (Depth) o sempre
# quella minima (Breadth) - i due estremi del comportamento, invece del
# compromesso implicito di mean_and_std (media+lambda*deviazione sul
# gradiente grezzo, indifferente al grado del candidato).
#
# Undicesima iterazione: le tre regole (MeanAndStdGradientSR inclusa)
# vengono qui rieseguite TUTTE da capo, stavolta sulle colonne del
# meta-kernel riscalate (StandardScaler) subito dopo la selezione - vedi
# svm_meta_scalato.py. I risultati non scalati di mean_and_std (09/10) e
# di Depth/Breadth (10) restano validi come confronto "prima del fix",
# ma non sono piu' riusabili qui: le colonne stesse sono diverse.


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
    """Base comune a Depth e Breadth: tra i candidati a gradiente medio
    (sui k fold interni) negativo, sceglie quello di grado piu' alto
    (Depth) o piu' basso (Breadth); a parita' di grado vince il gradiente
    piu' negativo (deciso con l'utente). Il codice chiamante fa sempre
    argmin sul valore restituito da get_best_gradient (vedi
    run_svm_selection_meta), quindi qui si costruisce un punteggio
    "finto" che realizza l'ordine voluto via argmin invece di un vero
    confronto (grado, gradiente):

    - i candidati NON eleggibili (gradiente medio >= 0) restituiscono il
      gradiente stesso (>= 0 per definizione) - restano fuori dal minimo
      globale esattamente come con le altre regole, e se sono TUTTI non
      eleggibili il valore minimo e' >= 0 e la CG si ferma, come deve.
    - i candidati eleggibili restituiscono un punteggio SEMPRE negativo,
      costruito da _degree_score(grado) (garantito < 0 per costruzione
      dalla sottoclasse, qualunque sia il grado - vedi Depth/Breadth
      sotto) piu' una piccola frazione di pareggio via rango del
      gradiente nel gruppo di pari grado, scalata da _tiebreak_scale(grado)
      cosi' da restare sempre ben dentro il divario tra _degree_score(grado)
      e _degree_score(grado+-1) - il rango non puo' mai far scavalcare un
      candidato di grado diverso, qualunque sia il grado raggiunto."""

    TIEBREAK_SPAN = 0.9  # < 1.0: mai abbastanza da scavalcare un grado intero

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
    """Tra i candidati a gradiente negativo, sceglie sempre quello di
    grado massimo - quanto in la' il meta-kernel arriva a spingere il
    grado quando la spinta e' sempre quella dominante."""

    def _degree_score(self, degree: int) -> float:
        return -float(degree)


class BreadthGradientSR(DegreeExtremeGradientSR):
    """Tra i candidati a gradiente negativo, sceglie sempre quello di
    grado minimo - quanto e' conservativo il meta-kernel quando non
    insegue mai il grado, il caso limite opposto a Depth.

    -1/grado (invece di grado - un offset grande fisso): sempre in
    (-1, 0) per costruzione, qualunque sia il grado - a differenza di un
    offset fisso, non puo' MAI toccare o superare lo 0 (che significherebbe
    "non eleggibile", fermando la CG per errore) nemmeno per gradi
    grandissimi. Il divario tra gradi consecutivi d e d+1 e' esattamente
    1/(d*(d+1)) - la scala del pareggio e' ridotta della stessa quantita'
    cosi' da restarci sempre ben dentro."""

    def _degree_score(self, degree: int) -> float:
        return -1.0 / float(degree)

    def _tiebreak_scale(self, degree: int) -> float:
        return 1.0 / (degree * (degree + 1))
