#import "@local/simple-unimi-thesis:0.2.0": *
#import "@preview/touying:0.7.3": *

#show: unimi-presentation.with(
  config-info(
    title: [SVM primale incrementale con column generation: un'alternativa esplicita al kernel trick],
    course: [Laurea Magistrale in Informatica],
    author: [Mattia Oldani],
    serial-number: [53690A],
    date: datetime.today(),
  ),
)

#set text(lang: "it")

// Due grafici affiancati, adattati allo spazio della slide.
#let due(a, b) = grid(
  columns: (1fr, 1fr),
  column-gutter: 0.5cm,
  align: center + horizon,
  image(a, width: 100%, height: 8.6cm, fit: "contain"), image(b, width: 100%, height: 8.6cm, fit: "contain"),
)

// Tabelle in corpo ridotto.
#show table: set text(size: 15pt)
#set table(inset: 6pt)

#title-slide()

= Kernel fisso

== Versione iniziale: MCC

#align(center)[
  #table(
    columns: 6,
    align: (left, center, center, center, center, center),
    [*Dataset*], [*SVM*], [*`SVC_KT`*], [*`SVC_L`*], [*`SVC_A`*], [*Colonne SVM*],
    [`churn`, grado 2],
    [$0.626 plus.minus 0.031$],
    [*$0.741 plus.minus 0.022$*],
    [$0.614 plus.minus 0.027$],
    [$0.739 plus.minus 0.016$],
    [20],

    [`churn`, grado 3],
    [$0.795 plus.minus 0.032$],
    [*$0.827 plus.minus 0.045$*],
    [$0.762 plus.minus 0.016$],
    [$0.820 plus.minus 0.032$],
    [94],

    [`churn`, grado 4],
    [$0.766 plus.minus 0.028$],
    [*$0.826 plus.minus 0.029$*],
    [$0.746 plus.minus 0.023$],
    [$0.813 plus.minus 0.030$],
    [122],

    [`cancer`, grado 2],
    [*$0.933 plus.minus 0.028$*],
    [$0.725 plus.minus 0.082$],
    [$0.929 plus.minus 0.024$],
    [$0.719 plus.minus 0.087$],
    [56],

    [`cancer`, grado 3],
    [$0.891 plus.minus 0.033$],
    [$0.899 plus.minus 0.038$],
    [$0.898 plus.minus 0.036$],
    [*$0.899 plus.minus 0.031$*],
    [106],

    [`cancer`, grado 4],
    [*$0.809 plus.minus 0.046$*],
    [$0.603 plus.minus 0.084$],
    [$0.797 plus.minus 0.031$],
    [$0.597 plus.minus 0.060$],
    [179],
  )

  #text(
    size: 14pt,
  )[Regola `mean_and_std_0`, motore `cold_barrier`. Nested 5 $times$ 5, `churn` sbilanciata e `cancer` normale.]
]

== Versione iniziale: tempo di fit, grado 2

#due("img/04_iniziale_fit_g2_churn.svg", "img/04_iniziale_fit_g2_cancer.svg")

== Versione iniziale: tempo di fit, grado 3

#due("img/04_iniziale_fit_g3_churn.svg", "img/04_iniziale_fit_g3_cancer.svg")

== Versione iniziale: tempo di fit, grado 4

#due("img/04_iniziale_fit_g4_churn.svg", "img/04_iniziale_fit_g4_cancer.svg")

== Versione iniziale: tempo di esecuzione, grado 2

#due("img/04_iniziale_esecuzione_g2_churn.svg", "img/04_iniziale_esecuzione_g2_cancer.svg")

== Versione iniziale: tempo di esecuzione, grado 3

#due("img/04_iniziale_esecuzione_g3_churn.svg", "img/04_iniziale_esecuzione_g3_cancer.svg")

== Versione iniziale: tempo di esecuzione, grado 4

#due("img/04_iniziale_esecuzione_g4_churn.svg", "img/04_iniziale_esecuzione_g4_cancer.svg")

== Miglioramenti

- *Regola di selezione*: da `mean_and_std_0` (sola media dei gradienti sui fold) a `mean_and_std_3` con $lambda = 3$, cioè $s_j = mu_j + 3 sigma_j$: si sceglie una colonna con gradiente negativo in modo consistente tra i fold.
- *Motore*: da `cold_barrier` (barriera, modello ricostruito a ogni colonna) a `warm_primal` (simplesso primale con warm start dalla base precedente).
- Fit finale invariato con `cold_barrier`.

== Versione migliorata: MCC

#show table: set text(size: 13pt)
#align(center)[
  #table(
    columns: 7,
    align: (left, center, center, center, center, center, center),
    [*Dataset*], [*SVM*], [*SVM iniziale*], [*`SVC_KT`*], [*`SVC_L`*], [*`SVC_A`*], [*Colonne SVM*],
    [`churn`, grado 2],
    [$0.605 plus.minus 0.028$],
    [$0.626$],
    [$0.741 plus.minus 0.022$],
    [$0.607 plus.minus 0.038$],
    [*$0.742 plus.minus 0.023$*],
    [20 $arrow.r$ 10],

    [`churn`, grado 3],
    [$0.740 plus.minus 0.047$],
    [$0.795$],
    [$0.827 plus.minus 0.045$],
    [$0.698 plus.minus 0.070$],
    [*$0.835 plus.minus 0.010$*],
    [94 $arrow.r$ 36],

    [`churn`, grado 4],
    [$0.756 plus.minus 0.019$],
    [$0.766$],
    [*$0.826 plus.minus 0.029$*],
    [$0.726 plus.minus 0.035$],
    [$0.816 plus.minus 0.028$],
    [122 $arrow.r$ 60],

    [`cancer`, grado 2],
    [*$0.948 plus.minus 0.031$*],
    [$0.933$],
    [$0.725 plus.minus 0.082$],
    [$0.936 plus.minus 0.048$],
    [$0.715 plus.minus 0.070$],
    [56 $arrow.r$ 13],

    [`cancer`, grado 3],
    [$0.925 plus.minus 0.054$],
    [$0.891$],
    [$0.899 plus.minus 0.038$],
    [*$0.937 plus.minus 0.060$*],
    [$0.908 plus.minus 0.052$],
    [106 $arrow.r$ 15],

    [`cancer`, grado 4],
    [$0.883 plus.minus 0.049$],
    [$0.809$],
    [$0.603 plus.minus 0.084$],
    [*$0.910 plus.minus 0.038$*],
    [$0.557 plus.minus 0.052$],
    [179 $arrow.r$ 26],
  )
]

#text(
  size: 14pt,
)[Nessuna selezione scaduta. Tempo di esecuzione della SVM ridotto da 51 a 108 volte su `cancer`, da 7 a 16 su `churn`.]

== Versione migliorata: tempo di fit, grado 2

#due("img/04_finale_fit_g2_churn.svg", "img/04_finale_fit_g2_cancer.svg")

== Versione migliorata: tempo di fit, grado 3

#due("img/04_finale_fit_g3_churn.svg", "img/04_finale_fit_g3_cancer.svg")

== Versione migliorata: tempo di fit, grado 4

#due("img/04_finale_fit_g4_churn.svg", "img/04_finale_fit_g4_cancer.svg")

== Versione migliorata: tempo di esecuzione, grado 2

#due("img/04_finale_esecuzione_g2_churn.svg", "img/04_finale_esecuzione_g2_cancer.svg")

== Versione migliorata: tempo di esecuzione, grado 3

#due("img/04_finale_esecuzione_g3_churn.svg", "img/04_finale_esecuzione_g3_cancer.svg")

== Versione migliorata: tempo di esecuzione, grado 4

#due("img/04_finale_esecuzione_g4_churn.svg", "img/04_finale_esecuzione_g4_cancer.svg")

= Kernel variabile

== Versione iniziale (`meta_exhaustive`)

#align(center)[
  #table(
    columns: 5,
    align: center + horizon,
    [*Cella*], [*MCC*], [*Colonne*], [*Grado massimo*], [*Tempo di esecuzione (s)*],
    [`churn` normale], [$0.823 plus.minus 0.025$], [1416], [$10.0$ (tetto)], [7993],
    [`churn` sbilanciata], [$0.853 plus.minus 0.027$], [1375], [$10.0$ (tetto)], [3310],
    [`orange` normale], [$0.439 plus.minus 0.074$], [590], [$14.2$], [7664],
    [`orange` sbilanciata], [$0.410 plus.minus 0.021$], [185], [$9.8$], [2731],
  )

  #text(
    size: 14pt,
  )[Nested 5 $times$ 5, griglia di 6 valori di $C$. Su `churn` il tetto di grado 10 è raggiunto in tutti i fold.]
]

== Versione iniziale: tempo per fase

#due("img/05_baseline_fasi_tempo_churn.svg", "img/05_baseline_fasi_tempo_orange.svg")

== Versione iniziale: candidati per fase

#due("img/05_baseline_fasi_candidati_churn.svg", "img/05_baseline_fasi_candidati_orange.svg")

== Miglioramenti

- *Screening per correlazione*: a ogni fase entra nel ciclo solo il $90%$ dei candidati più correlati con l'etichetta ($p = 0.9$).
- *Filtro sul peso*: a fine fase generano il pool successivo solo le colonne con peso almeno $tau = 0.2$ volte il massimo della fase.
- *`patience`*: arresto se l'MCC interno non migliora per $N = 55$ colonne, con ritorno al modello migliore.
- *Tetto sul grado rimosso* e griglia di $C$ riportata a 13 valori.
- Provati e non adottati: PCA e agglomerazione delle feature, beam, rimozione di colonne.

== Versione migliorata: MCC e tempo

#show table: set text(size: 13pt)
#align(center)[
  #table(
    columns: 6,
    align: center + horizon,
    [*Cella*], [*MCC baseline*], [*MCC migliorata*], [*MCC migliorata, 6 $C$*], [*Colonne*], [*Grado massimo*],
    [`churn` normale],
    [$0.823 plus.minus 0.025$],
    [$0.802 plus.minus 0.031$],
    [$0.802 plus.minus 0.031$],
    [1416 $arrow.r$ 276],
    [$10.0 arrow.r 13.8$],

    [`churn` sbilanciata],
    [$0.853 plus.minus 0.027$],
    [$0.841 plus.minus 0.041$],
    [$0.840 plus.minus 0.042$],
    [1375 $arrow.r$ 365],
    [$10.0 arrow.r 12.8$],

    [`orange` normale],
    [$0.439 plus.minus 0.074$],
    [$0.485 plus.minus 0.070$],
    [$0.485 plus.minus 0.070$],
    [590 $arrow.r$ 119],
    [$14.2 arrow.r 7.8$],

    [`orange` sbilanciata],
    [$0.410 plus.minus 0.021$],
    [$0.507 plus.minus 0.041$],
    [$0.469 plus.minus 0.020$],
    [185 $arrow.r$ 124],
    [$9.8 arrow.r 8.0$],
  )

  #table(
    columns: 6,
    align: center + horizon,
    [*Cella*], [*Baseline*], [*Migliorata*], [*Migliorata 6 $C$*], [*Accelerazione*], [*Accelerazione 6 $C$*],
    [`churn` normale], [7993 s], [979 s], [587 s], [$8.2 times$], [$13.6 times$],
    [`churn` sbilanciata], [3310 s], [1405 s], [697 s], [$2.4 times$], [$4.7 times$],
    [`orange` normale], [7664 s], [841 s], [400 s], [$9.1 times$], [$19.2 times$],
    [`orange` sbilanciata], [2731 s], [481 s], [179 s], [$5.7 times$], [$15.3 times$],
  )
]

== Versione migliorata: MCC contro tempo, `churn`

#due("img/05_confronto_churn_normale.svg", "img/05_confronto_churn_sbilanciata.svg")

== Versione migliorata: MCC contro tempo, `orange`

#due("img/05_confronto_orange_normale.svg", "img/05_confronto_orange_sbilanciata.svg")

== Versione migliorata: colonne per grado, `churn`

#due("img/05_colonne_grado_churn_normale.svg", "img/05_colonne_grado_churn_sbilanciata.svg")

== Versione migliorata: colonne per grado, `orange`

#due("img/05_colonne_grado_orange_normale.svg", "img/05_colonne_grado_orange_sbilanciata.svg")

== Versione migliorata: tempo per $C$, `churn`

#due("img/05_confronto_C_churn_normale.svg", "img/05_confronto_C_churn_sbilanciata.svg")

== Versione migliorata: tempo per $C$, `orange`

#due("img/05_confronto_C_orange_normale.svg", "img/05_confronto_C_orange_sbilanciata.svg")

= Power iteration

== Notazione

#set text(size: 17pt)
- $m$: righe del fold di addestramento; $n$: feature originali (standardizzate); $X in RR^(m times n)$: matrice delle feature, con righe $x_t$ ($t = 1, dots, m$).
- $y in {-1, +1}^m$: etichette; $alpha in RR^m$: moltiplicatori duali del problema ridotto corrente; $w = y ast.op alpha$, prodotto elemento per elemento.
- $P$: numero di colonne candidate nel pool; $Phi in RR^(m times P)$: matrice dei candidati valutati sulle righe.
- $g_j$: gradiente del candidato $j$; entra la colonna con $g_j$ più negativo, ci si ferma quando tutti i $g_j gt.eq 0$.
- $d$: grado del kernel fisso; $B$: colonne scelte nella fase precedente del kernel variabile.

== Il problema

- A ogni round i gradienti di tutti i candidati sono $g = -Phi^T w$: costo $O(m P)$ per round e per fold interno.
- Il pool cresce come $O(n^d)$ a kernel fisso; a kernel variabile ogni fase di grado $gt.eq 3$ ha $n B$ candidati.
- Idea: stimare, con costo lineare in $n$, *dove* sono i gradienti più negativi e calcolare il gradiente esatto solo su una *shortlist* di candidati.
- La ricerca diventa euristica: la qualità si misura con l'*hit-rate*, la frazione di round in cui la shortlist contiene la colonna migliore dell'intero pool.

== Grado 2

#set text(size: 17pt)
- Il candidato sulle feature $i lt.eq k$ è $c_(i k) x_i x_k$, con $c_(i k) = 1$ se $i = k$ e $sqrt(2)$ altrimenti. Il suo gradiente è
  $ g_(i k) = -c_(i k) M_(i k), quad M = X^T "diag"(w) X in RR^(n times n). $
- Sia $z in RR^n$ l'autovettore di $M$ con autovalore $lambda$ massimo in valore assoluto: se $M approx lambda z z^T$, allora $M_(i k) approx lambda z_i z_k$, grande dove $abs(z_i)$ e $abs(z_k)$ sono grandi.
- Power iteration da $z_0$ casuale ($j$ = indice del passo), senza costruire $M$:
  $ z_(j+1) = (M z_j) / norm(M z_j), quad M z_j = X^T (w ast.op (X z_j)), quad O(m n) "per passo". $
- Dopo $s = 20$ passi la shortlist sono le $K = ceil(sqrt(n))$ coordinate di $z$ maggiori in valore assoluto. Candidati: i monomi con entrambe le feature nell'unione delle shortlist dei fold, circa $K^2$ invece di $n^2$.

== Grado superiore al 2

#set text(size: 17pt)
- *Kernel fisso*: il monomio di indici $(i_1, dots, i_d)$ ha gradiente $-c T_(i_1 dots i_d)$, con $c$ radice del coefficiente multinomiale e $T = sum_t w_t x_t^(times.o d)$ tensore simmetrico di ordine $d$ ($n^d$ voci, $times.o$ prodotto tensoriale). Passo del *tensor power method* (potenza elemento per elemento):
  $ z arrow.l X^T (w ast.op (X z)^(d - 1)), quad "shortlist di" K = ceil(n^(1 \/ d)) "coordinate". $
- *Kernel variabile*: $Y in RR^(m times B)$ sono le colonne scelte nella fase precedente; il candidato $x_i y_j$ ha gradiente $-c N_(i j)$, con $N = X^T "diag"(w) Y in RR^(n times B)$. Iterazione alternata verso i vettori singolari dominanti $u in RR^n$, $v in RR^B$:
  $ u arrow.l X^T (w ast.op (Y v)), quad v arrow.l Y^T (w ast.op (X u)). $
  Shortlist: $ceil(sqrt(n))$ coordinate maggiori di $u$ e $ceil(sqrt(B))$ di $v$.

== Ordine $r$

#set text(size: 18pt)
- Con un solo vettore l'hit-rate è basso: $24.8%$ a grado 2, $4.8%$ a grado 3, $2.3%$ a grado 4.
- *Ordine $r$*: si tiene un sottospazio di $r$ direzioni invece di un vettore; la shortlist è l'unione delle $K$ coordinate maggiori di ciascuna.
  - Grado 2: metodo delle potenze a blocco, $Z_(j+1) = op("QR")(M Z_j)$, con $Z_j in RR^(n times r)$ e la fattorizzazione QR che tiene le colonne ortonormali.
  - Grado $gt.eq 3$: deflazione sequenziale, si sottrae a ogni passo il contributo delle direzioni già trovate.
- Costo per passo $O(r m n + n r^2)$: lineare in $n$ per $r$ piccolo; $r = n$ equivale alla scansione del pool.
- Scelti: kernel fisso $r = 3$ a grado 2 e $r = 4$ ai gradi 3 e 4; kernel variabile $r = 4$.

== Kernel fisso: MCC

#align(center)[
  #table(
    columns: 7,
    align: center + horizon,
    [*Dataset*], [*SVM PI*], [*SVM*], [*`SVC_KT`*], [*`SVC_L`*], [*`SVC_A`*], [*Colonne (PI / scansione)*],
    [`churn` g2],
    [$0.608 plus.minus 0.029$],
    [$0.605 plus.minus 0.028$],
    [*$0.741 plus.minus 0.022$*],
    [$0.602 plus.minus 0.023$],
    [$0.731 plus.minus 0.017$],
    [9.0 / 10.4],

    [`churn` g3],
    [$0.722 plus.minus 0.045$],
    [$0.740 plus.minus 0.047$],
    [$0.827 plus.minus 0.045$],
    [$0.716 plus.minus 0.035$],
    [*$0.829 plus.minus 0.023$*],
    [27.4 / 35.6],

    [`churn` g4],
    [$0.721 plus.minus 0.037$],
    [$0.756 plus.minus 0.019$],
    [*$0.826 plus.minus 0.029$*],
    [$0.725 plus.minus 0.029$],
    [$0.815 plus.minus 0.026$],
    [38.0 / 60.2],

    [`cancer` g2],
    [$0.925 plus.minus 0.051$],
    [*$0.948 plus.minus 0.031$*],
    [$0.725 plus.minus 0.082$],
    [$0.944 plus.minus 0.026$],
    [$0.677 plus.minus 0.056$],
    [3.6 / 12.8],

    [`cancer` g3],
    [$0.910 plus.minus 0.043$],
    [*$0.925 plus.minus 0.054$*],
    [$0.899 plus.minus 0.038$],
    [$0.918 plus.minus 0.031$],
    [$0.893 plus.minus 0.042$],
    [9.6 / 14.8],

    [`cancer` g4],
    [$0.898 plus.minus 0.043$],
    [$0.883 plus.minus 0.049$],
    [$0.603 plus.minus 0.084$],
    [*$0.910 plus.minus 0.047$*],
    [$0.558 plus.minus 0.119$],
    [8.4 / 26.0],
  )

  #text(
    size: 14pt,
  )[SVM = versione migliorata del kernel fisso, a scansione completa del pool. `SVC_L` e `SVC_A` sulle colonne della power iteration.]
]

== Kernel fisso: tempo di fit, grado 2

#due("img/06_fisso_fit_g2_churn.svg", "img/06_fisso_fit_g2_cancer.svg")

== Kernel fisso: tempo di fit, grado 3

#due("img/06_fisso_fit_g3_churn.svg", "img/06_fisso_fit_g3_cancer.svg")

== Kernel fisso: tempo di fit, grado 4

#due("img/06_fisso_fit_g4_churn.svg", "img/06_fisso_fit_g4_cancer.svg")

== Kernel fisso: tempo di esecuzione, grado 2

#due("img/06_fisso_esecuzione_g2_churn.svg", "img/06_fisso_esecuzione_g2_cancer.svg")

== Kernel fisso: tempo di esecuzione, grado 3

#due("img/06_fisso_esecuzione_g3_churn.svg", "img/06_fisso_esecuzione_g3_cancer.svg")

== Kernel fisso: tempo di esecuzione, grado 4

#due("img/06_fisso_esecuzione_g4_churn.svg", "img/06_fisso_esecuzione_g4_cancer.svg")

== Kernel variabile: MCC e tempo

#show table: set text(size: 13pt)
#align(center)[
  #table(
    columns: 4,
    align: center + horizon,
    [*Cella*], [*MCC baseline*], [*MCC migliorata*], [*MCC power iteration*],
    [`churn` normale], [$0.823 plus.minus 0.025$], [$0.802 plus.minus 0.031$], [*$0.832 plus.minus 0.029$*],
    [`churn` sbilanciata], [*$0.853 plus.minus 0.027$*], [$0.841 plus.minus 0.041$], [$0.842 plus.minus 0.018$],
    [`orange` normale], [$0.439 plus.minus 0.074$], [*$0.485 plus.minus 0.070$*], [$0.477 plus.minus 0.042$],
    [`orange` sbilanciata], [$0.410 plus.minus 0.021$], [*$0.507 plus.minus 0.041$*], [$0.487 plus.minus 0.038$],
  )

  #table(
    columns: 4,
    align: center + horizon,
    [*Cella*], [*Baseline (s)*], [*Migliorata (s)*], [*Power iteration (s)*],
    [`churn` normale], [7993], [979], [14617],
    [`churn` sbilanciata], [3310], [1405], [15670],
    [`orange` normale], [7664], [841], [10234],
    [`orange` sbilanciata], [2731], [481], [3794],
  )

  #text(
    size: 14pt,
  )[Power iteration senza screening, filtro, `patience` né tetto sul grado: su `churn` l'83-84% del tempo va in selezioni interrotte al limite di 30 minuti.]
]

== Kernel variabile: MCC contro tempo, `churn`

#due("img/06_var_confronto_churn_normale.svg", "img/06_var_confronto_churn_sbilanciata.svg")

== Kernel variabile: MCC contro tempo, `orange`

#due("img/06_var_confronto_orange_normale.svg", "img/06_var_confronto_orange_sbilanciata.svg")

== Kernel variabile: tempo per $C$, `churn`

#due("img/06_var_confronto_C_churn_normale.svg", "img/06_var_confronto_C_churn_sbilanciata.svg")

== Kernel variabile: tempo per $C$, `orange`

#due("img/06_var_confronto_C_orange_normale.svg", "img/06_var_confronto_C_orange_sbilanciata.svg")

#focus-slide("Grazie per l'attenzione.")
