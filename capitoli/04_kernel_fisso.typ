#set heading(numbering: "1.")

#let placeholder(desc) = align(center)[
  #box(width: 90%, inset: 8pt, stroke: (paint: gray, dash: "dashed"))[
    #align(center)[#text(fill: gray, size: 9pt)[#desc]]
  ]
]

= SVM a kernel fisso

Nel paradigma a *kernel fisso* il grado $d$ del polinomio è stabilito a priori e i candidati sono i monomi di quel grado. Il capitolo descrive la macchina che applica la column generation a questo caso, ne presenta la versione iniziale, i due miglioramenti (regola di selezione e motore di ottimizzazione) e la versione migliorata, e confronta le due versioni con le baseline del Capitolo 3.

== Formulazione del modello

*Il pool di candidati.* Dati $n$ feature originali e un grado $d$, il pool contiene un candidato per ogni monomio di grado $d$, moltiplicato per la radice del coefficiente multinomiale (Capitolo 2): $phi_p (x) = sqrt(d! \/ (p_1! dots.c p_n!)) product_i x_i^(p_i)$. Il pool ha $binom(n + d - 1, d)$ colonne, e la sua dimensione, che cresce come $O(n^d)$, limita i gradi praticabili.

#align(center)[
  #table(
    columns: 5,
    align: (left, right, right, right, right),
    [*Dataset*], [*Feature $n$*], [*Grado 2*], [*Grado 3*], [*Grado 4*],
    [`cancer`], [30], [465], [4960], [40920],
    [`churn`], [13], [91], [455], [1820],
    [`german`], [24], [300], [2600], [17550],
    [`ionosphere`], [34], [595], [7140], [66045],
    [`sonar`], [60], [1830], [37820], [595665],
  )
]

Il grado 5 è escluso per tutti i dataset: su `sonar` il pool supera i 7.6 milioni di colonne e la matrice dei candidati non sta più in memoria. Si tiene lo stesso tetto (grado 4) su tutti i dataset per non introdurre asimmetrie nei confronti.

Il modello contiene sempre le $n$ feature originali standardizzate (colonne di grado 1), che non sono candidate ma presenti fin dall'inizio; i candidati sono soltanto i monomi di grado $d$. Di conseguenza lo spazio della SVM non coincide con quello di `SVC_KT`, che usa il solo kernel omogeneo di grado $d$: la SVM parte dalle feature originali e vi aggiunge un sottoinsieme dei monomi di grado $d$.

*La column generation sui fold.* La selezione è eseguita contemporaneamente sui $K$ fold del K-fold interno (Capitolo 3): per ogni fold esiste un modello con il proprio scaler e con i propri moltiplicatori, ma la sequenza di colonne aggiunte è unica e condivisa. A ogni iterazione:
+ per ogni fold $k$ si risolve il problema quadratico sulle colonne correnti, e si ricavano i moltiplicatori duali $alpha^((k))$ e le metriche sul test del fold;
+ per ogni fold e per ogni candidato $j$ non ancora scelto si calcola il gradiente $g_j^((k)) = - sum_i y_i alpha_i^((k)) phi_j (x_i)$ (Capitolo 2), ottenendo per ciascun candidato un vettore di $K$ componenti;
+ una *regola di selezione* riduce il vettore a un punteggio $s_j$;
+ se $min_j s_j gt.eq 0$ la selezione si ferma; altrimenti si aggiunge a tutti i modelli la colonna $j^* = op("argmin")_j s_j$ e si riparte dal primo passo, con il problema esteso.

*Il fit finale.* Al termine della selezione le colonne sono fissate. Il modello finale è un unico problema quadratico sull'intero insieme di addestramento, con le colonne scelte, valutato una sola volta sul test. Nella nested cross-validation questo è il fit sul train esterno con le colonne e il $C$ scelti dal giro interno.

Restano da specificare due componenti che caratterizzano la macchina: la regola che riduce i gradienti dei fold a un punteggio e il motore che risolve i problemi quadratici. Sono le due leve dei miglioramenti descritti più avanti.

== Risultati sulla versione iniziale

La versione iniziale usa la regola `mean_and_std_0`, cioè la sola media dei gradienti tra i fold, e il motore a freddo `cold_barrier` (Gurobi, metodo a barriera senza crossover, modello ricostruito da zero a ogni colonna aggiunta). È la macchina di partenza da cui sono state provate le due modifiche successive. Il confronto è eseguito con il protocollo nested del Capitolo 3, a gradi 2, 3 e 4, contro `SVC_KT`, `SVC_L` e `SVC_A`. Tutti i metodi scelgono il proprio $C$ con l'MCC interno più alto, e `SVC_A` è riportata con il moltiplicatore dello sketch che ha l'MCC interno più alto.

I risultati sono mostrati per due dataset, scelti a priori. `churn` è il dataset con lo sbilanciamento maggiore (5.4:1) e ritorna nel Capitolo 5; `cancer` è bilanciato (1.68:1), quasi linearmente separabile e opposto a `churn` per dimensioni (30 feature e 569 righe contro 13 feature e 3150 righe). Di conseguenza `churn` è mostrato in modalità sbilanciata e `cancer` in modalità normale.

*Due misure di tempo.* Il confronto dei tempi distingue due quantità. Il *tempo di fit* riguarda solo SVM e `SVC_L`: `SVC_L` lavora sulle stesse colonne scelte dalla SVM e non ha né selezione né ricerca propria, per cui il confronto isola il solo solver, primale (Gurobi) contro duale (LIBSVM). Per la SVM è il fit finale sul train esterno al $C$ scelto, per `SVC_L` il fit lineare al $C$ scelto. Il *tempo di esecuzione* riguarda SVM, `SVC_KT` e `SVC_A` e comprende tutto ciò che serve a ottenere il modello tarato: la ricerca di $C$ su tutta la griglia di 13 valori, più il fit finale. Per la SVM è la somma dei tempi delle selezioni di colonne su tutta la griglia; per `SVC_KT` la somma dei fit sulla griglia e sui 5 fold interni; per `SVC_A` lo stesso su tutti i moltiplicatori dello sketch, perché la scelta del moltiplicatore fa parte della ricerca. I tempi sono somme di tempi di task, cioè il costo sequenziale equivalente, e le esecuzioni scadute contano per il tempo effettivamente speso. Come detto nel Capitolo 3, sono tempi di orologio su una macchina condivisa, e `SVC_KT` calcola il kernel in Python: vanno letti come ordini di grandezza.

#figure(
  table(
    columns: 7,
    align: (left, center, center, center, center, center, center),
    [*Dataset*], [*SVM*], [*`SVC_KT`*], [*`SVC_L`*], [*`SVC_A`*], [*Colonne SVM*], [*Scadute*],
    [`churn`, grado 2],
    [$0.626 plus.minus 0.031$],
    [*$0.741 plus.minus 0.022$*],
    [$0.614 plus.minus 0.027$],
    [$0.739 plus.minus 0.016$],
    [20],
    [0/65],

    [`churn`, grado 3],
    [$0.795 plus.minus 0.032$],
    [*$0.827 plus.minus 0.045$*],
    [$0.762 plus.minus 0.016$],
    [$0.820 plus.minus 0.032$],
    [94],
    [1/65],

    [`churn`, grado 4],
    [$0.766 plus.minus 0.028$],
    [*$0.826 plus.minus 0.029$*],
    [$0.746 plus.minus 0.023$],
    [$0.813 plus.minus 0.030$],
    [122],
    [65/65],

    [`cancer`, grado 2],
    [*$0.933 plus.minus 0.028$*],
    [$0.725 plus.minus 0.082$],
    [$0.929 plus.minus 0.024$],
    [$0.719 plus.minus 0.087$],
    [56],
    [0/65],

    [`cancer`, grado 3],
    [$0.891 plus.minus 0.033$],
    [$0.899 plus.minus 0.038$],
    [$0.898 plus.minus 0.036$],
    [*$0.899 plus.minus 0.031$*],
    [106],
    [0/65],

    [`cancer`, grado 4],
    [*$0.809 plus.minus 0.046$*],
    [$0.603 plus.minus 0.084$],
    [$0.797 plus.minus 0.031$],
    [$0.597 plus.minus 0.060$],
    [179],
    [48/65],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni, versione iniziale; in grassetto il valore più alto di ogni riga. "Colonne SVM" è il numero medio di colonne scelte; "Scadute" è il numero di esecuzioni di selezione, su 65 (13 valori di $C$ per 5 fold), che hanno raggiunto il limite di tempo di 5 minuti.],
)

Nei grafici seguenti vengono mostrati i tempi di fit della Versione iniziale: SVM contro `SVC_L`, MCC medio contro tempo (in scala logaritmica) per grado e dataset. Barre di errore: deviazione standard sui 5 fold esterni.

#figure(
  image("../img/04_iniziale_fit_g2_churn.svg"),
)

#figure(
  image("../img/04_iniziale_fit_g2_cancer.svg"),
)

#figure(
  image("../img/04_iniziale_fit_g3_churn.svg"),
)

#figure(
  image("../img/04_iniziale_fit_g3_cancer.svg"),
)

#figure(
  image("../img/04_iniziale_fit_g4_churn.svg"),
)

#figure(
  image("../img/04_iniziale_fit_g4_cancer.svg"),
)

Nei grafici seguenti invece vengono mostrati i tempi di esecuzione, intesi come ricerca di $C$ più fit finale su SVM, `SVC_KT` e `SVC_A`, con la stessa disposizione delle figure precedenti.

#figure(
  image("../img/04_iniziale_esecuzione_g2_churn.svg"),
)

#figure(
  image("../img/04_iniziale_esecuzione_g2_cancer.svg"),
)

#figure(
  image("../img/04_iniziale_esecuzione_g3_churn.svg"),
)

#figure(
  image("../img/04_iniziale_esecuzione_g3_cancer.svg"),
)

#figure(
  image("../img/04_iniziale_esecuzione_g4_churn.svg"),
)

#figure(
  image("../img/04_iniziale_esecuzione_g4_cancer.svg"),
)

Su `cancer` la versione iniziale della SVM è la migliore a grado 2 ($0.933$ contro $0.929$ di `SVC_L` e $0.725$ di `SVC_KT`) e a grado 4 ($0.809$ contro $0.797$ e $0.603$), mentre a grado 3 è appena sotto $0.899$ di `SVC_KT` e `SVC_A` ($0.891$). Il grande scarto da `SVC_KT` ai gradi 2 e 4, $0.208$ e $0.206$ di MCC, riflette in parte la fragilità della baseline su questo dataset, che ha MCC molto bassi e deviazioni elevate ($0.082$ e $0.084$). Su `churn` la SVM resta sotto le baseline a ogni grado: $0.626$ contro $0.741$ di `SVC_KT` a grado 2 ($-0.115$), $0.795$ contro $0.827$ a grado 3 ($-0.032$) e $0.766$ contro $0.826$ a grado 4 ($-0.060$). Con cinque fold esterni le deviazioni standard sono di $0.02$-$0.05$ e non è possibile un test di significatività (Capitolo 3): gli scarti di pochi centesimi vanno letti come indicativi.

Il limite di tempo pesa sui gradi alti. A grado 4 su `cancer` 48 esecuzioni su 65 raggiungono il limite di 5 minuti, e su `churn` tutte e 65; a grado 3 su `churn` una sola. I modelli di questi casi sono troncati e i risultati ai gradi alti vanno letti come censurati, non come il valore a convergenza. La versione iniziale sceglie molte colonne: fino a 179 su `cancer` a grado 4 e 122 su `churn`.

Sul tempo di esecuzione la versione iniziale è molto più lenta di `SVC_KT`: da circa 5 a circa 3300 volte, con $197$-$3930$ secondi su `churn` contro $41$-$78$, e $199$-$3690$ secondi su `cancer` contro circa $1$. `SVC_A` costa tra $59$ e $2060$ secondi, perché la ricerca copre sei moltiplicatori. Sul tempo di fit, `SVC_L` è da 7 a 15 volte più veloce della SVM su `cancer` ($0.006$-$0.028$ secondi contro $0.10$-$0.20$), ma su `churn` è la SVM a essere più veloce, da 2.6 a 18 volte ($0.22$-$1.0$ secondi contro $1.8$-$4.1$).

== Miglioramenti

Le due modifiche sono valutate ciascuna da sola, con un protocollo diretto e non nested: K-fold con $K$ da 2 a 10, $C = 1$, grado 2, cinque dataset e due modalità, cioè 45 punti appaiati per modalità. Per ogni metrica di qualità e per il tempo, le alternative sono confrontate a coppie con il test di Wilcoxon a segni @wilcoxon1945 con la correzione di Holm-Bonferroni @holm1979, secondo l'impostazione consigliata per il confronto di più metodi su più insiemi di dati @demsar2006. Un punto va letto con cautela: i 45 punti provengono da cinque dataset e nove valori di $K$, e non sono campioni indipendenti, per cui il test è usato per ordinare le alternative più che per stimare probabilità.

=== Regole di selezione

Le regole confrontate sono 17. Sono definite dal punteggio $s_j$ che assegnano al candidato $j$, a partire dal vettore dei gradienti $g_j^((k))$, con $k = 1, dots, K$.

#align(center)[
  #table(
    columns: 2,
    align: (left, left),
    [*Regola*], [*Punteggio $s_j$*],
    [`mean_and_std_`$lambda$, con $lambda in {0, 1, 2, 3}$],
    [$mu_j + lambda sigma_j$, con $mu_j$ e $sigma_j$ media e deviazione standard di $g_j^((k))$ sui fold],

    [`median`], [mediana di $g_j^((k))$ sui fold],
    [`min_across_folds`],
    [$max_k g_j^((k))$: caso peggiore tra i fold, negativo solo se il gradiente è negativo in tutti i fold],

    [`max_across_folds`], [$min_k g_j^((k))$: caso migliore, basta un fold],
    [`minimize_negatives`], [$g_j^((k^*))$, con $k^*$ il fold con più componenti negative],
    [`minimize_negatives_better`],
    [come sopra; a parità di numero di componenti negative, il fold con il gradiente minimo],

    [`maximize_`$M$, con $M$ tra recall, precision, accuracy, F1, MCC e balanced accuracy; `minimize_FPR`; `minimize_objective`],
    [$g_j^((k^*))$, con $k^*$ il fold in cui la metrica $M$ è migliore (o l'obiettivo è più basso) nel round corrente],
  )
]

Le regole di media e deviazione standard combinano i gradienti di tutti i fold e differiscono per il peso dato alla variabilità: con $lambda = 0$ conta solo la media, con $lambda$ crescente una colonna è preferita se il suo gradiente è negativo in modo consistente. Le altre regole decidono in base a un solo fold, scelto con un criterio diverso, oppure a un'aggregazione estrema (`min_across_folds`, `max_across_folds`).

La tabella riporta, per le regole più significative, vittorie, sconfitte e pareggi nei 16 confronti a coppie, sull'MCC e sul tempo di calcolo (le altre metriche seguono lo stesso ordinamento).

#align(center)[
  #table(
    columns: 5,
    align: center + horizon,
    [*Regola*], [*MCC normale*], [*MCC sbilanciata*], [*Tempo normale*], [*Tempo sbilanciata*],
    [`mean_and_std_3`], [15/0/1], [14/0/2], [16/0/0], [16/0/0],
    [`mean_and_std_2`], [15/0/1], [15/0/1], [14/1/1], [14/1/1],
    [`min_across_folds`], [13/2/1], [14/1/1], [14/1/1], [14/1/1],
    [`mean_and_std_1`], [13/2/1], [13/3/0], [11/3/2], [11/3/2],
    [`mean_and_std_0`], [7/4/5], [8/4/4], [3/6/7], [4/6/6],
    [`median`], [3/4/9], [3/4/9], [3/6/7], [4/6/6],
    [`maximize_mcc`], [3/4/9], [3/5/8], [11/3/2], [11/3/2],
    [`minimize_negatives`], [0/14/2], [1/14/1], [1/14/1], [1/14/1],
    [`max_across_folds`], [0/15/1], [0/16/0], [0/16/0], [0/16/0],
  )
]

Nei seguenti grafici sono mostrati MCC medio e tempo medio delle 17 regole, su `churn` (modalità sbilanciata) e `cancer` (modalità normale): media e deviazione standard su $K = 2, dots, 10$, con $C = 1$ e grado 2. Le regole sono ordinate dalla peggiore alla migliore secondo l'MCC, con lo stesso ordine per i due grafici di ciascun dataset.

#figure(
  image("../img/04_regole_mcc_churn.svg"),
)

#figure(
  image("../img/04_regole_mcc_cancer.svg"),
)

Le regole `mean_and_std_2` e `mean_and_std_3` dominano sulla qualità, senza alcuna sconfitta su nessuna metrica (l'MCC è riportato sopra) in entrambe le modalità, e `min_across_folds` e `mean_and_std_1` seguono con poche sconfitte. La sola media (`mean_and_std_0`) è sensibilmente peggiore, con 7 vittorie e 4 sconfitte sull'MCC nella modalità normale, e le regole che decidono in base a un solo fold restano indietro: `minimize_negatives` perde 14 confronti su 16 e `max_across_folds` quasi tutti. Il risultato indica che una colonna va scelta quando il suo gradiente è negativo in modo consistente tra i fold, non quando lo è in media.

#figure(
  image("../img/04_regole_tempo_churn.svg"),
)

#figure(
  image("../img/04_regole_tempo_churn.svg"),
)

Tra $lambda = 2$ e $lambda = 3$ la qualità è a pari merito, e lo spareggio è sul tempo: $lambda = 3$ vince tutti e 16 i confronti, mentre $lambda = 2$ ne perde uno. Un $lambda$ più alto rende più severa la condizione di scelta, e vengono aggiunte meno colonne. *La regola scelta è `mean_and_std` con $lambda = 3$.*

=== Motore

Il motore risolve il problema quadratico a ogni iterazione. Ne sono stati confrontati sette, a regola fissata (`mean_and_std_3`), sugli stessi punti del confronto tra le regole.

#align(center)[
  #table(
    columns: 2,
    align: (left, left),
    [*Motore*], [*Come risolve*],
    [`cold_barrier`], [Gurobi, metodo a barriera senza crossover; il modello è ricostruito da zero a ogni colonna],
    [`cold_barrier_crossover`], [come sopra, con crossover],
    [`cold_primal`], [Gurobi, simplesso primale, ricostruito da zero],
    [`cold_primal_numeric`], [come sopra, con `NumericFocus=3`],
    [`cold_dual`], [Gurobi, simplesso duale, ricostruito da zero],
    [`warm_primal`],
    [Gurobi, simplesso primale su un modello persistente: la nuova colonna è aggiunta con `chgCoeff` e la risoluzione riparte dalla base precedente],

    [`svc_linear`], [`SVC` con kernel lineare sulle stesse colonne esplicite],
  )
]

I motori a freddo usano il metodo a barriera, un metodo a punto interno @wright1997primaldual @nocedal2006numerical, con o senza crossover, cioè il passaggio da una soluzione interna a una base ottima @megiddo1991bases, oppure il simplesso primale o duale, tutti nell'implementazione di Gurobi @gurobi.

Il warm start è possibile perché aggiungere una colonna a un problema già risolto lascia ammissibile la vecchia base primale (la nuova variabile può stare a zero). Richiede il simplesso primale: il metodo a barriera di Gurobi non ammette un warm start.

Sulla qualità i sette motori sono indistinguibili: sull'MCC tutti i 21 confronti sono pareggi in entrambe le modalità, come atteso, perché il problema è convesso e i motori convergono alla stessa soluzione. Le differenze riguardano tempo e affidabilità. Nella tabella, i tempi mediani di un'esecuzione di selezione (secondi, escluse quelle fallite o scadute) e i fallimenti su 90 esecuzioni.

#align(center)[
  #table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    [*Motore*], [*`cancer`*], [*`churn`*], [*`german`*], [*`ionosphere`*], [*`sonar`*], [*Falliti*],
    [`cold_barrier`], [2.3], [9.7], [81.9], [6.5], [35.7], [0],
    [`cold_barrier_crossover`], [2.1], [9.6], [81.7], [4.9], [31.0], [0],
    [`cold_primal`], [2.1], [50.0], [75.9], [6.4], [101.3], [0],
    [`cold_primal_numeric`], [5.3], [149.0], [237.2], [13.7], [176.2], [0],
    [`cold_dual`], [0.8], [26.2], [102.6], [3.3], [31.0], [0],
    [`warm_primal`], [0.4], [5.4], [6.7], [2.0], [25.8], [0],
    [`svc_linear`], [0.4], [10.8], [27.9], [2.1], [18.7], [3],
  )
]

Nei grafici seguenti abbiamo il tempo medio dei sette motori su `churn` (modalità sbilanciata) e `cancer` (modalità normale): media e deviazione standard su $K = 2, dots, 10$, con $C = 1$ e grado 2. L'MCC è identico per tutti i motori e non è mostrato. I motori sono ordinati dal più lento al più veloce.

#figure(
  image("../img/04_motori_tempo_churn.svg"),
)

#figure(
  image("../img/04_motori_tempo_cancer.svg"),
)

`warm_primal` e `svc_linear` sono i più veloci: sul tempo `warm_primal` vince 5 confronti su 6 senza sconfitte nella modalità normale e li vince tutti e 6 nella sbilanciata, e a parità di dataset è da 1.4 a 12 volte più veloce di `cold_barrier`. `svc_linear` è altrettanto rapido ma non affidabile: fallisce 3 esecuzioni su 90, mentre `warm_primal` non fallisce mai. *Il motore scelto è `warm_primal`.*

Per il fit finale, dove le colonne sono già decise e non c'è un ciclo incrementale, il motore non incide sulla qualità. Sono stati confrontati i tre motori a freddo `cold_barrier`, `cold_barrier_crossover` e `cold_dual` su 150 fit finali: convergono tutti nel 100% dei casi, il primo e il secondo impiegano in media 156 e 158 ms, il terzo 445 ms. Per il fit finale si mantiene `cold_barrier`.

== Risultati sulla versione migliorata

La versione migliorata usa la regola `mean_and_std` con $lambda = 3$ e il motore `warm_primal`. È valutata con lo stesso protocollo nested, gli stessi fold, gli stessi dataset e le stesse baseline della versione iniziale, così che ogni differenza sia attribuibile alle due modifiche.

#figure(
  table(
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
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni, versione migliorata; in grassetto il valore più alto di ogni riga. La colonna "SVM iniziale" riporta l'MCC medio della versione iniziale; "Colonne SVM" è il numero medio di colonne scelte, dalla versione iniziale (a sinistra della freccia) alla migliorata.],
)

#figure(
  grid(
    columns: 2,
    image("../img/04_finale_fit_g2_churn.svg"), image("../img/04_finale_fit_g2_cancer.svg"),
    image("../img/04_finale_fit_g3_churn.svg"), image("../img/04_finale_fit_g3_cancer.svg"),
    image("../img/04_finale_fit_g4_churn.svg"), image("../img/04_finale_fit_g4_cancer.svg"),
  ),
  caption: [Versione migliorata, tempo di fit: SVM contro `SVC_L`. Il marcatore vuoto è la versione iniziale della SVM. Disposizione come nelle figure della versione iniziale.],
)

#figure(
  grid(
    columns: 2,
    align: center + horizon,
    image("../img/04_finale_esecuzione_g2_churn.svg"), image("../img/04_finale_esecuzione_g2_cancer.svg"),
    image("../img/04_finale_esecuzione_g3_churn.svg"), image("../img/04_finale_esecuzione_g3_cancer.svg"),
    image("../img/04_finale_esecuzione_g4_churn.svg"), image("../img/04_finale_esecuzione_g4_cancer.svg"),
  ),
  caption: [Versione migliorata, tempo di esecuzione (ricerca di $C$ più fit finale): SVM, `SVC_KT` e `SVC_A`, con la SVM iniziale (marcatore vuoto).],
)

*Effetto dei miglioramenti.* Le due modifiche riducono molto il costo e la dimensione dei modelli, mentre l'effetto sull'MCC dipende dal dataset. Su `cancer` il numero di colonne scelte passa da 56, 106 e 179 a 13, 15 e 26 (a grado 2, 3 e 4), l'MCC sale di $0.015$, $0.034$ e $0.074$, e il tempo di esecuzione della SVM scende da $199$, $513$ e $3690$ secondi a $1.9$, $5.8$ e $72$, cioè 108, 88 e 51 volte; a grado 4 non ci sono più esecuzioni scadute (da 48 su 65 a zero). Su `churn` le colonne passano da 20, 94 e 122 a 10, 36 e 60, e il tempo di esecuzione da $197$, $1760$ e $3930$ secondi a $27$, $110$ e $266$ (7, 16 e 15 volte), e anche qui le 65 esecuzioni scadute a grado 4 diventano zero. L'MCC però non migliora: scende di $0.021$ a grado 2 e di $0.055$ a grado 3, e a grado 4 resta invariato ($0.766$ contro $0.756$, dentro la deviazione standard). È coerente con una selezione più severa (con $lambda = 3$ vengono aggiunte meno colonne), che su `churn`, dove `SVC_KT` è nettamente sopra, toglie informazione utile. A grado 4 la versione iniziale è inoltre troncata ovunque dal limite di tempo, per cui il confronto non è a parità di condizioni.

*Confronto con le baseline.* Su `cancer` la SVM migliorata è la migliore a grado 2 ($0.948$ contro $0.936$ di `SVC_L` e $0.725$ di `SVC_KT`), ma a grado 3 e 4 è battuta da `SVC_L` (di $0.012$ e $0.027$; `SVC_L` usa le stesse colonne, per cui la differenza riguarda solo il solver e la scelta di $C$), mentre supera `SVC_KT` e `SVC_A`, molto più deboli a grado 4 ($0.603$ e $0.557$). Su `churn` la SVM resta sotto la migliore baseline di $0.137$, $0.095$ e $0.070$ a grado 2, 3 e 4, con `SVC_KT` e `SVC_A` sostanzialmente pari. La SVM è invece la più sobria: usa dal $0.06%$ (26 colonne su 40920, `cancer` a grado 4) all'$11%$ (10 su 91, `churn` a grado 2) dei candidati del pool.

*Tempi.* Sul tempo di esecuzione la SVM migliorata è più lenta di `SVC_KT` su `cancer` (da 1.7 a 64 volte) e in parte su `churn`: più veloce a grado 2 ($27$ contro $41$ secondi), più lenta di 1.9 e 3.4 volte ai gradi 3 e 4. `SVC_A` è la più costosa ($124$-$441$ secondi su `cancer`, $945$-$1460$ su `churn`). Sul tempo di fit, `SVC_L` è da 4 a 32 volte più veloce della SVM su `cancer`, mentre su `churn` la SVM è da 4.6 a 18 volte più veloce. L'andamento è coerente con un costo di LIBSVM che cresce con il numero di righe e con $C$ elevati, ma la causa non è stata verificata.

*Sintesi del capitolo.* A kernel fisso la selezione esplicita delle colonne è competitiva con le baseline solo su un dataset piccolo, quasi separabile e a grado basso (`cancer`, grado 2); su `churn` resta indietro di $0.07$-$0.14$ di MCC e, in generale, costa di più in tempo di esecuzione. Il suo vantaggio è la parsimonia del modello, con al più l'$11%$ del pool. I due miglioramenti, regola e motore, non rendono la SVM più accurata in modo uniforme, ma la rendono trattabile: eliminano le esecuzioni troncate dal limite di tempo e riducono il tempo di esecuzione della SVM di un fattore da 51 a 108 su `cancer` e da 7 a 16 su `churn`.
