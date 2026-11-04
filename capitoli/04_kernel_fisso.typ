#set heading(numbering: "1.")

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
    [$0.790 plus.minus 0.026$],
    [*$0.827 plus.minus 0.045$*],
    [$0.770 plus.minus 0.024$],
    [$0.818 plus.minus 0.031$],
    [91],
    [3/65],

    [`churn`, grado 4],
    [$0.773 plus.minus 0.026$],
    [*$0.826 plus.minus 0.029$*],
    [$0.751 plus.minus 0.041$],
    [$0.818 plus.minus 0.025$],
    [100],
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
    [*$0.813 plus.minus 0.045$*],
    [$0.603 plus.minus 0.084$],
    [$0.797 plus.minus 0.031$],
    [$0.574 plus.minus 0.087$],
    [147],
    [60/65],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni, versione iniziale; in grassetto il valore più alto di ogni riga. "Colonne SVM" è il numero medio di colonne scelte; "Scadute" è il numero di esecuzioni di selezione, su 65 (13 valori di $C$ per 5 fold), che hanno raggiunto il limite di tempo di 5 minuti.],
)

Nei grafici seguenti vengono mostrati i tempi di fit della Versione iniziale: SVM contro `SVC_L`, MCC medio contro tempo (in scala logaritmica) per grado e dataset. Barre di errore: deviazione standard sui 5 fold esterni.

// aggiungi caption
#figure(
  grid(
    columns: 2,
    image("../img/04_iniziale_fit_g2_churn.svg"), image("../img/04_iniziale_fit_g2_cancer.svg"),
    image("../img/04_iniziale_fit_g3_churn.svg"), image("../img/04_iniziale_fit_g3_cancer.svg"),
    image("../img/04_iniziale_fit_g4_churn.svg"), image("../img/04_iniziale_fit_g4_cancer.svg"),
  ),
)

Nei grafici seguenti invece vengono mostrati i tempi di esecuzione, intesi come ricerca di $C$ più fit finale su SVM, `SVC_KT` e `SVC_A`, con la stessa disposizione delle figure precedenti.

#figure(
  grid(
    columns: 2,
    image("../img/04_iniziale_esecuzione_g2_churn.svg"), image("../img/04_iniziale_esecuzione_g2_cancer.svg"),
    image("../img/04_iniziale_esecuzione_g3_churn.svg"), image("../img/04_iniziale_esecuzione_g3_cancer.svg"),
    image("../img/04_iniziale_esecuzione_g4_churn.svg"), image("../img/04_iniziale_esecuzione_g4_cancer.svg"),
  ),
)

Su `cancer` la versione iniziale della SVM è la migliore a grado 2 ($0.933$ contro $0.929$ di `SVC_L` e $0.725$ di `SVC_KT`) e a grado 4 ($0.813$ contro $0.797$ e $0.603$), mentre a grado 3 è appena sotto $0.899$ di `SVC_KT` e `SVC_A` ($0.891$). Il grande scarto da `SVC_KT` ai gradi 2 e 4, $0.208$ e $0.210$ di MCC, riflette in parte la fragilità della baseline su questo dataset, che ha MCC molto bassi e deviazioni elevate ($0.082$ e $0.084$). Su `churn` la SVM resta sotto le baseline a ogni grado: $0.626$ contro $0.741$ di `SVC_KT` a grado 2 ($-0.115$), $0.790$ contro $0.827$ a grado 3 ($-0.037$) e $0.773$ contro $0.826$ a grado 4 ($-0.053$). Con cinque fold esterni le deviazioni standard sono di $0.02$-$0.05$ e non è possibile un test di significatività (Capitolo 3): gli scarti di pochi centesimi vanno letti come indicativi.

Il limite di tempo pesa sui gradi alti. A grado 4 su `cancer` 60 esecuzioni su 65 raggiungono il limite di 5 minuti, e su `churn` tutte e 65; a grado 3 su `churn` tre. I modelli di questi casi sono troncati e i risultati ai gradi alti vanno letti come censurati, non come il valore a convergenza. La versione iniziale sceglie molte colonne: fino a 147 su `cancer` a grado 4 e 100 su `churn`.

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

La tabella riporta, per le regole più significative, in ordine vittorie, sconfitte e pareggi nei 16 confronti a coppie, sull'MCC e sul tempo di calcolo (le altre metriche seguono lo stesso ordinamento).

#align(center)[
  #table(
    columns: (1.75fr, 1fr, 1fr, 1fr, 1fr),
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

// sistema
#align(center)[
  #table(
    columns: (3.25fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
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
    [$0.608 plus.minus 0.026$],
    [$0.626$],
    [*$0.741 plus.minus 0.022$*],
    [$0.606 plus.minus 0.031$],
    [$0.725 plus.minus 0.018$],
    [20 $arrow.r$ 10],

    [`churn`, grado 3],
    [$0.781 plus.minus 0.026$],
    [$0.790$],
    [$0.827 plus.minus 0.045$],
    [$0.764 plus.minus 0.051$],
    [*$0.837 plus.minus 0.015$*],
    [91 $arrow.r$ 41],

    [`churn`, grado 4],
    [$0.767 plus.minus 0.034$],
    [$0.773$],
    [*$0.826 plus.minus 0.029$*],
    [$0.742 plus.minus 0.042$],
    [$0.816 plus.minus 0.024$],
    [100 $arrow.r$ 61],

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
    [$0.813$],
    [$0.603 plus.minus 0.084$],
    [*$0.910 plus.minus 0.038$*],
    [$0.557 plus.minus 0.052$],
    [147 $arrow.r$ 26],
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

*Effetto dei miglioramenti.* Le due modifiche riducono molto il costo e la dimensione dei modelli, mentre l'effetto sull'MCC dipende dal dataset. Su `cancer` il numero di colonne scelte passa da 56, 106 e 147 a 13, 15 e 26 (a grado 2, 3 e 4), l'MCC sale di $0.015$, $0.034$ e $0.070$, e il tempo di esecuzione della SVM scende da $199$, $513$ e $3690$ secondi a $1.9$, $5.8$ e $72$, cioè 108, 88 e 51 volte; a grado 4 non ci sono più esecuzioni scadute (da 60 su 65 a zero). Su `churn` le colonne passano da 20, 91 e 100 a 10, 41 e 61, e il tempo di esecuzione da $197$, $1760$ e $3930$ secondi a $27$, $110$ e $266$ (7, 16 e 15 volte), e anche qui le 65 esecuzioni scadute a grado 4 diventano zero. L'MCC però non migliora: scende di $0.018$, $0.009$ e $0.006$ a grado 2, 3 e 4, sempre dentro la deviazione standard. Con $lambda = 3$ vengono aggiunte meno colonne, e su `churn`, dove `SVC_KT` è nettamente sopra, la selezione più severa non porta guadagni di qualità. A grado 4 la versione iniziale è inoltre troncata ovunque dal limite di tempo, per cui il confronto non è a parità di condizioni.

*Confronto con le baseline.* Su `cancer` la SVM migliorata è la migliore a grado 2 ($0.948$ contro $0.936$ di `SVC_L` e $0.725$ di `SVC_KT`), ma a grado 3 e 4 è battuta da `SVC_L` (di $0.012$ e $0.027$; `SVC_L` usa le stesse colonne, per cui la differenza riguarda solo il solver e la scelta di $C$), mentre supera `SVC_KT` e `SVC_A`, molto più deboli a grado 4 ($0.603$ e $0.557$). Su `churn` la SVM resta sotto la migliore baseline di $0.133$, $0.056$ e $0.059$ a grado 2, 3 e 4, con `SVC_KT` e `SVC_A` sostanzialmente pari. La SVM è invece la più sobria: usa dal $0.06%$ (26 colonne su 40920, `cancer` a grado 4) all'$11%$ (10 su 91, `churn` a grado 2) dei candidati del pool.

*Tempi.* Sul tempo di esecuzione la SVM migliorata è più lenta di `SVC_KT` su `cancer` (da 1.7 a 64 volte) e in parte su `churn`: più veloce a grado 2 ($27$ contro $41$ secondi), più lenta di 1.9 e 3.4 volte ai gradi 3 e 4. `SVC_A` è la più costosa ($124$-$441$ secondi su `cancer`, $945$-$1460$ su `churn`). Sul tempo di fit, `SVC_L` è da 4 a 32 volte più veloce della SVM su `cancer`, mentre su `churn` la SVM è da 4.6 a 18 volte più veloce. L'andamento è coerente con un costo di LIBSVM che cresce con il numero di righe e con $C$ elevati, ma la causa non è stata verificata.

*Sintesi del capitolo.* A kernel fisso la selezione esplicita delle colonne è competitiva con le baseline solo su un dataset piccolo, quasi separabile e a grado basso (`cancer`, grado 2); su `churn` resta indietro di $0.06$-$0.13$ di MCC e, in generale, costa di più in tempo di esecuzione. Il suo vantaggio è la parsimonia del modello, con al più l'$11%$ del pool. I due miglioramenti, regola e motore, non rendono la SVM più accurata in modo uniforme, ma la rendono trattabile: eliminano le esecuzioni troncate dal limite di tempo e riducono il tempo di esecuzione della SVM di un fattore da 51 a 108 su `cancer` e da 7 a 16 su `churn`.

== Power iteration

Il costo della versione migliorata è dominato dalla scelta della colonna da aggiungere: a ogni round il gradiente va calcolato per tutte le colonne del pool. Questa sezione descrive una tecnica che evita di enumerare il pool, la *power iteration*, e la valuta a kernel fisso; la sua estensione al kernel variabile è nel Capitolo 5. Si spiega il funzionamento a grado 2, a grado superiore al 2 e nella sua estensione a un sottospazio di dimensione $r$, detta *ordine*, poi si presentano la scelta di $r$ e il confronto nested con le baseline di questo capitolo.

=== Come funziona

Con $m$ righe e un pool di $P$ colonne candidate, il calcolo dei gradienti $g = -Phi^T (y ast.op alpha)$ (Capitolo 2) costa $O(m P)$ a ogni round e per ogni fold interno. A kernel fisso il pool contiene tutti i monomi di grado $d$ e cresce come $O(n^d)$ nel numero $n$ di feature; a kernel variabile, a ogni fase di grado $g gt.eq 3$ contiene i prodotti tra le $n$ feature originali e le $B$ colonne scelte nella fase precedente, quindi $n B$ candidati (Capitolo 5). L'idea della power iteration è stimare, con un costo lineare in $n$, dove si concentrano i gradienti più negativi, e calcolare il gradiente esatto solo per un piccolo insieme di candidati, la *shortlist*, senza costruire né scandire il pool.

La colonna aggiunta è quindi il minimo del gradiente sulla shortlist, non sul pool, e anche il criterio di arresto ($g gt.eq 0$ per tutti i candidati) è verificato solo sulla shortlist. La ricerca diventa *euristica*: perde la garanzia che, all'arresto, nessuna colonna del pool abbia gradiente negativo. La sua qualità si misura con l'*hit-rate*, la frazione di round in cui la shortlist contiene la colonna con il gradiente più negativo dell'intero pool.

==== Grado 2

Sia $X in RR^(m times n)$ la matrice delle feature originali standardizzate di un fold interno e $w = y ast.op alpha$, dove $alpha$ sono i moltiplicatori duali del problema ridotto di quel fold. Il candidato di grado 2 associato alle feature $(i, k)$, con $i lt.eq k$, è $phi_(i k)(x) = c_(i k) x_i x_k$, con $c_(i k) = 1$ sulla diagonale e $sqrt(2)$ fuori diagonale. Il suo gradiente è

$ g_(i k) = -c_(i k) sum_t w_t x_(t i) x_(t k) = -c_(i k) M_(i k), quad M = X^T "diag"(w) X in RR^(n times n). $

$M$ è simmetrica e la colonna con il gradiente più negativo corrisponde alla voce più grande di $M$ (a meno del fattore $c_(i k)$). Costruire $M$ costa $O(m n^2)$, quanto scandire il pool, ma non serve costruirla per sapere dove sono le sue voci grandi. Se $M approx lambda z z^T$ con $z$ autovettore associato all'autovalore $lambda$ più grande in valore assoluto, allora $M_(i k) approx lambda z_i z_k$ è grande dove sono grandi entrambe le coordinate $abs(z_i)$ e $abs(z_k)$. L'autovettore si ottiene con la *power iteration* @golub2013matrix, che parte da un vettore casuale $z_0$ e itera

$ z_(j+1) = (M z_j) / norm(M z_j), quad M z_j = X^T (w ast.op (X z_j)). $

La seconda forma usa solo due prodotti matrice-vettore con $X$, di costo $O(m n)$ ciascuno, e non costruisce $M$. Dopo $s$ passi ($s = 20$ in tutti gli esperimenti del capitolo, con un seme fisso per l'inizializzazione) si prendono le $K = ceil(sqrt(n))$ coordinate di $z$ più grandi in valore assoluto. Ogni fold interno ha i propri moltiplicatori e quindi la propria shortlist: l'unione delle shortlist sui fold è l'insieme di feature su cui si costruiscono i candidati. Sono candidati i soli monomi $x_i x_k$ le cui *due* feature appartengono all'insieme, in numero dell'ordine di $K^2$ invece di $n^2$. Il gradiente esatto è calcolato per ogni fold su questi candidati e aggregato con la regola `mean_and_std` con $lambda = 3$ scelta sopra, e la colonna con punteggio più basso entra nel modello.

==== Grado superiore al 2

Un monomio di grado $d$ con indici $(i_1, dots, i_d)$ ha gradiente $g = -c sum_t w_t x_(t i_1) dots.c x_(t i_d) = -c T_(i_1 dots i_d)$, dove $c$ è la radice del coefficiente multinomiale e $T = sum_t w_t x_t^(times.o d)$ è un tensore simmetrico di ordine $d$ con $n^d$ voci. Il passo della power iteration, nella forma nota come *tensor power method* @delathauwer2000rank1 @kofidis2002rank1 @kolda2009tensor, contrae $T$ lungo $d - 1$ modi,

$
  z arrow.l (T (z, dots, z, dot)) / norm(T (z, dots, z, dot)), quad T (z, dots, z, dot) = X^T (w ast.op (X z)^(d - 1)),
$

dove la potenza è elemento per elemento. Il costo del passo è ancora $O(m n)$ e non dipende da $d$; cambia solo l'esponente. La shortlist contiene le $K = ceil(n^(1\/d))$ coordinate maggiori di $z$ e i candidati sono i monomi i cui $d$ indici stanno *tutti* nell'unione delle shortlist dei fold. Con $K = ceil(n^(1\/d))$ i candidati di una sola direzione sono dell'ordine di $n$ a ogni grado, contro $binom(n + d - 1, d)$ del pool; l'unione sui fold e sulle direzioni dell'ordine $r$ li aumenta.

==== Ordine

La power iteration seguita fino a convergenza dà una sola direzione, quella con l'autovalore maggiore in valore assoluto. Se la colonna con il gradiente più negativo carica su una direzione secondaria, non compare tra le coordinate grandi di $z$ e la shortlist non la contiene, per grande che sia $K$. L'hit-rate misurato sui cinque dataset del kernel fisso con il protocollo diretto e non nested della sezione sui miglioramenti ($K$ da 2 a 10, $C = 1$, due modalità) conferma il limite: con $r = 1$ è del $24.8%$ a grado 2, del $4.8%$ a grado 3 e del $2.5%$ a grado 4.

L'estensione all'*ordine* $r$ mantiene un sottospazio di dimensione $r$ invece di un vettore. A grado 2 si itera il *metodo delle potenze a blocco* @golub2013matrix,

$ Z_(j+1) = op("QR")(M Z_j), quad M Z_j = X^T (w ast.op (X Z_j)), $

con $Z_j in RR^(n times r)$ e la fattorizzazione QR che tiene le colonne ortonormali: senza la QR tutte le colonne convergerebbero alla stessa direzione. Dopo $s$ passi le colonne di $Z$ approssimano i primi $r$ autovettori di $M$, e la shortlist è l'unione delle $K$ coordinate maggiori di ciascuna colonna. A kernel fisso e grado 3 o più il tensore non ha una fattorizzazione ortogonale e non esiste un analogo diretto della QR. Si usa la *deflazione sequenziale* @anandkumar2014tensor: si calcola una prima direzione $z_1$ con l'autovalore $lambda_1 = sum_t w_t (x_t^T z_1)^d$, e la seconda si cerca sottraendo a ogni passo la componente già trovata,

$ z arrow.l X^T (w ast.op (X z)^(d - 1)) - lambda_1 (z_1^T z)^(d - 1) z_1, $

e così via per le componenti successive. A differenza del caso matriciale, non c'è la garanzia che le direzioni ottenute siano ortogonali o approssimino i primi $r$ autovettori: la deflazione è un meccanismo euristico, verificato su dati sintetici (senza deflazione le componenti collassano sulla stessa direzione, con la deflazione si separano).

Il costo per passo passa da $O(m n)$ a $O(r m n + n r^2)$, dove il secondo termine è la QR, e resta lineare in $n$ per $r$ fisso e piccolo. Il rango è il parametro che regola il compromesso: con $r = 1$ la ricerca è la più veloce e la più imprecisa, e al crescere di $r$ l'hit-rate sale ma la shortlist si allarga. Il caso limite $r = n$ coincide con la scansione del pool, senza alcun risparmio. La scelta di $r$ è discussa di seguito.

=== Scelta dell'ordine r

L'ordine $r$ è scelto con il protocollo diretto e non nested della sezione sui miglioramenti: K-fold con $K$ da 2 a 10, $C = 1$, i cinque dataset del kernel fisso (Capitolo 3) e due modalità, cioè 18 task per dataset e per grado. La power iteration con $r$ da 1 a 5 e $s = 20$ passi è confrontata con la scansione esaustiva, che usa la stessa regola (`mean_and_std` con $lambda = 3$) e lo stesso motore (`warm_primal`) della versione migliorata. Si misurano l'hit-rate e la coppia MCC e accelerazione. MCC e accelerazione sono calcolati sui soli task in cui la scansione e le cinque varianti della power iteration riescono e non scadono, così le medie sono accoppiate: sono 90 task su 90 a grado 2, 77 a grado 3 e 38 a grado 4: su `sonar` a grado 4 la scansione scade in 17 task su 18 e nessun task è accoppiato, per cui la media di grado 4 è sui soli altri quattro dataset. L'MCC è la media dei dataset, e l'accelerazione è il rapporto tra il tempo totale della scansione e quello della power iteration sugli stessi task.

#figure(
  image("../img/06_hitrate_fisso.svg", width: 60%),
  caption: [Hit-rate medio della shortlist contro l'ordine $r$, ai gradi 2, 3 e 4, sui cinque dataset del kernel fisso.],
)

L'hit-rate cresce con $r$ a ogni grado: da $24.8%$ a $80.2%$ a grado 2, da $4.8%$ a $53.9%$ a grado 3 e da $2.5%$ a $40.6%$ a grado 4, tra $r = 1$ e $r = 5$. A parità di $r$ è tanto più basso quanto più alto è il grado, perché il numero di candidati cresce come $n^d$ mentre la shortlist ne copre una frazione sempre più piccola.

#figure(
  [
    #grid(
      columns: 2,
      image("../img/06_scelta_r_fisso_g2.svg"), image("../img/06_scelta_r_fisso_g3.svg"),
    )
    #grid(
      columns: 1,
      image("../img/06_scelta_r_fisso_g4.svg", width: 75%),
    )
  ],
  caption: [MCC medio della power iteration contro l'ordine $r$, con la scansione esaustiva tratteggiata, sui task accoppiati. Sopra ogni punto l'accelerazione rispetto alla scansione. L'anello indica l'ordine scelto.],
)

Con $r = 1$ la power iteration è la più veloce, con accelerazione di $4.0$, $7.3$ e $25$ volte ai gradi 2, 3 e 4, ma perde $0.010$, $0.054$ e $0.037$ di MCC rispetto alla scansione. Già con $r = 2$ ai gradi 2 e 3 l'MCC è entro $0.006$ da quello della scansione, e a grado 4 lo è entro $0.009$ da $r = 3$ in su; oltre, le differenze restano entro $0.009$, mentre l'accelerazione cala: a grado 2 scende sotto 1, cioè la power iteration diventa più lenta della scansione, a $r = 4$ ($0.97$ volte), e a grado 3 a $r = 5$ ($0.95$ volte). A questi gradi il pool è piccolo, la shortlist unita su $r$ direzioni satura in fretta l'insieme delle feature e il metodo degenera verso la scansione. *Gli ordini scelti sono $r = 3$ a grado 2 e $r = 4$ ai gradi 3 e 4*: uno o due passi sopra il più piccolo ordine che si avvicina all'MCC della scansione ($r = 2$, $2$ e $3$), per avere un hit-rate più alto ($67.9%$, $44.7%$ e $31.4%$) mantenendo un'accelerazione maggiore di 1 ($1.05$, $1.06$ e $1.47$ volte). La scelta non discende da una regola netta: le differenze di MCC tra gli ordini da 2 in su sono nel rumore, e la si intende come un punto ragionevole della curva più che come un ottimo. A grado 4 l'ordine 4 ha $0.007$ di MCC in meno della scansione, contro $0.009$ dell'ordine 3, che avrebbe un'accelerazione maggiore ($2.3$ volte).

=== Risultati

La power iteration è valutata con il protocollo nested del Capitolo 3, sugli stessi due dataset dei risultati precedenti (`churn` in modalità sbilanciata e `cancer` in modalità normale, scelti a priori) e ai gradi 2, 3 e 4, con gli ordini scelti sopra. La macchina è quella della versione migliorata (regola `mean_and_std` con $lambda = 3$, motore `warm_primal`), in cui il gradiente esatto è calcolato solo sui candidati della shortlist. Il $C$ è scelto con la regola unica (MCC interno più alto) sulla griglia di 13 valori, e i fit finali al $C$ scelto sono rifatti con lo stesso solver della versione migliorata. Le baseline sono quelle dei risultati precedenti: la SVM a scansione esaustiva (versione migliorata) e `SVC_KT`, con gli stessi fold; `SVC_L` e `SVC_A` sono ricalcolate sulle colonne scelte dalla power iteration, come nei risultati precedenti lo sono su quelle della scansione. Come nei risultati precedenti sono riportati due tempi, di fit e di esecuzione. La selezione con la power iteration e quella con la scansione sono state eseguite in run diversi sullo stesso server, per cui i loro tempi vanno letti come ordini di grandezza.

#figure(
  table(
    columns: (1.25fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1.5fr),
    align: center + horizon,
    [*Dataset*], [*SVM PI*], [*SVM*], [*`SVC_KT`*], [*`SVC_L`*], [*`SVC_A`*], [*Colonne (PI/scansione)*],

    [`churn` g2],
    [$0.608 plus.minus 0.029$],
    [$0.608 plus.minus 0.026$],
    [*$0.741 plus.minus 0.022$*],
    [$0.606 plus.minus 0.026$],
    [$0.729 plus.minus 0.019$],
    [9.4 / 10.0],

    [`churn` g3],
    [$0.734 plus.minus 0.033$],
    [$0.781 plus.minus 0.026$],
    [*$0.827 plus.minus 0.045$*],
    [$0.734 plus.minus 0.037$],
    [$0.825 plus.minus 0.033$],
    [29.4 / 40.8],

    [`churn` g4],
    [$0.747 plus.minus 0.035$],
    [$0.767 plus.minus 0.034$],
    [*$0.826 plus.minus 0.029$*],
    [$0.720 plus.minus 0.024$],
    [$0.810 plus.minus 0.030$],
    [41.2 / 61.2],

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
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni; in grassetto il valore più alto di ogni riga. "Colonne" è il numero medio di colonne scelte dalla SVM con la power iteration e con la scansione esaustiva. `SVC_L` e `SVC_A` usano le colonne della power iteration.],
)

#figure(
  grid(
    columns: 2,
    image("../img/06_fisso_fit_g2_churn.svg"), image("../img/06_fisso_fit_g2_cancer.svg"),
    image("../img/06_fisso_fit_g3_churn.svg"), image("../img/06_fisso_fit_g3_cancer.svg"),
    image("../img/06_fisso_fit_g4_churn.svg"), image("../img/06_fisso_fit_g4_cancer.svg"),
  ),
  caption: [Tempo di fit, SVM con power iteration contro `SVC_L` sulle stesse colonne: MCC medio contro tempo (scala logaritmica), con le deviazioni standard sui 5 fold esterni. Una riga per grado, `churn` (sbilanciata) a sinistra e `cancer` (normale) a destra.],
)

#figure(
  grid(
    columns: 2,
    align: center + horizon,
    image("../img/06_fisso_esecuzione_g2_churn.svg"), image("../img/06_fisso_esecuzione_g2_cancer.svg"),
    image("../img/06_fisso_esecuzione_g3_churn.svg"), image("../img/06_fisso_esecuzione_g3_cancer.svg"),
    image("../img/06_fisso_esecuzione_g4_churn.svg"), image("../img/06_fisso_esecuzione_g4_cancer.svg"),
  ),
  caption: [Tempo di esecuzione (ricerca di $C$ più fit finale): SVM con power iteration, SVM a scansione esaustiva, `SVC_KT` e `SVC_A`. Disposizione come nella figura precedente.],
)

*Qualità.* Rispetto alla scansione esaustiva la power iteration ha differenze di MCC comprese tra $-0.047$ e $+0.015$: $0.000$, $-0.047$ e $-0.020$ su `churn` ai gradi 2, 3 e 4, $-0.023$, $-0.015$ e $+0.015$ su `cancer`. Sono differenze dell'ordine delle deviazioni standard, che con cinque fold sono di $0.03$-$0.05$, tranne su `churn` a grado 3, dove la power iteration perde in tutti e 5 i fold; negli altri confronti fold per fold vince tra 0 e 2 fold su 5. Il quadro rispetto alle altre baseline è quello dei risultati sulla versione migliorata. Su `churn` `SVC_KT` e `SVC_A` restano sopra la SVM di circa $0.1$ ($0.741$ e $0.729$ contro $0.608$ a grado 2), e `SVC_L`, con le stesse colonne, è alla pari. Su `cancer` la power iteration supera `SVC_KT` e `SVC_A` ai gradi 2 e 4 ($0.925$ contro $0.725$ e $0.677$ a grado 2, $0.898$ contro $0.603$ e $0.558$ a grado 4), ed è sotto `SVC_L` di $0.019$, $0.008$ e $0.012$.

*Modelli.* La power iteration sceglie meno colonne della scansione a ogni grado, e la differenza cresce con il grado: su `churn` da $10.0$ a $9.4$, da $40.8$ a $29.4$ e da $61.2$ a $41.2$, su `cancer` da $12.8$ a $3.6$, da $14.8$ a $9.6$ e da $26.0$ a $8.4$. Con la shortlist, i candidati sono in numero minore e la ricerca si ferma prima.

*Tempi.* Sul tempo di esecuzione la power iteration non accelera ai gradi bassi: su `churn` $27$ contro $27$ secondi a grado 2 e $96$ contro $110$ a grado 3, su `cancer` $1.6$ contro $1.9$ e $7.5$ contro $5.8$. Il guadagno compare a grado 4, con $151$ contro $266$ secondi su `churn` (1.8 volte) e $19$ contro $72$ su `cancer` (3.7 volte). Rispetto a `SVC_KT` resta più lenta, tranne su `churn` a grado 2 ($27$ contro $41$ secondi), e `SVC_A` è la più costosa ($168$-$1530$ secondi). Sul tempo di fit, che riguarda solo il solver, `SVC_L` è da 15 a 30 volte più veloce su `cancer` ($0.004$-$0.009$ secondi contro $0.11$-$0.14$), mentre su `churn` la SVM è da 3.2 a 17 volte più veloce ($0.17$-$0.30$ secondi contro $0.95$-$2.9$), come per la scansione esaustiva. A questi pool, da 91 a 40920 candidati, il costo di una selezione è probabilmente dominato dai fit di Gurobi a ogni round più che dal calcolo dei gradienti: il vantaggio della power iteration, che evita di scandire il pool, si vede solo a grado 4, dove il pool è più grande. La quota di tempo dei fit non è stata misurata.

*Sintesi.* A kernel fisso la power iteration dà modelli più piccoli e un MCC equivalente a quello della scansione esaustiva, con differenze da $-0.047$ a $+0.015$ per lo più dentro la deviazione standard, e un'accelerazione apprezzabile soltanto a grado 4. A gradi bassi e su pool piccoli non conviene rispetto alla scansione. La sua ragione d'essere è nei problemi in cui la scansione non è praticabile, per numero di feature o per grado.
