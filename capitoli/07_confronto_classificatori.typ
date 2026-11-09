#set heading(numbering: "1.")

= Confronto con altri classificatori

I Capitoli 4 e 5 hanno confrontato ciascun paradigma con le proprie baseline su due dataset scelti a priori. Questo capitolo mette le due macchine definitive a confronto su tutti e sei i dataset del Capitolo 3 e nelle due modalità, in due passi. Il primo è il confronto principale della tesi, con la SVC con kernel trick (`SVC_KT`), che lavora nello stesso spazio di feature polinomiale della SVM. Il secondo allarga lo sguardo a tre classificatori di riferimento che lavorano in spazi diversi: la SVC con kernel gaussiano, la Random Forest e XGBoost.

*Protocollo.* Tutti i metodi sono valutati con la nested cross-validation del Capitolo 3 ($K_"out" = K_"in" = 5$), sugli stessi fold esterni, e scelgono i propri iperparametri con la stessa regola, l'MCC medio interno più alto. Le due SVM sono le versioni definitive: a kernel fisso la regola `mean_and_std` con $lambda = 3$ e il motore `warm_primal`, con la scansione completa del pool ai gradi 2, 3 e 4; a kernel variabile la combinazione del Capitolo 5 (screening $0.8$, filtro $0.2$, `patience` 34, nessun tetto sul grado). Nessuna usa la power iteration né le tecniche del Capitolo 6. I numeri delle SVM vengono da una nuova esecuzione delle due macchine su tutti i dataset. Sui dataset dei Capitoli 4 e 5 l'MCC coincide con quello riportato lì; i tempi, misurati in un'esecuzione diversa, possono differire. Il tempo di esecuzione è quello completo, ricerca degli iperparametri più fit finale, sommando i tempi di tutti i task come se fossero eseguiti in sequenza; per le SVM comprende anche la costruzione del pool. Va letto come ordine di grandezza.

== SVM contro SVC con kernel trick

`SVC_KT` usa il kernel polinomiale omogeneo $(x^T z)^d$ nel duale, lo stesso spazio di feature che la SVM costruisce in modo esplicito. Il confronto è fatto grado per grado; la SVM a kernel variabile, che non ha un grado fissato, è confrontata con tutti e tre i gradi.

#[
#show figure: set block(breakable: true)
#set text(size: 8.5pt)
#figure(
  table(
    columns: (1.3fr, 0.5fr, 1fr, 1fr, 1fr, 0.7fr, 0.7fr, 0.8fr),
    align: center + horizon,
    inset: 3pt,
    table.header(
      table.cell(rowspan: 2)[*Cella*], table.cell(rowspan: 2)[*Grado*],
      table.cell(colspan: 3)[*MCC*], table.cell(colspan: 3)[*Tempo di esecuzione (s)*],
      [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*], [*`SVC_KT`*], [*SVM fisso*], [*SVM variabile*],
    ),
    table.cell(rowspan: 3)[`cancer` normale], [2], [$0.725 plus.minus 0.082$], [*$0.948 plus.minus 0.031$*], table.cell(rowspan: 3)[$0.932 plus.minus 0.055$], [1.1], [9.1], table.cell(rowspan: 3)[13],
    [3], [$0.899 plus.minus 0.038$], [$0.925 plus.minus 0.054$], [0.9], [13],
    [4], [$0.603 plus.minus 0.084$], [$0.883 plus.minus 0.049$], [1.1], [87],
    table.cell(rowspan: 3)[`cancer` sbilanciata], [2], [$0.685 plus.minus 0.043$], [*$0.940 plus.minus 0.049$*], table.cell(rowspan: 3)[$0.933 plus.minus 0.045$], [1.1], [11], table.cell(rowspan: 3)[14],
    [3], [$0.925 plus.minus 0.012$], [$0.925 plus.minus 0.044$], [0.8], [13],
    [4], [$0.609 plus.minus 0.080$], [$0.888 plus.minus 0.035$], [1.1], [88],
    table.cell(rowspan: 3)[`churn` normale], [2], [$0.790 plus.minus 0.026$], [$0.625 plus.minus 0.007$], table.cell(rowspan: 3)[*$0.796 plus.minus 0.040$*], [35], [41], table.cell(rowspan: 3)[303],
    [3], [*$0.844 plus.minus 0.017$*], [$0.791 plus.minus 0.026$], [53], [134],
    [4], [*$0.829 plus.minus 0.037$*], [$0.802 plus.minus 0.025$], [74], [368],
    table.cell(rowspan: 3)[`churn` sbilanciata], [2], [$0.741 plus.minus 0.022$], [$0.608 plus.minus 0.026$], table.cell(rowspan: 3)[*$0.842 plus.minus 0.034$*], [41], [48], table.cell(rowspan: 3)[661],
    [3], [$0.827 plus.minus 0.045$], [$0.781 plus.minus 0.026$], [57], [155],
    [4], [$0.826 plus.minus 0.029$], [$0.767 plus.minus 0.034$], [78], [402],
    table.cell(rowspan: 3)[`german` normale], [2], [$0.230 plus.minus 0.076$], [*$0.386 plus.minus 0.096$*], table.cell(rowspan: 3)[$0.299 plus.minus 0.055$], [50], [35], table.cell(rowspan: 3)[249],
    [3], [*$0.318 plus.minus 0.062$*], [$0.259 plus.minus 0.066$], [2.9], [549],
    [4], [$0.224 plus.minus 0.038$], [$0.184 plus.minus 0.048$], [2.7], [4349],
    table.cell(rowspan: 3)[`german` sbilanciata], [2], [$0.261 plus.minus 0.078$], [*$0.380 plus.minus 0.048$*], table.cell(rowspan: 3)[$0.305 plus.minus 0.050$], [50], [29], table.cell(rowspan: 3)[288],
    [3], [*$0.320 plus.minus 0.081$*], [$0.285 plus.minus 0.108$], [2.8], [544],
    [4], [$0.225 plus.minus 0.038$], [$0.174 plus.minus 0.075$], [2.7], [4242],
    table.cell(rowspan: 3)[`ionosphere` normale], [2], [*$0.788 plus.minus 0.096$*], [$0.636 plus.minus 0.145$], table.cell(rowspan: 3)[$0.687 plus.minus 0.083$], [0.2], [5.2], table.cell(rowspan: 3)[26],
    [3], [*$0.700 plus.minus 0.064$*], [$0.642 plus.minus 0.113$], [0.4], [150],
    [4], [*$0.746 plus.minus 0.039$*], [$0.577 plus.minus 0.071$], [0.4], [1440],
    table.cell(rowspan: 3)[`ionosphere` sbilanciata], [2], [*$0.793 plus.minus 0.060$*], [$0.697 plus.minus 0.114$], table.cell(rowspan: 3)[$0.700 plus.minus 0.131$], [0.2], [6.0], table.cell(rowspan: 3)[17],
    [3], [$0.692 plus.minus 0.075$], [*$0.701 plus.minus 0.080$*], [0.5], [152],
    [4], [*$0.732 plus.minus 0.051$*], [$0.483 plus.minus 0.093$], [0.4], [1630],
    table.cell(rowspan: 3)[`orange` normale], [2], [$0.377 plus.minus 0.051$], [$0.362 plus.minus 0.054$], table.cell(rowspan: 3)[*$0.463 plus.minus 0.068$*], [488], [83], table.cell(rowspan: 3)[337],
    [3], [*$0.573 plus.minus 0.062$*], [$0.370 plus.minus 0.070$], [624], [422],
    [4], [$0.331 plus.minus 0.031$], [$0.327 plus.minus 0.042$], [47], [1050],
    table.cell(rowspan: 3)[`orange` sbilanciata], [2], [$0.432 plus.minus 0.033$], [$0.441 plus.minus 0.017$], table.cell(rowspan: 3)[*$0.525 plus.minus 0.024$*], [489], [115], table.cell(rowspan: 3)[235],
    [3], [$0.455 plus.minus 0.031$], [$0.413 plus.minus 0.024$], [639], [440],
    [4], [$0.277 plus.minus 0.022$], [$0.332 plus.minus 0.035$], [47], [1897],
    table.cell(rowspan: 3)[`sonar` normale], [2], [$0.526 plus.minus 0.124$], [$0.615 plus.minus 0.077$], table.cell(rowspan: 3)[*$0.642 plus.minus 0.095$*], [0.2], [37], table.cell(rowspan: 3)[38],
    [3], [*$0.736 plus.minus 0.123$*], [$0.545 plus.minus 0.117$], [0.2], [4298],
    [4], [$0.450 plus.minus 0.121$], [$0.399 plus.minus 0.124$], [0.2], [6250],
    table.cell(rowspan: 3)[`sonar` sbilanciata], [2], [$0.523 plus.minus 0.111$], [*$0.643 plus.minus 0.173$*], table.cell(rowspan: 3)[$0.596 plus.minus 0.100$], [0.2], [36], table.cell(rowspan: 3)[41],
    [3], [*$0.736 plus.minus 0.123$*], [$0.496 plus.minus 0.132$], [0.3], [4517],
    [4], [$0.450 plus.minus 0.121$], [$0.460 plus.minus 0.166$], [0.3], [6096],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni e tempo di esecuzione medio per fold esterno. In grassetto il valore più alto di ogni riga; la SVM a kernel variabile compare in tutte e tre le righe della cella.],
) <tab-kt>
]

*Qualità.* Sulle 36 righe (6 dataset, 2 modalità, 3 gradi) una delle due SVM ha l'MCC più alto in 24 righe, 18 la SVM a kernel variabile e 6 quella a kernel fisso, e `SVC_KT` nelle altre 12. Nel confronto diretto allo stesso grado, la SVM a kernel fisso batte `SVC_KT` in 14 righe su 36 e la SVM a kernel variabile in 24. L'MCC medio sulle 36 righe è $0.589$ per `SVC_KT`, $0.575$ per la SVM a kernel fisso e $0.643$ per quella a kernel variabile. Il quadro dipende dal grado. `SVC_KT` è più forte a grado 3, dove è la migliore delle tre in 7 celle su 12, mentre a grado 4 lo è solo in 3 e perde molto su alcuni dataset (`cancer`: $0.603$ contro $0.883$ della SVM a kernel fisso). La SVM a kernel fisso è la migliore delle tre a grado 2 su `cancer` e `german` in entrambe le modalità e su `sonar` sbilanciata, cioè sui dataset con meno righe, e a grado 3 su `ionosphere` sbilanciata; su `churn` resta sotto `SVC_KT` a ogni grado. La SVM a kernel variabile è la più regolare: non ha bisogno di scegliere il grado, è la migliore delle tre in 9 righe di grado 4 su 12, e su `churn` sbilanciata e `orange` sbilanciata batte `SVC_KT` a ogni grado.

*Tempi.* `SVC_KT` è quasi sempre più veloce. Il rapporto mediano tra il tempo della SVM e quello di `SVC_KT` è di 29 volte a kernel fisso e di 15 volte a kernel variabile. Le eccezioni sono i dataset con molte righe a grado basso, dove il duale paga la matrice di Gram: su `orange` `SVC_KT` impiega $488$-$639$ secondi ai gradi 2 e 3, contro $83$-$115$ secondi della SVM a kernel fisso a grado 2 e $235$-$337$ secondi di quella a kernel variabile; su `german` a grado 2 la SVM a kernel fisso impiega $29$-$35$ secondi contro $50$.

== Classificatori di riferimento

Per collocare i risultati rispetto ai metodi più usati nella classificazione tabellare sono stati aggiunti tre classificatori, con griglie di iperparametri standard e scelti con lo stesso protocollo:
- la SVC con *kernel gaussiano* (RBF) di scikit-learn @chang2011libsvm, con i 13 valori di $C$ della griglia della tesi e $gamma = g \/ n$ per $g in {0.01, 0.1, 1, 10, 100}$, dove $n$ è il numero di feature ($1 \/ n$ è il valore di default di scikit-learn su dati standardizzati): 65 configurazioni;
- la *Random Forest* @breiman2001random di scikit-learn, con 500 alberi, profondità massima nessuna, 5 o 10, quota di feature per divisione $sqrt(n)$, $0.3 n$ o $0.6 n$ e almeno 1 o 5 esempi per foglia: 18 configurazioni;
- *XGBoost* @chen2016xgboost, con 100 o 300 alberi, learning rate $0.05$ o $0.1$, profondità 3 o 6, sottocampionamento delle righe $0.8$ o $1$ e delle colonne $0.8$: 16 configurazioni.

Nella modalità sbilanciata tutti usano gli stessi pesi per classe della SVM (per XGBoost come pesi sugli esempi). Ogni fit usa un solo thread, come Gurobi, così che i tempi siano confrontabili.

#[
#show figure: set block(breakable: true)
#set text(size: 8.5pt)
#figure(
  table(
    columns: (1.25fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    inset: 4pt,
    table.header([*Cella*], [*SVM migliore*], [*`SVC_KT` migliore*], [*SVC RBF*], [*Random Forest*], [*XGBoost*]),
    [`cancer` normale], [*$0.948 plus.minus 0.031$* \ #text(size: 8pt)[fisso g2, 9.1 s]], [$0.899 plus.minus 0.038$ \ #text(size: 8pt)[g3, 0.9 s]], [$0.936 plus.minus 0.047$ \ #text(size: 8pt)[2.9 s]], [$0.914 plus.minus 0.050$ \ #text(size: 8pt)[92 s]], [$0.921 plus.minus 0.054$ \ #text(size: 8pt)[7.8 s]],
    [`cancer` sbilanciata], [$0.940 plus.minus 0.049$ \ #text(size: 8pt)[fisso g2, 11 s]], [$0.925 plus.minus 0.012$ \ #text(size: 8pt)[g3, 0.8 s]], [*$0.940 plus.minus 0.051$* \ #text(size: 8pt)[3.2 s]], [$0.896 plus.minus 0.025$ \ #text(size: 8pt)[96 s]], [$0.933 plus.minus 0.045$ \ #text(size: 8pt)[7.9 s]],
    [`churn` normale], [$0.802 plus.minus 0.025$ \ #text(size: 8pt)[fisso g4, 368 s]], [$0.844 plus.minus 0.017$ \ #text(size: 8pt)[g3, 53 s]], [$0.843 plus.minus 0.029$ \ #text(size: 8pt)[30 s]], [$0.830 plus.minus 0.013$ \ #text(size: 8pt)[114 s]], [*$0.850 plus.minus 0.022$* \ #text(size: 8pt)[6.4 s]],
    [`churn` sbilanciata], [$0.842 plus.minus 0.034$ \ #text(size: 8pt)[variabile, 661 s]], [$0.827 plus.minus 0.045$ \ #text(size: 8pt)[g3, 57 s]], [$0.835 plus.minus 0.025$ \ #text(size: 8pt)[50 s]], [$0.863 plus.minus 0.033$ \ #text(size: 8pt)[117 s]], [*$0.870 plus.minus 0.032$* \ #text(size: 8pt)[6.7 s]],
    [`german` normale], [$0.386 plus.minus 0.096$ \ #text(size: 8pt)[fisso g2, 35 s]], [$0.318 plus.minus 0.062$ \ #text(size: 8pt)[g3, 2.9 s]], [*$0.438 plus.minus 0.075$* \ #text(size: 8pt)[8.4 s]], [$0.391 plus.minus 0.074$ \ #text(size: 8pt)[80 s]], [$0.401 plus.minus 0.045$ \ #text(size: 8pt)[3.7 s]],
    [`german` sbilanciata], [$0.380 plus.minus 0.048$ \ #text(size: 8pt)[fisso g2, 29 s]], [$0.320 plus.minus 0.081$ \ #text(size: 8pt)[g3, 2.8 s]], [*$0.425 plus.minus 0.060$* \ #text(size: 8pt)[9.7 s]], [$0.408 plus.minus 0.053$ \ #text(size: 8pt)[86 s]], [$0.398 plus.minus 0.059$ \ #text(size: 8pt)[3.8 s]],
    [`ionosphere` normale], [$0.687 plus.minus 0.083$ \ #text(size: 8pt)[variabile, 26 s]], [$0.788 plus.minus 0.096$ \ #text(size: 8pt)[g2, 0.2 s]], [*$0.890 plus.minus 0.055$* \ #text(size: 8pt)[1.9 s]], [$0.864 plus.minus 0.092$ \ #text(size: 8pt)[81 s]], [$0.864 plus.minus 0.071$ \ #text(size: 8pt)[7.3 s]],
    [`ionosphere` sbilanciata], [$0.701 plus.minus 0.080$ \ #text(size: 8pt)[fisso g3, 152 s]], [$0.793 plus.minus 0.060$ \ #text(size: 8pt)[g2, 0.2 s]], [*$0.890 plus.minus 0.064$* \ #text(size: 8pt)[2.0 s]], [$0.853 plus.minus 0.075$ \ #text(size: 8pt)[84 s]], [$0.846 plus.minus 0.079$ \ #text(size: 8pt)[7.2 s]],
    [`orange` normale], [$0.463 plus.minus 0.068$ \ #text(size: 8pt)[variabile, 337 s]], [$0.573 plus.minus 0.062$ \ #text(size: 8pt)[g3, 624 s]], [$0.587 plus.minus 0.057$ \ #text(size: 8pt)[54 s]], [$0.661 plus.minus 0.038$ \ #text(size: 8pt)[215 s]], [*$0.676 plus.minus 0.030$* \ #text(size: 8pt)[12 s]],
    [`orange` sbilanciata], [$0.525 plus.minus 0.024$ \ #text(size: 8pt)[variabile, 235 s]], [$0.455 plus.minus 0.031$ \ #text(size: 8pt)[g3, 639 s]], [$0.519 plus.minus 0.030$ \ #text(size: 8pt)[77 s]], [*$0.659 plus.minus 0.015$* \ #text(size: 8pt)[190 s]], [$0.646 plus.minus 0.027$ \ #text(size: 8pt)[13 s]],
    [`sonar` normale], [$0.642 plus.minus 0.095$ \ #text(size: 8pt)[variabile, 38 s]], [*$0.736 plus.minus 0.123$* \ #text(size: 8pt)[g3, 0.2 s]], [$0.696 plus.minus 0.095$ \ #text(size: 8pt)[1.6 s]], [$0.699 plus.minus 0.117$ \ #text(size: 8pt)[77 s]], [$0.721 plus.minus 0.150$ \ #text(size: 8pt)[8.4 s]],
    [`sonar` sbilanciata], [$0.643 plus.minus 0.173$ \ #text(size: 8pt)[fisso g2, 36 s]], [*$0.736 plus.minus 0.123$* \ #text(size: 8pt)[g3, 0.3 s]], [$0.686 plus.minus 0.083$ \ #text(size: 8pt)[1.5 s]], [$0.693 plus.minus 0.182$ \ #text(size: 8pt)[82 s]], [$0.721 plus.minus 0.129$ \ #text(size: 8pt)[8.4 s]],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard sui 5 fold esterni e, sotto, tempo di esecuzione medio per fold esterno. Per la SVM è riportata la migliore tra le due macchine e i tre gradi del kernel fisso, per `SVC_KT` il grado migliore; la scelta è fatta a posteriori sull'MCC esterno, ed è quindi favorevole a SVM e `SVC_KT`. In grassetto il valore più alto di ogni riga.],
) <tab-altri>
]

#for name in ("cancer", "churn", "german", "ionosphere", "orange", "sonar") [
  #figure(
    grid(
      columns: 2,
      image("../img/07_confronto_" + name + "_normale.svg"), image("../img/07_confronto_" + name + "_sbilanciata.svg"),
    ),
    caption: [#raw(name): MCC medio contro tempo di esecuzione per fold (scala logaritmica), con la deviazione standard sui 5 fold esterni. Marcatori pieni per le SVM, vuoti per gli altri metodi; la forma del marcatore distingue il grado (cerchio 2, quadrato 3, rombo 4).],
  )
]

*Qualità.* I tre classificatori di riferimento sono sopra la SVM quasi ovunque. Anche prendendo per ogni cella la migliore delle due SVM e dei tre gradi, una scelta fatta a posteriori e quindi favorevole, la SVM batte la SVC RBF in 3 celle su 12 e la Random Forest e XGBoost in 2; il migliore dei tre la supera in media di $0.088$ di MCC. L'unico dataset su cui la SVM è davanti a tutti è `cancer`, a grado 2 ($0.948$ contro $0.936$ della SVC RBF in modalità normale, alla pari in quella sbilanciata). Su `churn` e `german` lo scarto con il migliore è di $0.03$-$0.05$, su `sonar` di $0.08$; il distacco è grande su `ionosphere` ($0.19$-$0.20$ dalla SVC RBF) e su `orange` ($0.13$-$0.21$ dagli alberi). `SVC_KT` è nella stessa situazione della SVM: sotto il migliore dei tre riferimenti in 10 celle su 12, con l'eccezione di `sonar`, dove è la migliore in assoluto ($0.736$ a grado 3).

*Perché.* I tre classificatori di riferimento non lavorano nello spazio polinomiale. La SVC RBF lavora in uno spazio di dimensione infinita, che nessuna costruzione esplicita può riprodurre, e gli alberi imparano divisioni dello spazio delle feature e interazioni di ordine qualsiasi, adattandole ai dati. La SVM e `SVC_KT` sono invece limitate ai polinomi omogenei, e sono battute entrambe: sui dati di `ionosphere` e `orange` lo spazio polinomiale è insufficiente, chiunque lo esplori. Il confronto mostra quindi un limite dello spazio scelto più che della tecnica di selezione: dentro quello spazio la SVM regge il confronto con il kernel trick, fuori ne esistono di migliori per questi dati.

*Tempi.* XGBoost è il più veloce quasi ovunque, da $3.7$ a $13$ secondi per fold, la SVC RBF va da $1.5$ a $77$ secondi e la Random Forest, con 500 alberi, da $77$ a $215$. La SVM è più lenta di tutti i riferimenti tranne la Random Forest sui dataset piccoli.

== Interpretabilità e costo

Il prezzo che la SVM paga in tempo, e in qualità rispetto ai riferimenti, ha una contropartita: il modello. La SVM produce un iperpiano su poche colonne esplicite, ciascuna un monomio con un nome, su cui si possono porre vincoli. A kernel fisso e grado 2 sceglie da 10 a 37 colonne su tutti i dataset tranne `sonar` (132-143 colonne su 1830 candidati); a kernel variabile da 7 a 204 colonne, con un grado massimo medio da $2.4$ a $9.6$. `SVC_KT` e la SVC RBF producono una combinazione di vettori di supporto in uno spazio implicito, senza un insieme di feature da leggere o vincolare; la Random Forest e XGBoost producono centinaia di alberi, interpretabili solo attraverso misure aggregate come l'importanza delle feature. È questa la proprietà motivata nell'introduzione: un modello in cui la scelta delle feature è parte esplicita dell'ottimizzazione e può essere controllata. I classificatori di riferimento sono più accurati e più veloci, ma non la offrono.

== Sintesi del capitolo

Nello stesso spazio di feature, i polinomi omogenei di grado fino a 4, la SVM primale con selezione incrementale è competitiva con la SVC con kernel trick: una delle due SVM ha l'MCC più alto in 24 righe su 36, e la SVM a kernel variabile batte `SVC_KT` allo stesso grado in 24 righe su 36, con un MCC medio più alto di $0.054$. Il prezzo è il tempo, da 15 a 29 volte quello di `SVC_KT` in mediana. Rispetto a classificatori che lavorano in spazi diversi (SVC RBF, Random Forest, XGBoost) la SVM perde quasi ovunque, di $0.088$ di MCC in media dal migliore, con l'eccezione di `cancer` a grado 2. In cambio produce modelli piccoli ed espliciti, con colonne che hanno un nome e su cui si possono porre vincoli, una proprietà che nessuno dei metodi confrontati offre.
