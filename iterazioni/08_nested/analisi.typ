#set heading(numbering: "1.")


= Nested cross-validation

Ottava iterazione: regola (`mean_and_std`), motore (`warm_primal`), $C$ e $lambda$ (griglia ${0,1,2,3}$) sono ormai tutti fissati dalle iterazioni 03-07. Fino a qui, però, la combinazione $(C, lambda)$ migliore è sempre stata scelta e valutata sugli STESSI 8 K-fold - stesso dato usato per scegliere e per riportare quanto va bene, un bias ottimistico (winner's curse) potenzialmente forte quando le combinazioni confrontate sono molte (fino a 52). Il nested separa i due ruoli: 5 fold ESTERNI (`K_OUTER=5`) mai toccati dalla selezione danno la stima onesta; dentro ogni `outer_train` gira un giro INTERNO di selezione (stesso algoritmo di `scegli_lambda.py`, ma con un solo $K$ interno fisso a 8, non lo sweep 3..10) che sceglie $(C^*, lambda^*)$ solo sui dati di quel fold esterno. Il modello finale per ogni fold esterno è un singolo fit QP (nessuna CG incrementale, nessun warm-start) sulle colonne decise dal giro interno, valutato UNA VOLTA su `outer_test`.

== cancer

=== Confronto stimato/onesto e metriche oneste

#align(center)[
  #image("cancer/risultati_nested/bias_mcc_normale.svg", width: 45%)
  #image("cancer/risultati_nested/bias_mcc_sbilanciata.svg", width: 45%)
]

#align(center)[
  #image("cancer/risultati_nested/metriche_normale.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_nested/metriche_sbilanciata.svg", width: 80%)
]

#align(center)[
  #image("cancer/risultati_nested/tempo_normale.svg", width: 45%)
  #image("cancer/risultati_nested/tempo_sbilanciata.svg", width: 45%)
]

== churn

#align(center)[
  #image("churn/risultati_nested/bias_mcc_normale.svg", width: 45%)
  #image("churn/risultati_nested/bias_mcc_sbilanciata.svg", width: 45%)
]

#align(center)[
  #image("churn/risultati_nested/metriche_normale.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_nested/metriche_sbilanciata.svg", width: 80%)
]

#align(center)[
  #image("churn/risultati_nested/tempo_normale.svg", width: 45%)
  #image("churn/risultati_nested/tempo_sbilanciata.svg", width: 45%)
]

== german

#align(center)[
  #image("german/risultati_nested/bias_mcc_normale.svg", width: 45%)
  #image("german/risultati_nested/bias_mcc_sbilanciata.svg", width: 45%)
]

#align(center)[
  #image("german/risultati_nested/metriche_normale.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_nested/metriche_sbilanciata.svg", width: 80%)
]

#align(center)[
  #image("german/risultati_nested/tempo_normale.svg", width: 45%)
  #image("german/risultati_nested/tempo_sbilanciata.svg", width: 45%)
]

== ionosphere

#align(center)[
  #image("ionosphere/risultati_nested/bias_mcc_normale.svg", width: 45%)
  #image("ionosphere/risultati_nested/bias_mcc_sbilanciata.svg", width: 45%)
]

#align(center)[
  #image("ionosphere/risultati_nested/metriche_normale.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_nested/metriche_sbilanciata.svg", width: 80%)
]

#align(center)[
  #image("ionosphere/risultati_nested/tempo_normale.svg", width: 45%)
  #image("ionosphere/risultati_nested/tempo_sbilanciata.svg", width: 45%)
]

== sonar

#align(center)[
  #image("sonar/risultati_nested/bias_mcc_normale.svg", width: 45%)
  #image("sonar/risultati_nested/bias_mcc_sbilanciata.svg", width: 45%)
]

#align(center)[
  #image("sonar/risultati_nested/metriche_normale.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_nested/metriche_sbilanciata.svg", width: 80%)
]

#align(center)[
  #image("sonar/risultati_nested/tempo_normale.svg", width: 45%)
  #image("sonar/risultati_nested/tempo_sbilanciata.svg", width: 45%)
]

= Analisi

== Perche' non un Wilcoxon

Con $K_"OUTER"=5$ punti appaiati, il Wilcoxon signed-rank esatto ha p-value minimo $2 \/ 2^5 = 0.0625$ - già sopra la soglia $alpha=0.05$ PRIMA ancora di applicare Holm-Bonferroni per i confronti multipli. Nessun confronto può mai risultare significativo con soli 5 outer fold: si riporta quindi solo media $plus.minus$ deviazione standard sui 5 fold, senza test di ipotesi.

== MCC stimato (in-sample) contro MCC onesto (nested)

#align(center)[
  #table(
    columns: 6,
    align: left,
    [*dataset*], [*variante*], [*MCC stimato (07)*], [*MCC onesto (08)*], [*MCC SVC_KT onesto*], [*esito*],
    [cancer], [normale], [0.905], [$0.900 plus.minus 0.026$], [$0.660 plus.minus 0.052$], [confermato],
    [cancer], [sbilanciata], [0.900], [$0.904 plus.minus 0.032$], [$0.660 plus.minus 0.052$], [confermato],
    [churn], [normale], [0.632 (fallback)], [$0.598 plus.minus 0.035$], [$0.617 plus.minus 0.045$], [*ribaltato*],
    [churn], [sbilanciata], [0.622 (fallback)], [$0.617 plus.minus 0.021$], [$0.603 plus.minus 0.044$], [confermato (margine ridotto)],
    [german], [normale], [0.457], [$0.353 plus.minus 0.088$], [$0.282 plus.minus 0.093$], [confermato (ridimensionato)],
    [german], [sbilanciata], [0.471], [$0.336 plus.minus 0.101$], [$0.165 plus.minus 0.088$], [confermato (ridimensionato)],
    [ionosphere], [normale], [0.745], [$0.701 plus.minus 0.097$], [$0.667 plus.minus 0.140$], [confermato (margine ridotto)],
    [ionosphere], [sbilanciata], [0.755], [$0.660 plus.minus 0.080$], [$0.674 plus.minus 0.135$], [*ribaltato*],
    [sonar], [normale], [0.574], [$0.609 plus.minus 0.119$], [$0.503 plus.minus 0.127$], [confermato],
    [sonar], [sbilanciata], [0.574], [$0.625 plus.minus 0.133$], [$0.503 plus.minus 0.127$], [confermato],
  )
]

*cancer e sonar*: il vantaggio della SVM è così ampio e robusto che il nested lo lascia sostanzialmente invariato (cancer) o addirittura più alto (sonar, ma con deviazione standard grande - $0.12$-$0.13$ su MCC - quindi la differenza col dato in-sample è compatibile con rumore statistico più che con un guadagno reale). In nessuno dei due casi c'è un problema di winner's curse rilevante: la SVM domina abbastanza chiaramente da restare avanti anche sui fold esterni mai visti dalla selezione.

*german*: qui il winner's curse è visibile e quantificabile - il MCC scende di $0.10$-$0.13$ punti passando dalla stima in-sample al nested, in entrambe le varianti. La SVM resta comunque nettamente avanti a SVC_KT anche onestamente (mai un'inversione), ma il divario riportato in 07 era gonfiato.

*churn (normale) e ionosphere (sbilanciata)*: qui il nested *ribalta* la conclusione - la combinazione scelta come "vincente" in 07 (con o senza fallback) non batte più SVC_KT quando valutata su dati mai visti dalla selezione: SVC_KT onesto ha un MCC medio più alto (churn normale) o comparabile (ionosphere sbilanciata, entro l'incertezza). Sono esattamente i due casi in cui il numero di 07 andava preso con più cautela - churn perché già in fallback (nessuna combinazione batteva SVC_KT su tutte le metriche insieme), ionosphere sbilanciata perché tra le combinazioni con meno sopravvissute (5 su 52) e quindi più esposta al fenomeno.

== Stabilità della selezione tra i fold esterni

#align(center)[
  #table(
    columns: 4,
    align: left,
    [*dataset*], [*variante*], [*(C, lambda) per outer fold*], [*n. colonne selezionate per outer fold*],
    [cancer], [normale], [(1000,3) x4, (316,2) x1], [1, 0, 0, 0, 0],
    [cancer], [sbilanciata], [(1000,3) x3, (316,3), (1000,2)], [1, 0, 0, 0, 0],
    [churn], [normale], [(1000,2), (0.01,0), (1000,3), (0.003,0), (1000,1)], [16, 11, 14, 16, 16],
    [churn], [sbilanciata], [(316,3), (1000,2), (1000,1) x2, (1000,3)], [14, 15, 18, 20, 16],
    [german], [normale], [(0.316,3), (0.032,3) x2, (10,3), (0.003,3)], [30, 35, 42, 41, 31],
    [german], [sbilanciata], [(1000,3) x2, (1,3), (0.1,3), (10,3)], [32, 39, 39, 43, 33],
    [ionosphere], [normale], [(1000,3), (100,3), (1,3), (3.16,2), (3.16,3)], [0, 1, 23, 25, 8],
    [ionosphere], [sbilanciata], [(10,3) x2, (1,3), (0.316,3), (3.16,3)], [5, 17, 15, 17, 6],
    [sonar], [normale], [(316,3), (1000,3) x2, (31.6,3), (1000,3)], [2, 180, 170, 15, 139],
    [sonar], [sbilanciata], [(100,3), (1000,3) x3, (31.6,3)], [2, 168, 173, 8, 140],
  )
]

$lambda$ è quasi sempre $3$ (il tetto della griglia, coerente con 07) tranne che su `churn`, dove il giro interno non trova mai una combinazione che sopravviva alla soglia (fallback su tutti e 5 gli outer fold) e quindi oscilla parecchio ($lambda in {0,1,2,3}$ a seconda del fold). $C$ è invece molto meno stabile ovunque tranne `cancer` e `sonar` (quasi sempre al valore massimo $1000$) - su `german` varia di quasi 6 ordini di grandezza tra un fold e l'altro, segno che con questo dataset molte $C$ diverse sono pressoché equivalenti in prestazioni (coerente con "quasi tutte le combinazioni sopravvivono" già visto in 07).

Il numero di colonne selezionate è stabile e basso su `cancer` (0-1, il dataset dove bastano pochissime feature quadratiche) e ragionevole su `ionosphere`/`german`, ma estremamente variabile su `sonar` (da 2 a 180 colonne su un pool di 1830) e `churn` (11-20 su un pool di 91). Il caso più anomalo è `sonar`, fold 1: solo 2 colonne selezionate contro le 139-180 degli altri 4 fold, con $C$ appena più basso (316 invece di 1000) - non spiega da solo un salto così grande, e va probabilmente ricondotto al budget di tempo (`TASK_TIME_BUDGET["sonar"]=900s` per l'intero giro interno di selezione, condiviso tra 52 combinazioni $C times lambda$ per variante): su un pool così grande la CG di alcune combinazioni può non arrivare a convergenza entro il budget assegnato, fermandosi presto con poche colonne. Da verificare in un giro successivo se questo dataset merita un budget maggiore o un limite sul numero di colonne più esplicito, indipendente dal tempo.

== Conclusione

La nested CV conferma il messaggio principale delle iterazioni precedenti - la SVM incrementale batte SVC_KT - per 3 dataset su 5 (`cancer`, `german`, `sonar`, entrambe le varianti), con margini più piccoli di quanto suggerito dalla stima in-sample di 07 ma comunque netti. Per `churn` (variante normale) e `ionosphere` (variante sbilanciata) il confronto onesto NON conferma un vantaggio della SVM: va riportato in tesi come tale, non nascosto dietro il numero (più favorevole) di 07 - è esattamente il tipo di esito che la nested CV serve a scoprire.
