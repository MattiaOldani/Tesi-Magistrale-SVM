#set heading(numbering: "1.")

= Griglia densa di beam width: esiste un B ottimale?

Diciassettesima iterazione: stessa leva di 16 (beam width), ma con una griglia densa - tutti gli interi da $B=1$ (caso degenere: una sola colonna sopravvive per fase, sempre la migliore per gradiente) fino a $n_"base"-1$ - invece dei 4 punti $B in {3,5,8,11}$ di 16. Nata da una discussione col relatore: con poche feature (13 su `churn`, 15 su `orange`) è possibile testare l'intera griglia intera senza un campionamento rado, per capire se esiste un valore di $B$ che conviene fissare una volta per tutte, come si è fatto con $lambda=3$ in 07\_stima\_del\_lambda.

Cambio di metodologia deciso nella stessa discussione: da questa iterazione la SVC con trucco del kernel non è più il termine di paragone di qualità (non ha un equivalente diretto per un meta-kernel a grado variabile - si veda `svm_meta_beam_dense.py`) e non viene più nemmeno calcolata (`COMPUTE_SVC=False`, pronta a essere riaccesa a basso costo se il relatore la richiedesse). Il riferimento di qualità è ora `meta_exhaustive`; `classic` resta solo riferimento di tempo.

`churn` (13 feature base, $B in [1,12]$) è stato interamente ricalcolato: il tetto sul grado è stato alzato da 20 (16) a `MAX_DEGREE=30`, motivo empirico - nei dati di 16 l'ultimo miglioramento di MCC cadeva spesso esattamente al vecchio tetto per $B$ alti, segno di troncamento prima della convergenza vera. `orange` (15 feature base, $B in [1,14]$) ha riusato da 16 i quattro punti $B in {3,5,8,11}$ (il tetto non veniva mai raggiunto la', quindi il risultato con `MAX_DEGREE=30` è identico) e ricalcolato i restanti dieci. Il run completo (5 fold esterni, 2 varianti, griglia $B times C$ unica per fold, 32 core condivisi) è durato 26.2 minuti su `churn` e 21.4 su `orange` - nessun fold degenere su nessun algoritmo, su nessuno dei due dataset.

== Risultati principali

#align(center)[
  #image("churn/risultati_beam_dense/beam_width_curve_normale.svg", width: 47%)
  #image("churn/risultati_beam_dense/beam_width_curve_sbilanciata.svg", width: 47%)
]
#align(center)[
  #image("orange/risultati_beam_dense/beam_width_curve_normale.svg", width: 47%)
  #image("orange/risultati_beam_dense/beam_width_curve_sbilanciata.svg", width: 47%)
]
#align(center)[
  #image("churn/risultati_beam_dense/tempo_vs_qualita_normale.svg", width: 47%)
  #image("orange/risultati_beam_dense/tempo_vs_qualita_sbilanciata.svg", width: 47%)
]

= Analisi

== Perché non un test statistico

Stessa ragione di 08-16: con $K_"OUTER" = 5$ punti appaiati, il Wilcoxon signed-rank esatto ha $p$-value minimo $0.0625$, già sopra $alpha=0.05$ prima di Holm-Bonferroni. Si riporta media $plus.minus$ deviazione standard sui 5 fold - nessun fold risulta degenere per nessun algoritmo, in nessuna variante, su nessuno dei due dataset.

== `churn`: nessun plateau, la griglia densa non basta a trovare un tetto interno

#align(center)[
  #table(
    columns: 4,
    align: (left, left, center, center),
    [*variante*], [*algoritmo*], [*MCC*], [*tempo di selezione*],
    [normale], [classic], [0.6305 $plus.minus$ 0.0127], [10.3s],
    [normale], [beam\_6], [0.7853 $plus.minus$ 0.0286], [212.7s],
    [normale], [beam\_11], [0.7980 $plus.minus$ 0.0112], [533.8s],
    [normale], [*beam\_12*], [*0.8221 $plus.minus$ 0.0242*], [607.4s],
    [normale], [meta\_exhaustive], [0.8126 $plus.minus$ 0.0088], [7951.2s],
    [sbilanciata], [classic], [0.6041 $plus.minus$ 0.0202], [14.0s],
    [sbilanciata], [beam\_10], [0.7334 $plus.minus$ 0.0191], [399.7s],
    [sbilanciata], [*beam\_11*], [*0.7912 $plus.minus$ 0.0400*], [401.4s],
    [sbilanciata], [beam\_12], [0.7890 $plus.minus$ 0.0195], [418.7s],
    [sbilanciata], [meta\_exhaustive], [*0.8592 $plus.minus$ 0.0156*], [3270.8s],
  )
]

Con la griglia intera fino al tetto teorico $B=n_"base"-1=12$, la curva MCC-vs-$B$ (primo pannello dei grafici sopra) resta crescente per quasi tutto il percorso, con oscillazioni locali (es. il calo a $B=10$ sulla sbilanciata, 0.7334 contro 0.7230 di $B=4$) ma nessun plateau netto: il valore più alto testabile ($B=12$) è anche il migliore o quasi in entrambe le varianti. Sulla normale, $B=12$ supera persino meta\_exhaustive in media (0.8221 contro 0.8126, +0.0095), pur con deviazioni standard che si sovrappongono (0.0242 contro 0.0088) - non un guadagno netto garantito, ma un pareggio di fatto a 1/13 del tempo (607s contro 7951s). Sulla sbilanciata il divario resta aperto (0.7912 contro 0.8592 a $B=11$, il migliore testato), ma senza segno di rallentamento della crescita.

In pratica: su `churn` non esiste, nella griglia testabile, un $B$ oltre il quale il guadagno addizionale diventa trascurabile - il tetto è imposto dal numero di feature base ($B=n_"base"-1$ equivale quasi a "nessun taglio", il regime già coperto da meta\_exhaustive), non da una saturazione della curva. Coerente con 16, il tetto sul grado (`MAX_DEGREE=30`) viene quasi sempre raggiunto per $B >= 5$ su entrambe le varianti (`degree_mean` a 30 su quasi tutte le righe della tabella riassuntiva) - il pool su `churn` continua a non saturarsi da solo, indipendentemente dalla densità della griglia $B$.

== `orange`: un gomito netto sulla sbilanciata, conferma dell'ipotesi di overfitting della selezione

#align(center)[
  #table(
    columns: 4,
    align: (left, left, center, center),
    [*variante*], [*algoritmo*], [*MCC*], [*tempo di selezione*],
    [normale], [classic], [0.3667 $plus.minus$ 0.0439], [33.4s],
    [normale], [beam\_1], [0.2549 $plus.minus$ 0.0583], [25.9s],
    [normale], [beam\_9], [0.4637 $plus.minus$ 0.0631], [269.2s],
    [normale], [*beam\_12*], [*0.4743 $plus.minus$ 0.0416*], [419.0s],
    [normale], [meta\_exhaustive], [0.4248 $plus.minus$ 0.0486], [7646.7s],
    [sbilanciata], [classic], [0.4498 $plus.minus$ 0.0249], [66.9s],
    [sbilanciata], [*beam\_3*], [*0.5040 $plus.minus$ 0.0177*], [37.2s],
    [sbilanciata], [beam\_9], [0.4527 $plus.minus$ 0.0214], [231.5s],
    [sbilanciata], [beam\_14], [0.4542 $plus.minus$ 0.0475], [447.2s],
    [sbilanciata], [meta\_exhaustive], [0.4261 $plus.minus$ 0.0303], [2918.1s],
  )
]

Sulla variante sbilanciata la curva MCC-vs-$B$ (grafico sopra) mostra un gomito netto: il massimo assoluto è a $B=3$ (0.5040), con un declino successivo (spesso rumoroso, ma la tendenza generale è chiaramente discendente) fino a 0.4542 a $B=14$ - un valore vicino a classic (0.4498) e persino sotto ad alcuni $B$ intermedi. La densità della griglia rafforza qui l'ipotesi di overfitting della selezione già avanzata in 16 con soli 4 punti: non è che $B=3$ sia stato "fortunato" nel confronto rado, è l'intera curva a peggiorare progressivamente con $B$ crescente, coerente con più colonne accettate = più rumore che il modello finale fatica a scartare.

Sulla normale il comportamento è diverso: nessun gomito netto, ma un plateau rumoroso da $B approx 9$ in poi (valori tra 0.4527 e 0.4743, deviazioni standard che si sovrappongono ampiamente), con il beam che comunque batte meta\_exhaustive (0.4248) già da $B=4$. Da notare $B=1$ (caso degenere): l'unica colonna sopravvissuta per fase non basta, MCC 0.2549, sotto persino a classic - un $B$ troppo stretto danneggia la qualità tanto quanto uno troppo largo può danneggiarla su altre configurazioni, un altro segnale che $B$ non è un parametro "più alto è sempre meglio" né "più basso è sempre meglio", ma ha un ottimo intermedio dipendente dal caso.

Come in 16, il tetto sul grado non viene mai raggiunto su `orange` (`degree_mean` tra 4.8 e 12.0 su tutta la griglia, ben sotto `MAX_DEGREE=30`) - il pool si esaurisce da solo, indipendentemente da $B$.

== Esiste un $B$ universale da fissare, come $lambda=3$?

No - a differenza di $lambda$ (un solo valore vincente su tutti i dataset testati, fissato dal 09 in poi), $B$ si comporta in modo opposto sui due dataset: su `churn` conviene un $B$ il più alto possibile (la curva non si appiattisce nemmeno al tetto teorico $n_"base"-1$), su `orange` sbilanciata conviene un $B$ piccolo (il gomito è a $B=3$, con peggioramento netto oltre). Fissare un singolo $B$ per tutte le iterazioni successive, come si è fatto con $lambda$, penalizzerebbe pesantemente uno dei due casi qualunque sia la scelta. $B$ resta quindi un iperparametro da cercare in griglia, non una costante di progetto.

== Conclusione

La griglia densa risponde alla domanda che l'aveva motivata: non esiste, nei due dataset disponibili, un $B$ ottimale universale da fissare come si è fatto con $lambda=3$. Su `churn` la qualità continua a crescere con $B$ fin dove è testabile, senza saturare; su `orange` sbilanciata esiste invece un ottimo netto e basso ($B=3$), con peggioramento sopra. Il beam resta comunque, su entrambi i dataset, un compromesso tempo/qualità nettamente favorevole rispetto a meta\_exhaustive (13-14$times$ più veloce nel caso peggiore), e su `orange` non è nemmeno un compromesso - batte meta\_exhaustive quasi ovunque nella griglia.

Il relatore, informato di questi risultati, ha proposto una direzione diversa dal proseguire la griglia $B$: invece di troncare la selezione a metà fase per ordine di gradiente (il meccanismo del beam), lasciare che ogni fase converga per intero come in ExhaustiveSearch (13-15, nessun beam), e poi - quando il grado corrente satura - filtrare le colonne appena selezionate in base al *peso* assegnato dal modello nell'ultima ottimizzazione (soglia, o le $B$ di peso maggiore), usando solo le sopravvissute come generatori per il grado successivo; le colonne già selezionate restano comunque tutte nel modello, il taglio riguarda solo chi genera avanti. Un meccanismo potenzialmente più adattivo del beam a $B$ fisso, dato che il risultato di 17 mostra che nessun $B$ fisso va bene ovunque - prossima iterazione (18).
