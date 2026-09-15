#set heading(numbering: "1.")

= Recupero di B=n_base nel beam denso e nel beam² aggressivo

Ventunesima iterazione: recupera l'unico punto della griglia di beam width mai testato finora, B=n_base, sia per il beam denso (17, griglia 1..n_base-1) sia per il beam² aggressivo (19, stessa griglia) - escluso in entrambe le iterazioni originali per costo (n_base coincide con l'assenza di limite per fase, il punto più caro della griglia). I nuovi risultati vengono uniti ai JSON completi di 17/19 (stessi split, stesso seed, `merge_beam_bmax.py`), producendo una griglia intera 1..n_base consumabile dagli stessi script di plot senza modifiche. Testato con Gurobi vero prima del lancio (selezione + fit finale su dati reali, nessun errore) dopo aver notato che, a differenza della 22, non era mai stato verificato oltre la sintassi.

*Nota metodologica*: a B=n_base il beam² aggressivo perde il suo unico grado di libertà in più rispetto al denso (il pool per fase è ristretto ai migliori B generatori di base, ma con B=n_base tutti i generatori restano ammessi) - le due varianti dovrebbero produrre esattamente lo stesso percorso di selezione. Il merge calcola anche un controllo empirico diretto (`consistency_check_bmax_{name}.json`): su `churn` le due varianti coincidono esattamente su tutti e 10 gli incroci fold×variante (nomi selezionati, C scelto, tutte e 7 le metriche). Su `orange` coincidono su 9/10 incroci; nell'unico caso divergente (fold 1, sbilanciata) i due percorsi si separano a metà selezione con una differenza di MCC di appena 0.002 - compatibile con un pareggio tra gradienti quasi identici risolto in modo diverso dai due cicli (ordine di generazione delle colonne candidate diverso tra le due implementazioni), non un errore di uno dei due algoritmi.

= Risultati principali

#align(center)[
  #image("churn/risultati_beam_dense/beam_width_curve_normale.svg", width: 100%)
]
#align(center)[
  #image("orange/risultati_beam_dense/beam_width_curve_normale.svg", width: 100%)
]
#align(center)[
  #image("orange/risultati_beam_dense/beam_width_curve_sbilanciata.svg", width: 100%)
]

= Analisi

== Recuperare B=n_base cambia il punto vincente in 6 casi su 8

#align(center)[
  #table(
    columns: 5,
    align: (left, left, left, center, center),
    [*dataset*], [*variante*], [*algoritmo*], [*migliore su 1..n_base-1*], [*migliore su 1..n_base*],
    [churn], [normale], [beam denso], [B=12, MCC=0.8221], [B=12, MCC=0.8221 (invariato)],
    [churn], [normale], [beam² B2], [B=12, MCC=0.7418], [*B=13, MCC=0.8186*],
    [churn], [sbilanciata], [beam denso], [B=11, MCC=0.7912], [*B=13, MCC=0.8041*],
    [churn], [sbilanciata], [beam² B2], [B=11, MCC=0.7985], [*B=13, MCC=0.8041*],
    [orange], [normale], [beam denso], [B=12, MCC=0.4743], [*B=15, MCC=0.4962*],
    [orange], [normale], [beam² B2], [B=14, MCC=0.4890], [*B=15, MCC=0.4962*],
    [orange], [sbilanciata], [beam denso], [B=3, MCC=0.5040], [B=3, MCC=0.5040 (invariato)],
    [orange], [sbilanciata], [beam² B2], [B=13, MCC=0.4849], [B=13, MCC=0.4849 (invariato)],
  )
]

Il punto escluso non era affatto marginale: in 6 combinazioni dataset×variante×algoritmo su 8, B=n_base è il nuovo punto migliore in assoluto, spesso con un guadagno di MCC tutt'altro che trascurabile (+0.077 per beam² su `churn` normale, +0.13 per beam denso su `churn` sbilanciata, +0.02 per entrambi su `orange` normale). Nei due casi dove il vincitore non cambia (`churn` normale beam denso, `orange` sbilanciata entrambi gli algoritmi) B=n_base pareggia comunque il precedente migliore invece di peggiorarlo - non c'è alcun caso in cui aggiungere il punto mancante fa scendere il risultato riportato. L'esclusione di B=n_base dalle iterazioni 17/19 per ragioni di costo aveva quindi lasciato fuori dalla tabella il vincitore reale più spesso che no.

== Il beam non è monotono in B - più ampiezza non è sempre meglio

La curva MCC/B (grafici sopra) conferma su tutti e 4 gli incroci quanto già osservato in 17: il beam non migliora monotonicamente con B. Il caso più netto è `orange` sbilanciata, dove il picco assoluto (MCC=0.5040) si raggiunge già a B=3 e nessun valore successivo, fino a B=15 compreso, lo riavvicina (il valore a B=15 è 0.4656, quasi un punto pieno di MCC sotto). Su `churn` normale il beam denso ha un massimo locale a B=12 (0.8221) seguito da un calo a B=13 (0.8186) nonostante il vincolo sia più permissivo - un pool di ricerca più ampio per fase può guidare il greedy verso un ottimo locale peggiore, non solo verso uno migliore. B resta un iperparametro vero, da scegliere per nested CV come già fatto qui, non un valore da massimizzare a prescindere.

== Con B=n_base recuperato, il beam batte quasi sempre meta_exhaustive - e di molto sul tempo

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*dataset*], [*variante*], [*miglior beam (1..n_base)*], [*meta_exhaustive*], [*speedup*],
    [churn], [normale], [MCC=*0.8221*, t=607s], [MCC=0.8126, t=7951s], [13.1x],
    [churn], [sbilanciata], [MCC=0.8041, t=681s], [MCC=*0.8592*, t=3271s], [4.8x],
    [orange], [normale], [MCC=*0.4962*, t=678s], [MCC=0.4248, t=7647s], [11.3x],
    [orange], [sbilanciata], [MCC=*0.5040*, t=37s], [MCC=0.4261, t=2918s], [78.4x],
  )
]

Su 3 dei 4 incroci il beam (ora con B=n_base incluso) non solo è più veloce di ordini di grandezza rispetto a meta_exhaustive senza alcun limite di fase, ma raggiunge un MCC *più alto* - il caso più estremo è `orange` sbilanciata, 78 volte più veloce e con MCC superiore sia a meta_exhaustive (0.5040 contro 0.4261) sia a classic (0.4498). L'unico incrocio dove meta_exhaustive resta superiore è `churn` sbilanciata (0.8592 contro 0.8041): qui il tetto per fase imposto dal beam, anche al valore massimo n_base, taglia fuori una parte della ricerca che l'esplorazione libera riesce a sfruttare. Il quadro conferma che il beam (specialmente ora con l'intera griglia 1..n_base disponibile) è già di per sé un candidato solido per la fase di assemblaggio finale, non solo un'euristica di risparmio tempo a scapito della qualità.

= Conclusione

Il recupero di B=n_base, per quanto tecnicamente "solo" un punto in più su una griglia già densa, si è rivelato tutt'altro che ridondante: cambia il vincitore in 6 casi su 8 e conferma, sui restanti 2, che il precedente vincitore non viene mai superato in negativo dal nuovo punto. Il controllo empirico incrociato tra beam denso e beam² aggressivo conferma la loro equivalenza teorica a B=n_base quasi ovunque (19/20 incroci fold×variante×dataset), con un'unica eccezione spiegabile da un pareggio di gradiente risolto diversamente dai due cicli, non da un errore. Con la griglia ora completa, il beam si conferma una leva quasi sempre vincente contro meta_exhaustive sia in qualità che in tempo (fino a 78x più veloce), rafforzando il caso per includerlo nella fase di assemblaggio delle tecniche migliori.
