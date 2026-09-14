#set heading(numbering: "1.")
#set page(numbering: "1")

= Tre tecniche a confronto: beam denso, beam² aggressivo, filtro sul peso

Tre leve indipendenti, sviluppate in iterazioni separate (17, 18, 19), per contenere il costo del pool di candidati fase su fase senza rinunciare all'accesso a gradi superiori a 2:

- *beam denso* (17): tronca ogni fase non appena $B$ colonne sono state accettate. Pool per fase $n_"base" times B$ (tutta la base $times$ sopravvissuti).
- *filtro sul peso* (18): lascia ogni fase convergere per intero, poi filtra le colonne appena selezionate per peso assoluto relativo (soglia $tau$) prima che generino la fase successiva. Nessun tetto esplicito sulla larghezza per fase.
- *beam² aggressivo* (19): come il beam denso, ma restringe anche il lato base ai soli $B$ generatori di peso piu' alto nel fit lineare di grado 1 (costo aggiuntivo nullo, riusa il solve che `WarmFold` gia' esegue). Pool per fase $<= B^2$.

Tutte e tre sono confrontate sugli stessi due dataset (`churn`, `orange`), stessi 5 fold esterni, entrambe le varianti (normale, sbilanciata), contro `classic` (riferimento di tempo) e `meta_exhaustive` (riferimento di qualita', nessun tetto su alcuna leva).

= Il vincitore, dataset per dataset

#align(center)[
  #table(
    columns: 6,
    align: (left, left, center, center, center, center),
    [*dataset*], [*variante*], [*classic*], [*meta\_exhaustive*], [*vincitore tra le 3 leve*], [*tempo vincitore*],
    [churn], [normale], [0.6305 (10s)], [0.8126 (7951s)], [*beam denso B=12: 0.8221*], [607s],
    [churn], [sbilanciata], [0.6041 (14s)], [*0.8592 (3271s)*], [filtro τ=0.20: 0.8336], [2113s],
    [orange], [normale], [0.3667 (33s)], [0.4248 (7647s)], [*beam² B=14: 0.4890*], [629s],
    [orange], [sbilanciata], [*0.4498 (67s)*], [0.4261 (2918s)], [*beam denso B=3: 0.5040*], [37s],
  )
]

Nessuna delle tre leve vince ovunque - conferma diretta di quanto gia' emerso confrontando beam e filtro in 18: non esiste una tecnica universalmente migliore, ne' un iperparametro universale all'interno di ciascuna. Il beam denso vince 2 combinazioni su 4 (e in un caso, `orange` sbilanciata, con un margine enorme: MCC piu' alto di chiunque altro, incluso `meta_exhaustive`, a soli 37 secondi). Il beam² vince una combinazione, `orange` normale, superando anche `meta_exhaustive`. Il filtro vince una combinazione, `churn` sbilanciata, l'unico caso in cui si avvicina davvero a `meta_exhaustive` (0.8336 contro 0.8592) - ma resta comunque distante, e a un costo maggiore delle due varianti di beam.

Da notare `orange` sbilanciata: `classic` batte persino `meta_exhaustive` (0.4498 contro 0.4261) - il dataset dove la selezione a grado alto puo' fare piu' danno che bene se lasciata senza controllo, e dove infatti il beam piu' aggressivo nel tagliare presto (denso, $B=3$) vince nettamente.

= Tabella completa: tutte le combinazioni, MCC e tempo

Solo i migliori 4 valori per leva (il resto nelle rispettive analisi di iterazione: 17 per il beam denso, 18 per il filtro, 19 per il beam²) - qui l'obiettivo e' il confronto diretto, non la griglia intera.

#text(size: 9pt)[
  #table(
    columns: 5,
    align: (left, left, left, center, center),
    [*dataset (variante)*], [*leva*], [*miglior punto*], [*MCC*], [*tempo*],
    [churn (normale)], [beam denso], [B=12], [*0.8221 ± 0.0242*], [607s],
    [churn (normale)], [filtro], [τ=0.30], [0.7954 ± 0.0165], [1403s],
    [churn (normale)], [beam²], [B=12], [0.7418 ± 0.0514], [364s],
    [churn (sbilanciata)], [filtro], [τ=0.20], [*0.8336 ± 0.0273*], [2113s],
    [churn (sbilanciata)], [beam²], [B=11], [0.7985 ± 0.0456], [837s],
    [churn (sbilanciata)], [beam denso], [B=11], [0.7912 ± 0.0400], [401s],
    [orange (normale)], [beam²], [B=14], [*0.4890 ± 0.0370*], [629s],
    [orange (normale)], [beam denso], [B=12], [0.4743 ± 0.0416], [419s],
    [orange (normale)], [filtro], [τ=0.20], [0.4659 ± 0.0261], [341s],
    [orange (sbilanciata)], [beam denso], [B=3], [*0.5040 ± 0.0177*], [37s],
    [orange (sbilanciata)], [beam²], [B=13], [0.4849 ± 0.0178], [392s],
    [orange (sbilanciata)], [filtro], [τ=0.40], [0.4612 ± 0.0421], [70s],
  )
]

= Beam denso vs beam²: restringere anche i generatori, verdetto

Il beam² nasce con l'obiettivo di abbassare ulteriormente il costo del beam denso (pool $B^2$ invece di $n_"base" times B$), potenzialmente anche migliorando la qualita' (una selezione piu' mirata fin dal grado 1). Confrontando i due meccanismi a parita' di $B$, su tutte le 52 combinazioni dataset-variante-$B$ testate:

#align(center)[
  #table(
    columns: 4,
    align: (left, center, center, center),
    [*dataset (variante)*], [*beam² vince*], [*beam denso vince*], [*su quanti B*],
    [churn (normale)], [0], [12], [12],
    [churn (sbilanciata)], [3], [9], [12],
    [orange (normale)], [1], [13], [14],
    [orange (sbilanciata)], [6], [8], [14],
    [*totale*], [*10*], [*42*], [*52*],
  )
]

Il beam denso vince nella grande maggioranza dei confronti diretti (42/52). L'idea di restringere anche i generatori non e' priva di valore - l'eccezione di `orange` normale a $B$ alto (dove il beam² batte sia il beam denso sia `meta_exhaustive`) mostra che in un regime specifico la restrizione aggiuntiva puo' comportarsi da regolarizzatore utile - ma non e' un miglioramento sistematico: nella maggior parte dei casi, restringere il lato base *prima* di sapere quali generatori serviranno costa piu' qualita' di quanta se ne guadagni in tempo.

= Grafici: tempo vs qualità, le tre leve insieme

#align(center)[
  #image("risultati_confronto_3/confronto_3_churn_normale.svg", width: 90%)
]
#align(center)[
  #image("risultati_confronto_3/confronto_3_churn_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("risultati_confronto_3/confronto_3_orange_normale.svg", width: 90%)
]
#align(center)[
  #image("risultati_confronto_3/confronto_3_orange_sbilanciata.svg", width: 90%)
]

= Conclusione

Tre leve indipendenti, tre vincitori diversi, nessuna dominante: il beam denso resta il punto di riferimento piu' solido (vince 2 combinazioni su 4, incluso il risultato assoluto migliore su `orange` sbilanciata a costo bassissimo), il filtro sul peso resta l'unica leva capace di avvicinarsi davvero a `meta_exhaustive` quando serve piu' grado (`churn` sbilanciata), e il beam² aggressivo, pur non migliorando sistematicamente il beam denso, individua un caso (`orange` normale) in cui supera sia il beam denso sia `meta_exhaustive`. Il quadro complessivo conferma quanto gia' emerso confrontando a coppie (17-18): non esiste un iperparametro universale ne' una tecnica universalmente migliore - la scelta della leva giusta dipende dal dataset e dalla variante, coerentemente con la domanda di fondo del capitolo (individuare le variabili "giuste" per grado) che continua a non avere una risposta unica e valida ovunque.
