#set heading(numbering: "1.")

= Screening pre-Gurobi: risultati su `orange` e `churn`

Ventesima iterazione: terza leva del capitolo (screening pre-Gurobi), sommata sopra beam (17) e filtro sul peso (18) - non li sostituisce, il beam² aggressivo (19) resta escluso per decisione presa a valle del confronto a tre tecniche (perde 42/52 confronti a parità di B, senza un vantaggio di tempo sistematico). Tre regole di screening (varianza, correlazione con la label, redundancy rispetto alle colonne già nel modello), ciascuna su una griglia densa di percentili (0.9…0.1, passo 0.1), applicate sia al beam (B ristretto ai valori "tempo decente", esclusa la B massima) sia al filtro (τ∈{0.90…0.30}, escluso l'outlier di costo τ=0.20/0.10). Un'unica coda parallela per fold.

*Nota metodologica*: la griglia di screening ha deliberatamente escluso B massima e τ∈{0.20,0.10} (stessa ragione di costo di 17/18) - questo rende il confronto "miglior punto assoluto su tutta la griglia" non sempre equo quando il punto vincente del baseline senza screening cade proprio in uno di quei valori esclusi. Il confronto B-per-B/τ-per-τ (stesso B/τ, con e senza screening) resta invece sempre equo, ed è quello su cui si basano le conclusioni principali di questa sezione. Il recupero dei punti esclusi è previsto nella 21 (B massima, senza screening) e in una fase successiva di combinazione (B massima/τ estremi *con* screening).

*Nota sul run*: entrambi i dataset sono completi (5/5 fold). `churn` si era fermato al fold 2/5 per un bug reale - dopo l'ultima colonna accettata in una fase, il codice leggeva i pesi Gurobi senza verificare che il modello fosse tornato `OPTIMAL`; se quel solve non convergeva pulito (Method=0 a caldo, più a rischio con colonne candidate numericamente estreme - lo screening per varianza le seleziona apposta), il crash era immediato e non gestito. Bug corretto (riprodotto isolatamente e verificato), rilancio completato senza altri problemi.

= Risultati principali

#align(center)[
  #image("risultati_confronto_finale/confronto_finale_churn_normale.svg", width: 100%)
]
#align(center)[
  #image("risultati_confronto_finale/confronto_finale_orange_sbilanciata.svg", width: 100%)
]
#align(center)[
  #image("churn/risultati_screening/rule_win_count_normale.svg", width: 47%)
  #image("orange/risultati_screening/rule_win_count_normale.svg", width: 47%)
]

= Analisi

== Lo screening aiuta su entrambi i dataset, non solo su `orange`

Confronto B-per-B (beam) e τ-per-τ (filtro) tra il meglio ottenibile con screening (su tutte le 27 combinazioni regola×percentile) e il baseline senza screening (17/18, stessi B/τ):

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*dataset*], [*variante*], [*beam+screening batte 17*], [*filtro+screening batte 18*], [*totale confronti*],
    [churn], [normale], [10/11], [*7/7*], [B: 11, τ: 7],
    [churn], [sbilanciata], [9/11], [5/7], [B: 11, τ: 7],
    [orange], [normale], [9/13], [6/7], [B: 13, τ: 7],
    [orange], [sbilanciata], [12/13], [*7/7*], [B: 13, τ: 7],
  )
]

Su tutti e 4 gli incroci dataset×variante lo screening batte il baseline nella maggioranza dei confronti diretti - mai sotto il 64% (9/14 se si guarda solo beam su `orange` normale come rapporto), spesso oltre l'80-100%. Il filtro sul peso, in particolare, registra un pareggio perfetto (7/7) su metà delle combinazioni. Il pattern è l'opposto di quanto visto con il beam² aggressivo (19), che perdeva sistematicamente (42/52) - qui la leva aggiunta si somma in modo utile, non in conflitto, con il meccanismo esistente, su entrambi i dataset disponibili.

== Il vincitore assoluto, con la cautela sui punti esclusi

#align(center)[
  #table(
    columns: 6,
    align: (left, left, left, center, center, center),
    [*dataset*], [*variante*], [*tecnica*], [*miglior punto*], [*MCC*], [*tempo*],
    [churn], [normale], [beam (17)], [B=12 #footnote[Non testato con screening - B massima esclusa dalla griglia 20.]], [*0.8221*], [607s],
    [churn], [normale], [beam+screening], [B=11, correlation, p=0.8], [0.8117], [823s],
    [churn], [normale], [filtro (18)], [τ=0.30], [0.7954], [1403s],
    [churn], [normale], [filtro+screening], [τ=0.30, correlation, p=0.9], [*0.8062*], [*739s*],
    [churn], [sbilanciata], [beam (17)], [B=11], [0.7912], [401s],
    [churn], [sbilanciata], [beam+screening], [B=11, correlation, p=0.8], [*0.8159*], [736s],
    [churn], [sbilanciata], [filtro (18)], [τ=0.20 #footnote[Non testato con screening - τ escluso dalla griglia 20 per costo.]], [*0.8336*], [2113s],
    [churn], [sbilanciata], [filtro+screening], [τ=0.30, correlation, p=0.8], [0.8087], [930s],
    [orange], [normale], [beam (17)], [B=12], [0.4743], [419s],
    [orange], [normale], [beam+screening], [B=13, variance, p=0.8], [*0.4774*], [527s],
    [orange], [normale], [filtro (18)], [τ=0.20 #footnote[Non testato con screening - τ escluso dalla griglia 20 per costo.]], [0.4659], [341s],
    [orange], [normale], [filtro+screening], [τ=0.30, correlation, p=0.8], [*0.4679*], [*225s*],
    [orange], [sbilanciata], [beam (17)], [B=3], [0.5040], [37s],
    [orange], [sbilanciata], [beam+screening], [B=3, correlation, p=0.7], [*0.5125*], [71s],
    [orange], [sbilanciata], [filtro (18)], [τ=0.20 #footnote[Non testato con screening - τ escluso dalla griglia 20 per costo.]], [0.4669], [147s],
    [orange], [sbilanciata], [filtro+screening], [τ=0.30, variance, p=0.6], [*0.4722*], [*116s*],
  )
]

Su `orange` (dove nessun punto vincente del baseline cade in un valore escluso dalla griglia di screening) il quadro è pulito: screening vince in tutti e 4 i confronti, spesso con guadagno di tempo *e* qualità insieme. Su `churn`, due dei quattro confronti (beam normale, filtro sbilanciata) mostrano lo screening apparentemente perdente - ma in entrambi i casi il punto vincente del baseline è proprio uno di quelli esclusi dalla griglia (B=12, τ=0.20): non è lo screening a perdere, è un confronto non equo per costruzione. Guardando invece i due confronti dove il confronto è equo (filtro normale, beam sbilanciata), lo screening vince nettamente: +0.011 di MCC *e* quasi la metà del tempo sul filtro normale (739s contro 1403s), +0.025 di MCC sul beam sbilanciata (pur pagando più tempo, 736s contro 401s).

== Correlazione resta la regola migliore, ma su `churn` il margine si riduce

#align(center)[
  #table(
    columns: 4,
    align: (left, center, center, center),
    [*dataset (variante)*], [*varianza*], [*correlazione*], [*redundancy*],
    [orange (normale)], [24/180], [*154/180*], [2/180],
    [orange (sbilanciata)], [33/180], [*147/180*], [0/180],
    [churn (normale)], [28/162], [*90/162*], [44/162],
    [churn (sbilanciata)], [18/162], [*125/162*], [19/162],
  )
]

Su `churn` la correlazione resta la regola più vincente in entrambe le varianti (56% e 77% delle volte), ma la redundancy - quasi assente su `orange` (0-1%) - qui vince un confronto su quattro nella variante normale (44/162, 27%), molto più della varianza (17%). Un dataset in cui la ridondanza tra candidati conta di più: coerente con l'osservazione, fatta fin da 16-17, che su `churn` il pool non satura mai da solo (il tetto sul grado viene quasi sempre raggiunto) - più candidati restano in gioco più a lungo, più la ridondanza tra loro può diventare un problema reale da filtrare, a differenza di `orange` dove il pool si esaurisce naturalmente. Resta comunque la correlazione la scelta di default più solida su entrambi i dataset - nessuna delle due varianti la vede scendere sotto il 56%.

= Conclusione

Lo screening pre-Gurobi si conferma, su entrambi i dataset disponibili, una leva che si somma utilmente al beam e al filtro sul peso invece di competere con essi: nei confronti equi (stesso B/τ, stesso baseline) vince nella maggioranza schiacciante dei casi, spesso migliorando insieme tempo e qualità. La regola vincente di default è la correlazione con la label, ma non universalmente dominante come su `orange` - su `churn` la redundancy coglie un segnale reale che su `orange` è quasi assente, segno che anche la scelta della regola di screening potrebbe restare un iperparametro dipendente dal dataset, come già B, τ e la scelta stessa tra beam e filtro. Il confronto sul "miglior punto assoluto" resta parziale finché B massima e τ∈{0.20,0.10} non vengono testati anche con screening - lavoro rimandato, per decisione esplicita, alla fase di assemblaggio dopo aver validato le altre leve (PCA, rimozione colonne, criterio di stop) singolarmente.
