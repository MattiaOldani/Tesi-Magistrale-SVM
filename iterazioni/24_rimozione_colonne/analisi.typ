#set heading(numbering: "1.")

= Rimozione colonne

Ventiquattresima iterazione: quinta leva del capitolo meta-kernel, prima volta testata da sola (stessa filosofia delle iterazioni 21-25 - vedi roadmap). Diversa dal filtro sul peso (18/20): il filtro esclude una colonna scartata solo come generatrice futura, ma la lascia per sempre nel modello Gurobi; qui la colonna viene rimossa FISICAMENTE dal modello (`model.remove()`), esce dall'obiettivo, dal numero di variabili, dal fit finale.

Tre modalita', mai combinate nella stessa run (stessa convenzione di beam/filtro/screening):
- *fine_fase*: come il filtro-peso, ma con rimozione fisica - a fine fase si valutano solo le colonne aggiunte in QUELLA fase, il pool del grado successivo si costruisce dopo lo sfoltimento.
- *dopo_colonna*: dopo OGNI colonna aggiunta (dentro il ciclo greedy) si rivalutano i pesi di TUTTE le colonne vive, non solo l'ultima - una colonna piu' vecchia puo' scendere sotto soglia quando altre migliori arrivano dopo.
- *fine_run*: nessuna rimozione durante la selezione (identica a `ExhaustiveSearch` pura di 22) - un solo sfoltimento sui pesi finali, prima del fit di valutazione.

Soglia $tau$ relativa (mai assoluta - convenzione di progetto), stessa forma del filtro-peso: sopravvive chi ha $|"peso medio"| >= tau dot "peso massimo"$ tra le colonne valutate in quel controllo. Griglia completa 0.90-0.10 (passo 0.10). `MAX_DEGREE` abbassato da 30 a 10 dopo verifica empirica pre-lancio su `churn` (C=0.1, sbilanciata: `fine_run` a grado 5 aveva gia' 114 colonne vive e 49s di fase, ancora in crescita esponenziale; `dopo_colonna` a $tau=0.10$ - la piu' permissiva - cresceva ANCORA piu' in fretta, segno che la rimozione fisica da sola non basta a limitare il pool quando la soglia e' permissiva).

= Risultati principali

#align(center)[
  #image("churn/risultati_rimozione_colonne/matched_normale.svg", width: 100%)
]
#align(center)[
  #image("churn/risultati_rimozione_colonne/matched_sbilanciata.svg", width: 100%)
]
#align(center)[
  #image("orange/risultati_rimozione_colonne/matched_normale.svg", width: 100%)
]
#align(center)[
  #image("orange/risultati_rimozione_colonne/matched_sbilanciata.svg", width: 100%)
]

= Analisi

== `fine_run` e' la modalita' peggiore su entrambi i dataset, spesso degenere

#align(center)[
  #image("churn/risultati_rimozione_colonne/mode_win_count_normale.svg", width: 48%)
  #image("orange/risultati_rimozione_colonne/mode_win_count_sbilanciata.svg", width: 48%)
]

`fine_run` non vince mai su `churn` (0/9 soglie in entrambe le varianti) e vince una sola volta su `orange` (sbilanciata, 1/9). Alle soglie piu' alte (rimozione piu' aggressiva, $tau>=0.60$-$0.90$) il fit finale fallisce su tutti i 5 fold esterni per diverse combinazioni (MCC medio non definito) - la spiegazione e' quella gia' anticipata nella nota di lancio: senza rimozione durante la ricerca, il pool cresce come `ExhaustiveSearch` pura (crescita esponenziale col grado, gia' documentata in 22/25), e il singolo sfoltimento finale non basta a evitare che la selezione stessa richieda tempi enormi o produca configurazioni che il fit finale non riesce piu' a risolvere entro il limite di tempo. Su `churn` il tempo medio di selezione per `fine_run` arriva a 9328s (normale) e 3861s (sbilanciata) per un singolo punto della griglia - coerente con le 12+ ore osservate per l'intero run di `churn` (tutte le combinazioni mode/soglia/C/lambda, non solo `fine_run`, ma e' la modalita' che pesa di piu').

== `fine_fase` e `dopo_colonna` si dividono la vittoria per consistenza, ma il miglior singolo risultato non e' sempre della stessa modalita'

#align(center)[
  #table(
    columns: 4,
    align: (left, left, center, center),
    [*dataset*], [*variante*], [*fine_fase (win-count)*], [*dopo_colonna (win-count)*],
    [churn], [normale], [9/9], [0/9],
    [churn], [sbilanciata], [8/9], [1/9],
    [orange], [normale], [6/9], [3/9],
    [orange], [sbilanciata], [6/9], [2/9],
  )
]

Per numero di soglie in cui da' l'MCC piu' alto tra le tre modalita', `fine_fase` domina ovunque - specialmente su `churn`, dove `dopo_colonna` non riesce quasi mai a competere (probabilmente perche' rivalutare tutte le colonne vive dopo OGNI aggiunta introduce piu' rumore che segno su un dataset con solo 13 feature base). Il quadro cambia se si guarda solo al MIGLIOR combo assoluto (non alla consistenza) per dataset/variante:

#align(center)[
  #table(
    columns: 6,
    align: (left, left, left, center, center, center),
    [*dataset*], [*variante*], [*miglior combo*], [*MCC*], [*meta_exhaustive*], [*speedup*],
    [churn], [normale], [fine_fase\@$tau$=0.30, t=2928s], [0.704], [MCC=*0.813*, t=7951s], [2.7x],
    [churn], [sbilanciata], [fine_fase\@$tau$=0.40, t=2065s], [0.734], [MCC=*0.859*, t=3271s], [1.6x],
    [orange], [normale], [dopo_colonna\@$tau$=0.30, t=1952s], [*0.456*], [MCC=0.425, t=7647s], [3.9x],
    [orange], [sbilanciata], [dopo_colonna\@$tau$=0.20, t=707s], [*0.502*], [MCC=0.426, t=2918s], [4.1x],
  )
]

Su `churn` nessuna combinazione di rimozione colonne batte `meta_exhaustive` sulla qualita' (perdita di 0.11-0.13 punti di MCC), ma resta comunque sopra il riferimento `classic` a kernel statico (0.631 normale, 0.604 sbilanciata) e porta uno speedup reale (1.6x-2.7x). Su `orange` il quadro si ribalta: il miglior combo (sempre `dopo_colonna`, a soglie meno estreme di `churn`) batte `meta_exhaustive` in entrambe le varianti, con uno speedup molto piu' marcato (3.9x-4.1x) - stesso effetto "regolarizzante" gia' osservato per screening (22) e criterio di stop (25) su questo dataset. Da notare che su `orange` sbilanciata anche il riferimento `classic` (0.450) batte leggermente `meta_exhaustive` (0.426) - segno che questa combinazione dataset/variante e' generalmente instabile per la selezione a grado variabile, non solo per la rimozione colonne.

== La soglia migliore non e' mai agli estremi

Guardando le curve MCC-vs-soglia (`curva_mcc_*.svg` in ogni cartella dataset, non riprodotte qui per brevita'), il picco di `fine_fase` cade sempre in una zona intermedia ($tau$ 0.30-0.50 su `churn`, 0.40-0.60 su `orange`) - soglie troppo alte rimuovono troppo poco per fare la differenza, soglie troppo basse ($tau<=0.10$-0.20) iniziano a scartare colonne davvero utili (crollo netto, fino a MCC=0.0 su `orange` normale a $tau=0.10$). Nessuna soglia estrema (0.90 o 0.10) e' mai risultata la scelta migliore in nessuna delle 4 combinazioni dataset/variante.

= Conclusione

La rimozione colonne, testata in isolamento, si comporta in modo simile a PCA (23): nessun vincitore universale tra le tre modalita', ma un quadro chiaro su quale sia la peggiore (`fine_run`, spesso degenere e la piu' lenta) e su dove si giochi la scelta (soglia intermedia, mai agli estremi). A differenza di PCA, qui c'e' un vincitore di consistenza abbastanza netto (`fine_fase`, quasi sempre la modalita' con piu' vittorie), anche se il singolo miglior risultato assoluto su `orange` viene da `dopo_colonna`. Su `churn` la leva resta indietro rispetto a `meta_exhaustive` ma offre uno speedup concreto restando comunque sopra `classic`; su `orange` batte nettamente `meta_exhaustive` su entrambe le metriche. Va portata in fase di assemblaggio come candidata seria (probabilmente `fine_fase` per consistenza, con eventualmente `dopo_colonna` come alternativa specifica per `orange`), coerente con l'idea gia' abbozzata nella roadmap che la rimozione colonne puo' agire in piu' punti della pipeline.
