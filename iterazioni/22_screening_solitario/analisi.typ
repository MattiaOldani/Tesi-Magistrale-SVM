#set heading(numbering: "1.")

= Screening pre-Gurobi testato da solo

Ventiduesima iterazione: lo screening pre-Gurobi (introdotta in 20, dove era sempre sommato a beam o a filtro sul peso) testato per la prima volta DA SOLO, sopra ExhaustiveSearch pura (nessun beam_width, nessun filtro sul peso dopo la fase - identico a 15/17-senza-beam). Tre regole (variance, correlation, redundancy), ciascuna applicata a ogni fase prima del ciclo di selezione greedy, con un taglio percentile (mai una soglia assoluta) sul pool candidato.

*Nota metodologica - griglia percentili tagliata dopo audit del run reale*: la griglia iniziale copriva 9 percentili (0.1-0.9). Durante il run su `churn` è emerso che i percentili deboli (0.6-0.9, che tagliano poco o nulla del pool) fanno esplodere il costo per job in modo esponenziale - alcuni job ancora in corso dopo 8+ ore, senza convergere. Il problema non è la percentuale in sé ma il fatto che, a differenza del beam (che impone un tetto ASSOLUTO al pool per fase), lo screening taglia una FRAZIONE di un pool che può crescere senza controllo: se il pool cresce, la frazione tenuta cresce con lui, e niente ferma la spirale prima del cap di grado. I percentili 0.6-0.9 sono stati quindi rimossi dalla griglia (restano 0.1-0.5); il punto va rimesso in griglia in fase di assemblaggio finale se servisse confrontarlo di nuovo.

*Nota metodologica - cap di grado riportato a 10*: per lo stesso motivo, anche con la griglia ridotta (0.1-0.5) alcune combinazioni (regola correlation, C basso, percentile 0.3-0.5) mostravano crescita esponenziale del costo, fino a 8+ ore senza mai raggiungere il cap di grado ereditato dal beam (`MAX_DEGREE=30`). Il cap è stato riportato a 10 - lo stesso valore usato in 15 (meta_exhaustive, ExhaustiveSearch pura senza beam), scelto lì per lo stesso identico motivo: senza un meccanismo che limiti il pool per fase (il beam ce l'ha, lo screening no), un cap alto non è sicuro. Il cap più basso è un taglio esplicito di costo, non un vincolo teorico: i combo che convergerebbero comunque a poche colonne (crescita lineare, es. `variance`) perdono un po' di colonne raggiungibili a grado 10-30 in pochi secondi; i combo instabili (crescita esponenziale) vengono invece fermati prima che esplodano. Anche questo va segnalato in fase di assemblaggio: se si sceglie di adottare lo screening nella macchina finale, il cap di grado potrebbe tornare a un valore più alto se combinato con un meccanismo che limiti il pool (es. beam).

= Risultati principali

#align(center)[
  #image("churn/risultati_screening_solitario/matched_normale.svg", width: 100%)
]
#align(center)[
  #image("churn/risultati_screening_solitario/matched_sbilanciata.svg", width: 100%)
]
#align(center)[
  #image("orange/risultati_screening_solitario/matched_normale.svg", width: 100%)
]
#align(center)[
  #image("orange/risultati_screening_solitario/matched_sbilanciata.svg", width: 100%)
]

= Analisi

== La regola correlation domina nettamente le altre due

#align(center)[
  #table(
    columns: 4,
    align: (left, left, center, center),
    [*dataset*], [*variante*], [*vittorie correlation*], [*vittorie variance / redundancy*],
    [churn], [normale], [4/5], [1/5 variance, 0/5 redundancy],
    [churn], [sbilanciata], [4/5], [0/5 variance, 1/5 redundancy],
    [orange], [normale], [5/5], [0/5 entrambe],
    [orange], [sbilanciata], [5/5], [0/5 entrambe],
  )
]

Su 20 confronti (5 percentili x 4 combinazioni dataset/variante), `correlation` vince 18 volte su 20 - un dominio quasi totale. Confermato lo scetticismo iniziale su `variance`/`redundancy` (segnale univariato debole/di diversità, non legato direttamente alla label) e conferma che il segnale diretto con la label (già vincitore netto in 20, dove screening era sommato a beam/filtro) resta il più forte anche isolato.

== Screening da solo, senza beam né filtro, è quasi sempre competitivo con meta_exhaustive - e molto più veloce

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*dataset*], [*variante*], [*miglior screening (correlation)*], [*meta_exhaustive*], [*speedup*],
    [churn], [normale], [percentile 0.5, MCC=0.8026, t=481s], [MCC=*0.8126*, t=7951s], [16.5x],
    [churn], [sbilanciata], [percentile 0.5, MCC=0.8462, t=897s], [MCC=*0.8592*, t=3271s], [3.6x],
    [orange], [normale], [percentile 0.5, MCC=*0.4519*, t=343s], [MCC=0.4248, t=7647s], [22.3x],
    [orange], [sbilanciata], [percentile 0.2, MCC=*0.4987*, t=75s], [MCC=0.4261, t=2918s], [38.9x],
  )
]

Su `orange` lo screening isolato non solo è drasticamente più veloce (fino a 38.9x su sbilanciata) ma batte anche la qualità di meta_exhaustive, in entrambe le varianti - il taglio percentile guidato dalla correlazione con la label sembra fare da regolarizzatore utile, non solo da acceleratore. Su `churn` meta_exhaustive resta leggermente superiore in MCC (+0.010 normale, +0.013 sbilanciata), ma la differenza è minima a fronte di uno speedup di 3.6-16.5x - un compromesso quasi sempre favorevole allo screening, specialmente vista la semplicità del meccanismo (nessun beam, nessun filtro, solo un taglio a monte del pool).

== Il percentile migliore non è sempre lo stesso

Su 3 combinazioni su 4 il percentile vincente per `correlation` è 0.5 (il meno aggressivo della griglia ridotta), ma su `orange` sbilanciata vince invece 0.2 (screening molto più aggressivo, MCC=0.4987 contro 0.4781 di 0.5) - lo stesso pattern di non-monotonicità già visto per il beam width in 17/21: un taglio più aggressivo non è mai garantito essere peggiore, va scelto per nested CV come già fatto qui, non fissato a priori.

= Conclusione

Lo screening pre-Gurobi, testato per la prima volta in isolamento (senza beam né filtro), si conferma una leva solida e a basso costo implementativo: batte meta_exhaustive in qualità su `orange` (entrambe le varianti) e resta a pochi punti di MCC di distanza su `churn`, sempre con speedup tra 3.6x e 38.9x. La regola `correlation` domina nettamente le altre due (18/20 confronti), confermando quanto già osservato quando lo screening era sommato a beam/filtro in 20. Il percorso per arrivare a questo risultato ha richiesto due correzioni di costo (taglio percentili deboli, cap di grado riportato al valore sicuro di 15) - entrambe documentate per essere riconsiderate in fase di assemblaggio finale, quando lo screening potrebbe essere combinato con un meccanismo che limiti il pool (beam) e renda di nuovo sicuro un cap di grado più alto.
