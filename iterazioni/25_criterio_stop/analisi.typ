#set heading(numbering: "1.")

= Criterio di stop alternativo al gradiente

Venticinquesima iterazione: un criterio di arresto alternativo a `min(gradient) >= 0` (che resta comunque un vincolo necessario, mai si seleziona una colonna con gradiente non negativo), pensato per fermare la selezione PRIMA della convergenza naturale, sulla base dell'andamento del MCC di validazione interna (già calcolato gratis a ogni round). Motore: ExhaustiveSearch pura, nessun beam/screening/PCA/rimozione - stessa posizione del beam nella pipeline, alternativa non cumulabile con esso. Tre varianti sommate nella stessa coda: `patience` (stop se il MCC non migliora per N round consecutivi, rollback al best round), `miglioramento_minimo` (stop al primo round in cui il miglioramento di MCC scende sotto una soglia assoluta, stesso rollback), `gradiente_quasi_zero` (soglia relativa sul gradiente stesso, criterio preventivo senza rollback).

*Nota metodologica - cap di grado abbassato preventivamente*: a differenza delle altre iterazioni di questa sezione, qui il cap di grado (`MAX_DEGREE`) è stato abbassato da 30 a 10 PRIMA del lancio, non dopo un run reale - questo motore è il più esposto di tutti alla patologia scoperta durante l'audit di 22 (pool che cresce senza limite quando niente lo controlla): zero beam/screening/PCA/rimozione, ed alcuni valori di griglia volutamente permissivi (`patience=55`, `tau=0.50`, `miglioramento_minimo=0.001`) disattivano di fatto lo stop precoce, comportandosi come ExhaustiveSearch pura. Verificato empiricamente con Gurobi vero sui parametri più permissivi di ciascun criterio prima del lancio: nessuno dei combo testati ha mai raggiunto il cap di 10 senza fermarsi prima da solo (worst case osservato 289s) - i criteri contano round per colonna aggiunta, non per grado, quindi il budget si esaurisce comunque in fretta anche ai valori più permissivi. Cap=10 confermato sicuro, nessuna perdita di qualità attesa da questo taglio.

= Risultati principali

#align(center)[
  #image("churn/risultati_criterio_stop/pareto_normale.svg", width: 100%)
]
#align(center)[
  #image("churn/risultati_criterio_stop/pareto_sbilanciata.svg", width: 100%)
]
#align(center)[
  #image("orange/risultati_criterio_stop/pareto_normale.svg", width: 100%)
]
#align(center)[
  #image("orange/risultati_criterio_stop/pareto_sbilanciata.svg", width: 100%)
]

= Analisi

== Patience domina nettamente gli altri due criteri

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*dataset*], [*variante*], [*patience (migliore)*], [*miglioramento_minimo*], [*gradiente_quasi_zero*],
    [churn], [normale], [MCC=*0.8053*], [MCC=0.5476], [MCC=0.6287],
    [churn], [sbilanciata], [MCC=*0.8266*], [MCC=0.5979], [MCC=0.6053],
    [orange], [normale], [MCC=*0.4691*], [MCC=0.1260], [MCC=0.3677],
    [orange], [sbilanciata], [MCC=*0.4853*], [MCC=0.4641], [MCC=0.4549],
  )
]

Su tutti e 4 gli incroci dataset-variante, `patience` batte nettamente gli altri due criteri - il divario più netto su `orange` normale, dove `miglioramento_minimo` crolla a MCC 0.1260 (un collasso quasi totale rispetto a 0.4691 di `patience`). Interessante notare che il parametro migliore di `patience` è quasi sempre il valore più alto della griglia Fibonacci (55 in 2 casi su 4, 34 e 21 negli altri due) - il criterio "vuole" aspettare a lungo prima di arrendersi, coerente con un MCC di validazione spesso rumoroso round per round: una patience bassa rischia di fermarsi su un calo temporaneo, non su una vera stagnazione.

== Anche in isolamento, il criterio di stop è competitivo con meta_exhaustive - e molto più veloce

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*dataset*], [*variante*], [*miglior criterio (patience)*], [*meta_exhaustive*], [*speedup*],
    [churn], [normale], [patience=34, MCC=0.8053, t=265s], [MCC=*0.8126*, t=7951s], [30.0x],
    [churn], [sbilanciata], [patience=55, MCC=0.8266, t=433s], [MCC=*0.8592*, t=3271s], [7.6x],
    [orange], [normale], [patience=55, MCC=*0.4691*, t=1271s], [MCC=0.4248, t=7647s], [6.0x],
    [orange], [sbilanciata], [patience=21, MCC=*0.4853*, t=347s], [MCC=0.4261, t=2918s], [8.4x],
  )
]

Lo schema è lo stesso già visto per lo screening in isolamento (22): su `orange` il criterio di stop non solo è più veloce ma batte anche la qualità di meta_exhaustive in entrambe le varianti (+0.044 e +0.059 di MCC) - fermarsi prima della convergenza naturale sembra avere un effetto regolarizzante, non solo di risparmio tempo. Su `churn` meta_exhaustive resta superiore (-0.007 normale, -0.033 sbilanciata), ma lo speedup (fino a 30x su normale) rende il compromesso quasi sempre favorevole. Rispetto allo screening (22), qui lo speedup su `churn` normale è ancora più marcato (30x contro 16.5x) - un segnale che, su questo dataset, fermarsi prima nel training conta più di tagliare il pool di candidati.

= Conclusione

Il criterio di stop basato sul MCC di validazione, testato in isolamento, conferma lo stesso schema già visto per lo screening pre-Gurobi: competitivo o superiore a `meta_exhaustive` a una frazione del suo costo (6x-30x più veloce), con `patience` che domina nettamente `miglioramento_minimo` e `gradiente_quasi_zero`. Resta da chiarire, in fase di assemblaggio, se questa leva vada preferita al beam o combinata con esso (occupano la stessa posizione concettuale nella pipeline - quando fermare la selezione multi-grado - ma con meccanismi diversi: il beam limita QUANTO tenere per fase, il criterio di stop decide QUANDO fermarsi del tutto).
