#set heading(numbering: "1.")

= Ladder: column generation a fasi di grado

Dodicesima iterazione, nuova regola richiesta dal relatore dopo il collasso di 09/10 e il fix (solo del crash numerico, non del costo) di 11: invece del pool "a valanga" (generatori = base + TUTTE le colonne selezionate finora, ricalcolato per intero a ogni round - crescita quadratica nel numero di round, causa nota dell'esaurimento di RAM di 11 su `ttt`), *Ladder* cambia la generazione del pool:

- grado 2: pool statico base $times$ base, identico alla CG classica - si esplora finche' un candidato ha ancora gradiente medio + $lambda$ volte la deviazione standard negativo, poi la fase si chiude.
- grado $K >= 3$: pool = base $times$ (SOLE le colonne di grado $K-1$ effettivamente selezionate nella fase precedente) - niente prodotti tra due colonne di grado $K-1$ (che darebbero grado $2(K-1)$, un percorso alternativo per lo stesso grado, escluso di proposito). Il pool e' fisso per l'intera fase, costruito una volta sola - gia' di per se' evita la ricostruzione ad ogni round che affliggeva 09/10/11.
- si avanza al grado $K+1$ solo se la fase $K$ ha selezionato almeno una colonna; se una fase non seleziona nulla, la CG si ferma li'.

Il criterio di selezione dentro ogni fase resta `mean_and_std`, invariato. Le colonne selezionate vengono scalate subito dopo la selezione (stesso fix di 11) prima di diventare generatori della fase successiva.

Ambito deciso con l'utente: nessun riuso di baseline da iterazioni precedenti - `classic` e la griglia SVC_KT intera sono ricalcolati da zero. Si testa una sola regola nuova (Ladder), non un confronto a piu' regole. Dataset: `cancer`, `eye`, `gamma`, `spambase` - `ttt` escluso (feature categoriche, ed e' il dataset che aveva mandato 11 in OOM). Nessun tetto sul grado massimo, budget di tempo per combinazione identico a 09/10/11 (60s cancer, 300s eye/gamma/spambase) - un'analisi preliminare ha mostrato che il tempo non era mai stato il collo di bottiglia in 11, e alzarlo avrebbe solo aumentato la profondita' raggiunta senza risultati piu' puliti.

== cancer

#align(center)[
  #image("cancer/risultati_ladder/combo_falliti_normale.svg", width: 45%)
  #image("cancer/risultati_ladder/combo_falliti_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("cancer/risultati_ladder/metriche_normale.svg", width: 80%)
]
#align(center)[
  #image("cancer/risultati_ladder/metriche_sbilanciata.svg", width: 80%)
]
#align(center)[
  #image("cancer/risultati_ladder/n_selected_normale.svg", width: 45%)
  #image("cancer/risultati_ladder/layer_progression_normale.svg", width: 45%)
]
#align(center)[
  #image("cancer/risultati_ladder/tempo_normale.svg", width: 45%)
  #image("cancer/risultati_ladder/tempo_selezione_normale.svg", width: 45%)
]

== eye

#align(center)[
  #image("eye/risultati_ladder/combo_falliti_normale.svg", width: 45%)
  #image("eye/risultati_ladder/combo_falliti_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_ladder/metriche_normale.svg", width: 80%)
]
#align(center)[
  #image("eye/risultati_ladder/metriche_sbilanciata.svg", width: 80%)
]
#align(center)[
  #image("eye/risultati_ladder/n_selected_normale.svg", width: 45%)
  #image("eye/risultati_ladder/layer_progression_normale.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_ladder/tempo_normale.svg", width: 45%)
  #image("eye/risultati_ladder/tempo_selezione_normale.svg", width: 45%)
]

== gamma

#align(center)[
  #image("gamma/risultati_ladder/combo_falliti_normale.svg", width: 45%)
  #image("gamma/risultati_ladder/combo_falliti_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_ladder/degenerate_normale.svg", width: 45%)
  #image("gamma/risultati_ladder/n_selected_normale.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_ladder/grado_massimo_normale.svg", width: 45%)
  #image("gamma/risultati_ladder/layer_progression_normale.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_ladder/tempo_selezione_normale.svg", width: 45%)
  #image("gamma/risultati_ladder/layer_tempo_normale.svg", width: 45%)
]

== spambase

#align(center)[
  #image("spambase/risultati_ladder/combo_falliti_normale.svg", width: 45%)
  #image("spambase/risultati_ladder/combo_falliti_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_ladder/degenerate_normale.svg", width: 45%)
  #image("spambase/risultati_ladder/n_selected_normale.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_ladder/grado_massimo_normale.svg", width: 45%)
  #image("spambase/risultati_ladder/layer_progression_normale.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_ladder/tempo_selezione_normale.svg", width: 45%)
  #image("spambase/risultati_ladder/layer_tempo_normale.svg", width: 45%)
]

= Analisi

== Perche' non un test statistico

Stessa ragione di 08-11: con $K_"OUTER"=5$ punti appaiati, il Wilcoxon signed-rank esatto ha $p$-value minimo $2\/2^5=0.0625$, gia' sopra $alpha=0.05$ prima di Holm-Bonferroni. Si riporta media $plus.minus$ deviazione standard sui 5 fold, piu' un punteggio aggregato a singolo numero (vedi sotto).

== Un punteggio aggregato: il margine su tutte le 7 metriche

Oltre a MCC da solo, si introduce qui `metric_margin`: la somma, su tutte le 7 metriche standard del progetto, della differenza (SVM $-$ SVC_KT, FPR con segno invertito) sul fit finale onesto - positivo significa vantaggio dell'SVM sommato su tutte le metriche, negativo il contrario. E' l'esatto opposto della funzione `total_distance` gia' usata internamente da `choose_combo` per il fallback, reso qui un numero riassuntivo da riportare invece che solo da minimizzare.

#align(center)[
  #table(
    columns: 4,
    align: left,
    [*dataset*], [*variante*], [*margine classic*], [*margine meta\_ladder*],
    [cancer], [normale], [0.908 $plus.minus$ 0.267], [0.903 $plus.minus$ 0.278],
    [cancer], [sbilanciata], [0.903 $plus.minus$ 0.278], [0.886 $plus.minus$ 0.256],
    [eye], [normale], [0.845 $plus.minus$ 0.419], [0.710 $plus.minus$ 0.383],
    [eye], [sbilanciata], [0.867 $plus.minus$ 0.324], [0.807 $plus.minus$ 0.277],
    [gamma], [normale], [3.258 $plus.minus$ 0.309], [*3.701 $plus.minus$ 0.244*],
    [gamma], [sbilanciata], [3.049 $plus.minus$ 0.978], [*3.732 $plus.minus$ 0.172*],
    [spambase], [normale], [0.656 $plus.minus$ 0.199], [*0.806 $plus.minus$ 0.232*],
    [spambase], [sbilanciata], [0.777 $plus.minus$ 0.164], [*0.801 $plus.minus$ 0.118*],
  )
]

Il quadro e' misto, non uniformemente negativo: Ladder batte classic sul margine aggregato in *gamma e spambase* (entrambe le varianti), pareggia sostanzialmente su *cancer*, e perde su *eye*. Il messaggio "Ladder non porta benefici" andrebbe quindi qualificato per dataset, non generalizzato.

== cancer: nessuna differenza, enorme differenza di costo

Il vincitore di entrambi gli algoritmi coincide esattamente: 0 feature quadratiche aggiuntive in tutti i 5 fold, `max_degree`=1 (nessuna selezione), MCC pressoche' identico (0.87-0.96 a seconda del fold). Nessun fallimento numerico (`n_combos_failed_total`=0 per entrambi). Il costo pero' e' molto diverso: tempo di selezione medio per fold classic 65-70s, Ladder 2084-2120s (*~32x*). Tra i combo non falliti/non in timeout di Ladder si trovano pero' anche risultati molto piu' ricchi (es. $C=0.032$, $lambda=3$: 195 feature, grado *18*, MCC in-sample 0.9675) - non scelti come vincitori perche' il criterio `choose_combo` preferisce, tra i sopravvissuti, il piu' veloce: su `cancer` un modello quasi nullo batte gia' comodamente SVC_KT, quindi vince sempre quello. Lo stesso fenomeno esiste identico per classic (il suo miglior sopravvissuto arriva a MCC 0.97, il vincitore effettivo si ferma a 0.87-0.94) - non e' un limite specifico di Ladder.

== eye: qui si perde, e si capisce perche'

Ladder perde su tutti i 5 fold esterni (variante normale): MCC medio 0.313 $plus.minus$ 0.027 contro 0.343 $plus.minus$ 0.027 di classic (SVC_KT resta indietro a 0.150). La causa e' identificabile con precisione confrontando lo stesso $(C, lambda)$ tra i due algoritmi: per fold 2, $(C=1000, lambda=0)$ vince per classic con 9 feature, grado 2, MCC 0.331 - nessun problema. La STESSA combinazione su Ladder arriva a grado 2 con un risultato quasi identico (10 feature, MCC 0.324), ma poi tenta il grado 3 e quella combinazione risulta *fallita* (`failed=true`, non `timed_out`). Un candidato buono a grado 2 viene scartato per intero perche' il tentativo successivo fallisce, costringendo il fallback a scegliere un'altra combinazione con meno feature e MCC piu' basso. Su questo dataset e variante, 15 combinazioni su 260 falliscono e 111 vanno in timeout (contro 0 di classic, che non fallisce mai per costruzione, restando a grado 2 fisso).

== gamma e spambase: qui Ladder vince sul margine, nonostante il collasso "degenerate"

Su entrambi i dataset il vincitore di Ladder e' marcato *degenerate* su tutti i 5 fold (nessuna combinazione batte SVC_KT su tutte le 7 metriche insieme - criterio severo, SVC_KT ha performance particolarmente deboli su questi due dataset, con MCC medio negativo su `gamma`). Nonostante questo, il MCC e il margine aggregato del fallback scelto da Ladder superano quelli del vincitore (genuino, non fallback) di classic: su `gamma` normale, MCC 0.699 contro 0.685; su `spambase` normale, MCC 0.852 contro 0.831. Il grado massimo raggiunto dal vincitore resta pero' contenuto - 3.4 $plus.minus$ 0.49 su `gamma`, 2.2-2.8 su `spambase` - lontanissimo dai valori estremi (fino a 200000+) osservati per Depth in 10/11: il criterio `mean_and_std` a fasi di grado, a differenza della preferenza esplicita per il grado massimo di Depth, non spinge la ricerca oltre il necessario nemmeno quando il pool lo permetterebbe.

Il costo temporale resta comunque netto: su `gamma`, 251-255 combinazioni su 260 vanno in timeout per Ladder (contro 2-3 per classic), e il tempo di selezione sale a ~15800-16000s contro i ~6150-6170s di classic (*~2.5x*). Su `spambase` il divario e' molto piu' contenuto (~1.0-1.2x) - qui il grado massimo resta piu' basso, quindi il costo aggiuntivo per fase e' minore. Da notare che su `spambase` anche classic fallisce moltissime combinazioni (169-186 su 260, sia per classic sia per Ladder) - un problema di stabilita' numerica del dataset stesso, non specifico dell'algoritmo.

== Tempo del fit finale: quasi sempre economico per entrambi

A differenza del tempo di ricerca, il fit finale (il modello effettivamente utilizzabile) resta quasi sempre comparabile tra classic e Ladder, e su `eye` entrambi restano molto piu' veloci di SVC_KT (8-22s contro 93-94s, dataset da 14980 righe - il costo del kernel trick scala con le righe, quello del primal esplicito no). Fa eccezione `gamma`, dove il fit finale di Ladder (52-64s) supera quello di classic (26-29s): conseguenza diretta delle piu' feature selezionate quando si raggiunge grado 3-4.

== Conclusione

Ladder elimina la ricostruzione del pool ad ogni round che affliggeva 09-11 (nessun esaurimento di RAM osservato, `ttt` a parte gia' escluso per altri motivi) e mantiene il grado massimo raggiunto su valori contenuti (2-3.4 nei fold testati) senza bisogno di un tetto esplicito - un comportamento molto piu' disciplinato di Depth/Breadth. Il risultato in termini di qualita' e' pero' misto: vince sul margine aggregato in 2 dataset su 4 (`gamma`, `spambase`), pareggia su `cancer`, perde su `eye` per un meccanismo specifico e ora ben compreso (una combinazione valida a grado basso viene scartata per intero quando il tentativo di salire di grado fallisce). Il costo in tempo di ricerca resta sempre significativamente piu' alto di classic (da ~1x su `spambase` fino a ~32x su `cancer`), a fronte di un fit finale quasi sempre economico. Nessun beneficio di qualita' e' stato osservato che giustifichi, da solo, il costo aggiuntivo in fase di ricerca - il messaggio per la tredicesima iterazione (dove il relatore ha chiesto di ignorare il tempo e concentrarsi sulle metriche, su un dataset scelto per letteratura nota di beneficio da grado $>2$) e' che la domanda giusta non e' "quanto costa" ma "esiste davvero un caso in cui il grado alto migliora le metriche abbastanza da giustificarlo".
