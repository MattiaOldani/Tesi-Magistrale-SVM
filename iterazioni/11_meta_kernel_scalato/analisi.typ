#set heading(numbering: "1.")

= Colonne meta-kernel riscalate: il fix elimina il crash, non il collasso

Undicesima iterazione, fix per l'instabilita' numerica vista in 09/10: le colonne generate dal meta-kernel non venivano mai riscalate dopo essere state prodotte, quindi una colonna riusata come proprio generatore cresceva in modo composto (non lineare) fino a sforare float64. Il fix: appena una colonna e' selezionata, PRIMA di diventare generatore del round successivo, si fitta un nuovo `StandardScaler` indipendente (sui soli valori di train del fold) e la si scala. Verificato con una simulazione locale: un valore che parte da 64 arriva a $1.55 times 10^231$ in 8 round senza fix, resta stabile $approx 11$ per almeno 14 round con il fix.

Ambito: `classic` riusato verbatim da 09 (non cambia mai, resta a grado 2 fisso). Le tre regole (`mean_and_std`, `Depth`, `Breadth`) sono state rieseguite tutte da capo sulle colonne scalate - a differenza di 10, dove solo Depth e Breadth erano nuovi e `mean_and_std` veniva riusato da 09. Novita' di salvataggio: la griglia SVC_KT intera (13 $C$, non solo il vincitore) e, per ogni round del combo vincitore, la magnitudine massima della colonna prima di scalarla (`winner_column_scale_diagnostics`) - prova diretta, round per round, dell'effetto del fix.

== ttt escluso: un problema diverso da quello che il fix risolve <sec-ttt-escluso>

Il fix elimina il crash *numerico* (overflow float64), ma non impone alcun limite al *numero di round*. Il pool di candidati si ricostruisce da zero a ogni round, per tutti e 5 i fold interni, come tutte le coppie dei generatori (base $union$ colonne gia' selezionate): la sua larghezza cresce al *quadrato* del numero di round, non del grado. Su `ttt` (gia' noto da 10 come il dataset dove Breadth arriva a 339 feature selezionate in una singola esecuzione) uno o piu' combinazioni $C times lambda$ hanno fatto crescere il numero di round abbastanza da esaurire la RAM del server prima ancora di raggiungere il timeout o il crash numerico - `TerminatedWorkerError`/`SIGKILL`, il processo ucciso dal sistema operativo, non un'eccezione Python catturabile. Il problema si e' ripresentato identico riducendo `n_jobs` da 64 a 32: un singolo worker, da solo, puo' costruire un pool grande abbastanza da saturare la RAM del server indipendentemente da quanti altri ne girano insieme.

Servirebbe un tetto esplicito sul numero di round (diverso dal cap sul *grado*, gia' deciso di non introdurre in questa iterazione) per rendere `ttt` eseguibile in sicurezza. Non e' stato implementato: si e' deciso di non raccogliere dati per `ttt` in questa iterazione piuttosto che inseguire un'altra valvola di sicurezza - le tre iterazioni (09, 10, 11) hanno gia' risposto alla domanda del relatore sui restanti 4 dataset, e il fenomeno "alcuni dataset fanno esplodere il meta-kernel senza controllo" e' di per se' un risultato, non un buco da colmare a ogni costo.

== Dataset

- *cancer* (Breast Cancer Wisconsin, 569 righe, 30 feature) - riammesso in questa iterazione (in 10 era stato escluso perche' 04-09 mostravano gia' che bastano 0-1 feature quadratiche; qui si voleva comunque verificare l'effetto del fix su tutti i dataset disponibili).
- *eye* (Eye State, 14980 righe, 14 feature).
- *gamma* (MAGIC Gamma Telescope, 19020 righe, 10 feature).
- *spambase* (4601 righe, 57 feature).

== cancer

#align(center)[
  #image("cancer/risultati_scalato/combo_falliti_normale.svg", width: 45%)
  #image("cancer/risultati_scalato/combo_falliti_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("cancer/risultati_scalato/degenerate_normale.svg", width: 45%)
  #image("cancer/risultati_scalato/degenerate_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("cancer/risultati_scalato/degree_histogram_normale.svg", width: 45%)
  #image("cancer/risultati_scalato/degree_histogram_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("cancer/risultati_scalato/grado_eleggibile_normale.svg", width: 90%)
]
#align(center)[
  #image("cancer/risultati_scalato/grado_eleggibile_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("cancer/risultati_scalato/grado_massimo_normale.svg", width: 45%)
  #image("cancer/risultati_scalato/grado_massimo_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("cancer/risultati_scalato/n_selected_normale.svg", width: 45%)
  #image("cancer/risultati_scalato/n_selected_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("cancer/risultati_scalato/svc_grid_normale.svg", width: 90%)
]
#align(center)[
  #image("cancer/risultati_scalato/svc_grid_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("cancer/risultati_scalato/griglia_mcc_normale.svg", width: 90%)
]
#align(center)[
  #image("cancer/risultati_scalato/griglia_mcc_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("cancer/risultati_scalato/grado_vs_mcc_normale.svg", width: 45%)
  #image("cancer/risultati_scalato/grado_vs_mcc_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("cancer/risultati_scalato/column_scale_diagnostics_normale.svg", width: 90%)
]
#align(center)[
  #image("cancer/risultati_scalato/column_scale_diagnostics_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("cancer/risultati_scalato/tempo_selezione_normale.svg", width: 45%)
  #image("cancer/risultati_scalato/tempo_selezione_sbilanciata.svg", width: 45%)
]

== eye

#align(center)[
  #image("eye/risultati_scalato/combo_falliti_normale.svg", width: 45%)
  #image("eye/risultati_scalato/combo_falliti_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_scalato/degenerate_normale.svg", width: 45%)
  #image("eye/risultati_scalato/degenerate_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_scalato/degree_histogram_normale.svg", width: 45%)
  #image("eye/risultati_scalato/degree_histogram_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_scalato/grado_eleggibile_normale.svg", width: 90%)
]
#align(center)[
  #image("eye/risultati_scalato/grado_eleggibile_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("eye/risultati_scalato/grado_massimo_normale.svg", width: 45%)
  #image("eye/risultati_scalato/grado_massimo_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_scalato/n_selected_normale.svg", width: 45%)
  #image("eye/risultati_scalato/n_selected_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_scalato/svc_grid_normale.svg", width: 90%)
]
#align(center)[
  #image("eye/risultati_scalato/svc_grid_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("eye/risultati_scalato/griglia_mcc_normale.svg", width: 90%)
]
#align(center)[
  #image("eye/risultati_scalato/griglia_mcc_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("eye/risultati_scalato/grado_vs_mcc_normale.svg", width: 45%)
  #image("eye/risultati_scalato/grado_vs_mcc_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_scalato/column_scale_diagnostics_normale.svg", width: 90%)
]
#align(center)[
  #image("eye/risultati_scalato/column_scale_diagnostics_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("eye/risultati_scalato/tempo_selezione_normale.svg", width: 45%)
  #image("eye/risultati_scalato/tempo_selezione_sbilanciata.svg", width: 45%)
]

== gamma

#align(center)[
  #image("gamma/risultati_scalato/combo_falliti_normale.svg", width: 45%)
  #image("gamma/risultati_scalato/combo_falliti_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_scalato/degenerate_normale.svg", width: 45%)
  #image("gamma/risultati_scalato/degenerate_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_scalato/degree_histogram_normale.svg", width: 45%)
  #image("gamma/risultati_scalato/degree_histogram_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_scalato/grado_eleggibile_normale.svg", width: 90%)
]
#align(center)[
  #image("gamma/risultati_scalato/grado_eleggibile_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("gamma/risultati_scalato/grado_massimo_normale.svg", width: 45%)
  #image("gamma/risultati_scalato/grado_massimo_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_scalato/n_selected_normale.svg", width: 45%)
  #image("gamma/risultati_scalato/n_selected_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_scalato/svc_grid_normale.svg", width: 90%)
]
#align(center)[
  #image("gamma/risultati_scalato/svc_grid_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("gamma/risultati_scalato/griglia_mcc_normale.svg", width: 90%)
]
#align(center)[
  #image("gamma/risultati_scalato/griglia_mcc_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("gamma/risultati_scalato/grado_vs_mcc_normale.svg", width: 45%)
  #image("gamma/risultati_scalato/grado_vs_mcc_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_scalato/column_scale_diagnostics_normale.svg", width: 90%)
]
#align(center)[
  #image("gamma/risultati_scalato/column_scale_diagnostics_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("gamma/risultati_scalato/tempo_selezione_normale.svg", width: 45%)
  #image("gamma/risultati_scalato/tempo_selezione_sbilanciata.svg", width: 45%)
]

== spambase

#align(center)[
  #image("spambase/risultati_scalato/combo_falliti_normale.svg", width: 45%)
  #image("spambase/risultati_scalato/combo_falliti_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_scalato/degenerate_normale.svg", width: 45%)
  #image("spambase/risultati_scalato/degenerate_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_scalato/degree_histogram_normale.svg", width: 45%)
  #image("spambase/risultati_scalato/degree_histogram_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_scalato/grado_eleggibile_normale.svg", width: 90%)
]
#align(center)[
  #image("spambase/risultati_scalato/grado_eleggibile_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("spambase/risultati_scalato/grado_massimo_normale.svg", width: 45%)
  #image("spambase/risultati_scalato/grado_massimo_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_scalato/n_selected_normale.svg", width: 45%)
  #image("spambase/risultati_scalato/n_selected_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_scalato/svc_grid_normale.svg", width: 90%)
]
#align(center)[
  #image("spambase/risultati_scalato/svc_grid_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("spambase/risultati_scalato/griglia_mcc_normale.svg", width: 90%)
]
#align(center)[
  #image("spambase/risultati_scalato/griglia_mcc_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("spambase/risultati_scalato/grado_vs_mcc_normale.svg", width: 45%)
  #image("spambase/risultati_scalato/grado_vs_mcc_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_scalato/column_scale_diagnostics_normale.svg", width: 90%)
]
#align(center)[
  #image("spambase/risultati_scalato/column_scale_diagnostics_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("spambase/risultati_scalato/tempo_selezione_normale.svg", width: 45%)
  #image("spambase/risultati_scalato/tempo_selezione_sbilanciata.svg", width: 45%)
]

= Analisi

== Perche' non un test statistico

Stessa ragione di 08/09/10: con $K_"OUTER"=5$ punti appaiati, il Wilcoxon signed-rank esatto ha $p$-value minimo $2\/2^5=0.0625$, gia' sopra $alpha=0.05$ prima di Holm-Bonferroni. Si riporta solo media $plus.minus$ deviazione standard sulle metriche disponibili.

== Il fix funziona, ma non elimina l'overflow - lo rimanda

`winner_column_scale_diagnostics` conferma che il fix fa esattamente quello per cui e' stato scritto: le colonne restano stabili per molti piu' round di prima (il grado di Depth arriva ora a superare le 200000 su `gamma`/sbilanciata, contro il crollo a 128 di 10). Ma la magnitudine massima osservata *prima* di scalare una colonna, sui 4 dataset, tocca comunque *1.36-1.80 $times 10^308$* - a un pelo dal massimo rappresentabile in float64 ($approx 1.7977 times 10^308$). Il fix rallenta la crescita composta (ogni colonna riparte da scala $approx 1$ invece di ereditare la scala della precedente), ma non la rende impossibile: con abbastanza round anche una crescita "solo" moltiplicativa lineare puo' comunque arrivare al bordo. Questo spiega perche' `n_combos_failed_total` resti diverso da zero per i tre algoritmi meta su tutti e 4 i dataset (26-153 su 260 a seconda del dataset/variante) - il fix scaling + filtro sui valori non finiti (introdotto in questa sessione dopo il primo crash totale del run) evita il crash del processo, ma non evita che *alcune* combinazioni continuino a sforare e vengano marcate `failed`.

== `mean_and_std`: da collasso totale a recupero parziale

Il cambiamento piu' interessante rispetto a 09 riguarda proprio `mean_and_std`, l'unica regola gia' presente in entrambe le iterazioni con codice ricalcolato (non riusato) in 11. In 09, su `gamma` e `spambase`, `mean_and_std` falliva *tutte* le 260 combinazioni su 260, senza eccezioni - zero dati utilizzabili. In 11, sugli stessi due dataset, produce MCC ragionevoli (`gamma` normale: 0.699 medio; `spambase` normale: 0.867 medio) e resta comunque marcato `degenerate` su tutti i 5 fold (il criterio "batte SVC_KT su tutte le metriche insieme" resta severo) - ma non e' piu' un collasso totale, e' un fallback che restituisce numeri plausibili. Su `cancer`/`eye`, dove 09 era gia' stabile, il comportamento resta stabile anche qui (0/5 degenerate su entrambi).

== Depth: la previsione di 10 era solo parzialmente corretta

10 chiudeva prevedendo che il fix avrebbe "finalmente mostrato un confronto di qualita' pulito" per Depth, invece di collassare sempre. Non e' quello che si osserva: Depth resta `degenerate` su *tutti* i 5 fold, su tutti e 4 i dataset, in entrambe le varianti - identico a 10 su questo punto. La differenza e' altrove: non collassa piu' per errore numerico immediato (il grado ora arriva a *5050* su `cancer`, *724* su `eye`, *10918-132308* su `gamma`, *2028-3441* su `spambase`, contro il tetto di 128 imposto dal crash in 10), ma su `gamma` normale il fit finale del vincitore fallisce su *tutti* i 5 fold (`svm: None` ovunque) - il refit sul test esterno (che ripercorre la sequenza di colonne scelta in selezione, su dati mai visti durante quella selezione) sfora float64 anche quando il train restava finito, esattamente il secondo bug diagnosticato e corretto in questa sessione dopo il primo crash totale del run. La barra "batte SVC_KT su tutte le 7 metriche insieme" resta il vero collo di bottiglia, non la stabilita' numerica: il fix rimuove il crash ma non cambia il fatto che nessuna delle 52 combinazioni per fold riesce a battere SVC_KT ovunque.

== Breadth: comportamento invariato, conferma che il collo di bottiglia era gia' identificato

Come previsto in chiusura di 10, il fix non tocca Breadth: il grado massimo selezionato resta *2-4* su tutti e 4 i dataset, in ogni fold, esattamente come in 10 - nessuna colonna di grado alto viene mai generata, quindi non c'e' nulla da riscalare in modo significativo. Il numero di feature selezionate resta pero' alto (56-130 in media a seconda del dataset) e i tempi di selezione restano lunghi (8811-13298s medi per fold) - il collo di bottiglia era ed e' rimasto computazionale (nessun criterio di arresto naturale), non numerico, esattamente come gia' concluso in 10.

== Tabella riassuntiva (media sui 5 outer fold, variante normale)

#align(center)[
  #table(
    columns: 7,
    align: (left, left, center, center, center, center, center),
    [*dataset*], [*algoritmo*], [*degenerate*], [*grado max medio*], [*n selezionate*], [*MCC*], [*tempo selez. medio*],
    [cancer normale], [classica], [0/5], [1.0], [0.0], [0.904], [79s],
    [], [mean\_std], [0/5], [1.0], [0.0], [0.922], [2371s],
    [], [depth], [5/5], [5051], [101.8], [0.886], [3160s],
    [], [breadth], [5/5], [2.8], [130.4], [0.875], [3142s],
    [eye normale], [classica], [0/5], [2.0], [8.2], [0.343], [487s],
    [], [mean\_std], [0/5], [2.0], [3.0], [0.310], [7018s],
    [], [depth], [5/5], [724], [35.6], [0.301], [13526s],
    [], [breadth], [5/5], [2.8], [14.6], [0.304], [13298s],
    [gamma normale], [classica], [0/5], [2.0], [18.6], [0.685], [5059s],
    [], [mean\_std], [5/5], [80.0], [34.2], [0.699], [11790s],
    [], [depth], [5/5], [10918], [39.0], [--], [10241s],
    [], [breadth], [5/5], [3.0], [37.4], [0.685], [11841s],
    [spambase normale], [classica], [0/5], [2.0], [97.2], [0.836], [7676s],
    [], [mean\_std], [5/5], [6.8], [54.0], [0.867], [9292s],
    [], [depth], [5/5], [2028], [38.8], [0.852], [10917s],
    [], [breadth], [5/5], [2.0], [56.4], [0.859], [8811s],
  )
]

(Variante `sbilanciata`, andamento qualitativamente identico - vedi i json/grafici per i numeri esatti. Il grado massimo di `depth` su `gamma`/sbilanciata arriva a *132308* in media, contro *10918* della variante normale - la sbilanciatura delle classi non cambia la conclusione, solo l'ampiezza del fenomeno.)

== Un caso da segnalare: fit finale sempre fallito su `gamma`/normale/Depth

A differenza del caso "MCC alto nonostante degenerate" gia' visto su `ttt`/Breadth in 10, qui il problema e' l'opposto: su `gamma` variante normale, il combo vincitore di Depth non produce *nessun* MCC utilizzabile - il fit finale fallisce (overflow durante il refit sul test esterno) su *tutti* i 5 outer fold. Non e' un buco nei dati: e' il comportamento corretto e atteso del fix introdotto in questa sessione (la funzione ritorna `None` invece di far crashare l'intero processo), applicato a un caso dove il vincitore scelto in selezione risulta, alla prova del refit su dati mai visti, effettivamente irrecuperabile. La riga corrispondente in tabella riporta `--` per questo motivo.

== Conclusione

Il fix di scaling fa esattamente quello che doveva fare - le colonne restano numericamente stabili per ordini di grandezza in piu' di round rispetto a 09/10 (Depth passa da un tetto di 128 imposto dal crash a gradi di decine/centinaia di migliaia) - ma non risolve i due problemi di fondo gia' identificati:

- *Depth* e *Breadth* restano `degenerate` su *ogni singolo fold*, su tutti e 4 i dataset testati, in entrambe le varianti - la barra "batte SVC_KT su tutte le metriche insieme" non dipende dalla stabilita' numerica.
- *Breadth* mantiene lo stesso collo di bottiglia computazionale gia' descritto in 10 (nessun arresto naturale, tempi enormi) - il fix non lo tocca, come previsto.
- *Depth*, liberato dal tetto imposto dal crash, esplora gradi molto piu' alti ma senza guadagno di qualita' misurabile - e su almeno un dataset/variante (`gamma` normale) il prezzo e' un fit finale del tutto inutilizzabile.
- Un dataset (`ttt`) e' stato escluso dopo aver mostrato che il meta-kernel, senza un tetto sul numero di round, puo' far esaurire la RAM di un intero server condiviso - un fallimento di categoria diversa da quelli numerici o computazionali gia' visti, e non risolvibile riducendo la parallelizzazione.

In tre iterazioni (09-11) il meta-kernel e' stato costruito, esteso con due regole agli estremi del grado, e infine corretto dal punto di vista numerico - la storia completa risponde alla domanda originale del relatore ("quanto in la' puo' spingersi il meta-kernel") con una risposta netta: molto in la', ma senza controllo, e senza che questo si traduca in un vantaggio di qualita' misurabile rispetto alla column generation classica o a `mean_and_std`. Un'eventuale iterazione 12 (cap sul grado, o sul numero di round, scelto sui dati reali qui raccolti anziche' a caso) resta l'opzione aperta per trasformare questa esplorazione in un algoritmo effettivamente utilizzabile.
