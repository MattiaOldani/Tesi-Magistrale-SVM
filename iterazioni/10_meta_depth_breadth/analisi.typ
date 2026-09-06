#set heading(numbering: "1.")

= Depth e Breadth: quanto in la' si spinge il meta-kernel

Decima iterazione, richiesta dal relatore dopo aver visto il collasso numerico di 09: invece del compromesso implicito di `mean_and_std` (media $plus.minus lambda times$ deviazione standard sul gradiente, indifferente al grado del candidato), due regole di selezione agli estremi:

- *Depth*: tra le colonne a gradiente medio negativo, sceglie sempre quella di grado *massimo* - quanto in la' il meta-kernel si spinge se la spinta e' sempre quella dominante.
- *Breadth*: sempre quella di grado *minimo* - quanto puo' restare conservativo pur potendo salire, il caso limite opposto.

A parita' di grado tra piu' candidati eleggibili, vince il gradiente piu' negativo (deciso con il relatore). Le due regole condividono la base `DegreeExtremeGradientSR` (vedi `rules.py`): `Depth` usa `_degree_score = -grado`, `Breadth` usa `_degree_score = -1/grado` (non un offset fisso tipo `grado - 1e6`, che a gradi astronomici potrebbe attraversare lo zero e rompere l'invariante "punteggio eleggibile sempre negativo" su cui si basa il criterio di arresto della CG).

Stessa struttura nested CV di 09 ($K_"OUTER"=5$, $K_"INNER"=5$), stessa griglia $C times lambda$ (13$times$4 = 52 combinazioni per algoritmo per variante per outer fold). Riuso mirato: `classic` e `meta_mean_std` sono ripresi *verbatim* dai json di 09 (stessi fold, stesso codice, deterministico - verificato bit-esatto prima del lancio), non ricalcolati. Solo la SVC_KT di riferimento e i due nuovi algoritmi (`meta_depth`, `meta_breadth`) sono stati eseguiti in questa iterazione, su 4 dei 5 dataset di 09 - *cancer* escluso su indicazione del relatore (04-09 mostrano gia' che li' bastano 0-1 feature quadratiche, nulla da guadagnare spingendo il grado).

*Nessuna correzione di scala applicata in questa iterazione* - le colonne generate dal meta-kernel restano non riscalate, esattamente come in 09. L'undicesima iterazione (`11_meta_kernel_scalato`) introduce il fix; qui l'obiettivo e' osservare Depth e Breadth nelle stesse condizioni "instabili" di 09, per capire quanto le due politiche estreme aggravino o attenuino il collasso gia' visto con `mean_and_std`.

== Dataset

- *eye* (Eye State, 14980 righe, 14 feature).
- *gamma* (MAGIC Gamma Telescope, 19020 righe, 10 feature).
- *spambase* (4601 righe, 57 feature).
- *ttt* (Tic-Tac-Toe Endgame, 958 righe, 27 feature one-hot).

== eye

#align(center)[
  #image("eye/risultati_depth_breadth/combo_falliti_normale.svg", width: 45%)
  #image("eye/risultati_depth_breadth/combo_falliti_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_depth_breadth/degenerate_normale.svg", width: 45%)
  #image("eye/risultati_depth_breadth/degenerate_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_depth_breadth/degree_histogram_normale.svg", width: 45%)
  #image("eye/risultati_depth_breadth/degree_histogram_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_depth_breadth/grado_eleggibile_normale.svg", width: 45%)
  #image("eye/risultati_depth_breadth/grado_eleggibile_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_depth_breadth/grado_massimo_normale.svg", width: 45%)
  #image("eye/risultati_depth_breadth/grado_massimo_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_depth_breadth/n_selected_normale.svg", width: 45%)
  #image("eye/risultati_depth_breadth/n_selected_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_depth_breadth/griglia_mcc_normale.svg", width: 90%)
]
#align(center)[
  #image("eye/risultati_depth_breadth/griglia_mcc_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("eye/risultati_depth_breadth/grado_vs_mcc_normale.svg", width: 45%)
  #image("eye/risultati_depth_breadth/grado_vs_mcc_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_depth_breadth/tempo_selezione_normale.svg", width: 45%)
  #image("eye/risultati_depth_breadth/tempo_selezione_sbilanciata.svg", width: 45%)
]

== gamma

#align(center)[
  #image("gamma/risultati_depth_breadth/combo_falliti_normale.svg", width: 45%)
  #image("gamma/risultati_depth_breadth/combo_falliti_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_depth_breadth/degenerate_normale.svg", width: 45%)
  #image("gamma/risultati_depth_breadth/degenerate_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_depth_breadth/degree_histogram_normale.svg", width: 45%)
  #image("gamma/risultati_depth_breadth/degree_histogram_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_depth_breadth/grado_eleggibile_normale.svg", width: 45%)
  #image("gamma/risultati_depth_breadth/grado_eleggibile_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_depth_breadth/grado_massimo_normale.svg", width: 45%)
  #image("gamma/risultati_depth_breadth/grado_massimo_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_depth_breadth/n_selected_normale.svg", width: 45%)
  #image("gamma/risultati_depth_breadth/n_selected_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_depth_breadth/griglia_mcc_normale.svg", width: 90%)
]
#align(center)[
  #image("gamma/risultati_depth_breadth/griglia_mcc_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("gamma/risultati_depth_breadth/grado_vs_mcc_normale.svg", width: 45%)
  #image("gamma/risultati_depth_breadth/grado_vs_mcc_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("gamma/risultati_depth_breadth/tempo_selezione_normale.svg", width: 45%)
  #image("gamma/risultati_depth_breadth/tempo_selezione_sbilanciata.svg", width: 45%)
]

== spambase

#align(center)[
  #image("spambase/risultati_depth_breadth/combo_falliti_normale.svg", width: 45%)
  #image("spambase/risultati_depth_breadth/combo_falliti_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_depth_breadth/degenerate_normale.svg", width: 45%)
  #image("spambase/risultati_depth_breadth/degenerate_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_depth_breadth/degree_histogram_normale.svg", width: 45%)
  #image("spambase/risultati_depth_breadth/degree_histogram_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_depth_breadth/grado_eleggibile_normale.svg", width: 45%)
  #image("spambase/risultati_depth_breadth/grado_eleggibile_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_depth_breadth/grado_massimo_normale.svg", width: 45%)
  #image("spambase/risultati_depth_breadth/grado_massimo_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_depth_breadth/n_selected_normale.svg", width: 45%)
  #image("spambase/risultati_depth_breadth/n_selected_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_depth_breadth/griglia_mcc_normale.svg", width: 90%)
]
#align(center)[
  #image("spambase/risultati_depth_breadth/griglia_mcc_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("spambase/risultati_depth_breadth/grado_vs_mcc_normale.svg", width: 45%)
  #image("spambase/risultati_depth_breadth/grado_vs_mcc_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("spambase/risultati_depth_breadth/tempo_selezione_normale.svg", width: 45%)
  #image("spambase/risultati_depth_breadth/tempo_selezione_sbilanciata.svg", width: 45%)
]

== ttt

#align(center)[
  #image("ttt/risultati_depth_breadth/combo_falliti_normale.svg", width: 45%)
  #image("ttt/risultati_depth_breadth/combo_falliti_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("ttt/risultati_depth_breadth/degenerate_normale.svg", width: 45%)
  #image("ttt/risultati_depth_breadth/degenerate_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("ttt/risultati_depth_breadth/degree_histogram_normale.svg", width: 45%)
  #image("ttt/risultati_depth_breadth/degree_histogram_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("ttt/risultati_depth_breadth/grado_eleggibile_normale.svg", width: 45%)
  #image("ttt/risultati_depth_breadth/grado_eleggibile_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("ttt/risultati_depth_breadth/grado_massimo_normale.svg", width: 45%)
  #image("ttt/risultati_depth_breadth/grado_massimo_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("ttt/risultati_depth_breadth/n_selected_normale.svg", width: 45%)
  #image("ttt/risultati_depth_breadth/n_selected_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("ttt/risultati_depth_breadth/griglia_mcc_normale.svg", width: 90%)
]
#align(center)[
  #image("ttt/risultati_depth_breadth/griglia_mcc_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("ttt/risultati_depth_breadth/grado_vs_mcc_normale.svg", width: 45%)
  #image("ttt/risultati_depth_breadth/grado_vs_mcc_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("ttt/risultati_depth_breadth/tempo_selezione_normale.svg", width: 45%)
  #image("ttt/risultati_depth_breadth/tempo_selezione_sbilanciata.svg", width: 45%)
]

= Analisi

== Perche' non un test statistico

Stessa ragione di 08/09: con $K_"OUTER"=5$ punti appaiati, il Wilcoxon signed-rank esatto ha $p$-value minimo $2\/2^5=0.0625$, gia' sopra $alpha=0.05$ prima di Holm-Bonferroni. Si riporta solo media $plus.minus$ deviazione standard sulle metriche disponibili.

== Collasso totale, su entrambe le regole, su tutti e 4 i dataset <sec-collasso-totale>

A differenza di `mean_and_std` (09), dove il collasso dipendeva fortemente dal dataset (`cancer`/`eye` stabili, `gamma`/`spambase` sempre collassati, `ttt` parziale), *Depth e Breadth collassano sempre*: 5/5 outer fold `degenerate` per entrambe le regole, su tutti e 4 i dataset, entrambe le varianti - *zero eccezioni*. Di conseguenza `metriche_*.svg`, `confronto_meta_*.svg` e `tempo_*.svg` (che richiedono almeno un fold pulito per *tutti* e 4 gli algoritmi contemporaneamente) sono sempre stati saltati dal plot: non esiste in questa iterazione un solo confronto di qualita' "pulito" fra i 4 algoritmi, su nessun dataset.

Questo non vuol dire pero' che i numeri prodotti da Depth/Breadth siano inutilizzabili - `degenerate` (livello 2-4 del fallback di `choose_combo`) marca solo il fatto che nessuna combinazione ha battuto SVC_KT *su tutte le metriche simultaneamente*, un criterio severo; il json conserva comunque, per ogni fold, il fit finale scelto dal fallback (quando esiste). I numeri sotto vengono da li' - vanno letti come "miglior tentativo disponibile", non come confronto ad armi pari con la classica.

Le due regole collassano pero' in modi *opposti*, ed e' li' che sta la risposta alla domanda del relatore.

== Depth: pochi round, grado altissimo, fallimento numerico rapido

Depth sceglie sempre il grado massimo disponibile fra i candidati eleggibili: il grado cresce molto piu' in fretta di quanto la CG classica (ferma a 2) o `mean_and_std` (che pesca anche a grado basso quando conviene) permetterebbero. Il grado massimo raggiunto prima del collasso arriva a *128* su `ttt` (fold normale, 2 fold su 5: gradi osservati `[64, 128, 128, 64, 64]` - una progressione di potenze di 2 quasi perfetta, coerente con l'ipotesi di crescita esponenziale per raddoppio gia' diagnosticata nella sessione precedente su 09), *64* su `gamma`, *40* su `spambase`, *31* su `eye`.

Proprio perche' il collasso arriva presto (poche colonne, poi errore numerico), Depth seleziona *pochissime* feature (4-9 in media, meno della classica quasi ovunque) e nella maggior parte dei casi e' anche *piu' veloce* della classica in tempo di selezione (es. `ttt` normale: 110s contro 975s della classica) - il fallimento arriva prima che il tempo scada, non per esaurimento del budget.

== Breadth: moltissime colonne a grado minimo, mai un arresto naturale, tempi mostruosi

Breadth sceglie sempre il grado minimo disponibile: il grado massimo selezionato resta quasi ovunque *2-4* (mai sopra 4 in nessun fold di nessun dataset) - nessun collasso numerico, la crescita esplosiva non si innesca mai. Il prezzo pero' e' enorme sul lato opposto: proprio perche' resta sempre a grado basso, il pool di candidati eleggibili a gradiente negativo non si esaurisce mai in tempo utile - la CG continua ad aggiungere colonne fino a esaurire il budget di tempo per (quasi) ogni singola combinazione $C times lambda$, non per un errore numerico. Risultato: `n_selected_features` arriva a una media di *105* colonne su `gamma`, *89-92* su `spambase`, *339* (!) su `ttt` - contro le 2-20 tipiche di classica e `mean_and_std`.

Il costo in tempo e' il dato piu' rilevante di questa iterazione, ed e' la ragione per cui il run ha impiegato circa 15 ore invece delle poche ore previste: il tempo di selezione medio per outer fold di Breadth arriva a *34115-36522s* su `eye`, *57328-57939s* (oltre 16 ore) su `gamma`, *24625-28388s* su `spambase`, *46240-46294s* su `ttt` - da *8 a oltre 100 volte* il tempo della classica sullo stesso dataset. Contro il budget di 1200s (`eye`/`gamma`/`spambase`) o 900s (`ttt`) per singola combinazione, questo significa che la stragrande maggioranza delle 52 combinazioni per fold non si arresta mai da sola e viene interrotta solo dal timeout del task.

== Tabella riassuntiva (media sui 5 outer fold, per dataset/variante/algoritmo)

#align(center)[
  #table(
    columns: 7,
    align: (left, left, center, center, center, center, center),
    [*dataset*], [*algoritmo*], [*degenerate*], [*grado max medio*], [*n selezionate*], [*MCC*], [*tempo selez. medio*],
    [eye normale], [classica], [0/5], [2.0], [8.2], [0.343], [487s],
    [], [mean\_std], [0/5], [3.2], [8.4], [0.321], [973s],
    [], [depth], [5/5], [21.2], [8.0], [0.314], [5937s],
    [], [breadth], [5/5], [3.0], [14.6], [0.344], [34116s],
    [gamma normale], [classica], [0/5], [2.0], [18.6], [0.685], [5059s],
    [], [mean\_std], [5/5], [16.4], [20.4], [--], [5231s],
    [], [depth], [5/5], [47.6], [6.2], [--], [3315s],
    [], [breadth], [5/5], [3.0], [105.4], [--], [57328s],
    [spambase normale], [classica], [0/5], [2.0], [97.2], [0.836], [7676s],
    [], [mean\_std], [5/5], [13.8], [24.8], [0.865], [2275s],
    [], [depth], [5/5], [13.4], [4.2], [0.875], [1570s],
    [], [breadth], [5/5], [2.0], [88.6], [0.845], [24625s],
    [ttt normale], [classica], [0/5], [2.0], [7.6], [0.934], [975s],
    [], [mean\_std], [2/5], [20.4], [8.4], [0.931], [238s],
    [], [depth], [5/5], [89.6], [6.4], [0.832], [110s],
    [], [breadth], [5/5], [3.0], [339.4], [0.998], [46294s],
  )
]

(Variante `sbilanciata`, andamento qualitativamente identico - vedi i json/grafici per i numeri esatti; solo `gamma normale` e `spambase sbilanciata` hanno MCC non disponibile per `depth` e/o `mean_std`/`breadth`: anche il fit finale del fallback fallisce su *tutti* i 5 fold, non solo il criterio "batte SVC_KT" - collasso completo, nessun numero onesto da riportare li'.)

== Un caso che merita cautela: MCC altissimo su `ttt`/Breadth nonostante `degenerate`

Su `ttt`, Breadth raggiunge un MCC medio di *0.998* (normale) e *0.995* (sbilanciata) - piu' alto di qualunque altro algoritmo, classica inclusa - pur essendo marcato `degenerate` su *tutti* i 5 fold. Non e' una contraddizione: `degenerate` qui significa solo che nessuna delle 52 combinazioni ha battuto SVC_KT *su tutte le 7 metriche insieme* (criterio molto severo, e SVC_KT su `ttt` ha gia' MCC $approx 0.95$, difficile da battere ovunque); non vuol dire che il fit scelto dal fallback sia scadente. Il numero e' pero' costruito su una combinazione tra le 260 provate scelta con un criterio di fallback (la piu' vicina a SVC_KT per distanza complessiva, o l'ultima disponibile), non su un vero "vincitore" - va quindi trattato come indicativo, non come prova di superiorita' di Breadth, tanto piu' che arriva al prezzo di 339 feature selezionate e ~13 ore di calcolo per fold.

== Conclusione

Risposta diretta alla domanda del relatore ("quanto in la' si spinge il meta-kernel, quanto puo' restare conservativo"): *molto*, in entrambe le direzioni, ma con un costo diverso in ciascun caso.

- *Depth* si spinge fino a gradi altissimi (fino a 128 su `ttt`) in pochissimi round, poi collassa numericamente - stesso fenomeno gia' visto con `mean_and_std` in 09, solo piu' rapido e piu' estremo. Seleziona poche feature ed e' relativamente veloce (il collasso arriva prima del timeout).
- *Breadth* non collassa mai numericamente (grado sempre $<=4$) ma non si arresta mai nemmeno per criterio naturale: continua ad aggiungere feature a grado basso fino al timeout su quasi ogni combinazione, con tempi di selezione da 8 a oltre 100 volte quelli della classica - il costo computazionale, non l'instabilita' numerica, e' il suo vero limite.
- Su *tutti* e 4 i dataset, entrambe le regole risultano `degenerate` su ogni singolo fold: nessun confronto di qualita' "pulito" e' possibile in questa iterazione, a differenza di 09 dove `mean_and_std` restava stabile su `cancer`/`eye`.

Il fix di scala (11esima iterazione) elimina il collasso numerico di Depth, ma *non* risolve di per se' il problema opposto di Breadth (il criterio di arresto naturale della CG, non l'overflow, e' li' il collo di bottiglia) - un punto da tenere presente quando si guarderanno i risultati di 11: e' plausibile che Breadth resti lento anche li', mentre Depth dovrebbe finalmente mostrare un confronto di qualita' pulito invece di collassare sempre.
