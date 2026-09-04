#set heading(numbering: "1.")

= Meta-kernel (kernel misto)

Nona iterazione, richiesta dal relatore: la CG usata fin qui (03-08) pesca sempre da un pool statico, l'espansione quadratica (grado 2 fisso) delle sole feature base, calcolata una volta sola prima di partire. Qui si testa un'alternativa - il *meta-kernel* - dove il pool viene rigenerato a ogni round della CG come espansione quadratica di base $union$ colonne già selezionate: il grado dei monomi non è più fissato (base$times$base resta grado 2, base$times$(colonna selezionata) sale a grado 3, (colonna selezionata)$times$se stessa a grado 4, e così via, senza limite superiore in questo run).

Stessa struttura nested CV di 08 ($K_"OUTER"=5$, $K_"INNER"=5$, regola `mean_and_std`, motore `warm_primal`), ma ogni giro interno esegue *due* algoritmi di column generation sugli stessi fold - quello classico (pool statico, identico a 08) e il meta-kernel - condividendo la stessa griglia SVC_KT di riferimento (che non dipende dall'algoritmo di generazione delle colonne, lavora sempre e solo sul dataset base). Griglia $C times lambda$: 13 valori di $C$ (${10^{-3}, ..., 10^3}$) $times$ $lambda in {0,1,2,3}$, 52 combinazioni per algoritmo per variante per outer fold.

== Dataset

Cinque dataset, scelti per testare il meta-kernel su scale e strutture diverse da quelle usate in 01-08 (mai stressato il kernel oltre grado 2 su quelli):

- *cancer* (Breast Cancer Wisconsin, 569 righe, 30 feature) - già usato in 08, qui come controllo: sappiamo già che bastano 0-1 feature quadratiche.
- *eye* (Eye State, 14980 righe, 14 feature) - dataset medio, mai visto dal meta-kernel prima.
- *gamma* (MAGIC Gamma Telescope, 19020 righe, 10 feature) - il più grande per numero di righe, pool grado-2 piccolo ($binom(10,2)+10=65$ candidati).
- *spambase* (4601 righe, 57 feature) - il pool grado-2 più grande ($binom(57,2)+57=1710$ candidati).
- *ttt* (Tic-Tac-Toe Endgame, 958 righe, 27 feature one-hot da 9 celle categoriche x/o/b) - il tris (vittoria) è *esattamente* il prodotto di 3 indicatori "cella $i$ è x", un vero monomio di grado 3, non solo un pattern difficile da approssimare.

== cancer

#align(center)[
  #image("cancer/risultati_meta/confronto_svm_normale.svg", width: 90%)
]
#align(center)[
  #image("cancer/risultati_meta/confronto_svm_sbilanciata.svg", width: 90%)
]

#align(center)[
  #image("cancer/risultati_meta/metriche_normale.svg", width: 90%)
]
#align(center)[
  #image("cancer/risultati_meta/metriche_sbilanciata.svg", width: 90%)
]

#align(center)[
  #image("cancer/risultati_meta/n_selected_normale.svg", width: 45%)
  #image("cancer/risultati_meta/grado_massimo_normale.svg", width: 45%)
]
#align(center)[
  #image("cancer/risultati_meta/n_selected_sbilanciata.svg", width: 45%)
  #image("cancer/risultati_meta/grado_massimo_sbilanciata.svg", width: 45%)
]

#align(center)[
  #image("cancer/risultati_meta/tempo_normale.svg", width: 30%)
  #image("cancer/risultati_meta/tempo_selezione_normale.svg", width: 30%)
  #image("cancer/risultati_meta/combo_falliti_normale.svg", width: 30%)
]

#align(center)[
  #image("cancer/risultati_meta/griglia_mcc_normale.svg", width: 90%)
]

== eye

#align(center)[
  #image("eye/risultati_meta/confronto_svm_normale.svg", width: 90%)
]
#align(center)[
  #image("eye/risultati_meta/confronto_svm_sbilanciata.svg", width: 90%)
]

#align(center)[
  #image("eye/risultati_meta/metriche_normale.svg", width: 90%)
]
#align(center)[
  #image("eye/risultati_meta/metriche_sbilanciata.svg", width: 90%)
]

#align(center)[
  #image("eye/risultati_meta/n_selected_normale.svg", width: 45%)
  #image("eye/risultati_meta/grado_massimo_normale.svg", width: 45%)
]
#align(center)[
  #image("eye/risultati_meta/n_selected_sbilanciata.svg", width: 45%)
  #image("eye/risultati_meta/grado_massimo_sbilanciata.svg", width: 45%)
]

#align(center)[
  #image("eye/risultati_meta/tempo_normale.svg", width: 30%)
  #image("eye/risultati_meta/tempo_selezione_normale.svg", width: 30%)
  #image("eye/risultati_meta/combo_falliti_normale.svg", width: 30%)
]

#align(center)[
  #image("eye/risultati_meta/griglia_mcc_normale.svg", width: 90%)
]

== gamma

Il meta-kernel collassa su *tutti* i 5 outer fold, entrambe le varianti - vedi @sec-collasso. Niente `metriche_*`/`confronto_svm_*`/`tempo_*`: nessun fold pulito da cui calcolarli.

#align(center)[
  #image("gamma/risultati_meta/degenerate_normale.svg", width: 45%)
  #image("gamma/risultati_meta/degenerate_sbilanciata.svg", width: 45%)
]

#align(center)[
  #image("gamma/risultati_meta/combo_falliti_normale.svg", width: 45%)
  #image("gamma/risultati_meta/combo_falliti_sbilanciata.svg", width: 45%)
]

#align(center)[
  #image("gamma/risultati_meta/n_selected_normale.svg", width: 45%)
  #image("gamma/risultati_meta/grado_massimo_normale.svg", width: 45%)
]

#align(center)[
  #image("gamma/risultati_meta/tempo_selezione_normale.svg", width: 30%)
  #image("gamma/risultati_meta/griglia_mcc_normale.svg", width: 60%)
]

== spambase

Stesso collasso totale di `gamma` - vedi @sec-collasso.

#align(center)[
  #image("spambase/risultati_meta/degenerate_normale.svg", width: 45%)
  #image("spambase/risultati_meta/degenerate_sbilanciata.svg", width: 45%)
]

#align(center)[
  #image("spambase/risultati_meta/combo_falliti_normale.svg", width: 45%)
  #image("spambase/risultati_meta/combo_falliti_sbilanciata.svg", width: 45%)
]

#align(center)[
  #image("spambase/risultati_meta/n_selected_normale.svg", width: 45%)
  #image("spambase/risultati_meta/grado_massimo_normale.svg", width: 45%)
]

#align(center)[
  #image("spambase/risultati_meta/tempo_selezione_normale.svg", width: 30%)
  #image("spambase/risultati_meta/griglia_mcc_normale.svg", width: 60%)
]

== ttt

#align(center)[
  #image("ttt/risultati_meta/confronto_svm_normale.svg", width: 90%)
]
#align(center)[
  #image("ttt/risultati_meta/confronto_svm_sbilanciata.svg", width: 90%)
]

#align(center)[
  #image("ttt/risultati_meta/metriche_normale.svg", width: 90%)
]
#align(center)[
  #image("ttt/risultati_meta/metriche_sbilanciata.svg", width: 90%)
]

#align(center)[
  #image("ttt/risultati_meta/n_selected_normale.svg", width: 45%)
  #image("ttt/risultati_meta/grado_massimo_normale.svg", width: 45%)
]
#align(center)[
  #image("ttt/risultati_meta/n_selected_sbilanciata.svg", width: 45%)
  #image("ttt/risultati_meta/grado_massimo_sbilanciata.svg", width: 45%)
]

#align(center)[
  #image("ttt/risultati_meta/degenerate_normale.svg", width: 30%)
  #image("ttt/risultati_meta/combo_falliti_normale.svg", width: 30%)
  #image("ttt/risultati_meta/griglia_mcc_normale.svg", width: 30%)
]

= Analisi

== Perché non un test statistico

Stessa ragione di 08: con $K_"OUTER"=5$ punti appaiati, il Wilcoxon signed-rank esatto ha $p$-value minimo $2\/2^5=0.0625$, già sopra $alpha=0.05$ prima di Holm-Bonferroni. Si riporta solo media $plus.minus$ deviazione standard, e solo sui fold *non degenerate* (vedi sotto).

== Il fallback `degenerate` <sec-collasso>

Su `gamma` e `spambase` il meta-kernel manda in `failed` (non in `timed_out`) *tutte e 52* le combinazioni $C times lambda$ del giro interno, su *tutti e 5* gli outer fold, in entrambe le varianti: 260/260 combo fallite per dataset/variante. Non è una questione di budget - `n_combos_timed_out=0` in entrambi i casi, contro `n_combos_failed=260` - il solver arriva a un errore numerico prima ancora di esaurire il tempo assegnato (`TASK_TIME_BUDGET=1200`s), coerente con la diagnosi già fatta nella sessione precedente: la crescita illimitata del grado dei monomi porta a un collasso numerico, non a una lentezza. Il grado massimo raggiunto prima del collasso è comunque alto in entrambi i casi (14-48 su `gamma`, 12-22 su `spambase`).

`choose_combo` (vedi `svm_meta_kernel.py`) intercetta questo caso invece di far crashare tutta la pipeline: sceglie comunque un vincitore tra le combo "sporche" (quella più vicina a SVC_KT tra quelle con almeno un round completato prima del collasso, o in ultima istanza un fit sulle sole feature base) e marca il fold `degenerate=true`. Questi fold sono esclusi dai grafici di qualità (`metriche_`, `confronto_svm_`, `tempo_`) e restano visibili solo nei grafici diagnostici (`degenerate_`, `combo_falliti_`, `grado_massimo_`, `griglia_mcc_`) - motivo per cui `gamma` e `spambase` non hanno grafici di qualità per il meta-kernel: *zero* fold puliti, nessuna media calcolabile.

Su `ttt` il collasso è parziale: 2/5 fold `degenerate` in `normale`, 1/5 in `sbilanciata` (contro 0/5 in entrambe le varianti per `cancer` ed `eye`). Interessante: la dimensione del pool grado-2 di base *non* predice il collasso - `gamma` ha il pool più piccolo dei cinque (65 candidati) e collassa comunque del tutto, mentre `cancer` ha un pool più grande (495 candidati) e non collassa mai. La classica, per confronto, non collassa *mai* su nessun dataset (0 fold degenerate ovunque) - è per costruzione ferma al grado 2, quindi non ha modo di innescare la stessa instabilità numerica. Anche la classica ha comunque combinazioni fallite/timeout non trascurabili su `spambase` (158-167 su 260) e più raramente su `eye`/`ttt` - ma mai al punto da perdere un intero outer fold, perché basta *una* combinazione pulita su 52 per evitare il fallback degenerate.

== cancer: nessun cambiamento rispetto a 08

Media $plus.minus$ std sui fold puliti (5/5 in entrambe le varianti, nessun degenerate):

#align(center)[
  #table(
    columns: 4,
    align: left,
    [*variante*], [*MCC classica*], [*MCC meta*], [*MCC SVC_KT*],
    [normale], [$0.904 plus.minus 0.032$], [$0.900 plus.minus 0.035$], [$0.660 plus.minus 0.052$],
    [sbilanciata], [$0.901 plus.minus 0.034$], [$0.904 plus.minus 0.036$], [$0.660 plus.minus 0.052$],
  )
]

Entrambi gli algoritmi selezionano *zero* feature aggiuntive in tutti e 5 gli outer fold, entrambe le varianti - identico al risultato di 08. Il meta-kernel, potendo in teoria salire di grado, semplicemente non trova motivo di farlo: coerente con l'idea che su questo dataset le sole feature base già separano bene le classi.

== eye: meta leggermente sotto la classica, entrambe nettamente sopra SVC_KT

#align(center)[
  #table(
    columns: 4,
    align: left,
    [*variante*], [*MCC classica*], [*MCC meta*], [*MCC SVC_KT*],
    [normale], [$0.343 plus.minus 0.026$], [$0.321 plus.minus 0.034$], [$0.150 plus.minus 0.085$],
    [sbilanciata], [$0.349 plus.minus 0.042$], [$0.332 plus.minus 0.054$], [$0.160 plus.minus 0.060$],
  )
]

Nessun fold degenerate, ma *tutti e 5* i fold sono `fallback` (livello 2 - nessuna combinazione batte SVC_KT su tutte le metriche insieme, si sceglie la più vicina) per entrambi gli algoritmi ed entrambe le varianti: il dataset è oggettivamente difficile per questa famiglia di modelli (SVC_KT stesso ha MCC $approx 0.15$-$0.16$, ben lontano da 1). Il meta-kernel resta comunque competitivo con la classica (differenza $<0.03$ di MCC) e batte sempre SVC_KT con margine ampio. Il grado massimo selezionato dal meta-kernel sale poco sopra 2 solo in un fold su cinque per variante (grado 8 in `normale` fold 4, grado 4 in `sbilanciata` fold 4) - nella maggior parte dei fold si comporta come la classica.

== gamma e spambase: meta-kernel inutilizzabile così com'è

Nessun numero di qualità onesto da riportare - collasso totale (@sec-collasso). La classica, sullo stesso dataset e stessa griglia, funziona bene e batte SVC_KT con ampio margine:

#align(center)[
  #table(
    columns: 3,
    align: left,
    [*dataset*], [*variante*], [*MCC classica vs SVC_KT*],
    [gamma], [normale], [$0.685 plus.minus 0.011$ contro $-0.163 plus.minus 0.068$],
    [gamma], [sbilanciata], [$0.682 plus.minus 0.015$ contro $-0.187 plus.minus 0.031$],
    [spambase], [normale], [$0.836 plus.minus 0.015$ contro $0.697 plus.minus 0.079$ (3/5 fold, 2 fit finali falliti anche per la classica)],
    [spambase], [sbilanciata], [$0.856 plus.minus 0.022$ contro $0.694 plus.minus 0.062$ (4/5 fold)],
  )
]

Su `gamma`, in particolare, SVC_KT ha MCC *negativo* - il kernel lineare puro fa peggio di un classificatore casuale su questo dataset, mentre la SVM quadratica classica va molto bene. È esattamente il tipo di dataset dove il meta-kernel avrebbe potuto dare un vantaggio ulteriore (interazioni complesse tra feature continue), ma qui non arriva mai a un fit valido da confrontare.

== ttt: risultati onesti sui fold puliti

Media $plus.minus$ std sui soli fold non degenerate:

#align(center)[
  #table(
    columns: 5,
    align: left,
    [*variante*], [*MCC classica (5/5)*], [*MCC meta*], [*fold puliti (meta)*], [*MCC SVC_KT*],
    [normale], [$0.934 plus.minus 0.018$], [$0.931 plus.minus 0.000$], [3/5], [$0.954 plus.minus 0.026$],
    [sbilanciata], [$0.910 plus.minus 0.022$], [$0.932 plus.minus 0.011$], [4/5], [$0.954 plus.minus 0.026$],
  )
]

Il quadro è invariato rispetto alla versione preliminare di questa analisi (pre-collasso): il meta-kernel resta competitivo con la classica sui fold dove arriva a un fit valido, ma qui il confronto è onesto solo a metà - 2/5 e 1/5 fold rispettivamente sono `degenerate` e quindi esclusi, quindi le medie non sono a parità di numerosità. Da notare anche che, nei fold *non* degenerate, il grado massimo selezionato dal meta-kernel può comunque essere molto alto (fino a 58 in `sbilanciata`) senza che il fit finale fallisca - il collasso non è quindi una soglia fissa di grado, ma dipende dal dataset e dal punto $(C,lambda)$ specifico.

*Parsimonia*: dove il meta-kernel arriva a un fit pulito, tende a selezionare meno colonne della classica a parità (o quasi) di MCC - coerente con l'idea che potendo comporre direttamente monomi di grado 3 (il tris vero) non serva sommare tanti monomi di grado 2 per approssimare lo stesso pattern.

== Conclusione

Il meta-kernel senza limite di grado non è pronto per un confronto sistematico:

- Su *cancer* non cambia nulla (entrambi gli algoritmi restano sulle sole feature base).
- Su *eye* è leggermente sotto la classica ma stabile (nessun fold degenerate) e batte comunque SVC_KT con ampio margine.
- Su *ttt* resta competitivo e più parsimonioso sui fold dove converge, ma con 1-2 fold su 5 persi al fallback.
- Su *gamma* e *spambase* collassa completamente: tutte le 260 combinazioni $C times lambda$ provate per dataset/variante falliscono numericamente (mai per timeout), zero fold utilizzabili per un confronto di qualità. Sono anche i due dataset dove la classica ha il margine più ampio su SVC_KT - il caso in cui un guadagno dal meta-kernel sarebbe stato più interessante da vedere, e invece non c'è dato da riportare.

La causa resta la stessa identificata nella sessione precedente: crescita illimitata del grado dei monomi generati round dopo round, senza alcun limite (`max_degree_cap=None` in questo run per scelta esplicita, in attesa di un confronto col relatore). Non si trova qui una relazione semplice tra dimensione del pool base e collasso (il pool più piccolo, `gamma`, collassa comunque del tutto) - il fenomeno sembra dipendere dal dataset in un modo non ancora caratterizzato. La domanda se e come limitare il grado (cap fisso, o una regola di selezione che penalizza i gradi alti) resta aperta e rimandata a un'iterazione successiva.
