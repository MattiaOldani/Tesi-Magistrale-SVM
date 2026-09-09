#set heading(numbering: "1.")

= Il motore giusto per il fit finale

Quattordicesima iterazione, nata da un limite scoperto scrivendo l'analisi della 13: il fit finale (un unico QP monolitico, tutte le colonne selezionate insieme, senza mai chiamare `add_column` - a differenza della ricerca incrementale, che resta warm-started) può fallire per errore numerico di Gurobi (`GRB.NUMERIC`, simplesso primale `Method=0`) anche quando l'intera selezione a monte è riuscita senza un solo fallimento. Su `orange` questo aveva reso invalutabili 3 fold su 5 di `meta_exhaustive` in variante sbilanciata, più un fold di `classic` per variante - un problema di solver, non di algoritmo.

`warm_primal` (la scelta storica per la ricerca incrementale, capitolo 04 della tesi) non è un candidato qui: su un solve one-shot, senza mai riusare una base precedente, `warm_primal` è meccanicamente identico a `cold_primal` (`Method=0` a freddo) - confrontarli sarebbe un confronto contro se stesso.

== Primo giro: sei motori, stesso problema

Sei motori, tutti applicati agli STESSI identici problemi (stesse feature già selezionate e congelate in `final_orange.json` della 13, stesso $C$, nessuna nuova column generation) per ognuna delle 20 combinazioni fold$times$variante$times$algoritmo:

#align(center)[
  #table(
    columns: 4,
    align: left,
    [*motore*], [*come risolve*], [*successi*], [*tempo medio (max)*],
    [`cold_barrier`], [Gurobi Method=2 (barrier), Crossover=0], [20/20], [3.31s (23.2s)],
    [`cold_barrier_crossover`], [Method=2, Crossover=1], [20/20], [3.50s (25.7s)],
    [`cold_dual`], [Method=1 (simplesso duale)], [20/20], [7.27s (21.0s)],
    [`cold_primal` (attuale)], [Method=0, a freddo], [15/20], [92.1s (1135.6s)],
    [`cold_primal_numeric`], [Method=0, NumericFocus=3], [12/20], [46.0s (177.3s)],
    [`svc_linear`], [sklearn SVC(kernel="linear")], [10/20], [1.6s (4.2s)],
  )
]

Tre risultati netti. Primo: `cold_barrier`, `cold_barrier_crossover` e `cold_dual` arrivano a 20/20 - su ogni combinazione dove più motori riescono, l'MCC coincide esattamente a 6 decimali (il problema è strettamente convesso per la regolarizzazione $L_2$ su $w$: l'ottimo è unico, cambia solo il percorso per raggiungerlo). Secondo: `cold_primal` fallisce esattamente sui 5 casi già noti dalla 13 (i 3 sbilanciata/meta\_exhaustive più i 2 classic, uno per variante) - riproduzione pulita della diagnosi precedente. Terzo, e controintuitivo: `NumericFocus=3` *peggiora* `cold_primal` invece di correggerlo (12/20 contro 15/20) - più cautela numerica non significa automaticamente più affidabilità. `svc_linear` fallisce a metà (10/20), senza un pattern chiaro legato a $C$ o alla dimensione del problema (fallisce anche a 27 feature, grado 2) - molto meno affidabile di quanto il precedente storico (capitolo 04, dove falliva solo a $C$ alta su altri dataset) suggerisse.

== Secondo giro: NumericFocus aiuta i già vincenti?

Ipotesi naturale: se NumericFocus ha peggiorato un motore fragile, forse velocizza uno già stabile. Verificato applicandolo anche a `cold_barrier`, `cold_barrier_crossover` e `cold_dual`:

#align(center)[
  #table(
    columns: 3,
    align: left,
    [*motore*], [*tempo medio*], [*tempo max*],
    [`cold_barrier_crossover`], [3.54s], [23.7s],
    [`cold_barrier`], [3.96s], [31.7s],
    [`cold_barrier_numeric`], [5.89s], [41.1s],
    [`cold_barrier_crossover_numeric`], [5.80s], [40.7s],
    [`cold_dual`], [9.47s], [24.4s],
    [`cold_dual_numeric`], [27.51s], [65.5s],
  )
]

Risposta netta: no. NumericFocus rallenta tutti e tre (barrier +50% circa, dual quasi 3 volte più lento), senza correggere alcun fallimento che non c'era già (tutti e sei a 20/20, MCC identico ovunque). Ha senso a posteriori: forza un percorso più cauto anche quando non serve.

Motore scelto: *`cold_barrier_crossover`* - tempo indistinguibile da `cold_barrier` puro (differenza nel rumore di sistema, non un pattern), con il vantaggio di restituire una soluzione su un vertice del poliedro invece che un punto interno (igiene numerica, non un vantaggio di qualità: per un problema strettamente convesso l'ottimo è unico, il crossover lo esprime solo in una forma diversa - verificato, MCC identico con o senza in ogni singolo confronto).

== Rifare il fit finale della 13

Con `ColdBarrierCrossoverFit` al posto di `WarmFold` (SOLO nel fit finale - la ricerca incrementale resta invariata, warm-started, Method=0), tutte e 20 le combinazioni della 13 sono state rivalutate:

#align(center)[
  #image("orange/risultati_motore_migliore/metriche_normale.svg", width: 80%)
]
#align(center)[
  #image("orange/risultati_motore_migliore/metriche_sbilanciata.svg", width: 80%)
]

*Tutte e 20 riescono ora* (prima 15/20) - recuperati esattamente i 5 fold falliti, nessuna sorpresa altrove: sulle 15 combinazioni già valide in 13, l'MCC del nuovo fit coincide esattamente con quello vecchio (verificato riga per riga), confermando che il cambio di motore non altera la soluzione, solo l'affidabilità nel raggiungerla.

#align(center)[
  #table(
    columns: 4,
    align: left,
    [*variante*], [*algoritmo*], [*margine (n fold)*], [*MCC medio (svm / SVC\_KT)*],
    [normale], [classic], [0.049 $plus.minus$ 0.099 (n=5)], [0.367 $plus.minus$ 0.044 / 0.355 $plus.minus$ 0.030],
    [normale], [meta\_exhaustive], [*0.303 $plus.minus$ 0.187 (n=5)*], [*0.425 $plus.minus$ 0.049* / 0.358 $plus.minus$ 0.029],
    [sbilanciata], [classic], [0.467 $plus.minus$ 0.660 (n=5)], [*0.450 $plus.minus$ 0.025* / 0.345 $plus.minus$ 0.137],
    [sbilanciata], [meta\_exhaustive], [*0.474 $plus.minus$ 0.901 (n=5)*], [0.426 $plus.minus$ 0.030 / 0.321 $plus.minus$ 0.195],
  )
]

Il confronto cambia sostanza rispetto alla 13, non solo dettaglio. Sulla normale il quadro è invariato: meta\_exhaustive supera nettamente classic, sia sul margine aggregato (0.303 contro 0.049) sia sull'MCC medio (0.425 contro 0.367), raggiungendo gradi massimi tra 11 e 18. Sulla sbilanciata - dove in 13 il confronto era fondato su soli 2 fold validi per meta\_exhaustive, e classic sembrava vincere nettamente (margine 0.541 contro 0.004) - con tutti e 5 i fold disponibili il quadro si ribalta in un sostanziale *pareggio sul margine aggregato* (0.474 contro 0.467, deviazioni standard ampiamente sovrapposte): meta\_exhaustive resta indietro sul solo MCC medio (0.426 contro 0.450) ma recupera sulle altre 6 metriche standard abbastanza da pareggiare il punteggio complessivo. La conclusione della 13 su questa variante - "il confronto resta inconcludente" - era corretta nella cautela ma per il motivo sbagliato: non serviva più dato, serviva un motore che non perdesse quello che già c'era.

#align(center)[
  #image("orange/risultati_motore_migliore/svc_poly_vs_degree_normale.svg", width: 90%)
]

Il risultato sulla domanda del relatore (SVC a kernel polinomiale puro, grado per grado) non cambia: quell'esperimento non dipende dal motore Gurobi discusso qui (usa `sklearn.svm.SVC`), resta grado 3 ottimo con degrado ai gradi successivi per saturazione numerica del kernel - vedi analisi della 13.

= Conclusione

Un bug di solver, non di algoritmo, aveva silenziosamente tolto dati proprio dal confronto più delicato (la variante sbilanciata, dove le metriche di SVC\_KT sono già deboli e ogni punto pesa di più). `cold_barrier_crossover` (Gurobi Method=2, Crossover=1) sostituisce `WarmFold` solo nel fit finale - mai nella ricerca incrementale, che resta warm-started - portando il tasso di successo dal 75% (15/20) al 100% (20/20) senza cambiare una sola cifra delle 15 soluzioni già corrette. Il risultato più importante non è la velocità (comunque netta: da minuti nel caso peggiore a pochi secondi) ma l'aver recuperato un confronto che sembrava perso: sulla variante sbilanciata, con i dati completi, ExhaustiveSearch non perde contro la column generation classica come sembrava dalla 13 - pareggia. Lezione di metodo per le iterazioni successive: quando un fit finale monolitico (nessun warm-start) inizia a fallire su problemi grandi, il primo sospetto deve andare al motore di ottimizzazione, non all'algoritmo a monte.
