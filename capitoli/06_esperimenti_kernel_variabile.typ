= Esperimenti SVM a kernel variabile <cap-variabile>

Questo capitolo riporta gli esperimenti sulla macchina a kernel variabile: la versione iniziale, le modifiche provate e la versione migliorata che ne risulta.

== Selezione singola <sec-variabile-singola>

Da questo momento, la lettera *N* indica la *modalità normale* e la lettera *S* indica la *modalità sbilanciata* quando viene trattata la modalità di risoluzione.

=== Risultati sulla versione iniziale <sec-variabile-iniziale>

La versione iniziale è stata provata su *`churn`* e *`orange`*  nelle due modalità.

#figure(
  table(
    fill: (x, y) => { if y == 0 { rgb(7, 27, 80).lighten(75%) } },
    columns: (1.55fr, 1.2fr, 0.8fr, 1fr, 1fr),
    align: center + horizon,
    [*Dataset, modalità*], [*MCC*], [*Colonne*], [*Grado massimo*], [*Tempo (s)*],
    [`churn` N], [$0.843 plus.minus 0.041$], [$446$], [$10$ (tetto)], [$7772$],
    [`churn` S], [$0.851 plus.minus 0.028$], [$892$], [$10$ (tetto)], [$4021$],
    [`orange` N], [$0.435 plus.minus 0.035$], [$267$], [$11$], [$2353$],
    [`orange` S], [$0.438 plus.minus 0.035$], [$177$], [$8$], [$924$],
  ),
  caption: [MCC medio $plus.minus$ deviazione standard, numero medio di colonne, grado massimo medio e tempo di esecuzione medio.],
)

Tra i due dataset *`orange`* è il più difficile: il suo MCC è circa la metà di quello di `churn`. I modelli sono *grandi*, con centinaia di colonne. Su *`churn`* il tetto sul grado è raggiunto in tutti i fold, per cui il risultato è troncato dal tetto e non dalla convergenza. Su *`orange`* la ricerca termina da sola, in media al grado $11$ in modalità normale e $8$ in quella sbilanciata.

#figure(
  grid(
    columns: 2,
    image("../img/6/baseline_fasi_tempo_churn.svg"), image("../img/6/baseline_fasi_tempo_orange.svg"),
    image("../img/6/baseline_fasi_candidati_churn.svg"), image("../img/6/baseline_fasi_candidati_orange.svg"),
  ),
  caption: [Tempo (in alto) e numero di candidati del pool (in basso) di ogni fase, in funzione del grado, in scala logaritmica.],
)

=== Miglioramenti <sec-variabile-miglioramenti>

Le tecniche sono state aggiunte una alla volta alla baseline. Delle tecniche della @sec-tecniche ne sono state adottate tre: lo *screening per correlazione*, il *criterio di arresto `patience`* e il *filtro sul peso*. Le altre perdono troppa qualità oppure rallentano l'esecuzione.

*Screening.* Tra i tre punteggi la *correlazione* è nettamente la migliore a ogni percentile, ed è l'unica che tenendo una quota alta del pool quasi non peggiora la qualità. Il tempo, con quei percentili, ha un guadagno modesto.

#figure(
  grid(
    columns: 1,
    image("../img/6/screening_delta_mcc.svg"),
    image("../img/6/screening_accelerazione.svg"),
  ),
  caption: [Differenza di MCC dalla baseline (sopra) e speedup (sotto) per i tre punteggi e i nove percentili tenuti.],
)

*Criterio di arresto.* Il criterio *`patience`* domina le altre varianti proposte. Con $N$ basso si ferma su cali temporanei dell'MCC e perde molta qualità. Al crescere di $N$ la perdita si annulla.

#figure(
  grid(
    columns: 1,
    image("../img/6/patience_delta_mcc.svg"),
    image("../img/6/patience_accelerazione.svg"),
  ),
  caption: [Differenza di MCC dalla baseline (sopra) e speedup (sotto) per i nove valori.],
)

#figure(
  grid(
    columns: 1,
    image("../img/6/patience_traiettoria_churn.svg"),
    image("../img/6/patience_traiettoria_orange.svg"),
  ),
  caption: [MCC medio sui fold interni lungo una selezione senza arresto, con il round migliore (stella). Sotto, per ogni valore di $N$, la freccia va dal round in cui `patience` fermerebbe la selezione al round a cui torna il modello (rollback), con il suo MCC.],
)

*Filtro sul peso.* A soglia $tau$ bassa il filtro taglia poco e la qualità resta invariata. Al crescere di $tau$ la macchina accelera molto, fino a $30$ volte, ma perde in MCC.

#figure(
  grid(
    columns: 1,
    image("../img/6/filtro_delta_mcc.svg"),
    image("../img/6/filtro_accelerazione.svg"),
  ),
  caption: [Differenza di MCC dalla baseline (sopra) e speedup (sotto) per le nove soglie $tau$.],
)

*Combinazione scelta.* Prese da sole le tre tecniche mostrano lo stesso compromesso: i valori blandi perdono poca qualità e accelerano poco, quelli aggressivi accelerano molto e perdono molta qualità. La macchina migliorata le combina con *valori blandi*, che insieme accelerano senza la stessa perdita. Le tecniche non sono indipendenti, per cui i valori non si scelgono uno alla volta: una restrizione progressiva con il test di Friedman @friedman1937 ha lasciato $12$ combinazioni:
- $p in {0.7, 0.8, 0.9}$.
- $tau in {0.1, 0.2}$.
- $N in {34, 55}$.

Nessuna differenza di qualità è significativa. La scelta si fa basandosi sul tempo: *screening $p = 0.8$* con *filtro $tau = 0.2$* e *`patience` $N = 34$*. È tra le più rapide e perde solo $0.011$ di MCC dalla migliore combinazione.

*Rimozione del tetto sul grado.* Con la macchina migliorata il tetto di $10$ su `churn` è tolto: screening, filtro e `patience` tagliano il pool e fermano la selezione, e la ricerca termina da sola in tutte le esecuzioni riuscite.

=== Risultati sulla versione migliorata <sec-variabile-migliorata>

La *versione migliorata* torna con la *griglia* di $C$ a $13$ valori vista l'introduzione di tecniche di contenimento del pool. La *baseline* usa invece la *griglia* di $C$ a $6$ valori. Per separare l'effetto delle tecniche da quello dei valori bassi di $C$, la versione migliorata è riportata anche ristretta agli stessi $6$ valori della baseline.

#figure(
  [
    #table(
      fill: (x, y) => {
        let code = ("rggg", "rggg", "gggg", "gggg")
        let color = (g: rgb(0, 255, 0), y: rgb(255, 255, 0), r: rgb(255, 0, 0))
        if y == 0 { rgb(7, 27, 80).lighten(75%) } else if x >= 1 { color.at(code.at(y - 1).at(x - 1)).lighten(75%) }
      },
      columns: (1.25fr, 1.25fr, 1fr, 1fr, 1.25fr),
      align: center + horizon,
      [*Dataset, \ modalità*], [*MCC*], [*Colonne*], [*Grado massimo*], [*Tempo*],
      [`churn` N], [$0.843 arrow.r 0.796$], [$446 arrow.r 79$], [$10.0 arrow.r 8.4$], [$7772 arrow.r 626$],
      [`churn` S], [$0.851 arrow.r 0.842$], [$892 arrow.r 204$], [$10.0 arrow.r 9.6$], [$4021 arrow.r 1287$],
      [`orange` N], [$0.435 arrow.r 0.463$], [$267 arrow.r 71$], [$11.0 arrow.r 6.6$], [$2353 arrow.r 575$],
      [`orange` S], [$0.438 arrow.r 0.525$], [$177 arrow.r 79$], [$8.0 arrow.r 4.6$], [$924 arrow.r 363$],
    )
    #table(
      fill: (x, y) => {
        let code = ("rggg", "rggg", "gggg", "gggg")
        let color = (g: rgb(0, 255, 0), y: rgb(255, 255, 0), r: rgb(255, 0, 0))
        if y == 0 { rgb(7, 27, 80).lighten(75%) } else if x >= 1 { color.at(code.at(y - 1).at(x - 1)).lighten(75%) }
      },
      columns: (1.25fr, 1.25fr, 1fr, 1fr, 1.25fr),
      align: center + horizon,
      [*Dataset, \ modalità*], [*MCC*], [*Colonne*], [*Grado massimo*], [*Tempo (s)*],
      [`churn` N], [$0.843 arrow.r 0.790$], [$446$ $arrow.r$ $83$], [$10.0 arrow.r 9.0$], [$7772$ $arrow.r$ $356$],
      [`churn` S], [$0.851 arrow.r 0.842$], [$892$ $arrow.r$ $204$], [$10.0 arrow.r 9.6$], [$4021$ $arrow.r$ $626$],
      [`orange` N], [$0.435 arrow.r 0.463$], [$267$ $arrow.r$ $71$], [$11.0 arrow.r 6.6$], [$2353$ $arrow.r$ $248$],
      [`orange` S], [$0.438 arrow.r 0.467$], [$177$ $arrow.r$ $28$], [$8.0 arrow.r 4.8$], [$924$ $arrow.r$ $138$],
    )
  ],
  caption: [Dalla baseline (a sinistra della freccia) alla versione migliorata sulla griglia da $13$ valori di $C$ (sopra) e sulla griglia da $6$ valori di $C$ (sotto). MCC, numero di colonne scelte, grado massimo e tempo di esecuzione sono calcolati come media.],
) <tab-variabile-migliorata-13>

#figure(
  grid(
    columns: 2,
    image("../img/6/baseline_migliorata_churn.svg"), image("../img/6/baseline_migliorata_orange.svg"),
  ),
  caption: [MCC contro tempo di esecuzione per baseline, versione migliorata a $13$ $C$ e a $6$ $C$. La divisione tra macchine avviene per colori. La divisione tra modalità avviene per forma. I marcatori grandi sono le medie sui $5$ fold esterni, quelli piccoli i singoli fold.],
)

#figure(
  grid(
    columns: 2,
    image("../img/6/fasi_tempo_churn.svg"), image("../img/6/fasi_tempo_orange.svg"),
    image("../img/6/fasi_candidati_churn.svg"), image("../img/6/fasi_candidati_orange.svg"),
  ),
  caption: [Tempo (in alto) e numero di candidati del pool (in basso) di ogni fase, in funzione del grado, in scala logaritmica, per baseline e versione migliorata.],
)

*Effetti dei miglioramenti.* La versione migliorata costa molto meno: il tempo di esecuzione scende da $2.5$ a $12.4$ volte sulla griglia di $13$ valori di $C$, e da $6.4$ a $21.8$ volte sugli stessi $6$ valori della baseline. I modelli sono da $2$ a $6$ volte più piccoli e di grado più basso: la ricerca termina da sola, senza tetto, e le colonne non crescono più con il grado. Sulla qualità l'effetto dipende dal dataset.

== Selezione multipla <sec-variabile-multipla>

=== Versione iniziale <sec-variabile-multipla-iniziale>

La selezione multipla non ha una vera e propria *versione iniziale*. Il punto di partenza è il *profiling* della @sec-multipla-variabile, che aggiunge a ogni round *tutte* le colonne negative: i modelli diventano più grandi e di grado più alto, e il simplesso warm si interrompe in molte esecuzioni.

=== Miglioramenti <sec-variabile-multipla-miglioramenti>

Le regole, le `patience` e i motori della @sec-multipla-variabile sono stati provati sulla macchina migliorata, con la selezione singola come riferimento.

#figure(
  grid(
    columns: 2,
    image("../img/6/multipla_churn_sbilanciata.svg"), image("../img/6/multipla_orange_normale.svg"),
  ),
  caption: [MCC medio contro tempo di esecuzione medio. Ogni regola è un segmento da `patience` $3$ a `patience` $5$. La stella e le linee nere sono la selezione singola.],
) <fig:multipla_variabile>

*Regole e `patience`.* La `patience` con valore $5$ è nettamente migliore della $3$: alza l'MCC con un costo temporale minimo. Il test di Friedman premia `fix` $5%$ e "condanna" `rel` $25%$ perché verso la fine di ogni fase i suoi blocchi diventano minuscoli e la `patience` scatta prima che l'MCC risalga. Sul tempo l'ordine è inverso: blocchi più grandi danno modelli migliori ma ricerche più lunghe.

*Configurazione scelta.* La configurazione migliore è *`fix` $5%$* con valore di *`patience` $5$*. I tre motori non differiscono né sull'MCC né sul tempo, ma `warm_primal` lascia incomplete $130$ esecuzioni su $1040$ e il metodo a barriera è molto più lento su `churn`. Il motore scelto è quindi l'*`ibrido`*

=== Risultati sulla versione migliorata <sec-variabile-multipla-migliorata>

Il riferimento è la selezione singola, con il confronto riportato nella @tab-variabile-multipla.

#figure(
  table(
    fill: (x, y) => {
      let code = ("grrg", "grrg", "grgg", "grrg")
      let color = (g: rgb(0, 255, 0), y: rgb(255, 255, 0), r: rgb(255, 0, 0))
      if y == 0 { rgb(7, 27, 80).lighten(75%) } else if x >= 1 { color.at(code.at(y - 1).at(x - 1)).lighten(75%) }
    },
    columns: (1.25fr, 1.25fr, 1fr, 1fr, 1.25fr),
    align: center + horizon,
    [*Dataset, \ modalità*], [*MCC*], [*Colonne*], [*Grado massimo*], [*Tempo (s)*],
    [`churn` N], [$0.796 arrow.r 0.836$], [$79$ $arrow.r$ $139$], [$8.4 arrow.r 10.2$], [$626$ $arrow.r$ $326$],
    [`churn` S], [$0.842 arrow.r 0.857$], [$204$ $arrow.r$ $304$], [$9.6 arrow.r 11.8$], [$1287$ $arrow.r$ $593$],
    [`orange` N], [$0.463 arrow.r 0.464$], [$71$ $arrow.r$ $133$], [$6.6 arrow.r 5.8$], [$575$ $arrow.r$ $271$],
    [`orange` S], [$0.525 arrow.r 0.527$], [$79$ $arrow.r$ $113$], [$4.6 arrow.r 4.8$], [$363$ $arrow.r$ $224$],
  ),
  caption: [Dalla selezione singola (a sinistra della freccia) alla selezione multipla. MCC, numero di colonne aggiunte, grado massimo e tempo di esecuzione calcolati come media.],
) <tab-variabile-multipla>

La selezione multipla ottiene la stessa qualità della selezione singola, con un MCC appena più alto in tutte e quattro le celle e in circa metà del tempo. I modelli sono più grandi, perché i blocchi fanno entrare anche colonne che una alla volta non sarebbero state scelte.
