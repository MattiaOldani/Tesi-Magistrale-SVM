= Esperimenti SVM a kernel fisso <cap-fisso>

Questo capitolo riporta gli *esperimenti* sulla macchina a kernel fisso: la versione iniziale, le modifiche provate e la versione migliorata che ne risulta. I risultati sono mostrati per due dataset, scelti a priori:
- *`churn`* è il dataset con lo sbilanciamento maggiore ($5.4$:$1$).
- *`cancer`* è bilanciato ($1.68$:$1$), quasi linearmente separabile e opposto a `churn` per dimensioni.

Di conseguenza, `churn` è mostrato in *modalità sbilanciata* e `cancer` in *modalità normale*.

== Selezione singola <sec-fisso-singola>

=== Risultati sulla versione iniziale <sec-fisso-iniziale>

La versione iniziale usa la regola *`mean_and_std_0`*, cioè la sola media dei gradienti tra i fold, e il motore a freddo *`cold_barrier`*.

Il tempo riportato è il *tempo di esecuzione*: la somma dei tempi delle selezioni di colonne su tutta la griglia di $13$ valori di $C$, ciascuna misurata dalla costruzione del pool all'ultima colonna, più il fit finale.

#figure(
  table(
    fill: (x, y) => { if y == 0 { rgb(7, 27, 80).lighten(75%) } },
    columns: (1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    [*Dataset, grado*], [*MCC*], [*Colonne*], [*Tempo (s)*],
    [`churn`, $2$], [$0.626 plus.minus 0.031$], [$20$], [$175$],
    [`churn`, $3$], [$0.795 plus.minus 0.032$], [$94$], [$1710$],
    [`churn`, $4$], [$0.770 plus.minus 0.016$], [$136$], [$3940$],
    [`cancer`, $2$], [$0.933 plus.minus 0.028$], [$56$], [$233$],
    [`cancer`, $3$], [$0.891 plus.minus 0.033$], [$106$], [$861$],
    [`cancer`, $4$], [$0.809 plus.minus 0.046$], [$179$], [$3750$],
  ),
  caption: [Versione iniziale: MCC medio $plus.minus$ deviazione standard sui $5$ fold esterni, numero medio di colonne scelte e tempo di esecuzione medio.],
)

Il limite di tempo pesa sui gradi alti. A grado $4$ su `cancer` $41$ esecuzioni su $65$ raggiungono il limite di $5$ minuti, e su `churn` tutte e $65$. I modelli di questi casi sono troncati: su `churn` a grado $4$ nessuna selezione si conclude, e $C$ è scelto tra le selezioni scadute, con il secondo livello di fallback. I risultati ai gradi alti vanno quindi letti come censurati, non come il valore a convergenza. La versione iniziale sceglie molte colonne: fino a $179$ su `cancer` a grado $4$ e $136$ su `churn`.

=== Miglioramenti <sec-fisso-miglioramenti>

La macchina è stata modificata in due passi: prima la *regola di selezione*, poi il *motore*. Per ogni metrica di qualità e per il tempo le alternative sono confrontate a coppie con il test di Wilcoxon a segni @wilcoxon1945 con la correzione di Holm-Bonferroni @holm1979, come consigliato per il confronto di più metodi su più insiemi di dati @demsar2006.

*Regole di selezione.* Le $17$ regole della @sec-regole sono state confrontate a coppie. La tabella riporta, per le regole più significative, vittorie, sconfitte e pareggi nei $16$ confronti a coppie sull'MCC e sul tempo in modalità normale; la modalità sbilanciata e le altre metriche danno lo stesso ordinamento.

#figure(
  table(
    fill: (x, y) => {
      if y == 0 {
        rgb(7, 27, 80).lighten(75%)
      } else if y <= 2 {
        rgb(0, 255, 0).lighten(75%)
      } else if y >= 3 and y <= 4 {
        rgb(255, 255, 0).lighten(75%)
      } else if y >= 8 {
        rgb(255, 0, 0).lighten(75%)
      }
    },
    columns: (2fr, 1fr, 1fr),
    align: center + horizon,
    [*Regola*], [*MCC*], [*Tempo*],
    [`mean_and_std_3`], [$15$/$0$/$1$], [$16$/$0$/$0$],
    [`mean_and_std_2`], [$15$/$0$/$1$], [$14$/$1$/$1$],
    [`min_across_folds`], [$13$/$2$/$1$], [$14$/$1$/$1$],
    [`mean_and_std_1`], [$13$/$2$/$1$], [$11$/$3$/$2$],
    [`mean_and_std_0`], [$7$/$4$/$5$], [$3$/$6$/$7$],
    [`median`], [$3$/$4$/$9$], [$3$/$6$/$7$],
    [`maximize_mcc`], [$3$/$4$/$9$], [$11$/$3$/$2$],
    [`minimize_negatives`], [$0$/$14$/$2$], [$1$/$14$/$1$],
    [`max_across_folds`], [$0$/$15$/$1$], [$0$/$16$/$0$],
  ),
  caption: [Vittorie, sconfitte e pareggi delle regole più significative nei $16$ confronti a coppie, sull'MCC e sul tempo; solo modalità normale.],
)

Nei seguenti grafici sono mostrati *MCC medio* e *tempo medio* delle $17$ regole, ordinate dalla peggiore alla migliore secondo l'MCC.

#figure(
  image("../img/5/regole_mcc_churn.svg"),
  caption: [MCC medio delle $17$ regole su `churn` in modalità sbilanciata. Il dato è rappresentato come media e deviazione standard delle esecuzioni dalla peggiore alla migliore.],
)

#figure(
  image("../img/5/regole_mcc_cancer.svg"),
  caption: [MCC medio delle $17$ regole su `cancer` in modalità normale. Il dato è rappresentato come media e deviazione standard delle esecuzioni dalla peggiore alla migliore.],
)

#figure(
  image("../img/5/regole_tempo_churn.svg"),
  caption: [Tempo medio delle $17$ regole su `churn` in modalità sbilanciata. Il dato è rappresentato come media e deviazione standard delle esecuzioni dalla peggiore alla migliore.],
)

#figure(
  image("../img/5/regole_tempo_cancer.svg"),
  caption: [Tempo medio delle $17$ regole su `cancer` in modalità normale. Il dato è rappresentato come media e deviazione standard delle esecuzioni dalla peggiore alla migliore.],
)

Vincono le regole che richiedono che il gradiente sia negativo in modo *consistente* tra i vari fold:
- Le regole *`mean_and_std_2`* e *`mean_and_std_3`* non perdono alcun confronto sulla qualità rispetto alle altre.
- Le regole *`min_across_folds`* e *`mean_and_std_1`*, che chiedono la stessa consistenza in forma più severa o più debole, seguono con poche sconfitte.

La condizione di ingresso più restrittiva aggiunge inoltre *meno colonne*, e riduce così anche il tempo. Perdono invece le regole che si affidano a un solo fold: *`max_across_folds`*, a cui basta un fold con gradiente negativo, e *`minimize_negatives`*, che perdono quasi tutti i confronti sia sulla qualità sia sul tempo perché aggiungono colonne il cui gradiente è negativo solo per effetto di una particolare partizione dei dati. La media semplice *`mean_and_std_0`* e la mediana si collocano in posizione intermedia.

Tra `mean_and_std_2` e `mean_and_std_3` la qualità è equivalente, e la scelta si decide sul tempo: *`mean_and_std_3`* vince tutti e $16$ i confronti, mentre `mean_and_std_2` ne perde uno. Un valore di $lambda$ più alto rende più restrittiva la condizione di ingresso e riduce il numero di colonne aggiunte.

*Motore di ottimizzazione.* I sette motori della @sec-motore sono stati confrontati con la regola `mean_and_std_3` appena scelta.

Sulla qualità sono *indistinguibili*: sull'MCC tutti i $21$ confronti sono pareggi in entrambe le modalità, come atteso, perché il problema è convesso e i motori convergono alla stessa soluzione. Le differenze riguardano tempo e affidabilità.

#figure(
  table(
    fill: (x, y) => {
      if y == 0 { rgb(7, 27, 80).lighten(75%) } else if y == 6 { rgb(0, 255, 0).lighten(75%) } else if y == 7 {
        rgb(255, 255, 0).lighten(75%)
      }
    },
    columns: (2.75fr, 0.9fr, 0.8fr, 1fr, 1.5fr, 1fr),
    align: center + horizon,
    [*Motore*], [*`cancer`*], [*`churn`*], [*`german`*], [*`ionosphere`*], [*`sonar`*],
    [`cold_barrier`], [$2.4$], [$10.1$], [$86.8$], [$3.9$], [$23.9$],
    [`cold_barrier_crossover`], [$2.9$], [$10.7$], [$87.9$], [$3.9$], [$26.5$],
    [`cold_primal`], [$3.1$], [$59.4$], [$68.4$], [$4.5$], [$34.2$],
    [`cold_primal_numeric`], [$6.7$], [$126.5$], [$261.3$], [$10.3$], [$56.8$],
    [`cold_dual`], [$0.9$], [$23.8$], [$93.6$], [$2.1$], [$25.1$],
    [`warm_primal`], [$1.3$], [$9.4$], [$6.6$], [$2.0$], [$20.5$],
    [`svc_linear`], [$0.5$], [$9.3$], [$19.3$], [$1.7$], [$19.4$],
  ),
  caption: [Tempo mediano di un'esecuzione per motore e dataset in secondi.],
)

Le figure seguenti riportano il *tempo medio*, con *deviazione standard*, dei sette motori nelle varie esecuzioni. I motori sono ordinati dal più lento al più veloce. L'MCC, identico per tutti, non è mostrato.

#figure(
  image("../img/5/motori_tempo_churn.svg", width: 95%),
  caption: [Tempo medio di selezione dei sette motori su `churn` in modalità sbilanciata.],
)

#figure(
  image("../img/5/motori_tempo_cancer.svg", width: 95%),
  caption: [Tempo medio di selezione dei sette motori su `cancer` in modalità normale.],
)

I motori `warm_primal` e `svc_linear` sono i più veloci: sul tempo *`warm_primal`* vince $5$ confronti su $6$ senza sconfitte in entrambe le modalità, pareggiando solo con `svc_linear`, e a parità di dataset è da $1.1$ a $13$ volte più veloce di `cold_barrier`. Il motore *`svc_linear`* è altrettanto rapido ma *non affidabile*: fallisce $3$ esecuzioni su $90$ ed è l'unico dei sette motori a fallire, mentre *`warm_primal`*, come gli altri motori Gurobi, *non fallisce mai*.

Per il *fit finale*, dove le colonne sono già decise e non c'è un ciclo incrementale, il motore non incide sulla qualità. Sono stati confrontati i tre *motori a freddo*: convergono tutti nel $100%$ dei casi, ma come tempi il migliore è quello *`cold_barrier`*, già utilizzato per il fit finale.

=== Risultati sulla versione migliorata <sec-fisso-migliorata>

La versione migliorata usa quindi la *regola di selezione `mean_and_std_3`* con il *motore `warm_primal`*, entrambi vincitori nella sezione precedente.

#figure(
  table(
    fill: (x, y) => {
      if y == 0 {
        rgb(7, 27, 80).lighten(75%)
      } else if x == 1 and y >= 1 and y <= 3 {
        rgb(255, 0, 0).lighten(75%)
      } else if (x == 1 and y >= 4) or (x >= 2 and y >= 1) {
        rgb(0, 255, 0).lighten(75%)
      }
    },
    columns: (1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    [*Dataset, grado*], [*MCC*], [*Colonne*], [*Tempo (s)*],
    [`churn`, $2$], [$0.626 arrow.r 0.608$], [$20 arrow.r 10$], [$175 arrow.r 76$],
    [`churn`, $3$], [$0.795 arrow.r 0.781$], [$94 arrow.r 41$], [$1710 arrow.r 272$],
    [`churn`, $4$], [$0.770 arrow.r 0.767$], [$136 arrow.r 61$], [$3940 arrow.r 638$],
    [`cancer`, $2$], [$0.933 arrow.r 0.948$], [$56 arrow.r 13$], [$233 arrow.r 12$],
    [`cancer`, $3$], [$0.891 arrow.r 0.925$], [$106 arrow.r 15$], [$861 arrow.r 29$],
    [`cancer`, $4$], [$0.809 arrow.r 0.883$], [$179 arrow.r 26$], [$3750 arrow.r 219$],
  ),
  caption: [Dalla versione iniziale (a sinistra della freccia) alla migliorata: MCC, numero di colonne scelte e tempo di esecuzione calcolati come media.],
)

*Effetto dei miglioramenti.* Le due modifiche riducono molto il costo e la dimensione dei modelli. Le colonne scelte scendono di $2$-$7$ volte, il tempo di esecuzione di $2.3$-$30$ volte e le esecuzioni scadute a grado $4$ scompaiono. Le cause principali sono due:
+ Con *`mean_and_std_3`* entra solo una colonna con gradiente negativo consistente tra i fold, per cui la selezione si arresta prima.
+ Il *warm start* ha iterazioni più economiche di una ricostruzione da zero.

L'effetto sull'MCC dipende invece dal dataset.
- Su *`cancer`* sale a ogni grado perché le colonne escluse dalla regola più severa erano rumore, e il modello più piccolo generalizza meglio.
- Su *`churn`* scende dentro la deviazione standard: qui le colonne iniziali in più non erano dannose, e la selezione più severa non porta guadagni.

== Selezione multipla <sec-fisso-multipla>

=== Versione iniziale <sec-fisso-multipla-iniziale>

La selezione multipla non ha una vera *versione iniziale*. Il punto di partenza è il *profiling* della @sec-multipla-fisso, che aggiunge ad ogni round *tutte* le colonne negative. L'MCC a fine selezione è più basso, e il modello finale ha da $1.3$ a $230$ volte più colonne.

=== Miglioramenti <sec-fisso-multipla-miglioramenti>

*Regole di selezione.* Le cinque regole della @sec-multipla-fisso sono provate con il motore *`warm_primal`* e confrontate tramite il test di Friedman @friedman1937 con il post-hoc di Nemenyi @demsar2006.

#figure(
  table(
    fill: (x, y) => {
      if y == 0 { rgb(7, 27, 80).lighten(75%) } else if y >= 1 and y <= 2 { rgb(0, 255, 0).lighten(75%) } else if (
        y == 3
      ) { rgb(255, 255, 0).lighten(75%) }
    },
    columns: (1fr, 1fr, 1fr),
    align: center + horizon,
    [*Regola*], [*Rango medio MCC*], [*Rango medio tempo*],
    [`fix` $0.25%$], [$3.553$], [$2.307$],
    [`fix` $0.5%$], [$3.627$], [$2.407$],
    [`rel` $25%$], [$3.383$], [$3.693$],
    [`rel` $15%$], [$3.443$], [$3.947$],
    [`rel` $5%$], [$3.437$], [$4.247$],
    [$K = 1$], [$3.557$], [$4.400$],
  ),
  caption: [Rango medio di Friedman sull'MCC e sul tempo di esecuzione, ordinati per rango medio sul tempo dal migliore al peggiore.],
)

Sull'*MCC* il test di Friedman non rileva differenze: nessuna regola peggiora la qualità della selezione singola. Sul *tempo* la differenza è netta: le due regole fisse sono significativamente più veloci della selezione singola e delle regole relative. Tra queste, solo `rel` $25%$ si stacca in modo significativo da $K = 1$.

#figure(
  grid(
    columns: 2,
    image("../img/5/multipla_regole_tempo_churn.svg"), image("../img/5/multipla_regole_tempo_cancer.svg"),
  ),
  caption: [Tempo di esecuzione medio in scala logaritmica con la deviazione standard.],
)

È stato riscontrato comunque un problema: dopo un blocco di colonne il simplesso primale può restituire *`UNBOUNDED`* su un problema limitato, e il modello va ricostruito da zero. È il limite del *warm start*: aggiungere una colonna lascia ammissibile la base precedente, e lo stesso vale per un blocco di colonne, ma dopo un blocco grande la base di partenza può essere molto lontana da quella ottima, e il simplesso impiega molte iterazioni o perde stabilità numerica.

*Motore di ottimizzazione.* Come per le regole di selezione, tutti e quattro i motori della @sec-multipla-fisso sono stati confrontati con $K = 1$ tramite il test di Friedman @friedman1937 con il post-hoc di Nemenyi @demsar2006.

#figure(
  table(
    fill: (x, y) => {
      if y == 0 { rgb(7, 27, 80).lighten(75%) } else if y >= 1 and y <= 2 { rgb(0, 255, 0).lighten(75%) }
    },
    columns: (1fr, 1fr, 1fr, 1fr, 1.2fr),
    align: center + horizon,
    [*Regola*], [*`warm_primal`*], [*`barrier`*], [*`ibrido` \ (errore)*], [*`ibrido` \ (errore o pivot)*],
    [`fix` $0.25%$], [$2.307$], [$2.387$], [$2.747$], [$2.493$],
    [`fix` $0.5%$], [$2.407$], [$2.647$], [$2.093$], [$1.807$],
    [`rel` $25%$], [$3.693$], [$3.280$], [$3.573$], [$3.447$],
    [`rel` $15%$], [$3.947$], [$4.240$], [$3.747$], [$3.753$],
    [`rel` $5%$], [$4.247$], [$5.473$], [$4.273$], [$4.327$],
    [$K = 1$], [$4.400$], [$2.973$], [$4.567$], [$5.173$],
  ),
  caption: [Rango medio di Friedman sul tempo di esecuzione.],
)

*Risultati.* Il motore *`barrier`* non ha una base da mantenere. Diventa il motore più veloce ma non sulle celle leggere, dove è più lento di `warm_primal` perché ogni round è un'ottimizzazione da zero, mentre il warm start fa pochi pivot. Il primo motore *`ibrido`* prende il meglio dei due solo in parte: risolve i fallimenti, ma il suo tempo resta quasi quello di `warm_primal`. Infatti, il simplesso è lento anche quando non si rompe, perché dopo un blocco grande richiede moltissime iterazioni, e lo stato `UNBOUNDED` arriva spesso. Il passaggio al metodo a barriera va quindi *anticipato* quando il simplesso diventa costoso, non solo quando fallisce.

*Calibrazione della soglia sui pivot.* La soglia è calibrata sulle esecuzioni già disponibili, e il costo di un round è misurato in iterazioni del simplesso per riga del modello (*pivot per riga*).

#figure(
  image("../img/5/multipla_soglia_pivot.svg"),
  caption: [Tempo totale delle esecuzioni di selezione al variare della soglia $T$.],
)

Il minimo è piatto tra $T = 3$ e $T = 4$. Si sceglie $T = 3$, con un *guadagno possibile* del $73%$. Il *guadagno reale* è però *minore* perché il motore si accorge del round costoso solo dopo averlo pagato. Il passaggio riguarda tutti i fold perché la crescita dei pivot è simile tra i fold.

#figure(
  table(
    fill: (x, y) => {
      if y == 0 {
        rgb(7, 27, 80).lighten(75%)
      } else if (x == 4 and y not in (0, 9, 14, 15)) or (x == 2 and y in (9, 14)) {
        rgb(0, 255, 0).lighten(75%)
      } else if x == 4 and y == 15 {
        rgb(255, 255, 0).lighten(75%)
      }
    },
    columns: (1.5fr, 1.2fr, 0.8fr, 0.9fr, 1fr, 1fr),
    align: center + horizon,
    inset: 4.75pt,
    [*Dataset, grado*],
    [*`warm_primal`*],
    [*`barrier`*],
    [*`ibrido` \ (errore)*],
    [*`ibrido` \ (errore o pivot)*],
    [*Passaggi*],

    [`cancer`, $2$], [$1.18$], [$0.50$], [$1.11$], [$1.52$], [$0$/$910$],
    [`cancer`, $3$], [$1.41$], [$0.87$], [$1.40$], [$1.71$], [$0$/$910$],
    [`cancer`, $4$], [$0.99$], [$0.93$], [$0.99$], [$1.29$], [$24$/$910$],
    [`ionosphere`, $2$], [$1.23$], [$0.66$], [$1.18$], [$1.60$], [$0$/$910$],
    [`ionosphere`, $3$], [$5.91$], [$3.66$], [$5.84$], [$6.77$], [$24$/$910$],
    [`ionosphere`, $4$], [$3.32$], [$3.33$], [$3.28$], [$4.17$], [$322$/$910$],
    [`churn`, $2$], [$0.97$], [$0.89$], [$0.89$], [$1.18$], [$103$/$910$],
    [`churn`, $3$], [$0.98$], [$0.91$], [$1.05$], [$1.26$], [$332$/$910$],
    [`churn`, $4$], [$0.57$], [$1.12$], [$0.49$], [$1.08$], [$740$/$910$],
    [`german`, $2$], [$1.11$], [$0.12$], [$0.98$], [$1.28$], [$0$/$910$],
    [`german`, $3$], [$2.40$], [$1.46$], [$2.20$], [$2.76$], [$212$/$910$],
    [`german`, $4$], [$1.99$], [$4.21$], [$2.00$], [$4.45$], [$855$/$910$],
    [`sonar`, $2$], [$2.79$], [$2.08$], [$2.30$], [$3.17$], [$0$/$910$],
    [`sonar`, $3$], [$15.68$], [$20.27$], [$13.09$], [$15.12$], [$207$/$910$],
    [`sonar`, $4$], [$0.68$], [$0.70$], [$0.68$], [$0.71$], [$910$/$910$],
  ),
  caption: [Speedup del tempo di esecuzione rispetto a $K = 1$ con la regola `fix` $0.25%$.],
) <tab:multipla_motori_speedup>

#figure(
  image("../img/5/multipla_motori_accelerazione.svg"),
  caption: [Accelerazione del tempo di esecuzione con la regola `fix` $0.25%$.],
)

Con `fix` $0.25%$ il secondo `ibrido` è il motore più veloce in $13$ celle su $15$: il passaggio al metodo a barriera non scatta mai sulle celle leggere e quasi sempre su quelle pesanti, per cui ottiene il meglio dei due motori senza sapere in anticipo quale usare. Le selezioni costano circa un terzo in meno che con `warm_primal`.

=== Risultati sulla versione migliorata <sec-fisso-multipla-migliorata>

Le due regole più veloci non differiscono in modo significativo sull'MCC, e sul tempo nessuna delle due domina. La configurazione scelta è quindi *`fix` $0.25%$* con il *motore `ibrido`*.

*Risultati.* La selezione multipla, come indicato prima, non ha una versione iniziale con cui confrontarsi: il riferimento diventa la selezione singola. La @tab-fisso-multipla riporta il passaggio da $K = 1$ alla configurazione scelta.

#figure(
  table(
    fill: (x, y) => {
      let mcc = "rgrggryggyrgggr"
      let cols = "rrrrrryrryrrgrr"
      let time = "ggggggggggggggr"
      let color = (g: rgb(0, 255, 0), y: rgb(255, 255, 0), r: rgb(255, 0, 0))
      if y == 0 {
        rgb(7, 27, 80).lighten(75%)
      } else if x == 1 {
        color.at(mcc.at(y - 1)).lighten(75%)
      } else if x == 2 {
        color.at(cols.at(y - 1)).lighten(75%)
      } else if x == 3 {
        color.at(time.at(y - 1)).lighten(75%)
      }
    },
    columns: (1fr, 1fr, 1fr, 1fr),
    align: center + horizon,
    [*Dataset, grado*], [*MCC*], [*Colonne*], [*Tempo (s)*],
    [`cancer`, $2$], [$0.948 arrow.r 0.929$], [$13$ $arrow.r$ $15$], [$12$ $arrow.r$ $8$],
    [`cancer`, $3$], [$0.925 arrow.r 0.937$], [$15$ $arrow.r$ $42$], [$29$ $arrow.r$ $18$],
    [`cancer`, $4$], [$0.883 arrow.r 0.866$], [$26$ $arrow.r$ $114$], [$219$ $arrow.r$ $178$],
    [`ionosphere`, $2$], [$0.636 arrow.r 0.683$], [$26$ $arrow.r$ $28$], [$10$ $arrow.r$ $7$],
    [`ionosphere`, $3$], [$0.642 arrow.r 0.679$], [$361$ $arrow.r$ $425$], [$312$ $arrow.r$ $48$],
    [`ionosphere`, $4$], [$0.571 arrow.r 0.553$], [$141$ $arrow.r$ $2569$], [$1709$ $arrow.r$ $434$],
    [`churn`, $2$], [$0.625 arrow.r 0.625$], [$11$ $arrow.r$ $11$], [$72$ $arrow.r$ $63$],
    [`churn`, $3$], [$0.791 arrow.r 0.818$], [$38$ $arrow.r$ $51$], [$243$ $arrow.r$ $197$],
    [`churn`, $4$], [$0.802 arrow.r 0.805$], [$69$ $arrow.r$ $112$], [$606$ $arrow.r$ $544$],
    [`german`, $2$], [$0.386 arrow.r 0.386$], [$37$ $arrow.r$ $37$], [$57$ $arrow.r$ $48$],
    [`german`, $3$], [$0.259 arrow.r 0.257$], [$235$ $arrow.r$ $294$], [$994$ $arrow.r$ $348$],
    [`german`, $4$], [$0.166 arrow.r 0.216$], [$315$ $arrow.r$ $1292$], [$5154$ $arrow.r$ $1226$],
    [`sonar`, $2$], [$0.615 arrow.r 0.644$], [$143$ $arrow.r$ $141$], [$61$ $arrow.r$ $19$],
    [`sonar`, $3$], [$0.457 arrow.r 0.517$], [$1030$ $arrow.r$ $1761$], [$6354$ $arrow.r$ $431$],
    [`sonar`, $4$], [$0.468 arrow.r 0.427$], [$174$ $arrow.r$ $44093$], [$8460$ $arrow.r$ $11881$],
  ),
  caption: [Dalla selezione singola (a sinistra della freccia) alla selezione multipla. MCC, numero di colonne scelte e tempo di esecuzione calcolati con la media.],
) <tab-fisso-multipla>

L'*MCC* resta vicino a quello di $K = 1$ con differenze in entrambe le direzioni. Il *tempo* scende in tutte le celle tranne `sonar` a grado $4$, sempre al limite di tempo. Le colonne aumentano perché un blocco fa entrare anche colonne che, aggiunte una alla volta, non sarebbero mai state scelte.
