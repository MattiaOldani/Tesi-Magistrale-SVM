= Selezione multipla di colonne

Le macchine dei Capitoli 4 e 5 aggiungono una sola colonna per iterazione: la regola di selezione sceglie il candidato con il punteggio più negativo, si risolve di nuovo il problema esteso e si ricalcolano i gradienti su tutto il pool. Il costo della selezione è quindi proporzionale al numero di colonne scelte, perché ogni colonna costa un'ottimizzazione e una scansione del pool. Nella column generation è pratica comune aggiungere a ogni iterazione più colonne con costo ridotto negativo @lubbecke2005 @desrosiers2005primer: le iterazioni diminuiscono, a fronte di problemi intermedi più grandi e di colonne scelte con informazione meno aggiornata.

Questo capitolo porta l'idea in entrambe le macchine, a kernel fisso (Capitolo 4) e a kernel variabile (Capitolo 5). Il primo passo è un profiling che misura quante colonne avrebbero gradiente negativo a ogni round; da questo si ricavano le regole che fissano quante colonne aggiungere. Le regole sono poi valutate nella macchina completa, con il protocollo nested, e la valutazione mostra che il motore `warm_primal` non regge sempre l'aggiunta di molte colonne alla volta. Per questo vengono confrontati quattro motori: `warm_primal`, il metodo a barriera e due motori ibridi. Profiling, regole e motori sono studiati prima a kernel fisso e poi a kernel variabile.

== Profiling: quante colonne sono negative

*Protocollo.* Il profiling usa la macchina migliorata del Capitolo 4 (regola `mean_and_std` con $lambda = 3$, motore `warm_primal`, gradi 2, 3 e 4, 13 valori di $C$, modalità normale e sbilanciata, 5 fold esterni) con una sola modifica: a ogni round si aggiungono *tutte* le colonne con punteggio negativo, senza alcuna soglia, e ci si ferma quando non ne resta nessuna. In tutto il capitolo $K$ indica il numero di colonne aggiunte in un round, e $K = 1$ è la macchina a una colonna per round dei Capitoli 4 e 5; il numero di fold resta $K_"out" = K_"in" = 5$. Si ottengono 130 esecuzioni per dataset e grado, di cui si registra a ogni round il numero di candidati negativi.

#page(flipped: true)[
#set par(justify: false)
#figure(
  table(
    columns: 8,
    align: (left, right, right, right, right, right, center, center),
    [*Dataset, grado*],
    [*Pool*],
    [*Negativi al round 0*],
    [*Round*],
    [*Colonne (tutte)*],
    [*Colonne ($K = 1$)*],
    [*MCC interno (tutte / $K = 1$)*],
    [*Non concluse*],

    [`cancer`, 2], [465], [0.6%], [1], [6], [1.5], [0.921 / 0.926], [–],
    [`cancer`, 3], [4960], [1.9%], [3], [136], [9], [0.883 / 0.912], [–],
    [`cancer`, 4], [40920], [0.5%], [5], [800], [15], [0.728 / 0.897], [9 scadute],
    [`ionosphere`, 2], [595], [2.7%], [3], [22], [10], [0.699 / 0.735], [–],
    [`ionosphere`, 3], [7140], [2.9%], [6], [516], [84], [0.749 / 0.807], [–],
    [`ionosphere`, 4], [66045], [1.9%], [6], [3369], [55], [0.694 / 0.742], [22 scadute],
    [`sonar`, 2], [1830], [5.7%], [6], [306], [63], [0.797 / 0.798], [–],
    [`sonar`, 3], [37820], [2.5%], [7], [3665], [1143], [0.894 / 0.977], [–],
    [`sonar`, 4], [595665], [2.4%], [1], [60626], [319], [0.547 / 0.782], [tutte scadute],
    [`german`, 2], [300], [8.0%], [5], [44], [32], [0.473 / 0.482], [–],
    [`german`, 3], [2600], [7.6%], [8], [328], [178], [0.438 / 0.558], [1 fallita],
    [`german`, 4], [17550], [6.2%], [8], [2241], [164], [0.577 / 0.597], [80 scadute],
    [`churn`, 2], [91], [9.9%], [3], [15], [9], [0.606 / 0.601], [–],
    [`churn`, 3], [455], [13.8%], [3], [100], [39], [0.709 / 0.726], [56 fallite],
    [`churn`, 4], [1820], [21%], [0], [410], [65], [0.579 / 0.765], [72 fallite, 27 scadute],
  ),
  caption: [Profiling con l'aggiunta di tutte le colonne negative a ogni round: mediane sulle 130 esecuzioni (5 fold esterni, 13 valori di $C$, 2 modalità) di ogni dataset e grado. "Negativi al round 0" è la quota del pool con punteggio negativo prima della prima aggiunta; "Colonne" è il numero di colonne aggiunte a fine selezione, con tutte le negative a ogni round e con la macchina del Capitolo 4 ($K = 1$); "Non concluse" conta le esecuzioni scadute per limite di tempo o fallite.],
)
]

*Le colonne negative sono poche.* Già al primo round i candidati con punteggio negativo sono una piccola frazione del pool: dallo 0.5% (`cancer`, grado 4) al 21% (`churn`, grado 4), e sotto il 3% su `cancer`, su `ionosphere` e su `sonar` ai gradi 3 e 4. Da un round al successivo il loro numero scende rapidamente, a circa il 20-30% del round precedente su `cancer`, `ionosphere`, `sonar` e `churn`, e al 45-60% su `german`. La selezione si chiude quindi in pochi round, al più 8 in mediana.

*Il kernel completo non serve.* Il profiling dà un argomento indipendente a favore dell'impostazione della tesi. Anche aggiungendo a ogni round *tutte* le colonne che la regola giudica utili, il criterio di arresto (nessun punteggio negativo residuo) scatta con una piccola parte del pool. In mediana le colonne finali sono l'1.3%, il 2.8% e il 2.0% del pool su `cancer` (gradi 2, 3 e 4), il 3.8%, il 7.2% e il 5.1% su `ionosphere`, il 13% su `german` ai gradi 3 e 4 e il 22-23% su `churn` ai gradi 3 e 4. Con una colonna per round la quota è ancora più bassa: lo 0.04% del pool su `cancer` a grado 4 e lo 0.05% su `sonar` a grado 4. Il kernel completo, che `SVC_KT` usa per intero in forma implicita, contiene quindi soprattutto direzioni che, alla soluzione trovata, non hanno gradiente negativo. L'argomento è più forte ai gradi alti; sui pool piccoli (`churn` e `german` a grado 2) anche la selezione a una colonna tiene circa il 10% dei candidati.

*Aggiungerle tutte peggiora la qualità.* L'aggiunta di tutte le negative abbassa l'MCC interno rispetto a $K = 1$ in ogni caso tranne `churn` a grado 2, con perdite fino a $0.169$ (`cancer`, grado 4) e $0.235$ (`sonar`, grado 4). Una spiegazione plausibile è che le colonne scelte nello stesso round sono valutate tutte con i moltiplicatori duali di partenza e non tengono conto l'una dell'altra: molte possono diventare superflue appena le altre entrano nel modello, ma restano. Su `churn` ai gradi 3 e 4 compaiono inoltre esecuzioni fallite, discusse più avanti: dopo l'aggiunta di un blocco grande di colonne il simplesso primale di Gurobi restituisce lo stato `UNBOUNDED`, impossibile per questo problema, che è limitato.

Il profiling suggerisce quindi una via intermedia: aggiungere più di una colonna per round, ma molte meno di tutte le negative.

== Regole di selezione multipla

Sia $N_"neg"$ il numero di candidati con punteggio negativo nel round corrente e $abs(P)$ la dimensione del pool del grado. Sono state definite due famiglie di regole, con tre valori relativi e quattro fissi, scelti sulle quantità misurate dal profiling:

#figure(
  table(
    columns: (0.85fr, 1.45fr, 1.75fr),
    align: center + horizon,
    [*Regola*], [*Colonne aggiunte nel round*], [*Valori*],
    [relativa (`rel`)], [$K = ceil(rho dot N_"neg")$], [$rho in {5%, 15%, 25%}$],
    [fissa (`fix`)], [$K = min(ceil(x dot abs(P)), N_"neg")$], [$x in {0.1%, 0.25%, 0.3%, 0.5%}$],
  ),
  caption: [Regole di selezione multipla: colonne aggiunte nel round e valori provati.],
)

In entrambe si aggiungono i $K$ candidati con il punteggio più negativo. La regola relativa si adatta al round: aggiunge molto all'inizio, quando le negative sono tante, e sempre meno verso la fine. La regola fissa aggiunge un numero costante di colonne, proporzionale al pool, finché ce ne sono abbastanza. Le percentuali fisse sono basse perché il profiling mostra che le negative sono già poche: sul pool di `sonar` a grado 4 lo 0.5% vale circa 3000 colonne per round, mentre su `churn` a grado 2 una sola. Il criterio di arresto non cambia: la selezione si ferma quando nessun punteggio è negativo. La regola di punteggio (`mean_and_std` con $lambda = 3$) resta quella del Capitolo 4. Con $K = 1$ si ritrova esattamente la macchina del Capitolo 4, che fa da riferimento. Il valore `fix` 0.25% è stato aggiunto dopo i primi risultati, come valore intermedio tra 0.1% e 0.5%, ed eseguito con tutti i motori; è la regola scelta per il confronto finale (Capitolo 9).

*Protocollo.* Le sette regole sono valutate nella macchina completa con il protocollo nested del Capitolo 3, sugli stessi fold, sugli stessi cinque dataset e ai gradi 2, 3 e 4: per ogni regola, ogni fold esterno e ogni modalità si sceglie $C$ con l'MCC interno più alto e si esegue il fit finale sul train esterno. Il riferimento $K = 1$ è la versione migliorata del Capitolo 4, non rieseguita. I tempi sono tempi di esecuzione nel senso del Capitolo 4 (selezioni su tutta la griglia di $C$ più fit finale) e il limite di tempo per esecuzione è quello del Capitolo 4. Il confronto tra le otto alternative ($K = 1$ e le sette regole) usa il test di Friedman @friedman1937 con il post-hoc di Nemenyi @demsar2006, con blocchi dati da dataset, modalità, grado e fold esterno: 150 blocchi, e una differenza critica di $0.857$ sul rango medio.

== Risultati con il motore `warm_primal`

#figure(
  table(
    columns: 3,
    align: center + horizon,
    [*Regola*], [*Rango medio MCC*], [*Rango medio tempo*],
    [`fix` 0.25%], [4.440], [*3.100*],
    [`fix` 0.5%], [4.643], [3.340],
    [`fix` 0.3%], [4.740], [3.407],
    [`fix` 0.1%], [4.620], [4.087],
    [`rel` 25%], [4.293], [5.080],
    [`rel` 15%], [4.340], [5.373],
    [`rel` 5%], [4.370], [5.767],
    [$K = 1$], [4.553], [5.847],
  ),
  caption: [Motore `warm_primal`: rango medio di Friedman (1 = migliore) sull'MCC del test esterno e sul tempo di esecuzione, su 150 blocchi (5 dataset, 2 modalità, 3 gradi, 5 fold esterni). MCC: $p = 0.63$; tempo: $p = 6 dot 10^(-46)$, differenza critica di Nemenyi $0.857$.],
)

*La qualità non cambia.* Sull'MCC del test esterno il test di Friedman non rileva differenze ($p = 0.63$): i ranghi medi delle otto alternative stanno tra $4.29$ e $4.74$, con $K = 1$ in mezzo. Aggiungere più colonne per round non peggiora i modelli finali, a differenza dell'aggiunta di tutte le negative del profiling.

*Il tempo cambia molto.* Sul tempo la differenza è netta ($p = 6 dot 10^(-46)$). Le quattro regole fisse sono significativamente più veloci di $K = 1$, mentre le tre regole relative non se ne distinguono (`rel` 25% resta poco sotto la differenza critica). Le regole fisse sono le migliori, con `fix` 0.25% in testa, seguita da `fix` 0.5% e `fix` 0.3%. Gli effetti maggiori sono ai gradi alti con pool grandi: su `sonar` a grado 3 il tempo di esecuzione scende da $6354$ a $436$ secondi in modalità normale e da $6846$ a $451$ in modalità sbilanciata con `fix` 0.3% (circa 15 volte), con un MCC che passa da $0.457$ e $0.471$ a $0.489$ e $0.508$; su `ionosphere` a grado 3 `fix` 0.5% è 6.3 e 6.7 volte più veloce di $K = 1$, con MCC $0.702$ contro $0.642$ (normale) e $0.671$ contro $0.701$ (sbilanciata); su `german` a grado 3 il guadagno è di circa 2.3 volte.

#figure(
  grid(
    columns: 2,
    image("../img/07_multipla_regole_g2_churn.svg"), image("../img/07_multipla_regole_g2_cancer.svg"),
    image("../img/07_multipla_regole_g3_churn.svg"), image("../img/07_multipla_regole_g3_cancer.svg"),
    image("../img/07_multipla_regole_g4_churn.svg"), image("../img/07_multipla_regole_g4_cancer.svg"),
  ),
  caption: [Motore `warm_primal`: MCC medio contro tempo di esecuzione (scala logaritmica) per $K = 1$ (stella) e per le sette regole, su `churn` (sbilanciata) e `cancer` (normale). Barre di errore: deviazione standard sui 5 fold esterni.],
)

*Dove `warm_primal` perde.* In tre casi le regole multiple sono più lente di $K = 1$.
- Su `churn` ai gradi 3 e 4 il motore si rompe: dopo un blocco di colonne il simplesso primale restituisce `UNBOUNDED` su un problema limitato. In questi casi il modello del fold è ricostruito da zero sulle colonne correnti e risolto di nuovo, ma le ricostruzioni sono molte (fino a 496 per modalità a grado 4, contro al più 22 negli altri dataset) e molte esecuzioni finiscono comunque per limite di tempo (247 in modalità sbilanciata a grado 4). Su `churn` a grado 4 ogni regola è da 1.5 a 3.1 volte più lenta di $K = 1$ in modalità sbilanciata.
- Su `sonar` a grado 4 tutte le 390 esecuzioni di ciascuna modalità raggiungono il limite di tempo: le regole accumulano da 16 a 26 mila colonne prima del limite e sono da 0.5 a 0.7 volte la velocità di $K = 1$. Come si vedrà, la cella resta al limite di tempo con qualunque motore.
- Su `cancer` a grado 4 le regole relative sono da 1.4 a 2 volte più lente di $K = 1$, pur scegliendo poche colonne al $C$ selezionato; la causa non è stata indagata.

Il caso di `churn` indica il limite del warm start. Aggiungere una colonna lascia ammissibile la base precedente (Capitolo 4), e lo stesso vale per un blocco di colonne; ma dopo un blocco grande la base di partenza può essere molto lontana da quella ottima, e il simplesso primale impiega molte iterazioni o perde la stabilità numerica. È l'ipotesi da cui nascono i confronti successivi: con molte colonne nuove un metodo che non dipende dalla base, come quello a barriera, potrebbe convenire.

== Motori per la selezione multipla

Sono stati confrontati quattro motori, con le stesse sette regole e lo stesso protocollo:
- `warm_primal`: il motore del Capitolo 4, con la ricostruzione del modello in caso di stato non ottimo;
- `barrier`: lo stesso modello persistente, ma risolto a ogni round con il metodo a barriera senza crossover. Non c'è una base da mantenere e un blocco grande non può romperla; in cambio, ogni round riparte da zero;
- *ibrido (errore)*: `warm_primal` finché un fold termina con uno stato diverso da ottimo o limite di tempo; da quel momento quel fold passa al metodo a barriera sullo stesso modello, senza ricostruirlo, e lo stato non ottimo viene risolto di nuovo;
- *ibrido (errore o pivot)*: come il precedente, ma il passaggio riguarda tutti e cinque i fold insieme e scatta anche quando un round di `warm_primal` richiede più di $T = 3$ iterazioni del simplesso per riga del modello. La soglia è stata calibrata come descritto più avanti.

Il metodo a barriera senza crossover restituisce una soluzione interna e non un vertice, quindi moltiplicatori duali in generale diversi da quelli del simplesso quando il problema è degenere. Sulla scelta delle colonne la differenza è piccola: su `cancer` le selezioni con `barrier` e con `warm_primal` coincidono in 1939 esecuzioni su 2340 (83%), e gli MCC finali coincidono.

Tutti e quattro i motori sono stati eseguiti su tutte le celle, `sonar` a grado 4 compresa, per cui ogni confronto usa gli stessi 150 blocchi (differenza critica $0.857$).

#figure(
  table(
    columns: 5,
    align: center + horizon,
    [*Rango medio tempo*], [*`warm_primal`*], [*`barrier`*], [*ibrido (errore)*], [*ibrido (errore o pivot)*],
    [`fix` 0.25%], [*3.100*], [*2.613*], [3.833], [3.480],
    [`fix` 0.5%], [3.340], [3.087], [*3.013*], [*2.420*],
    [`fix` 0.3%], [3.407], [4.253], [3.033], [2.867],
    [`fix` 0.1%], [4.087], [5.540], [4.027], [4.340],
    [`rel` 25%], [5.080], [4.347], [4.960], [4.827],
    [`rel` 15%], [5.373], [5.440], [5.213], [5.213],
    [`rel` 5%], [5.767], [6.993], [5.833], [5.887],
    [$K = 1$], [5.847], [3.727], [6.087], [6.967],
    [$p$ MCC], [0.63], [0.51], [0.65], [0.61],
  ),
  caption: [Rango medio di Friedman del tempo di esecuzione per ogni motore (1 = più veloce; $K = 1$ è sempre la macchina del Capitolo 4 con `warm_primal`). L'ultima riga riporta il $p$ del test di Friedman sull'MCC del test esterno: con nessun motore le alternative differiscono in qualità.],
)

*Qualità.* Con nessun motore le regole differiscono da $K = 1$ sull'MCC ($p$ tra $0.51$ e $0.65$). Il motore cambia solo il tempo.

*`barrier`.* Il metodo a barriera elimina i fallimenti: su `churn` le ricostruzioni e le esecuzioni scadute scendono a zero, e a grado 4 `fix` 0.25% diventa 1.12 volte più veloce di $K = 1$, contro 0.57 volte con `warm_primal` (@tab:multipla_motori_speedup). Su `german` a grado 4 il guadagno sale da 2.0 a 4.2 volte, su `sonar` a grado 3 da 15.7 a 20.3 volte. Sulle celle leggere, però, è più lento di `warm_primal`, perché ogni round è un'ottimizzazione da zero mentre il warm start fa pochi pivot: su `cancer` è più lento di $K = 1$ a ogni grado, e su `german` a grado 2 lo è di 8 volte. Per questo nel ranking del tempo $K = 1$ risale al terzo posto, dietro `fix` 0.25% e `fix` 0.5%. Su `sonar` a grado 4, nello stesso limite di tempo, `barrier` accumula da 27 a 56 mila colonne, e con circa 50 mila colonne sei fit finali superano il proprio limite di tempo.

*ibrido (errore).* Il primo motore ibrido tiene la velocità di `warm_primal` sulle celle leggere e risolve i fallimenti: su `churn` a grado 4 il passaggio al metodo a barriera scatta in 465 esecuzioni su 910, le ricostruzioni scendono da 906 a zero e le esecuzioni scadute da 435 a 26 (le due modalità insieme). Il tempo però resta quasi quello di `warm_primal`, sia su `churn` (0.49 volte $K = 1$ a grado 4 con `fix` 0.25%) sia su `german` (2.0 volte a grado 4, contro 4.2 di `barrier`). Il motivo è che `warm_primal` è lento anche quando non si rompe: dopo un blocco grande richiede moltissime iterazioni, e lo stato `UNBOUNDED` arriva spesso dopo che le iterazioni sono già state pagate. Il passaggio va quindi anticipato quando il simplesso diventa costoso, non solo quando fallisce.

=== Calibrazione della soglia sui pivot

Per decidere quando un round di `warm_primal` è troppo costoso si sono usate le esecuzioni già disponibili. Per ogni esecuzione di selezione (stesso fold esterno, grado, modalità, regola e $C$) esistono sia la versione `warm_primal` sia la versione `barrier`, per 10920 coppie (le sei regole disponibili al momento della calibrazione, cioè tutte tranne `fix` 0.25%, esclusa `sonar` a grado 4). Come misura del costo si prende il numero di iterazioni del simplesso del round peggiore, diviso per il numero di righe del modello (pivot per riga), escluso il primo round, che è l'ottimizzazione iniziale a freddo.

La misura separa bene i due casi. Nelle 8309 esecuzioni in cui `warm_primal` è più veloce, il round peggiore ha in mediana 0.81 pivot per riga (0.34 e 1.62 al primo e al terzo quartile); nelle 2611 in cui è più veloce `barrier` ne ha 2.55 (1.03 e 5.13). Le celle in cui vince `barrier` sono quelle con molti pivot: `german` a grado 4 (mediana 5.5, `barrier` più veloce nell'83% delle esecuzioni) e `churn` a grado 4 (3.7, 55%); le celle leggere stanno sotto 1.

La soglia è scelta con una simulazione: per ogni $T$ si usa `barrier` nelle esecuzioni il cui round peggiore supera $T$ e `warm_primal` nelle altre, e si somma il tempo di tutte le esecuzioni.

#figure(
  image("../img/07_multipla_soglia_pivot.svg"),
  caption: [Tempo totale delle 10920 esecuzioni di selezione al variare della soglia $T$: `warm_primal` sotto la soglia e `barrier` sopra. Le linee orizzontali sono tutto `warm_primal`, tutto `barrier` e l'oracolo che sceglie per ogni esecuzione il motore più veloce.],
)

Tutto `warm_primal` costa 142 ore, tutto `barrier` 139 e l'oracolo 106. Il minimo della simulazione è a $T = 3$, con 116 ore: circa il 70% del guadagno massimo possibile (26 ore su 36), e il 62% delle esecuzioni sopra soglia sono effettivamente quelle in cui `barrier` è più veloce. La simulazione sceglie il motore per l'intera esecuzione, mentre il motore ibrido se ne accorge solo dopo il primo round costoso, per cui il guadagno reale atteso è un po' minore. Il passaggio riguarda tutti i fold insieme perché la crescita dei pivot è simile tra i fold.

=== Risultati dei motori

#figure(
  table(
    columns: 6,
    align: (left, center, center, center, center, center),
    [*Dataset, grado*],
    [*`warm_primal`*],
    [*`barrier`*],
    [*ibrido (errore)*],
    [*ibrido (errore o pivot)*],
    [*Passaggi*],

    [`cancer`, 2], [1.18], [0.50], [1.11], [*1.52*], [0/910],
    [`cancer`, 3], [1.41], [0.87], [1.40], [*1.71*], [0/910],
    [`cancer`, 4], [0.99], [0.93], [0.99], [*1.29*], [24/910],
    [`ionosphere`, 2], [1.23], [0.66], [1.18], [*1.60*], [0/910],
    [`ionosphere`, 3], [5.91], [3.66], [5.84], [*6.77*], [24/910],
    [`ionosphere`, 4], [3.32], [3.33], [3.28], [*4.17*], [322/910],
    [`churn`, 2], [0.97], [0.89], [0.89], [*1.18*], [103/910],
    [`churn`, 3], [0.98], [0.91], [1.05], [*1.26*], [332/910],
    [`churn`, 4], [0.57], [*1.12*], [0.49], [1.08], [740/910],
    [`german`, 2], [1.11], [0.12], [0.98], [*1.28*], [0/910],
    [`german`, 3], [2.40], [1.46], [2.20], [*2.76*], [212/910],
    [`german`, 4], [1.99], [4.21], [2.00], [*4.45*], [855/910],
    [`sonar`, 2], [2.79], [2.08], [2.30], [*3.17*], [0/910],
    [`sonar`, 3], [15.68], [*20.27*], [13.09], [15.12], [207/910],
    [`sonar`, 4], [0.68], [0.70], [0.68], [*0.71*], [910/910],
  ),
  caption: [Accelerazione del tempo di esecuzione rispetto a $K = 1$ con la regola `fix` 0.25%, media delle due modalità; in grassetto il motore più veloce. "Passaggi" è il numero di esecuzioni di selezione (7 regole, 13 valori di $C$, 5 fold, 2 modalità) in cui il secondo motore ibrido è passato al metodo a barriera.],
) <tab:multipla_motori_speedup>

#figure(
  image("../img/07_multipla_motori_speedup.svg", width: 85%),
  caption: [Accelerazione del tempo di esecuzione rispetto a $K = 1$ (scala logaritmica) con la regola `fix` 0.25%, per i quattro motori; la linea tratteggiata è $K = 1$.],
)

*ibrido (errore o pivot).* Con `fix` 0.25% il secondo motore ibrido è il più veloce in 13 celle su 15; nelle altre due vince `barrier` (`churn` a grado 4, 1.12 contro 1.08 volte, e `sonar` a grado 3, 20.3 contro 15.1 volte). Il passaggio scatta dove serve: mai sulle celle leggere (`cancer` ai gradi 2 e 3, i gradi 2 di `ionosphere`, `german` e `sonar`) e quasi sempre su `churn`, `german` e `sonar` a grado 4 (740, 855 e 910 esecuzioni su 910). Quasi tutti i passaggi sono dovuti ai pivot; quelli dovuti a un fallimento si trovano su `churn` (67 a grado 3 e 100 a grado 4) e, in 8 casi, su `german` a grado 4. Con la regola `fix` 0.25% la selezione è più veloce di $K = 1$ in 14 celle su 15, da 1.08 volte (`churn`, grado 4) a 15.1 volte (`sonar`, grado 3); l'eccezione è `sonar` a grado 4, dove con ogni motore e ogni regola quasi tutte le esecuzioni arrivano al limite di tempo e costano circa 0.7 volte $K = 1$. Nel ranking del tempo le regole fisse occupano i primi quattro posti, con `fix` 0.5% in testa ($2.42$) e `fix` 0.25% terza ($3.48$), e $K = 1$ è ultimo con $6.97$ ($p approx 5 dot 10^(-86)$). Sommando tutte le regole e tutte le celle tranne `sonar` a grado 4, le selezioni costano 106 ore con questo motore, contro 158 con `warm_primal`, 152 con `barrier` e 149 con il primo ibrido; `sonar` a grado 4 da sola costa altre 230-265 ore per motore, quasi tutte al limite di tempo.

*Una cautela sui tempi.* I quattro motori sono stati eseguiti in momenti diversi sulla stessa macchina condivisa (Capitolo 3); anche le esecuzioni di `fix` 0.25%, aggiunte dopo, sono avvenute in un momento diverso dalle altre regole dello stesso motore. Lo si vede nelle celle in cui il passaggio non scatta mai, dove il secondo ibrido esegue esattamente le stesse operazioni di `warm_primal` e risulta comunque da 1.1 a 1.3 volte più veloce (per esempio `cancer` a grado 2, 1.52 contro 1.18). Una parte del guadagno è quindi dovuta al carico. Anche correggendo per questo fattore, il secondo ibrido resta almeno al livello del motore migliore di ogni cella: circa come `barrier` su `churn` e `german` a grado 4, circa come `warm_primal` sulle celle leggere. Il suo pregio è ottenere il meglio dei due motori senza sapere in anticipo quale usare.

=== Scelta della regola

Per il confronto finale del Capitolo 9 serve una sola regola. Le candidate sono le due fisse in testa ai ranking del tempo, `fix` 0.25% e `fix` 0.5%. Sui 150 fold (30 celle per 5 fold esterni) l'MCC del test esterno di `fix` 0.25% è più alto con tutti e quattro i motori, di $0.004$-$0.006$ in media, ma la differenza non è mai significativa (Wilcoxon $p$ tra $0.06$ e $0.34$). Sul tempo il quadro dipende dal motore: con `warm_primal` è più veloce `fix` 0.25% (in 92 fold su 150, $p approx 10^(-7)$), con `barrier` e con il primo ibrido non c'è differenza significativa ($p = 0.23$ e $0.73$), con il secondo ibrido è più veloce `fix` 0.5% (accelerazione mediana $1.94$ contro $1.62$, $p approx 10^(-5)$). Con la cautela sul carico vista sopra, nessuna delle due domina: `fix` 0.5% è un po' più veloce sui motori ibridi, `fix` 0.25% ha un MCC appena migliore e una buona accelerazione su tutti i motori. La regola scelta è `fix` 0.25%; nel Capitolo 9 è eseguita con il primo motore ibrido, lo stesso usato per il kernel variabile.

== Selezione multipla sul kernel variabile

La stessa idea si applica alla macchina a kernel variabile del Capitolo 5, con due differenze che cambiano il quadro. I pool sono piccoli, perché ogni fase genera solo i prodotti tra le feature di grado 1 e le colonne sopravvissute al filtro della fase precedente, dopo lo screening per correlazione: da decine a qualche centinaio di candidati, contro le migliaia o le centinaia di migliaia del kernel fisso a grado alto. E la ricerca non ha un grado massimo: si ferma con la `patience` sull'MCC interno, non quando i punteggi negativi si esauriscono. Il lavoro segue lo stesso schema: profiling, regole, motori.

=== Profiling

*Protocollo.* Il profiling usa la macchina del Capitolo 5 nella combinazione scelta lì (screening $0.8$, filtro $0.2$, `mean_and_std` con $lambda = 3$, motore `warm_primal`, 13 valori di $C$, due modalità, 5 fold esterni) su `churn` e `orange`, e a ogni round aggiunge tutte le colonne con punteggio negativo. Una prova senza alcun criterio di arresto non si fermava (su `churn` aveva superato il grado 40: ogni nuova fase contiene sempre qualche colonna negativa e il filtro ne lascia sopravvivere alcune), per cui il profiling usa una `patience` di sicurezza di 10 round senza miglioramento dell'MCC interno. La `patience` taglia la traiettoria dell'MCC interno senza modificarla, e ogni `patience` più piccola si ricostruisce esattamente dai log. Quando un fold fallisce, il profiling lo prosegue con il metodo a barriera; i numeri che seguono sono quelli del solo `warm_primal`, ottenuti troncando ogni esecuzione al primo passaggio.

#figure(
  table(
    columns: 6,
    align: center + horizon,
    [*Dataset, modalità*],
    [*Rotte da `warm_primal`*],
    [*Grado massimo (tutte / $K = 1$)*],
    [*Colonne (tutte / $K = 1$)*],
    [*Negativi per round*],
    [*Round sopra $T = 3$*],

    [`churn`, normale], [27 / 65], [12 / 6], [97 / 42], [7.0%], [36 / 2171],
    [`churn`, sbilanciata], [29 / 65], [12 / 8], [99 / 68], [7.3%], [26 / 2482],
    [`orange`, normale], [8 / 65], [8 / 4], [184 / 44.5], [6.2%], [20 / 1227],
    [`orange`, sbilanciata], [19 / 65], [4 / 4], [46 / 27], [8.3%], [3 / 509],
  ),
  caption: [Profiling sul kernel variabile con l'aggiunta di tutte le colonne negative (solo `warm_primal`): esecuzioni interrotte da un fallimento del simplesso, mediane del grado massimo e delle colonne aggiunte (contro la macchina del Capitolo 5, $K = 1$), mediana dei negativi per round in percentuale del pool della fase dopo lo screening, round con più di 3 iterazioni del simplesso per riga.],
) <tab:multipla_profiling_variabile>

*Le negative sono poche anche qui.* In mediana un round ha negativo dal 6% all'8% del pool della fase, e solo nel 10% dei round si supera il 19-24%. Rispetto alla macchina a una colonna, aggiungere tutte le negative porta a modelli più grandi (fino a 4 volte su `orange` in modalità normale) e a gradi più alti.

*Il simplesso si rompe, ma non per i pivot.* Su `churn` quasi metà delle esecuzioni si interrompe per uno stato `UNBOUNDED`, e su `orange` dal 12% al 29%. Nella prova preliminare lo stato si ripresentava anche ricostruendo il modello da zero con il simplesso: non è quindi una base resa inutilizzabile dal blocco, ma un problema numerico del simplesso su queste colonne, prodotti di molte feature e quindi spesso quasi collineari. Proseguendo con il metodo a barriera tutte queste esecuzioni si chiudono. Il numero di iterazioni per riga resta invece basso: la soglia $T = 3$ calibrata sul kernel fisso è superata in meno del 2% dei round. A differenza del kernel fisso, quindi, qui il simplesso non diventa lento dopo un blocco; diventa instabile.

#figure(
  table(
    columns: 7,
    align: (left, center, center, center, center, center, center),
    [*Dataset, modalità*],
    [*`patience` 1*],
    [*`patience` 2*],
    [*`patience` 3*],
    [*`patience` 5*],
    [*`patience` 10*],
    [*$K = 1$*],

    [`churn`, normale], [0.601], [0.696], [0.733], [0.746], [0.748], [0.764],
    [`churn`, sbilanciata], [0.610], [0.654], [0.668], [0.695], [0.701], [0.726],
    [`orange`, normale], [0.402], [0.424], [0.427], [0.433], [0.439], [0.448],
    [`orange`, sbilanciata], [0.460], [0.492], [0.495], [0.495], [0.495], [0.511],
  ),
  caption: [MCC interno (mediana sulle 65 esecuzioni) con l'aggiunta di tutte le negative e `patience` simulata sui log del profiling, contro la macchina del Capitolo 5 ($K = 1$, `patience` 34). Rollback al round migliore in tutti i casi.],
) <tab:multipla_patience_simulata>

*La `patience` può essere molto più bassa.* Con una colonna per round la macchina del Capitolo 5 usa una `patience` di 34 round; con un blocco per round ogni round aggiunge molte colonne e ne servono meno. La simulazione mostra che l'MCC interno si stabilizza tra 3 e 5 round: da `patience` 5 a `patience` 10 guadagna al più $0.006$, mentre con `patience` 1 e 2 perde molto. Anche aggiungendo tutte le negative l'MCC interno resta sotto quello di $K = 1$ di $0.01$-$0.03$: una perdita molto più piccola di quella del kernel fisso, ma che suggerisce di nuovo una via intermedia.

=== Regole, `patience` e motori

Le regole hanno la stessa forma di quelle del kernel fisso, con valori adattati ai pool più piccoli: `rel` 25% e 50% dei negativi del round, `fix` 2.5% e 5% del pool della fase dopo lo screening (con i valori del kernel fisso, `fix` 0.5% varrebbe quasi sempre una colonna). Ciascuna regola è valutata con `patience` 3 e 5. Poiché la `patience` è un taglio della traiettoria, l'esecuzione con `patience` 3 coincide con la parte iniziale di quella con `patience` 5: ogni esecuzione prosegue fino a `patience` 5 e registra il punto in cui si sarebbe fermata con 3 (colonne, round migliore e tempo trascorso), e le due `patience` sono poi trattate come configurazioni separate, ciascuna con la propria scelta di $C$ e il proprio fit finale. Le otto configurazioni sono eseguite con tre motori: `warm_primal` con ricostruzione, il metodo a barriera e l'ibrido che passa al metodo a barriera il solo fold che fallisce. Il secondo ibrido non è stato usato: con meno del 2% dei round sopra la soglia dei pivot si comporterebbe come il primo, e il suo passaggio di gruppo, pensato per una causa comune a tutti i fold, sposterebbe sul metodo a barriera anche i fold sani a ogni fallimento, che qui sono frequenti.

*Protocollo.* Nested 5 $times$ 5 sugli stessi fold del Capitolo 5, 13 valori di $C$, due modalità, scelta di $C$ per MCC interno massimo tra le esecuzioni riuscite, fit finale come nel Capitolo 5. Il riferimento $K = 1$ è la macchina del Capitolo 5, non rieseguita. I test usano come blocchi i 20 fold esterni (2 dataset, 2 modalità, 5 fold).

#figure(
  table(
    columns: 5,
    align: (left, center, center, center, center),
    [*Configurazione*],
    [*`churn`, normale*],
    [*`churn`, sbilanciata*],
    [*`orange`, normale*],
    [*`orange`, sbilanciata*],

    [$K = 1$, `patience` 34], [0.796 (626 s)], [0.842 (1287 s)], [0.463 (575 s)], [0.525 (363 s)],
    [`rel` 25%, `patience` 3], [0.707 (68 s)], [0.688 (61 s)], [0.458 (178 s)], [0.494 (153 s)],
    [`rel` 25%, `patience` 5], [0.741 (115 s)], [0.731 (126 s)], [0.466 (220 s)], [0.490 (201 s)],
    [`rel` 50%, `patience` 3], [0.795 (127 s)], [0.784 (145 s)], [0.491 (212 s)], [0.496 (197 s)],
    [`rel` 50%, `patience` 5], [0.807 (233 s)], [0.819 (452 s)], [0.483 (307 s)], [0.517 (239 s)],
    [`fix` 2.5%, `patience` 3], [0.768 (90 s)], [0.725 (85 s)], [0.468 (155 s)], [0.500 (161 s)],
    [`fix` 2.5%, `patience` 5], [0.793 (184 s)], [0.832 (300 s)], [0.482 (191 s)], [0.508 (206 s)],
    [`fix` 5%, `patience` 3], [0.811 (184 s)], [0.795 (204 s)], [0.456 (206 s)], [0.500 (171 s)],
    [`fix` 5%, `patience` 5], [*0.836* (326 s)], [*0.857* (593 s)], [0.464 (271 s)], [*0.527* (224 s)],
  ),
  caption: [Kernel variabile, motore ibrido: MCC medio del test esterno sui 5 fold e, tra parentesi, tempo di esecuzione medio (selezioni sui 13 valori di $C$ più fit finale).],
) <tab:multipla_variabile_risultati>

#figure(
  grid(
    columns: 2,
    image("../img/07_multipla_variabile_churn_normale.svg"),
    image("../img/07_multipla_variabile_churn_sbilanciata.svg"),

    image("../img/07_multipla_variabile_orange_normale.svg"),
    image("../img/07_multipla_variabile_orange_sbilanciata.svg"),
  ),
  caption: [Kernel variabile, motore ibrido: MCC medio contro tempo di esecuzione (scala logaritmica) per $K = 1$ (stella) e per le quattro regole con `patience` 3 (marcatori vuoti) e 5 (pieni). Barre di errore: deviazione standard sui 5 fold esterni.],
) <fig:multipla_variabile>

*`patience` 5 è meglio di 3.* Sulle 240 coppie (20 fold esterni, 3 motori, 4 regole) `patience` 5 alza l'MCC in media di $0.028$ (test di Wilcoxon @wilcoxon1945 $p approx 2 dot 10^(-15)$), al costo di 75 secondi in più in mediana. La perdita di `patience` 3 è più grande di quella prevista dal profiling, perché con blocchi più piccoli di tutte le negative la risalita dell'MCC richiede più round: su `churn` in modalità sbilanciata con `fix` 2.5% l'MCC scende da $0.832$ a $0.725$.

*Le regole.* Con `patience` 5 il test di Friedman sulle quattro regole (60 blocchi: fold esterni per motore) è significativo sull'MCC ($p approx 3 dot 10^(-8)$): `fix` 5% ha il rango medio migliore ($1.95$), seguita da `rel` 50% ($2.16$), `fix` 2.5% ($2.63$) e `rel` 25% ($3.27$); con una differenza critica di $0.606$, `rel` 25% è significativamente peggiore delle altre tre. Sul tempo l'ordine è inverso: blocchi più grandi danno modelli migliori ma ricerche più lunghe. `rel` 25% è debole soprattutto su `churn`: verso la fine di ogni fase i negativi sono pochi, i blocchi diventano minuscoli e la `patience` scatta prima che l'MCC risalga.

*Il confronto con $K = 1$.* Per ciascun motore il test di Friedman su $K = 1$ e le otto configurazioni dà a `fix` 5% con `patience` 5 il rango medio dell'MCC migliore con `warm_primal` e con l'ibrido ($3.10$ e $3.00$, contro $3.40$ e $3.63$ di $K = 1$) e il secondo con il metodo a barriera, dietro `rel` 50% con `patience` 5; la differenza da $K = 1$ è molto sotto la differenza critica di $2.69$. Sul tempo $K = 1$ è ultimo con ogni motore. Il confronto appaiato sui 20 fold esterni dà, per l'ibrido con `fix` 5% e `patience` 5, un MCC più alto di $0.015$ in media, migliore in 13 fold su 20 (Wilcoxon $p = 0.049$, al limite e non robusto a una correzione per confronti multipli), e un tempo più basso in tutti i 20 fold, con un'accelerazione mediana di $1.99$. Il guadagno di MCC su `churn` in modalità normale ($0.836$ contro $0.796$) viene soprattutto da un fold ($+0.122$); negli altri la differenza va da $-0.026$ a $+0.065$. La lettura corretta è quindi: *stessa qualità in metà del tempo*.

#figure(
  table(
    columns: 4,
    align: (left, center, center, center),
    [], [*`warm_primal`*], [*`barrier`*], [*ibrido (errore)*],
    [Esecuzioni non concluse, `churn`], [62 / 520], [2 / 520], [0 / 520],
    [Esecuzioni non concluse, `orange`], [68 / 520], [0 / 520], [0 / 520],
    [Ricostruzioni / passaggi], [425 ricostruzioni], [–], [179 esecuzioni con passaggio],
    [`churn`, normale], [0.824 (328 s)], [0.814 (1127 s)], [0.836 (326 s)],
    [`churn`, sbilanciata], [0.844 (673 s)], [0.829 (2539 s)], [0.857 (593 s)],
    [`orange`, normale], [0.464 (260 s)], [0.473 (307 s)], [0.464 (271 s)],
    [`orange`, sbilanciata], [0.527 (211 s)], [0.527 (166 s)], [0.527 (224 s)],
    [accelerazione mediana su $K = 1$], [1.97], [1.67], [1.99],
    [più veloce di $K = 1$ in], [20 / 20], [14 / 20], [20 / 20],
  ),
  caption: [Kernel variabile, i tre motori. In alto: esecuzioni fallite o scadute su tutte le configurazioni, ricostruzioni di `warm_primal` ed esecuzioni dell'ibrido in cui almeno un fold è passato al metodo a barriera. In basso: MCC medio del test esterno e tempo di esecuzione medio con `fix` 5% e `patience` 5, e accelerazione rispetto a $K = 1$ sui 20 fold esterni.],
) <tab:multipla_variabile_motori>

*I motori.* Sui 160 blocchi (fold esterni per regola e `patience`) i tre motori non differiscono né sull'MCC (Friedman $p = 0.29$) né sul tempo ($p = 0.88$). Cambia l'affidabilità. `warm_primal` lascia incomplete 130 esecuzioni su 1040: le ricostruzioni da zero non bastano, e su `churn` 51 esecuzioni scadono perché la ricostruzione supera il limite di tempo del singolo solve, ben prima del limite dell'esecuzione. Le esecuzioni perse escono dalla scelta di $C$; nelle celle di questo esperimento ne restano abbastanza da non perdere mai il fit finale, ma è un rischio che cresce con la dimensione del problema. Il metodo a barriera non fallisce, ma rinuncia al warm start a ogni round: su `orange` è il più veloce in modalità sbilanciata, su `churn` con `fix` 5% è da 3 a 4 volte più lento dell'ibrido, con una variabilità molto alta tra i fold. L'ibrido non lascia nessuna esecuzione incompleta, passa al metodo a barriera in 179 esecuzioni su 1040 e mantiene i tempi di `warm_primal`: è il motore da usare.

*Una cautela sui tempi.* Come per il kernel fisso, le tre esecuzioni e la macchina $K = 1$ sono state eseguite in momenti diversi sul server condiviso, con un carico diverso; il confronto tra i motori e l'accelerazione rispetto a $K = 1$ vanno letti come ordini di grandezza.

=== Rimozione fisica delle colonne scartate

Nel Capitolo 5 le colonne scartate dal filtro sul peso restano nel modello: il filtro le esclude solo come generatrici del pool successivo. Con i blocchi, che fanno crescere il modello più in fretta, ci si può chiedere se convenga toglierle davvero. La variante con rimozione fisica, a fine fase, elimina le colonne non sopravvissute dai modelli Gurobi di tutti i fold interni e dalle matrici, e riottimizza prima di passare alla fase successiva; il rollback al round migliore ripristina l'insieme di colonne vive in quel round. Il problema quadratico diventa più piccolo, ma la base ottima del round precedente non è più valida: le colonne rimosse possono essere in base, e il simplesso primale deve ricostruirla. La variante è stata eseguita con il motore ibrido, sulle stesse otto configurazioni e con lo stesso protocollo.

#figure(
  table(
    columns: 3,
    align: (left, center, center),
    [*Cella* (`fix` 5%, `patience` 5)], [*Ibrido*], [*Ibrido con rimozione*],
    [`churn`, normale], [0.836 (326 s)], [0.815 (2748 s)],
    [`churn`, sbilanciata], [0.857 (593 s)], [0.857 (4261 s)],
    [`orange`, normale], [0.464 (271 s)], [0.480 (774 s)],
    [`orange`, sbilanciata], [0.527 (224 s)], [0.490 (425 s)],
    [Passaggi al metodo a barriera, `churn`], [205 (92 esecuzioni)], [458 (141 esecuzioni)],
    [Passaggi al metodo a barriera, `orange`], [282 (87 esecuzioni)], [851 (258 esecuzioni)],
    [Round sopra 3 pivot per riga, `churn`], [97 / 12643], [1390 / 10913],
    [Round sopra 3 pivot per riga, `orange`], [86 / 7709], [337 / 5160],
  ),
  caption: [Kernel variabile, motore ibrido senza e con rimozione fisica delle colonne scartate a fine fase. In alto: MCC medio del test esterno e tempo di esecuzione medio con `fix` 5% e `patience` 5. In basso: passaggi al metodo a barriera e round in cui il simplesso primale supera 3 pivot per riga, su tutte le 520 esecuzioni di ciascun dataset.],
) <tab:multipla_rimozione>

*La rimozione non conviene.* Sulle 160 coppie appaiate (20 fold esterni per otto configurazioni) la rimozione abbassa l'MCC in media di $0.013$, con un risultato migliore solo in 61 coppie (Wilcoxon $p < 0.001$), e allunga il tempo di esecuzione di $2.2$ volte in mediana. Il rallentamento c'è in tutte le configurazioni, da $1.8$ volte con `rel` 25% e `patience` 3 a $3.5$ volte con `fix` 5% e `patience` 5, ed è massimo su `churn`, dove con la configurazione migliore si passa da 5 a 46 minuti in modalità normale. La causa è il warm start (@tab:multipla_rimozione): dopo la rimozione il simplesso primale riparte da una base non più valida, i round con più di 3 pivot per riga crescono di un ordine di grandezza su `churn` e i fallimenti, quindi i passaggi al metodo a barriera, si moltiplicano. Il modello più piccolo non compensa: le colonne scartate hanno peso basso e, lasciate nel modello, costano poco al solutore. Sull'MCC la rimozione non è peggiore in modo uniforme (su `orange` in modalità normale guadagna $0.016$), ma in media perde, e la differenza è significativa. La scelta del Capitolo 5, escludere senza rimuovere, resta quella giusta anche con la selezione multipla.

== Sintesi del capitolo

Aggiungere più colonne per round è la prima tecnica di accelerazione che non costa qualità: con nessuna delle sette regole e con nessuno dei quattro motori l'MCC del test esterno si distingue da quello della macchina del Capitolo 4. Il profiling mostra che le colonne con gradiente negativo sono poche, e che anche aggiungendole tutte il criterio di arresto scatta con una piccola parte del pool: il kernel completo contiene soprattutto colonne che non servono. Aggiungerle tutte insieme, però, abbassa la qualità; aggiungerne un numero moderato no. Le regole fisse, che aggiungono una quota costante del pool, sono le più veloci; tra `fix` 0.25% e `fix` 0.5% la differenza è piccola e dipende dal motore, e la regola scelta per il confronto finale è `fix` 0.25%, che ha l'MCC appena migliore.

Il motore `warm_primal` del Capitolo 4 non regge sempre i blocchi grandi: dove i blocchi spostano molto la soluzione, il simplesso primale fa molti pivot o si rompe. Il metodo a barriera risolve questi casi ma rallenta gli altri. Il motore ibrido che passa al metodo a barriera quando un round supera 3 pivot per riga, o quando il simplesso fallisce, prende il meglio dei due: con `fix` 0.25% la selezione è più veloce della macchina del Capitolo 4 in 14 celle su 15, da 1.08 a 15.1 volte; l'eccezione è `sonar` a grado 4, troppo grande per chiudere la selezione nel limite di tempo con qualunque motore.

Sul kernel variabile la selezione multipla funziona ancora meglio. I pool delle fasi sono piccoli e le negative sono il 6-8% per round; il simplesso primale non diventa lento ma si rompe spesso per instabilità numerica, e il motore ibrido che passa al metodo a barriera il solo fold che fallisce elimina tutte le esecuzioni perse. Con la regola `fix` 5% e una `patience` di 5 round, contro i 34 della macchina a una colonna, l'MCC del test esterno è almeno alla pari con quello del Capitolo 5 su `churn` e `orange`, e il tempo di esecuzione è circa la metà in tutti i 20 fold esterni. Rimuovere fisicamente le colonne scartate a fine fase, invece, non conviene: il warm start si perde e il tempo raddoppia, senza guadagno di MCC.

Una cautela riguarda tutti i tempi di questo capitolo: i riferimenti $K = 1$ sono quelli dei Capitoli 4 e 5, eseguiti con lo stesso codice delle regole. Il Capitolo 9 ripete il confronto su tutti e sei i dataset con il codice più recente, che rende molto più veloce la macchina a una colonna: con questo codice la selezione multipla resta molto più rapida solo dove il pool è grande e $K = 1$ è lento (kernel fisso ai gradi alti su `ionosphere`, `german` e `sonar`), mentre altrove è alla pari o più lenta.
