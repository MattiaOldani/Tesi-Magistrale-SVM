= Esperimenti

Questo capitolo descrive l'impianto sperimentale comune a tutto il resto della tesi: gli strumenti software, le baseline di confronto, l'ambiente di calcolo, i dataset e il protocollo di valutazione. Le scelte specifiche di ciascun esperimento sono discusse nel capitolo in cui compaiono.

== Tecnologie utilizzate

Il codice è scritto in *Python $3.12$*. NumPy @harris2020numpy e pandas @mckinney2010pandas gestiscono il calcolo numerico e i dati, scikit-learn @pedregosa2011 fornisce le baseline, la standardizzazione delle feature e l'approssimazione dei kernel, joblib parallelizza i task indipendenti e matplotlib @hunter2007matplotlib produce i grafici. Il problema di ottimizzazione della SVM è risolto con Gurobi @gurobi (versione 13.0.2) tramite l'interfaccia *gurobipy*.

*Perché Gurobi.* Lo standard per l'addestramento di una SVM sono i solver specializzati sulla struttura del problema, come SMO @platt1998 in LIBSVM @chang2011libsvm e i metodi a coordinate in LIBLINEAR @fan2008liblinear, molto più veloci di un solver generico. La scelta di Gurobi, un solver di programmazione matematica di uso generale, va quindi contro lo standard e ha quattro motivi, tutti legati all'approccio della tesi:
+ la column generation ha bisogno, a ogni iterazione, dei moltiplicatori duali dei vincoli di margine, e Gurobi li restituisce direttamente insieme alla soluzione primale;
+ il modello può essere *modificato in modo incrementale*: una nuova colonna si aggiunge a un modello già risolto come nuova variabile con i suoi coefficienti nei vincoli esistenti, e la risoluzione riparte dalla base precedente. L'implementazione di scikit-learn basata su LIBSVM non offre questo tipo di approccio, chiamato *warm start*, in maniera nativa;
+ Gurobi permette di scegliere l'algoritmo di risoluzione -- metodo a barriera, con o senza crossover, simplesso primale o duale -- e di confrontarli a parità di problema, cosa che nei vari capitoli viene sfruttata per scegliere il motore;
+ il problema è un modello di programmazione matematica esplicito, a cui si possono aggiungere vincoli lineari (sul numero di feature, sull'esclusione di gruppi di attributi) senza cambiare solver: è la ragione stessa per cui si resta nel primale.

Il costo di questa scelta è la velocità. Su un problema di SVM semplice, un'implementazione C ottimizzata come LIBSVM risolve più rapidamente di un solver generico, e questo va tenuto presente quando si confrontano i tempi di calcolo con le baseline (@sec-baseline).

== Baseline di scikit-learn <sec-baseline>

Il riferimento per le SVM in Python è la classe *SVC* di scikit-learn, che implementa il duale con SMO tramite LIBSVM @chang2011libsvm. Le quattro baseline usate nella tesi sono tutte costruite su di essa, e ciascuna isola una domanda diversa. Come nella notazione dell'introduzione, con *SVC* si indicano le baseline e con *SVM* la macchina sviluppata.

- *`SVC_KT`* (*kernel trick*): la SVC con kernel polinomiale omogeneo $K(x, z) = (x^T z)^d$ sulle feature standardizzate, addestrata nel duale senza costruire la mappa. È il riferimento standard, e il confronto con la SVM è il confronto tra paradigma duale e paradigma primale a selezione esplicita.
- *`SVC_L`* (*lineare sulle stesse colonne*): una SVC con kernel lineare sulle sole colonne scelte dalla nostra SVM, senza kernel trick. Le due macchine lavorano nello stesso spazio esplicito e differiscono soltanto per il solver, primale con Gurobi contro duale con LIBSVM: il confronto isola l'effetto del solver dalla scelta delle colonne.
- *`SVC_A`* (*approssimata*): la mappa polinomiale di grado $d$ è approssimata con il Tensor Sketch @pham2013tensorsketch, con un numero di componenti pari a un multiplo del numero di colonne scelte dalla SVM, e su di essa si addestra una SVC lineare. Risponde alla domanda se un'approssimazione casuale con un numero comparabile di colonne regga il confronto con la selezione mirata.
- *`SVC_KT_RBF`* (*kernel trick gaussiano*): la SVC con kernel gaussiano $K(x, z) = exp(-gamma norm(x - z)^2)$ sulle feature standardizzate, con $gamma = g \/ n$ e $g in {0.01, 0.1, 1, 10, 100}$ ($1 \/ n$ è il valore di default di scikit-learn su dati standardizzati), e la stessa griglia di $C$ estesa fino a $10^5$ delle macchine RBF. È il riferimento per le macchine RBF del Capitolo 8, che usano lo stesso kernel troncato a un grado finito.

`SVC_KT` e `SVC_A` sono valutate ai gradi da 2 a 4 e confrontate con la SVM grado per grado: a ogni grado ciascuna sceglie il proprio iperparametro $C$, e `SVC_A` anche il moltiplicatore dello sketch, con la regola descritta più avanti (@sec-ambiente-test). Tutte usano gli stessi pesi per classe della SVM nella variante sbilanciata e un limite di un milione di iterazioni, con la convergenza registrata a ogni fit tramite `fit_status_`. Nella linea a kernel variabile `SVC_KT` non ha un equivalente diretto, perché il grado non è fissato: il riferimento diventa la ricerca esaustiva della SVM stessa, come discusso nel Capitolo 5.

== Ambiente di esecuzione

Gli esperimenti sono sviluppati e provati in locale su piccola scala, ed eseguiti su un server dell'Università, raggiunto via SSH.

#figure(
  table(
    columns: 2,
    align: (left, left),
    [*Componente*], [*Specifica*],
    [Processore], [2 $times$ Intel Xeon Gold 6258R a 2.70 GHz (28 core per socket, 56 core fisici, 112 thread)],
    [Memoria], [754 GB di RAM],
    [Sistema operativo], [Ubuntu 24.04.5 LTS, kernel Linux 6.8],
    [Python], [3.12.3],
    [Gurobi (`gurobipy`)], [13.0.2],
    [NumPy / SciPy / pandas], [2.5.2 / 1.18.0 / 3.0.5],
    [scikit-learn], [1.9.0],
    [joblib / matplotlib], [1.5.3 / 3.11.1],
  ),
  caption: [Caratteristiche del server su cui sono eseguiti gli esperimenti e versioni del software.],
)

I task indipendenti di un esperimento (una combinazione di dataset, variante, fold e valore di $C$) sono messi in un'unica coda e distribuiti su più processi con joblib, con salvataggio periodico dei risultati parziali (*checkpoint*) per poter riprendere un'esecuzione interrotta. Poiché la macchina è condivisa, i tempi di calcolo sono tempi di orologio (*wall time*) misurati con carichi variabili: il confronto tra tempi all'interno di uno stesso esperimento, eseguito sulla stessa coda, è affidabile, mentre il confronto tra esperimenti diversi va letto con cautela.

== Dataset analizzati

I dataset sono *sei* problemi di classificazione binaria, scelti per coprire dimensioni, numero di feature e sbilanciamento diversi:
- `cancer`, `churn`, `german`, `ionosphere` e `sonar` sono usati nello sviluppo della linea a *kernel fisso*;
- `churn` e `orange` sono usati invece nello sviluppo della linea a *kernel variabile*.

Nel confronto finale del Capitolo 9 tutti e sei i dataset sono usati con entrambe le macchine, anche quelli su cui una macchina non è stata sviluppata, per vedere i punti di forza e di debolezza di ciascun metodo anche su dataset non del tutto adatti a esso.

#figure(
  table(
    columns: 6,
    align: center + horizon,
    [*Dataset*], [*Righe*], [*Feature*], [*Classi $-1$/$+1$*], [*Rapporto*], [*Sviluppo*],
    [`cancer`], [569], [30], [212 / 357], [1.68], [fisso],
    [`churn`], [3150], [13], [2655 / 495], [5.36], [fisso e variabile],
    [`german`], [1000], [24], [700 / 300], [2.33], [fisso],
    [`ionosphere`], [351], [34], [126 / 225], [1.79], [fisso],
    [`sonar`], [208], [60], [111 / 97], [1.14], [fisso],
    [`orange`], [3333], [15], [2850 / 483], [5.90], [variabile],
  ),
  caption: [I sei dataset: numero di righe e di feature, punti per classe, rapporto tra la classe più numerosa e la meno numerosa e linea della cui fase di sviluppo fanno parte.],
)

I dataset `cancer`, `german`, `ionosphere`, `sonar` e `churn` provengono dallo UCI Machine Learning Repository @dua2019uci:
+ il primo è il Breast Cancer Wisconsin (Diagnostic) @street1993nuclear;
+ il secondo il German Credit (Statlog) nella versione numerica;
+ il terzo e il quarto i dataset su radar ionosferico @sigillito1989ionosphere e su echi di sonar @gorman1988sonar;
+ l'ultimo un dataset di abbandono di clienti di un operatore telefonico iraniano.

Il dataset `orange` è quello churn di Orange Telecom, scaricato da Kaggle. Il rapporto è quello tra la classe più numerosa e la meno numerosa.

Tutti i dataset contengono solo feature numeriche continue o di conteggio e non hanno valori mancanti. Su `orange` sono state rimosse in fase di preparazione le colonne categoriche e binarie, lasciando 15 feature numeriche. L'etichetta è convertita in $-1$ e $+1$ assegnando $-1$ al valore più piccolo, e le righe sono mescolate con un seme fisso (25) prima di ogni altra operazione, per la riproducibilità.

I sei dataset coprono situazioni diverse:
+ `sonar` ha pochissime righe (208) rispetto alle feature (60);
+ `ionosphere` e `cancer` sono piccoli;
+ `cancer` è noto per essere quasi linearmente separabile;
+ `german` è un problema difficile con sbilanciamento moderato;
+ `churn` e `orange` hanno oltre 3000 righe e uno sbilanciamento intorno a 5.4:1 e 5.9:1, il più marcato del progetto.

Lo sviluppo del kernel variabile è stato fatto solo su questi ultimi due, che hanno poche feature base (13 e 15), per le quali la ricerca a gradi elevati è praticabile.

== Ambiente di test <sec-ambiente-test>

Il protocollo di test è comune a tutti gli esperimenti. Ogni modello è valutato con sette metriche calcolate sulla matrice di confusione (TP, FP, TN, FN), con la classe positiva definita come quella con l'etichetta più grande: recall, precisione, accuracy, tasso di falsi positivi (FPR), F1, accuracy bilanciata e il *coefficiente di correlazione di Matthews* (MCC) @matthews1975

$
  op("MCC") = (op("TP") dot op("TN") - op("FP") dot op("FN")) / sqrt((op("TP") + op("FP"))(op("TP") + op("FN"))(op("TN") + op("FP"))(op("TN") + op("FN")))
$

posto pari a zero quando il denominatore si annulla. L'MCC vale 1 per una classificazione perfetta, 0 per una equivalente al caso e $-1$ per una completamente errata. Usa tutte e quattro le celle della matrice di confusione e non si lascia ingannare dallo sbilanciamento @chicco2020mcc: su `churn` un classificatore che risponde sempre "nessun abbandono" ha l'$84.3%$ di accuracy e MCC pari a zero; su `orange` l'$85.5%$ di accuracy e MCC pari a zero. Per questo l'MCC è la metrica principale di tutta la tesi. Le altre sei sono riportate per completezza.

*Scaler.* Le feature sono standardizzate con lo `StandardScaler` di scikit-learn (media zero e varianza unitaria), con un'attenzione precisa a *dove* lo scaler è adattato. A ogni suddivisione in addestramento e test, lo scaler è adattato *solo* sui dati di addestramento e poi applicato a entrambi, per evitare che l'informazione sulla scala dei dati di test filtri nell'addestramento. La standardizzazione avviene *prima* dell'espansione polinomiale, e non dopo: così $(x_"s"^T z_"s")^d$ resta il prodotto scalare nello spazio delle feature standardizzate espanse, e `SVC_KT` e la SVM lavorano nello stesso spazio. Nel kernel variabile ogni colonna selezionata è ri-scalata a sua volta con uno scaler indipendente, adattato sui soli dati di addestramento, prima di diventare generatrice delle colonne del grado successivo.

La standardizzazione è necessaria anche per la stabilità numerica. In una fase iniziale del lavoro, su `cancer`, feature come `area` (fino a 4254) e `fractal_dimension` (circa 0.05) senza scaling producevano nel kernel quadratico valori della matrice di Gram fino a circa $6 dot 10^14$, e SMO impiegava circa 136 milioni di iterazioni per convergere.

*K-fold e Nested K-fold.* Nella validazione a *K-fold* @stone1974cv @hastie2009elements il dataset è diviso in $K$ blocchi (*fold*); a rotazione, $K - 1$ blocchi servono per addestrare e il rimanente per valutare, e le metriche sono la media sui $K$ test. La suddivisione non usa `StratifiedKFold` di scikit-learn: i punti sono ordinati per etichetta, quelli di ciascuna classe sono divisi in $K$ blocchi contigui di dimensione quasi uguale, e il fold $i$ contiene l'$i$-esimo blocco di ciascuna classe. Il risultato è una stratificazione (ogni fold conserva la proporzione delle classi) con un'implementazione diretta e deterministica, che garantisce che SVM e baseline siano valutate sugli stessi fold. Nella column generation il K-fold ha anche un ruolo interno: la selezione delle colonne è eseguita su tutti i $K$ fold contemporaneamente, con la stessa sequenza di colonne per tutti e un modello per fold, e il gradiente diventa un vettore con una componente per fold (Capitolo 4).

Il K-fold semplice è usato per le prove rapide sulle scelte interne alla macchina (regola di selezione, motore, tecniche di miglioramento), con $K$ da 2 a 10 e $C$ fissato a 1: in questi confronti la stessa validazione serve sia a scegliere sia a riportare. Il difetto è un bias ottimistico (*winner's curse*), tanto più forte quante più combinazioni sono confrontate @cawley2010overfitting @varma2006bias. La stima ottenuta dentro il ciclo di selezione tende quindi a sovrastimare la qualità misurata su dati mai visti.

Per i confronti finali contro le baseline si usa quindi la *nested cross-validation* @varma2006bias, con $K_"out" = 5$ fold esterni e $K_"in" = 5$ interni. Per ciascun fold esterno:
+ sul suo insieme di addestramento si esegue l'intera procedura di selezione (colonne e iperparametro $C$) con un K-fold interno a 5 fold, senza mai vedere il fold esterno di test;
+ con le colonne e il $C$ scelti si esegue un unico fit del problema quadratico sull'intero insieme di addestramento esterno;
+ il modello è valutato una sola volta sul fold esterno di test.

Di ogni metrica si riporta la media sui 5 fold esterni e la deviazione standard campionaria, con $K_"out" - 1 = 4$ al denominatore, perché i 5 fold sono un campione e non l'intera popolazione. La stessa definizione, con il numero di valori meno uno al denominatore, vale per le deviazioni standard riportate sulle prove dirette, calcolate sui valori di $K$, e per quella usata dentro l'algoritmo dalla regola di selezione `mean_and_std` (Capitolo 4), calcolata sui $K$ fold interni. Le differenze tra due valori riportate nel testo sono calcolate sui valori non arrotondati, per cui possono differire di un'unità sull'ultima cifra dalla differenza dei valori arrotondati delle tabelle.

*Modalità normale e sbilanciata.* Nella formulazione originale $C$ è un unico scalare: ogni violazione del margine costa $C$, che il punto appartenga alla classe maggioritaria o alla minoritaria. Su un dataset sbilanciato il solver può risparmiare sull'obiettivo sacrificando la classe minoritaria: poiché la somma delle violazioni è dominata dai punti della classe più numerosa, sbagliare quasi tutti i pochi punti minoritari costa poco.

Nella modalità *sbilanciata* il costo diventa per punto, $C_i = C dot omega(y_i)$, con

$ omega(y) = m / (2 m_y), $

dove $m$ è il numero di punti di addestramento e $m_y$ quello della classe $y$. Una violazione della classe minoritaria costa più di $C$, una della maggioritaria meno, e l'obiettivo diventa $sum_i C_i xi_i$. I pesi sono calcolati sui soli dati di addestramento di ogni suddivisione. La modalità *normale* è la formulazione originale con $C_i = C$. Tutti gli esperimenti sono eseguiti in entrambe le modalità, su tutti i dataset, per capire quanto il ribilanciamento serva: la differenza attesa è massima su `churn` e `orange`.

*Valutazione dell'iperparametro $C$.* Il parametro $C$ è cercato su una griglia di 13 valori su scala logaritmica, a passo di mezza decade, da $10^(-3)$ a $10^3$: $C = 10^(e \/ 2)$ con $e = -6, dots, 6$. La scala logaritmica è naturale perché $C$ agisce in modo moltiplicativo sul peso degli errori; la griglia raddoppia la risoluzione di quella standard per le SVC (potenze intere di 10, 7 valori), perché il costo per dataset, una volta fissate le altre scelte, permette una ricerca più fine.

Ogni metodo è valutato al *proprio* $C$ migliore, scelto sui soli dati di addestramento del fold esterno con il K-fold interno, e mai forzato al valore scelto per un altro metodo. Il criterio è lo stesso per tutti: si sceglie il $C$ con l'MCC medio più alto sui fold interni, per la SVM come per `SVC_KT` (a ogni grado), `SVC_L`, `SVC_A` (a ogni multiplo) e `SVC_KT_RBF` (insieme a $g$). In questo modo ogni metodo compete con il proprio $C$ migliore e nessuno è avvantaggiato da un riferimento più debole.

*Limiti di tempo.* Ogni selezione di colonne ha un limite di tempo. A kernel fisso è di 5 minuti su `cancer`, `churn`, `ionosphere` e `orange` e di 15 minuti su `german` e `sonar`, e nella selezione a una colonna ogni singola ottimizzazione di Gurobi è limitata a 15 secondi. A kernel variabile la macchina del Capitolo 5 non ha limiti di tempo, mentre le versioni dei Capitoli 7 e 8 hanno un limite di sicurezza di un'ora; i limiti specifici di alcuni esperimenti sono indicati dove compaiono. Una selezione che raggiunge il limite si ferma con le colonne scelte fino a quel momento, cioè con un modello troncato.

*Fallback nella scelta di $C$.* A kernel fisso la scelta dell'iperparametro $C$ procede per livelli:
+ si sceglie il $C$ con l'MCC interno più alto tra le selezioni concluse, né fallite né scadute;
+ se nessuna selezione della griglia si è conclusa, si sceglie allo stesso modo tra quelle scadute, che hanno un modello troncato: il risultato è un dato *censurato*, non il valore a convergenza;
+ se tutte le selezioni sono fallite, si prende il $C$ più piccolo della griglia.
A parità di MCC interno vince il $C$ più piccolo. A kernel variabile le selezioni fallite o scadute sono escluse, e a parità di MCC interno vince la selezione più rapida; se il fit finale al $C$ scelto non riesce, si passa al $C$ successivo nell'ordine dell'MCC interno, finché un fit riesce. I casi in cui serve il secondo livello sono segnalati nei capitoli.

Per il kernel variabile alcuni estremi della griglia non sono praticabili (a $C$ molto alto il problema quadratico diventa numericamente mal condizionato, a $C$ molto basso la ricerca non converge in tempi utili) e i casi sono descritti nel Capitolo 5. In ogni esperimento le metriche sono salvate per l'intera griglia, non solo per il valore vincente.
