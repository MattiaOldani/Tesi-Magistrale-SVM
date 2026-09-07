#set heading(numbering: "1.")

= Il meta-kernel

== Estensione del pool di colonne

Nella column generation descritta nel capitolo precedente il pool di colonne candidate è statico: l'espansione quadratica delle sole feature base, calcolata una volta sola all'inizio e mai modificata durante l'esecuzione. Il *meta-kernel* rimuove questo vincolo: a ogni round il pool viene rigenerato come espansione quadratica dell'unione tra le feature base e le colonne già selezionate nei round precedenti. Il grado dei monomi generati può quindi crescere oltre 2: una coppia base$times$base resta di grado 2, una coppia base$times$(colonna selezionata) sale a grado 3, una coppia (colonna selezionata)$times$se stessa a grado 4, e così via, senza un limite superiore imposto a priori.

== Instabilità numerica

Il meta-kernel è stato confrontato con la column generation classica (pool statico, grado 2 fisso) su cinque dataset (`cancer`, `eye`, `gamma`, `spambase`, `ttt`), con lo stesso protocollo di nested cross-validation del capitolo precedente ($K_"OUTER"=5$, $K_"INNER"=5$) e sugli stessi fold per entrambi gli algoritmi.

Il risultato principale non è un confronto di qualità, ma un'instabilità sistematica: su `gamma` e `spambase` il meta-kernel fallisce tutte le 52 combinazioni $C times lambda$ testate, su tutti e cinque gli outer fold, in entrambe le varianti (bilanciata e sbilanciata) - 260 fallimenti su 260 per dataset e variante, sempre per errore numerico (il conteggio dei fallimenti per esaurimento del budget di tempo resta a zero, escludendo quindi una causa di semplice lentezza). Su `ttt` il collasso è parziale (2 fold su 5 in una variante, 1 su 5 nell'altra). Su `cancer` ed `eye` il meta-kernel resta invece stabile, senza alcun fold degenere.

#align(center)[
  #image("../img/09_meta_combo_falliti_gamma.svg")
]

La causa della instabilità è che la crescita del grado non è lineare, ma esponenziale: una colonna riselezionata come proprio stesso generatore raddoppia il proprio grado a ogni round, e in doppia precisione (float64, il cui range arriva a circa $1.8 times 10^308$) sono sufficienti una decina di round di questo tipo per uscire dal range rappresentabile. Per evitare di perdere interi outer fold a causa di questo collasso, la routine di scelta della combinazione vincente è stata estesa con un meccanismo di fallback a quattro livelli, dal vincitore che batte la SVC di riferimento fino a un fallback deterministico sulle sole feature base quando anche le combinazioni degradate risultano vuote. Ogni fold la cui combinazione vincente proviene da un livello di fallback viene marcato come *degenere*: escluso dai confronti di qualità, ma conservato a fini diagnostici.

Sui fold non degeneri il meta-kernel risulta competitivo con la column generation classica (un lieve vantaggio o svantaggio a seconda del dataset, mai un divario netto) e più parsimonioso, selezionando in media meno colonne a parità di prestazioni. La conclusione rilevante di questo esperimento resta però l'instabilità osservata, non il confronto di qualità in sé.

== Regole agli estremi: Depth e Breadth

A seguito del collasso osservato nella sezione precedente, sono state introdotte due regole di selezione poste agli estremi opposti rispetto al criterio implicito della regola `mean_and_std` (media più $lambda$ volte la deviazione standard del gradiente, indifferente al grado del candidato):

- *Depth*: tra le colonne a gradiente medio negativo, seleziona sempre quella di grado *massimo* - l'obiettivo è osservare fino a che punto il grado dei monomi può crescere quando la spinta verso l'alto è sistematica.
- *Breadth*: seleziona sempre quella di grado *minimo* - il caso limite opposto, per verificare quanto la column generation possa restare conservativa pur avendo la possibilità di salire di grado.

A parità di grado tra più candidati eleggibili prevale il gradiente più negativo.

La struttura sperimentale ricalca quella della sezione precedente, con un riuso mirato dei risultati già calcolati: gli algoritmi classico e meta (`mean_and_std`) sono ripresi verbatim dall'esperimento precedente - stessi fold esterni, stesso codice di generazione, corrispondenza verificata bit a bit prima dell'esecuzione - senza essere ricalcolati. Sono eseguiti in questo esperimento soltanto la SVC di riferimento e i due nuovi algoritmi (Depth e Breadth, 52 combinazioni $C times lambda$ ciascuno). I dataset testati sono `eye`, `gamma`, `spambase` e `ttt`; `cancer` è escluso poiché i risultati dei capitoli precedenti mostrano già che in quel caso sono sufficienti zero o una feature quadratica aggiuntiva, rendendo l'esperimento non informativo.

Il risultato principale è che Depth e Breadth collassano in modo totale, su tutti e quattro i dataset ed entrambe le varianti: ogni singolo outer fold è marcato come degenere, senza eccezioni - una situazione più estesa del collasso solo parziale, dipendente dal dataset, osservato per `mean_and_std`. Le due regole falliscono però in modi opposti.

Depth spinge il grado dei monomi a valori molto elevati in pochi round (fino a 128 su `ttt`, con una progressione di potenze di due coerente con l'ipotesi di crescita esponenziale), per poi incorrere rapidamente in un errore numerico: seleziona quindi poche feature e, poiché il collasso sopraggiunge presto, risulta spesso più rapido della column generation classica.

Breadth, al contrario, non genera mai monomi di grado superiore a 3-4 in nessun fold di nessun dataset - la crescita esplosiva del grado non si innesca mai - ma proprio per questo il pool di candidati a gradiente negativo non si esaurisce in tempo utile: la selezione continua ad aggiungere colonne di grado basso fino all'esaurimento del budget di tempo assegnato a ciascuna combinazione, anziché arrestarsi per il criterio naturale di convergenza. Il numero di feature selezionate supera le 300 su `ttt`, e il tempo di selezione medio per outer fold raggiunge le 8-16 ore su alcuni dataset - da 8 a oltre 100 volte quello della column generation classica sullo stesso dataset. Questo comportamento è la causa principale della durata complessiva dell'esperimento (circa 15 ore).

#align(center)[
  #image("../img/10_depth_breadth_degree_histogram_ttt.svg")
]

Il fix di riscalatura descritto nella sezione seguente elimina il collasso numerico osservato per Depth, ma non incide sul comportamento di Breadth, il cui limite è di natura computazionale (assenza di un criterio di arresto naturale) piuttosto che numerica.

== Il fix di riscalatura

L'instabilità non era mai comparsa prima dell'introduzione del meta-kernel perché, fino ad allora, la column generation restava sempre a grado 2 fisso sulle sole feature base, già standardizzate (`StandardScaler`, media 0 e varianza 1) prima dell'espansione quadratica. Il meta-kernel rompe questa garanzia: le colonne che genera vengono riusate come generatori dei round successivi senza mai essere riscalate, quindi una colonna che rientra come proprio generatore cresce in modo composto, non lineare - verificato con una simulazione locale, un valore che parte da 64 raggiunge $1.55 times 10^231$ in 8 round e supera il range rappresentabile in float64 al nono.

Il fix consiste nell'adattare, non appena una colonna viene selezionata e prima che diventi generatore del round successivo, un nuovo `StandardScaler` - un'istanza indipendente da quella delle feature base, adattata sui soli valori di training del fold - e nello scalare con esso sia il training sia il test. Ogni generatore che entra in un round ha quindi sempre scala approssimativamente unitaria; il prodotto di due generatori di scala unitaria resta di scala unitaria, indipendentemente dal round raggiunto.

L'algoritmo classico è riusato come nella sezione precedente (invariato, resta a grado 2 fisso, non influenzato dal fix); le tre regole (`mean_and_std`, Depth, Breadth) sono invece rieseguite da capo sulle colonne riscalate, su quattro dei cinque dataset (`cancer` riammesso, `ttt` escluso per il motivo discusso sotto), in entrambe le varianti. Rispetto all'esperimento precedente vengono inoltre salvate l'intera griglia della SVC di riferimento (tutti i 13 valori di $C$, non solo il vincitore) e, per ogni round della combinazione vincente, la magnitudine massima della colonna prima di essere riscalata - una prova diretta, round per round, dell'effetto del fix.

Durante l'esecuzione sono emersi due difetti non previsti, entrambi corretti nella stessa sessione: un valore non finito (overflow di float64), generato da un'unica riga anomala e non intercettato dopo il riscalamento, mandava in crash l'intero processo per ogni dataset (eccezione non gestita all'interno di `StandardScaler.transform`); lo stesso tipo di overflow poteva manifestarsi anche nel refit finale del vincitore sul test esterno, un punto del codice privo di protezione. Entrambi sono stati risolti filtrando i valori non finiti prima della selezione e restituendo un fallimento pulito (equivalente a una mancata convergenza di Gurobi) invece di propagare l'eccezione.

Il fix raggiunge lo scopo per cui è stato introdotto - la diagnostica sulla magnitudine delle colonne conferma che restano stabili per molti più round rispetto agli esperimenti precedenti (Depth raggiunge ora gradi superiori a 200000, contro il tetto di 128 imposto in precedenza dal crash) - ma non risolve i problemi di fondo: Depth e Breadth restano degeneri su ogni singolo fold, su tutti i dataset testati, esattamente come prima del fix; il criterio "batte la SVC di riferimento su tutte le metriche insieme" non dipende dalla stabilità numerica. Breadth mantiene lo stesso collo di bottiglia computazionale (nessun arresto naturale, tempi molto elevati), confermando che il fix non lo riguarda. La magnitudine massima osservata prima di scalare una colonna raggiunge comunque, su tutti i dataset, valori molto vicini al limite rappresentabile in float64: il fix rallenta la crescita composta, senza eliminarla.

Un dataset, `ttt`, è stato escluso da questo esperimento: il pool di candidati viene ricostruito da zero a ogni round come l'insieme di tutte le coppie di generatori, con un numero di colonne che cresce quadraticamente con il numero di round (non con il grado) - su `ttt` questo ha esaurito la memoria disponibile sul server di calcolo prima di raggiungere un timeout o un crash numerico, in modo riproducibile anche riducendo il grado di parallelismo. Si è scelto di non raccogliere dati per questo dataset piuttosto che introdurre, in questo esperimento, un ulteriore limite di sicurezza sul numero di round, distinto dal limite sul grado.

#align(center)[
  #image("../img/11_meta_scalato_grado_massimo_gamma.svg")
]

== Ladder: column generation a fasi di grado

A seguito dei risultati delle sezioni precedenti, viene introdotta una quarta regola, *Ladder*, che modifica la generazione del pool invece della sola politica di selezione al suo interno. Il pool non cresce piu' come espansione dell'unione tra base e TUTTE le colonne selezionate finora (il meccanismo "a valanga" di 09-11, la cui ricostruzione integrale a ogni round e' la causa nota della crescita quadratica di memoria osservata su `ttt`): il grado 2 resta il pool statico base $times$ base della column generation classica; il grado $K >= 3$ e' generato come base $times$ (sole colonne di grado $K-1$ effettivamente selezionate nella fase precedente), escludendo esplicitamente i prodotti tra due colonne di grado $K-1$ - un percorso alternativo che darebbe grado $2(K-1)$ invece di $K$. Il pool e' quindi fisso per l'intera fase, costruito una volta sola anziche' ad ogni round; si avanza alla fase successiva solo se quella corrente ha selezionato almeno una colonna. Il criterio di selezione all'interno di ciascuna fase resta `mean_and_std`, invariato rispetto alle sezioni precedenti; le colonne selezionate vengono scalate immediatamente dopo la selezione, come nel fix descritto sopra.

L'esperimento e' stato condotto senza riuso di risultati precedenti - column generation classica e SVC di riferimento sono state ricalcolate da zero - su quattro dataset (`cancer`, `eye`, `gamma`, `spambase`; `ttt` escluso per le stesse ragioni della sezione precedente), con lo stesso protocollo di nested cross-validation, senza alcun limite esplicito sul grado massimo.

Il primo risultato e' che il meccanismo elimina l'esaurimento di memoria osservato in precedenza (nessun problema analogo a quello di `ttt` in questo esperimento) e mantiene il grado massimo raggiunto dalla combinazione vincente su valori contenuti - tra 2 e 3.4 in media a seconda del dataset - senza necessita' di un tetto esplicito: un comportamento nettamente piu' disciplinato di Depth, che nella stessa configurazione (nessun limite di grado) raggiungeva valori superiori a 200000.

#align(center)[
  #image("../img/12_ladder_grado_massimo_gamma.svg", width: 90%)
]

Il confronto di qualita', misurato come somma delle differenze rispetto alla SVC di riferimento su tutte e sette le metriche standard del progetto (un punteggio aggregato positivo quando l'SVM prevale), da' un esito non uniforme: Ladder supera la column generation classica su `gamma` e `spambase`, pareggia sostanzialmente su `cancer`, e perde su `eye`. Su `eye` la causa e' identificabile con precisione: una combinazione di iperparametri che a grado 2 produce un risultato pressoche' identico a quello scelto dalla classica, tentando di salire al grado 3 incontra un errore numerico e viene scartata per intero, lasciando al meccanismo di fallback solo combinazioni con meno colonne selezionate e qualita' inferiore. Su `gamma` e `spambase`, al contrario, il vincitore di Ladder ottiene un punteggio aggregato migliore di quello della classica pur restando marcato *degenere* su tutti i fold esterni (la SVC di riferimento vi ha prestazioni particolarmente deboli, in un caso con MCC medio negativo, rendendo il criterio "batte la SVC su tutte le metriche insieme" difficile da soddisfare indipendentemente dalla qualita' assoluta raggiunta).

Il costo computazionale in fase di ricerca resta comunque sempre superiore a quello della column generation classica, con un rapporto che varia ampiamente tra dataset - da un fattore prossimo a 1 su `spambase` fino a circa 32 su `cancer`, dove il vincitore finale dei due algoritmi coincide esattamente (nessuna colonna quadratica aggiuntiva) e l'unico effetto osservabile di Ladder e' quindi il tempo speso a esplorare, senza alcun beneficio. Il tempo del fit finale - il modello effettivamente utilizzabile una volta conclusa la selezione - resta invece quasi sempre economico per entrambi gli algoritmi, e su `eye` entrambi restano piu' rapidi della SVC di riferimento nonostante quest'ultima non compia alcuna selezione di colonne: il costo del kernel trick scala con il numero di osservazioni, quello della formulazione primal esplicita no.

== Sintesi e lavoro futuro

Il meta-kernel, con la regola implicita `mean_and_std`, passa da un collasso totale su due dei cinque dataset testati (prima del fix di riscalatura) a un recupero parziale sugli stessi dataset (dopo il fix). Le regole Depth e Breadth restano invece degeneri su ogni fold e ogni dataset testato, indipendentemente dal fix di riscalatura, ma per ragioni diverse e complementari: Depth per un collasso numerico ora attenuato ma non eliminato, Breadth per l'assenza di un criterio di arresto naturale, di natura puramente computazionale. Ladder, cambiando la generazione del pool invece della sola politica di selezione, elimina sia il collasso numerico sia l'assenza di arresto naturale, ma non produce un beneficio di qualita' che giustifichi da solo il costo aggiuntivo in fase di ricerca, sistematicamente piu' alto di quello della column generation classica.

Il confronto tra le quattro varianti suggerisce che la domanda rilevante per un ulteriore sviluppo non e' soltanto "quanto costa" spingersi oltre il grado 2, ma se esista un caso in cui farlo migliori le metriche di accuratezza abbastanza da giustificarne il costo. Resta aperta, per lo sviluppo successivo, l'introduzione di un limite esplicito - sul grado massimo dei monomi o sul numero di round consentiti (quest'ultimo il responsabile diretto della crescita di memoria osservata su `ttt`) - da calibrare sui risultati numerici raccolti in questo capitolo piuttosto che scelto arbitrariamente, e la verifica, su un dataset per cui la letteratura documenta un beneficio noto di un kernel polinomiale di grado superiore a due, se il meccanismo qui descritto sia in grado di replicarlo.
