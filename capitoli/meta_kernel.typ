#set heading(numbering: "1.")

= Meta-kernel: una storia in tre iterazioni

Le iterazioni 09, 10 e 11 sono un unico filo - non tre esperimenti indipendenti, ma tre tappe della stessa domanda del relatore: cosa succede se la column generation, invece di pescare da un pool statico di grado 2 fisso, puo' rigenerare il pool ad ogni round includendo anche le colonne gia' selezionate, lasciando il grado libero di crescere? Questo file racconta la storia in ordine, con lo status di ciascuna tappa; l'analisi dataset-per-dataset completa (tabelle, grafici per ognuno dei 5 dataset) resta nei rispettivi `iterazioni/09_meta_kernel/analisi.typ` (completo), `10_meta_depth_breadth/analisi.typ` e `11_meta_kernel_scalato/analisi.typ` (da scrivere quando i dati sono completi).

== 09 - il meta-kernel e la scoperta dell'instabilita'

L'idea (dal relatore): la CG usata in 03-08 pesca sempre da un pool statico, l'espansione quadratica delle sole feature base, calcolata una volta sola. Il *meta-kernel* rigenera il pool ad ogni round come espansione quadratica di base $union$ colonne gia' selezionate - base$times$base resta grado 2, base$times$(colonna selezionata) sale a grado 3, (colonna selezionata)$times$se stessa a grado 4, e cosi' via, senza limite superiore imposto a priori.

Testato su 5 dataset (cancer, eye, gamma, spambase, ttt - non i soliti 01-08, mai stressato il kernel oltre grado 2 su quelli), nested CV identica a 08 ($K_"OUTER"=5$, $K_"INNER"=5$), due algoritmi confrontati sugli stessi fold: la CG classica (pool statico, invariata da 08) e la CG meta-kernel.

*Il risultato principale non e' un numero di qualita', e' un'instabilita'*: su `gamma` e `spambase` il meta-kernel manda in `failed` *tutte le 52* combinazioni $C times lambda$ provate, su *tutti* i 5 outer fold, in entrambe le varianti (bilanciata/sbilanciata) - 260 combinazioni su 260 fallite per dataset/variante, sempre per errore numerico (`n_combos_timed_out=0`, non e' una questione di budget di tempo). Su `ttt` il collasso e' parziale (2/5 e 1/5 fold degenerate a seconda della variante). Su `cancer` ed `eye` il meta-kernel resta invece stabile (zero fold degenerate).

#align(center)[
  #image("../iterazioni/09_meta_kernel/gamma/risultati_meta/combo_falliti_normale.svg", width: 60%)
]

La causa: la crescita del grado non e' lineare, e' *esponenziale* - una colonna riselezionata come generatore di se stessa raddoppia il proprio grado ogni round, e in float64 (range fino a $approx 1.8 times 10^308$) bastano una decina di round di questo tipo per sforare. Per non perdere interi outer fold a questo collasso, `choose_combo` e' stato esteso con un fallback a 4 livelli (dal vincitore che batte la SVC di riferimento, fino a un fallback deterministico sulle sole feature base se anche le combinazioni "sporche" sono vuote), con un flag `degenerate` che marca i fold il cui vincitore non e' affidabile - esclusi dai confronti di qualita' ma non buttati via, restano per la diagnostica.

Sui fold puliti il meta-kernel e' competitivo con la classica (leggero vantaggio o svantaggio a seconda del dataset, mai un divario netto) e piu' parsimonioso (meno colonne selezionate a parita' di prestazioni) - ma la storia di questa iterazione e' l'instabilita' trovata, non il confronto di qualita' in se'. Analisi completa, dataset per dataset, in `09_meta_kernel/analisi.typ`.

== 10 - quanto si spinge il grado: Depth e Breadth

A seguito del collasso osservato in 09, sono state introdotte due regole di selezione poste agli estremi opposti rispetto al criterio implicito di `mean_and_std` (media piu' $lambda$ volte la deviazione standard del gradiente, indifferente al grado del candidato):

- *Depth*: tra le colonne a gradiente medio negativo, seleziona sempre quella di grado *massimo* - l'obiettivo e' osservare fino a che punto il grado dei monomi puo' crescere quando la spinta verso l'alto e' sistematica.
- *Breadth*: seleziona sempre quella di grado *minimo* - il caso limite opposto, per verificare quanto la column generation possa restare conservativa pur avendo la possibilita' di salire di grado.

A parita' di grado tra piu' candidati eleggibili prevale il gradiente piu' negativo.

La struttura sperimentale ricalca quella di 09, con un riuso mirato dei risultati gia' calcolati: `classic` e `meta` (`mean_and_std`) sono ripresi verbatim dai risultati di 09 - stessi fold esterni, stesso codice di generazione, corrispondenza verificata bit a bit prima dell'esecuzione - senza essere ricalcolati. Vengono eseguiti in questa iterazione soltanto la SVC di riferimento e i due nuovi algoritmi (Depth e Breadth, 52 combinazioni $C times lambda$ ciascuno). I dataset testati sono eye, gamma, spambase e ttt; cancer e' stato escluso poiche' le iterazioni 04-09 mostrano gia' che in quel caso sono sufficienti zero o una feature quadratica aggiuntiva, rendendo l'esperimento non informativo.

Il risultato principale e' che *Depth e Breadth collassano in modo totale*, su tutti e quattro i dataset ed entrambe le varianti (bilanciata/sbilanciata): ogni singolo outer fold viene marcato `degenerate`, senza eccezioni - una situazione ben piu' estesa del collasso solo parziale, dipendente dal dataset, osservato per `mean_and_std` in 09. Le due regole falliscono pero' in modi opposti, ed e' in questa differenza che sta la risposta alla domanda che ha motivato l'iterazione.

*Depth* spinge il grado dei monomi a valori molto elevati in pochi round (fino a 128 su ttt, con una progressione osservata di potenze di due coerente con l'ipotesi di crescita esponenziale gia' formulata in 09), per poi incorrere rapidamente in un errore numerico: seleziona quindi poche feature e, poiche' il collasso sopraggiunge presto, risulta spesso piu' rapido della column generation classica.

*Breadth*, al contrario, non genera mai monomi di grado superiore a 3-4 in nessun fold di nessun dataset - la crescita esplosiva del grado non si innesca mai - ma proprio per questo il pool di candidati a gradiente negativo non si esaurisce in tempo utile: la selezione continua ad aggiungere colonne di grado basso fino all'esaurimento del budget di tempo assegnato a ciascuna combinazione, anziche' arrestarsi per il criterio naturale di convergenza. Il numero di feature selezionate arriva a superare le 300 su ttt, e il tempo di selezione medio per outer fold raggiunge le 8-16 ore su alcuni dataset - da otto a oltre cento volte quello della column generation classica sullo stesso dataset. Questo comportamento e' la causa principale della durata complessiva dell'esecuzione (circa 15 ore).

#align(center)[
  #image("../iterazioni/10_meta_depth_breadth/ttt/risultati_depth_breadth/degree_histogram_normale.svg", width: 70%)
]

Il fix di riscalatura introdotto nell'undicesima iterazione elimina il collasso numerico osservato per Depth, ma non incide sul comportamento di Breadth, il cui limite e' di natura computazionale (assenza di un criterio di arresto naturale) piuttosto che numerica. L'analisi completa, con le tabelle riassuntive per ciascun dataset e variante, e' riportata in `10_meta_depth_breadth/analisi.typ`.

== 11 - il fix: colonne del meta-kernel riscalate

Perche' l'instabilita' non era mai comparsa prima di 09: fino a 08 la CG restava sempre a grado 2 fisso sulle sole feature base, gia' standardizzate (`StandardScaler`, media 0 std 1) prima dell'espansione quadratica. Il meta-kernel rompe questa garanzia - le colonne che genera vengono riusate come generatori dei round successivi *senza mai essere riscalate*, quindi una colonna che rientra come proprio generatore cresce in modo composto, non lineare: verificato con una simulazione locale, un valore che parte da 64 arriva a $1.55 times 10^231$ in 8 round e sfora float64 al nono.

Il fix: appena una colonna viene selezionata, PRIMA di diventare generatore del round successivo, si fitta un nuovo `StandardScaler` - un'istanza indipendente da quella delle feature base, sui soli valori di train del fold - e la si scala (train e test) con quello. Ogni generatore che entra in un round e' quindi sempre di scala $approx 1$; il prodotto di due generatori di scala $approx 1$ resta di scala $approx 1$, indipendentemente dal round raggiunto.

Ambito: `classic` riusato da 09 come in 10 (non cambia, resta a grado 2 fisso, mai influenzato da questo fix); le tre regole (`mean_and_std`, Depth, Breadth) rieseguite tutte da capo sulle colonne scalate, su 4 dei 5 dataset (cancer riammesso, escluso invece `ttt` - vedi sotto), entrambe le varianti. Novita' di salvataggio rispetto a 10: la griglia SVC intera (tutti i 13 $C$, non solo il vincitore) e, per ogni round del combo vincitore, la magnitudine massima della colonna prima di scalarla (`winner_column_scale_diagnostics`, prova diretta, round per round, dell'effetto del fix).

Durante l'esecuzione sono emersi due bug non previsti, entrambi corretti nella stessa sessione: un valore non finito (overflow float64) che sopravviveva al riscalamento su una singola riga outlier, senza essere mai catturato, mandava in crash l'intero processo per ogni dataset (`ValueError` non gestito dentro `StandardScaler.transform`); e lo stesso tipo di overflow poteva manifestarsi anche nel refit finale del vincitore sul test esterno, un punto del codice privo di qualunque protezione. Entrambi sono stati risolti filtrando i valori non finiti prima della selezione e restituendo un fallimento pulito (`None`, stesso trattamento di un mancato arresto Gurobi) invece di lasciare propagare l'eccezione.

*Il fix funziona per lo scopo per cui e' stato scritto* - `winner_column_scale_diagnostics` conferma che le colonne restano stabili per molti piu' round rispetto a 09/10 (Depth arriva ora a gradi che superano le 200000, contro il tetto di 128 imposto dal crash in 10) - *ma non risolve i problemi di fondo*: Depth e Breadth restano `degenerate` su ogni singolo fold, su tutti i dataset testati, esattamente come in 10; la barra "batte la SVC di riferimento su tutte le metriche insieme" non dipende dalla stabilita' numerica. Breadth mantiene lo stesso collo di bottiglia computazionale (nessun arresto naturale, tempi enormi), confermando che il fix non lo tocca, come gia' previsto in chiusura di 10. La magnitudine massima osservata prima di scalare una colonna tocca comunque, su tutti i dataset, valori vicinissimi al limite rappresentabile in float64 - il fix rallenta la crescita composta, non la rende impossibile.

Un dataset, *ttt*, e' stato escluso: il pool di candidati si ricostruisce da zero a ogni round come tutte le coppie dei generatori, con larghezza che cresce al quadrato del numero di round (non del grado) - su `ttt` questo ha fatto esaurire la RAM del server (`TerminatedWorkerError`/`SIGKILL`, il processo ucciso dal sistema operativo) prima di raggiungere un timeout o un crash numerico, riproducendosi identico anche riducendo il grado di parallelismo. Si e' deciso di non raccogliere dati per questo dataset piuttosto che introdurre un ulteriore tetto di sicurezza (sul numero di round, distinto dal cap sul grado) in questa iterazione.

#align(center)[
  #image("../iterazioni/11_meta_kernel_scalato/gamma/risultati_scalato/grado_massimo_normale.svg", width: 70%)
]

== Stato e prossimi passi

- *09*: completo, analisi scritta (`09_meta_kernel/analisi.typ`).
- *10*: completo, analisi scritta (`10_meta_depth_breadth/analisi.typ`) - collasso totale di Depth e Breadth su tutti i dataset, in modalita' opposte (numerica vs. computazionale).
- *11*: completo su 4 dataset (cancer, eye, gamma, spambase; `ttt` escluso per esaurimento RAM), analisi scritta (`11_meta_kernel_scalato/analisi.typ`) - il fix di scaling elimina il crash numerico ma non il collasso: Depth/Breadth restano degenerate ovunque, `mean_and_std` passa da collasso totale (09, gamma/spambase) a recupero parziale.
- Decisione aperta per un'eventuale iterazione 12: un cap esplicito, sul grado o sul numero di round (diverso dal grado - e' quest'ultimo il vero responsabile della crescita di memoria vista su `ttt`), scelto sui numeri reali raccolti in 09-11 anziche' a caso.
