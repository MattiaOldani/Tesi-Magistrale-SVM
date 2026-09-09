#set heading(numbering: "1.")

= ExhaustiveSearch senza limiti di tempo o di grado

Tredicesima iterazione: stesso meccanismo a fasi di grado di Ladder (12), rinominato *ExhaustiveSearch* su richiesta del relatore per evitare ambiguità con *Breadth* (10), ma con due cambi di scopo espliciti: nessun limite di tempo, né per combinazione né per singolo solve Gurobi (la ricerca va fino a convergenza naturale o fallimento numerico genuino - unica eccezione `SVC_MAX_ITER=1_000_000`, una valvola di sicurezza del solver, non un tetto di onestà del confronto); nessun limite sul grado massimo raggiungibile. Dataset: `orange` (Orange Telecom Churn, 3333 righe, 15 feature numeriche dopo la rimozione delle colonne categoriche/binarie), scelto dopo che un primo tentativo su `usps` (cifre 4 vs 9, 55 componenti PCA) non è arrivato a convergenza in circa 24 ore di esecuzione non presidiata sul server condiviso. La letteratura sul dataset (studio PMC su un dataset telecom churn affine) riporta un kernel polinomiale di grado 3 come ottimo senza sovracampionamento (95.05% accuracy) e di grado 5 come migliore con SMOTE ENN (97.14% accuracy) - nessun sovracampionamento è stato applicato in questo esperimento.

Due difficoltà pratiche, emerse durante l'esecuzione e risolte prima di ottenere i risultati riportati qui, meritano di essere documentate perché motivano scelte di configurazione non arbitrarie:

- con $lambda$ libero di variare su {0, 1, 2, 3} e $C$ sui 13 valori usati nei capitoli precedenti, un $lambda$ basso non offre un criterio di arresto naturale in tempi utili (il pool cresce di fase in fase fino a migliaia di candidati). Fissato $lambda=3$ sulla base di due evidenze indipendenti (vincente su tutti e quattro i dataset di 07_stima_del_lambda; unico valore che nella pratica evita l'esplosione del pool su questo dataset) - vedi `capitoli/meta_kernel.typ` per la trattazione completa.
- con la griglia di 13 $C$, i valori estremi falliscono in due modi opposti e ugualmente inutilizzabili: $C$ alta (100, 316.2, 1000) fa fallire il solve Gurobi per condizionamento numerico del QP (rapido ma inutile); $C$ bassa (0.001, 0.003162, 0.01) non fallisce ma il pool esplode senza convergere in tempi ragionevoli (oltre un'ora, ancora in salita). La griglia è stata ristretta ai 7 valori centrali (0.03162…31.62) osservati stabili sul primo fold. Durante l'esecuzione, $C=0.03162$ - pur non fallendo mai - si è rivelato l'unico valore capace, da solo, di bloccare per ore l'intera coda mista (oltre 11 ore sul terzo fold, contro pochi minuti per gli altri sei), un problema diventato più visibile dopo l'unificazione delle code (sezione successiva): rimosso a griglia in corso, restano *6* valori di $C$ (0.1…31.62). I fold 1 e 2, già completati con la griglia a 7 valori, sono stati ripuliti a posteriori (righe rimosse, vincitore ri-scelto e fit finale rifatto quando la combinazione vincente usava $C=0.03162$ - 4 casi su 20 combinazioni algoritmo$times$fold$times$variante) da `finalize_and_merge.py`, così tutti i 5 fold condividono la stessa griglia finale di confronto.

Ottimizzazione di scheduling, non del metodo: le codeSVC, classica ed ExhaustiveSearch (indipendenti tra loro fino alla scelta finale) sono state unite in un'unica coda `joblib` per fold/variante invece di tre code sequenziali, per non lasciare inutilizzati gli slot dei 32 core condivisi quando un gruppo (7, poi 6, combinazioni) è più piccolo della capacità disponibile. Il tempo per gruppo (`*_parallel_wall_time`) resta comunque calcolato separatamente, come tempo di arrivo dell'ultimo risultato di quel gruppo nella coda condivisa.

Accanto a ExhaustiveSearch, è stato eseguito uno scan indipendente (`svc_poly_degree_scan.py`) di una SVC a kernel polinomiale *omogeneo puro* $(X dot Y^T)^d$ (nessuna mescolanza di gradi, stessa convenzione di SVC_KT a grado 2), grado per grado da 3 a 18 (i gradi effettivamente raggiunti da ExhaustiveSearch sui 5 fold, grado 2 escluso perché già coperto da SVC_KT nel confronto principale), con $C$ scelta in modo indipendente per ciascun grado (non condivisa con l'algoritmo) - questo risponde direttamente e senza ambiguità alla domanda del relatore, slegato dal meccanismo di selezione incrementale.

== Risultati principali

#align(center)[
  #image("orange/risultati_exhaustive/metriche_normale.svg", width: 80%)
]
#align(center)[
  #image("orange/risultati_exhaustive/metriche_sbilanciata.svg", width: 80%)
]
#align(center)[
  #image("orange/risultati_exhaustive/grado_massimo_normale.svg", width: 45%)
  #image("orange/risultati_exhaustive/grado_massimo_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("orange/risultati_exhaustive/n_selected_normale.svg", width: 45%)
  #image("orange/risultati_exhaustive/degree_histogram_normale.svg", width: 45%)
]
#align(center)[
  #image("orange/risultati_exhaustive/layer_progression_normale.svg", width: 90%)
]
#align(center)[
  #image("orange/risultati_exhaustive/tempo_selezione_normale.svg", width: 45%)
  #image("orange/risultati_exhaustive/tempo_selezione_sbilanciata.svg", width: 45%)
]
#align(center)[
  #image("orange/risultati_exhaustive/svc_grid_normale.svg", width: 90%)
]
#align(center)[
  #image("orange/risultati_exhaustive/svc_poly_vs_degree_normale.svg", width: 90%)
]
#align(center)[
  #image("orange/risultati_exhaustive/svc_poly_vs_degree_sbilanciata.svg", width: 90%)
]

= Analisi

== Perché non un test statistico

Stessa ragione di 08-12: con $K_"OUTER"=5$ punti appaiati, il Wilcoxon signed-rank esatto ha $p$-value minimo $2\/2^5=0.0625$, già sopra $alpha=0.05$ prima di Holm-Bonferroni. Si riporta media $plus.minus$ deviazione standard sui fold disponibili - qui con un'avvertenza aggiuntiva rispetto ai capitoli precedenti: alcuni fold non producono un fit finale valido (sezione "Il fit finale può fallire anche quando la selezione riesce"), quindi il numero di punti mediati non è sempre 5 e va dichiarato caso per caso.

== Margine aggregato: ExhaustiveSearch batte classic in un caso, perde nell'altro

#align(center)[
  #table(
    columns: 4,
    align: left,
    [*variante*], [*algoritmo*], [*margine (n fold validi)*], [*MCC medio (svm / SVC\_KT)*],
    [normale], [classic], [0.086 $plus.minus$ 0.073 (n=4)], [0.377 $plus.minus$ 0.043 / 0.355 $plus.minus$ 0.030],
    [normale], [meta\_exhaustive], [*0.303 $plus.minus$ 0.187 (n=5)*], [*0.425 $plus.minus$ 0.049* / 0.358 $plus.minus$ 0.029],
    [sbilanciata], [classic], [*0.541 $plus.minus$ 0.719 (n=4)*], [*0.449 $plus.minus$ 0.028* / 0.345 $plus.minus$ 0.137],
    [sbilanciata], [meta\_exhaustive], [0.004 $plus.minus$ 0.094 (n=2)], [0.401 $plus.minus$ 0.026 / 0.321 $plus.minus$ 0.195],
  )
]

Sulla variante normale ExhaustiveSearch supera nettamente classic (margine aggregato 0.303 contro 0.086, MCC 0.425 contro 0.377), raggiungendo gradi massimi medi di 13.8 contro il grado 2 fisso di classic - qui la spinta oltre grado 2 sembra pagare. Sulla variante sbilanciata il quadro si ribalta: classic vince nettamente (margine 0.541 contro 0.004), ma il confronto per ExhaustiveSearch è fondato su *soli 2 fold su 5* - negli altri 3 il fit finale non produce un modello valutabile (sezione seguente). Il margine di 0.004 non va quindi letto come "quasi pareggio", ma come un dato quasi privo di potere statistico: ExhaustiveSearch è l'unico, tra i due algoritmi, a trovare almeno un fold in cui batte SVC_KT su tutte le 7 metriche insieme (`fallback=False`, fold 1 e 5 della sbilanciata), un risultato che classic non raggiunge mai (sempre in fallback su tutti e 4 i confronti), ma su un campione troppo piccolo per generalizzare.

== Il fit finale può fallire anche quando la selezione riesce

Un fenomeno non osservato nei capitoli precedenti: la selezione incrementale (con warm-start, una colonna alla volta) può concludersi con successo su tutte le combinazioni della griglia (`n_combos_failed`=0 o quasi ovunque), ma il *fit finale* - che ricostruisce da zero, in un unico QP monolitico senza warm-start, le feature scelte sull'intero training set esterno - può comunque fallire. Su `orange` questo accade per classic una volta su cinque in ciascuna variante (fold 5 normale, fold 4 sbilanciata - entrambi a grado 2, con appena 12-16 feature aggiuntive), e per meta\_exhaustive zero volte su cinque nella normale ma *tre volte su cinque* nella sbilanciata (fold 2, 3, 4).

Indagando direttamente uno di questi casi (sbilanciata, fold 2, vincitore a grado 11, 92 feature) il solve Gurobi del fit finale termina con `Status=12` (`GRB.NUMERIC`), preceduto da numerosi avvisi "variables dropped from basis" - un guasto numerico genuino del simplesso primale (`Method=0`), non un errore di codice. Lo stesso status compare, con la stessa identica diagnostica, anche nel caso classic a grado 2 (fold 5 normale, 16 feature): il guasto non è quindi specifico del grado alto, ma una fragilità generale del QP monolitico non warm-started, molto più frequente quando si combinano molte feature di grado alto con i pesi per classe fortemente sbilanciati della variante `sbilanciata` (che alterano la scala relativa dei coefficienti di penalità riga per riga nel vincolo). La costruzione incrementale con warm-start, al contrario, non ha mai fallito per questo motivo durante la selezione: il problema riguarda specificamente la ricostruzione "pulita" a fine processo, non il meccanismo di ricerca.

== La domanda del relatore, isolata dal nostro algoritmo: SVC a kernel puro

Lo scan indipendente (`svc_poly_degree_scan.py`, C scelta per ciascun grado separatamente) dà una risposta netta: il grado 3 è ottimo (MCC 0.528 $plus.minus$ 0.037, accuracy 88.90% $plus.minus$ 0.65% nella variante normale), e ogni grado successivo *peggiora* rispetto al grado 3, stabilizzandosi su un plateau (MCC tra 0.18 e 0.29, accuracy tra il 75% e l'80%) che non dipende quasi per nulla dal grado esatto tra 4 e 18.

#align(center)[
  #image("orange/risultati_exhaustive/svc_poly_vs_degree_normale.svg", width: 90%)
]

Un fatto sorprendente accompagna questo plateau: da grado 4 in su, MCC e accuracy risultano numericamente indistinguibili tra la variante normale e quella sbilanciata, pur con $C$ scelte indipendentemente e spesso diverse tra le due varianti - come se il ribilanciamento dei pesi per classe smettesse di avere effetto sul modello finale. Una verifica diretta sulla matrice kernel (fold 1, feature standardizzate) spiega il fenomeno: a grado 3 il range dei valori kernel è già ampio ($-5.7 times 10^4$ … $2.5 times 10^5$) ma il modello non converge nel numero massimo di iterazioni (`fit_status_=1`, la valvola di sicurezza `SVC_MAX_ITER` interviene) pur restando comunque il miglior risultato osservato; da grado 4 in su il range esplode di diversi ordini di grandezza a ogni grado aggiuntivo (fino a $1.5 times 10^{-120}$ … $2.3 times 10^{32}$ a grado 18, oltre 150 ordini di grandezza di spanning) e il modello converge regolarmente (`fit_status_=0`) ma a una soluzione dominata dai pochi valori kernel estremi, insensibile al riequilibrio dei pesi per classe: il numero di vettori di supporto della classe maggioritaria cresce sistematicamente con il grado (479 a grado 3, 865 a grado 18) mentre quello della classe minoritaria resta pressoché costante (237-263) - il kernel omogeneo puro, a grado alto, "satura" numericamente indipendentemente da come si pesano le classi.

Questo risultato è qualitativamente coerente con la letteratura di riferimento (grado 3 ottimo senza sovracampionamento), pur con un divario assoluto di accuracy (88.9% contro il 95.05% riportato) attribuibile a differenze di protocollo (nessun sovracampionamento qui, split e feature engineering non identici) piuttosto che a un disaccordo sulla forma della relazione grado-prestazioni. La spiegazione numerica trovata qui - saturazione del kernel omogeneo puro per la crescita del range dei suoi valori con il grado - è inoltre coerente con la fragilità del fit finale monolitico osservata per il nostro stesso algoritmo alla sezione precedente: entrambi i fenomeni condividono la stessa causa di fondo (instabilità numerica crescente con il grado in un QP/kernel che opera su feature di scala molto eterogenea), affrontata dal nostro algoritmo con lo scaling per-colonna subito dopo la selezione, che il kernel trick della SVC non ha modo di replicare.

== Tempo: la ricerca costa molto di più, il fit finale resta comparabile

Il tempo di selezione medio per outer fold di meta\_exhaustive varia da circa 25 minuti (sbilanciata) a oltre 2 ore (normale), contro pochi minuti (30-110s) per classic - coerente con l'esplorazione di gradi fino a 18 contro il grado 2 fisso. Il tempo del fit finale, quando riesce, resta nell'ordine di pochi secondi fino a circa un minuto per entrambi gli algoritmi, con una sola eccezione marcata (fold 3 normale, meta\_exhaustive: 1328s per un vincitore a 1146 feature/grado 18) - un caso isolato, non rappresentativo della media.

= Conclusione

La ricerca senza limiti di tempo né di grado, su un dataset scelto per un beneficio noto di grado $>2$ in letteratura, dà una risposta articolata piuttosto che un sì o no secco. Per il nostro algoritmo incrementale, spingersi oltre grado 2 aiuta nella variante normale (margine aggregato quasi quadruplicato rispetto a classic) ma il confronto sulla variante sbilanciata resta inconcludente per un problema pratico nuovo - il fit finale monolitico fallisce per instabilità numerica in 3 fold su 5, indipendentemente dalla bontà della selezione a monte. Per una SVC a kernel polinomiale puro, isolata dal nostro meccanismo di selezione, la risposta è invece negativa oltre grado 3: il grado 3 è ottimo (in accordo qualitativo con la letteratura), ogni grado successivo peggiora fino a un plateau dominato da un'instabilità numerica del kernel stesso che rende il modello insensibile persino al bilanciamento delle classi. Il vantaggio strutturale del nostro algoritmo - scalare ogni colonna indipendentemente subito dopo la selezione - previene questo tipo di saturazione nella fase di ricerca, ma non (ancora) nel fit finale, che la ricostruisce da zero senza lo stesso trattamento: un'estensione naturale per il lavoro successivo è applicare lo stesso scaling incrementale, o un metodo Gurobi diverso dal simplesso primale, anche al fit finale.
