= 40: validazione nested della PI a rango r - analisi

Validazione sincera (nested K_outer = 5, K_inner = 5, metriche sul test esterno mai visto dalla selezione) della PI a blocco di 38/39 contro le baseline. Selezione di C (13 valori, da 10^-3 a 10^3) e scelta del vincitore con `survives`/`total_distance`/`choose_combo`, come nelle macchine 26-33. Script `analisi_40.py`, riassunto in `risultati_validazione_PI/riassunto_40.json`, grafici `kernel_fisso_pi_vs_kt.svg` e `kernel_variabile_pi_vs_meta.svg`.

== Kernel fisso (5 dataset, gradi 2-4, `solve_primal`, Method=2/Crossover=0)

Baseline: SVC con trucco del kernel (SVC_KT) allo stesso grado, SVC primale nello stesso spazio, SVC approssimata. Delta MCC medio (PI - SVC_KT) sui 5 dataset e vittorie per outer fold (PI / KT / pari):

- normale: grado 2 +0.039 (15/10/0), grado 3 -0.058 (9/16/0), grado 4 +0.009 (8/16/1).
- sbilanciata: grado 2 +0.043 (15/10/0), grado 3 -0.078 (8/17/0), grado 4 +0.022 (12/13/0).

Il grado 2 favorisce la PI su cancer (+0.18/+0.22), german (+0.16/+0.12) e sonar (+0.10), la sfavorisce su churn (-0.18/-0.13), ionosphere (-0.06/-0.09). Il grado 3 è negativo su quasi tutti i dataset (sonar -0.22/-0.20, churn -0.09/-0.12, german -0.08/-0.05), con l'eccezione di ionosphere normale (+0.07) e cancer (+0.02/+0.00). Il grado 4 è misto: cancer +0.29/+0.30, sonar +0.02/+0.10, ma churn -0.05/-0.11, german -0.05/-0.06, ionosphere -0.17/-0.13. Il dato su cancer a grado 2 e 4 (SVC_KT 0.72/0.60, approx 0.12-0.21) mostra che la baseline SVC_KT/approx è essa stessa fragile su alcuni gradi (il C scelto in nested cade su un valore estremo), quindi i delta grandi su cancer vanno letti più come debolezza della baseline che come forza della PI.

Costo: il fit finale della PI è un solo solve (0.02-0.3 s), ma la selezione somma 13 C × fold interni; a grado 4 su german/sonar la somma dei task per fold arriva a 5000-6700 s (task che sfruttano tutto il limite di tempo per task del kernel fisso), contro secondi per SVC_KT.

== Kernel variabile (churn, orange, PI a rango singolo r = 4, coda unica, 130 task per dataset, 48 job, budget 30 min per task)

Baseline: `meta_exhaustive` di 24 (stessi fold esterni, nessun limite di tempo), metriche sul test esterno (campo `svm` di ogni fold della baseline). MCC media ± std sul test esterno:

- churn normale: PI 0.8325 ± 0.026, meta_exhaustive 0.8126 ± 0.009 (delta +0.0200, PI 4 / meta 1 fold); churn sbilanciata: PI 0.8374 ± 0.024 contro 0.8592 ± 0.016 (delta -0.0219, 0/4, un pari).
- orange normale: PI 0.4651 ± 0.049 contro 0.4248 ± 0.049 (delta +0.0403, 5/0); orange sbilanciata: PI 0.4656 ± 0.016 contro 0.4261 ± 0.030 (delta +0.0395, 4/1).

La PI a rango 4 supera dunque `meta_exhaustive` in tre casi su quattro (orange in entrambe le varianti, churn normale) e perde solo su churn sbilanciata, con differenze piccole rispetto alla dispersione tra fold (churn) o consistenti su quasi tutti i fold (orange). Contro `classic` (churn 0.6305/0.6041, orange 0.3667/0.4498) la PI vince ovunque.

Errore corretto. Una prima versione di questa analisi confrontava la PI con il punteggio interno della ricerca di `meta_exhaustive` (l'ultimo valore della traiettoria `winner_full`, misurato sui fold interni di selezione) invece del campo `svm`, che è la valutazione sul test esterno. Il punteggio interno è ottimistico (orange 0.6152 contro 0.4248 sul test esterno) e faceva apparire un divario a favore della baseline che non esiste. Il kernel fisso non era interessato (usava già il test esterno).

Timeout (budget di 30 minuti per task): su churn 70 task su 130 chiudono in timeout, tutti quelli con C ≤ 0.1 (per C piccolo la ricerca continua ad aggiungere colonne) e una minoranza sopra; su orange solo 16 su 130, concentrati agli estremi (C = 0.001, 0.003, 100, 316, 1000). I C scelti dai vincitori stanno nella zona centrale (1-316). Su churn 5 fold su 10 (varianti incluse) hanno usato il fallback di `choose_combo` (nessun C con tutte le metriche a parità o meglio del riferimento di selezione), un motivo per leggere con cautela il dato di churn.

Complessità del modello: la PI seleziona molte meno colonne di `meta_exhaustive` (churn 208/344 contro 1570/1192, orange 152/62 contro 659/148) e raggiunge un grado massimo più alto su churn (17-27 contro 10) e più basso su orange (9/6.6 contro 13.8/9.6). Modelli molto più piccoli con qualità uguale o migliore.

Nota numerica: nel primo lancio l'85% dei task falliva con stato Gurobi 5 (UNBOUNDED) o 12 (NUMERIC) spuri sul simplesso primale con warm start a grado 4-7; dopo il fallback con barriera (`n_solver_fallbacks` nel JSON) nessun task è fallito (525 ri-risoluzioni con barriera su churn e 552 su orange, sull'intera coda). Il fallback risolve lo stesso ottimo per altra via ed è documentato per ogni riga.

Tempo, a parità di configurazione (stesso fold, variante e C, sui 25 casi in comune tra la griglia della PI e quella della baseline; la baseline non ha limiti di tempo, la PI ne ha uno di 30 minuti per task): su orange la PI è 4.5 volte più veloce nella variante normale (7694 s contro 34885 s) e 3.4 nella sbilanciata (3405 s contro 11670 s), senza timeout. Su churn il quadro è misto: 1.5 volte più veloce nella normale (26280 s contro 39555 s) ma 0.5 nella sbilanciata (32497 s contro 16174 s), con 12 e 15 task della PI interrotti a 30 minuti (tempo troncato, quindi sottostimato); la mediana per configurazione è a favore della baseline. Sulla sola configurazione vincitrice di ogni fold la PI è molto più rapida (churn 395 s contro 5231 s e 394 contro 1758; orange 364 contro 1906 e 51 contro 255), ma per trovarla si percorre tutta la griglia. In wall time la coda unica ha chiuso churn in 3850 s e orange in 2490 s con 48 job, contro 20000-39000 s della coda mista della baseline (32 job, 6 valori di C): il confronto è confuso dalla parallelizzazione e dal limite di tempo diversi, e non va letto come uno speedup del metodo.

== Conclusione

Nel test sincero la PI a rango r è competitiva con SVC_KT solo a grado 2 (kernel fisso), mentre a grado 3 è sistematicamente peggiore e a grado 4 misto. Nel kernel variabile invece la PI a rango 4 è alla pari o migliore della ricerca esaustiva `meta_exhaustive` (migliore su orange in entrambe le varianti e su churn normale, peggiore di 0.02 su churn sbilanciata) con modelli molto più piccoli e, a parità di configurazione, più rapida su orange (3-4.5 volte) e mista su churn: è il risultato positivo della linea PI. Il kernel fisso resta il punto debole.

== Quadro completo delle baseline (SVM esaustiva, SVC_L, SVC_A)

Il confronto nested di 40 sostituisce solo il motore di ricerca interna rispetto a 35/05: SVC_KT e' riusata da 35/02 (stessi fold, MCC identici nei due JSON, verificato), SVC_L e SVC_A sono ricalcolate sulle colonne scelte dalla PI, la SVM a scansione esaustiva e' quella di 35/05. L'analisi di 40 commentava solo PI contro SVC_KT; i dati di SVC_L e SVC_A erano nel JSON ma non analizzati. Script `analisi_40_quadro_completo.py`, output `risultati_validazione_PI/quadro_completo_40.json`.

MCC medio sul test esterno, media dei 5 dataset (media dei fold esterni per dataset, poi dei dataset). SVC_A con moltiplicatore x1 e x50 e con il miglior moltiplicatore, scelto a posteriori sul test (quindi ottimistico; il moltiplicatore non e' selezionato sui fold interni):

- normale: grado 2, SVM esaustiva 0.641, SVM PI 0.651, SVC_KT 0.612, SVC_L 0.648, SVC_A x1 0.247 / x50 0.481 / miglior 0.483; grado 3, 0.619, 0.642, 0.700, 0.633, 0.395 / 0.632 / 0.656; grado 4, 0.611, 0.579, 0.570, 0.605, 0.268 / 0.468 / 0.468.
- sbilanciata: grado 2, 0.636, 0.644, 0.601, 0.646, 0.263 / 0.458 / 0.460; grado 3, 0.624, 0.622, 0.700, 0.633, 0.419 / 0.673 / 0.687; grado 4, 0.562, 0.591, 0.568, 0.596, 0.273 / 0.447 / 0.454.

Letture: (i) la PI e la scansione esaustiva sono nel rumore a ogni grado (differenza PI - esaustiva: +0.010, +0.023, -0.032 normale; +0.008, -0.002, +0.029 sbilanciata), coerente con hit-rate e MCC di 38; (ii) SVC_L, cioe' la SVC primale sullo stesso insieme di colonne, fa quanto la SVM o poco meglio (SVC_L - SVM tra -0.01 e +0.03): il vantaggio o svantaggio della SVM incrementale rispetto a SVC_KT e' dovuto alla scelta delle colonne, non al motore di fit; (iii) la SVC_KT domina a grado 3 (0.700 in entrambe le varianti, +0.06-0.08 sulla SVM) e non a grado 2 e 4, dove e' pari o sotto; (iv) SVC_A e' la baseline piu' debole a ogni grado e molto sensibile al moltiplicatore (x1 0.25-0.42, x50 0.45-0.67), con un massimo di 0.687 a grado 3 sbilanciata solo con il moltiplicatore scelto sul test.

Costo di selezione (somma sulle 13 C, media su dataset e fold, secondi) e colonne selezionate (normale): grado 2, esaustiva 16.0 s / 13.5 colonne, PI 16.7 s / 10.3; grado 3, 873.7 s / 295.8 colonne, PI 300.0 s / 69.6 (speedup 2.9x, modello 4.2 volte piu' piccolo con MCC +0.023); grado 4, 2935.9 s / 62.8, PI 2480.3 s / 38.5 (speedup 1.18x). Sbilanciata: 16.9 / 914.2 / 2968.4 s contro 18.1 / 282.9 / 2603.7 s. Lo speedup del nested e' quindi 0.9-1x a grado 2, circa 3.2x a grado 3 e 1.1-1.2x a grado 4: piu' basso di quello del protocollo diretto di 38 perche' a grado 4 molti task sono chiusi dal limite di tempo per task.
