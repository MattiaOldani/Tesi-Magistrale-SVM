#set heading(numbering: "1.")

= PCA a inizio pipeline

Ventitreesima iterazione: una riduzione di dimensionalita' PCA applicata alle feature raw PRIMA del ciclo di selezione greedy (ExhaustiveSearch pura, nessun beam/screening/rimozione - stessa posizione nella pipeline di 22, alternativa non cumulabile con essi in questo test). Due varianti: `pca` (standard, non supervisionata) e `pca_weighted` (feature scalate pesate per la correlazione assoluta con la label, sul train, prima di PCA - proposta come alternativa piu' semplice a PLS-DA). Griglia "PCA barone": invece di una griglia di soglie di varianza spiegata (che per un n_base piccolo produce spesso lo stesso k a soglie diverse, job sprecato), si enumera esaustivamente ogni k intero da 1 a n_base-1 (12 valori per churn, 14 per orange); per ogni k il range di soglia che lo avrebbe prodotto e' comunque salvato come diagnostica, mai usato per calcolare k.

*Nota metodologica - cap di grado abbassato due volte*: `MAX_DEGREE` e' stato abbassato prima da 30 a 20 (dopo un primo audit sul fold 1 di churn, dove il 94% dei job convergeva naturalmente a grado <=10 con solo una manciata di combo esposta e crescita apparentemente tardiva), poi da 20 a 10 (dopo che il fold 4 di churn ha smentito quella lettura: la stessa manciata di combo, `pca`/`pca_weighted` a k=9-12/C basso-medio/variante normale, mostrava in realta' una crescita esponenziale sistemica gia' a partire da grado 10 - tempo di fase 207.7s a grado 10, raddoppiato quasi ad ogni grado successivo fino a 4663.2s a grado 16, per un totale di 15642.9s (4.3h) su un solo job e ancora in salita). Il cap e' stato quindi riportato a 10, lo stesso valore usato in 15/22/24/25 per lo stesso motivo di fondo: la PCA riduce solo la base di partenza, non impone alcun tetto assoluto al pool combinatorio che cresce con il grado - senza un meccanismo come il beam, un cap alto non e' mai sicuro. Il taglio e' reversibile in fase di assemblaggio finale, come gia' documentato per le altre iterazioni di questa sezione.

*Nota metodologica - correzione a posteriori dei fold gia' completi*: la seconda correzione e' arrivata a meta' del run di churn - i fold 1-3 erano gia' completi (e su checkpoint) con cap=20, mentre i fold 4-5 sono stati eseguiti con cap=10. Per rendere la media sui 5 fold comparabile, i 25 combo (su 864, ~2.9%) dei fold 1-3 con grado massimo raggiunto >10 sono stati troncati al round subito successivo all'ultima colonna di grado <=10 - le metriche di quel round erano gia' registrate live durante la selezione originale, nessun ricalcolo Gurobi necessario per questa parte. Le 21 combinazioni variante/modo/k coinvolte sono state poi rigiocate attraverso la stessa logica di scelta del vincitore (`choose_combo`) con le metriche corrette, e il fit finale sul test esterno e' stato rifatto per intero con Gurobi per i vincitori risultanti, cosi' da garantire lo stesso identico procedimento usato per i fold nativamente a cap=10. L'effetto e' piccolo (esempio: `pca@k9`, variante normale, fold 1: MCC del vincitore da 0.7354 a 0.7230), ma necessario per la correttezza della media. Su orange questa correzione non e' servita: nessun fold ha mai superato grado 9 in nessuna combinazione, il cap non e' mai stato il fattore limitante.

= Risultati principali

#align(center)[
  #image("churn/risultati_pca/matched_normale.svg", width: 100%)
]
#align(center)[
  #image("churn/risultati_pca/matched_sbilanciata.svg", width: 100%)
]
#align(center)[
  #image("orange/risultati_pca/matched_normale.svg", width: 100%)
]
#align(center)[
  #image("orange/risultati_pca/matched_sbilanciata.svg", width: 100%)
]

= Analisi

== Il modo pesato per correlazione non domina sempre, ma non fa mai peggio della versione vanilla su orange

#align(center)[
  #table(
    columns: 3,
    align: (left, left, center),
    [*dataset*], [*variante*], [*pca_weighted batte pca vanilla*],
    [churn], [normale], [3/12],
    [churn], [sbilanciata], [3/12],
    [orange], [normale], [14/14],
    [orange], [sbilanciata], [14/14],
  )
]

Su `orange` pesare per correlazione con la label prima di PCA e' sempre una scelta migliore (14/14 valori di k in entrambe le varianti); su `churn` il vantaggio si vede solo in una minoranza di k (3/12). Un'asimmetria simile tra i due dataset era gia' emersa per le regole di screening in 22 - qui pero' riguarda il modo di costruire la proiezione, non la selezione delle colonne.

== PCA a inizio pipeline e' quasi sempre svantaggioso rispetto a meta_exhaustive, tranne su orange sbilanciata

#align(center)[
  #table(
    columns: 6,
    align: (left, left, center, center, center, center),
    [*dataset*], [*variante*], [*miglior combo*], [*MCC*], [*meta_exhaustive*], [*speedup*],
    [churn], [normale], [pca\@k12, t=199.2s], [0.7685], [MCC=*0.8126*, t=7951.2s], [39.9x],
    [churn], [sbilanciata], [pca\@k12, t=128.6s], [0.6995], [MCC=*0.8592*, t=3270.8s], [25.4x],
    [orange], [normale], [pca_weighted\@k11, t=49.9s], [0.4033], [MCC=*0.4248*, t=7646.7s], [153.2x],
    [orange], [sbilanciata], [pca_weighted\@k8, t=25.9s], [*0.4898*], [MCC=0.4261, t=2918.1s], [112.7x],
  )
]

Su `churn` la perdita di qualita' e' netta (-0.044 normale, -0.160 sbilanciata) e cresce con lo sbilanciamento - coerente con il fatto che il miglior k trovato e' 12 su un n_base di 13: la combinazione migliore scarta una sola dimensione, segno che su questo dataset comprimere la base prima della ricerca costa piu' di quanto liberi in velocita'. Su `orange` (n_base=15) il quadro e' diverso: in variante normale PCA resta leggermente sotto meta_exhaustive (-0.022) ma con uno speedup molto piu' marcato (153x); in variante sbilanciata PCA vince nettamente (+0.064 di MCC) restando comunque 112x piu' veloce - lo stesso effetto regolarizzante gia' osservato per lo screening (22) e il criterio di stop (25) su questo dataset, qui ottenuto pero' comprimendo la rappresentazione invece di tagliare candidati o fermarsi prima.

= Conclusione

La PCA a inizio pipeline, testata in isolamento, si conferma una leva a bassissimo costo (speedup 25x-153x) ma di qualita' incerta: penalizza `churn` in entrambe le varianti (fino a -0.160 di MCC), mentre su `orange` e' competitiva in variante normale e migliora nettamente `meta_exhaustive` in variante sbilanciata. A differenza di screening (22) e criterio di stop (25), qui il beneficio non e' sistemico sui due dataset - va probabilmente riservata a `orange` o usata solo se combinata con altre tecniche che ne compensino la perdita di segnale su dataset a bassa dimensionalita' come `churn`. Resta da chiarire in fase di assemblaggio se convenga includerla nella macchina finale o scartarla a favore di screening/criterio di stop, che su entrambi i dataset hanno mostrato risultati piu' stabili.
