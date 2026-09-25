= 43: Lanczos contro power iteration su Parkinson (752 feature) - analisi

Confronto nested (K_out = 5, K_in = 5, 13 valori di C, varianti normale e sbilanciata, metriche sul solo test esterno) tra la power iteration a blocco (`pi_r{r}_s{s}`) e Lanczos con piena ri-ortogonalizzazione (`lz_r{r}_m{m}`) a parità di budget di prodotti matrice-vettore m = r × s, su un dataset con molte feature base. Script `analisi_43.py`, riassunto in `risultati_43/riassunto_43.json`, grafici in `risultati_43/`. Le deviazioni standard sono sui 5 fold esterni con ddof = 1 (quelle del riassunto dello script di run usano ddof = 0 e sono un po' più piccole).

== Dataset e protocollo

Parkinson speech (UCI): 756 righe, 752 feature continue, classi 564 / 192, 3 registrazioni per paziente (252 pazienti). I fold non sono per paziente: le tre registrazioni dello stesso paziente possono cadere in fold diversi, quindi i valori assoluti sono ottimistici. Il confronto tra metodi, fatto a parità di fold, resta valido. Alternative scartate: Madelon (SVC lineare 0.54, poly2 0.56, rbf 0.57: quasi caso) e Musk v2 (6598 righe da 102 molecole, leakage).

Pool quadratico implicito: 283128 candidati (752 × 753 / 2). Kernel fisso: grado 2, r = 3, varianti `pi_r3_s20` (60 matvec), `lz_r3_m60` (60), `pi_r3_s5` (15), `lz_r3_m15` (15), più SVC_KT a grado 2 come baseline. Kernel variabile: ladder di gradi, r = 4, varianti `pi_r4_s20`, `lz_r4_m80`, `pi_r4_s5`, `lz_r4_m20`. Ogni ricerca si ferma a 60 colonne selezionate (tetto scelto per costo, non concordato prima del lancio: vedi la sezione Limiti). Coda unica, 64 processi: fisso 650 task in 5004 s, variabile 520 task in 4832 s, nessun task fallito o in timeout.

== MCC sul test esterno

Media ± std sui 5 fold esterni (grafico `43_mcc_test_esterno.svg`):

- Kernel fisso, normale: `pi_r3_s5` 0.637 ± 0.045, `lz_r3_m15` 0.625 ± 0.038, `lz_r3_m60` 0.612 ± 0.057, SVC_KT 0.612 ± 0.077, `pi_r3_s20` 0.596 ± 0.113.
- Kernel fisso, sbilanciata: `pi_r3_s5` 0.639 ± 0.067, `lz_r3_m60` 0.633 ± 0.067, SVC_KT 0.612 ± 0.077, `lz_r3_m15` 0.601 ± 0.076, `pi_r3_s20` 0.591 ± 0.107.
- Kernel variabile, normale: `pi_r4_s5` 0.650 ± 0.027, `lz_r4_m20` = `lz_r4_m80` 0.627 ± 0.033, `pi_r4_s20` 0.615 ± 0.030.
- Kernel variabile, sbilanciata: `lz_r4_m20` = `lz_r4_m80` = `pi_r4_s5` 0.637 (± 0.073, ± 0.073, ± 0.053), `pi_r4_s20` 0.629 ± 0.069.

Differenza Lanczos - PI a parità di budget, con vittorie fold per fold (Lanczos / PI):

- Fisso normale: m = 60 vs s = 20 +0.016 (2/3), m = 15 vs s = 5 -0.011 (2/3). Fisso sbilanciata: +0.042 (4/1), -0.038 (2/3).
- Variabile normale: +0.012 (4/1), -0.023 (2/3). Variabile sbilanciata: +0.008 (3/2), +0.000 (2/2, 1 pari).

Nessuna differenza è distinguibile dal rumore (le std della differenza sono 0.02-0.12 con 5 fold). Con 5 fold accoppiati il test di Wilcoxon esatto non può scendere sotto p = 0.0625, quindi nessun test può dichiarare significatività: si riportano solo i conteggi. Il segno cambia da una coppia all'altra, e la PI con s = 5 (il budget più piccolo) ottiene i valori medi più alti in quasi tutte le celle: non c'è alcun vantaggio misurabile dall'avere una shortlist più esatta.

Contro SVC_KT (fisso, differenza media del metodo, vittorie metodo / KT): normale `pi_r3_s20` -0.016 (3/2), `lz_r3_m60` +0.000 (3/2), `pi_r3_s5` +0.025 (4/1), `lz_r3_m15` +0.014 (3/1, 1 pari); sbilanciata -0.020 (3/2), +0.022 (3/2), +0.027 (3/2), -0.011 (3/2). Anche qui differenze dentro il rumore: la SVM con colonne selezionate è alla pari della SVC con trucco del kernel.

== Qualità della shortlist

Diagnostica esatta (hit-rate: la coppia con gradiente più negativo è nella shortlist; sin_max: seno del massimo angolo principale tra sottospazio calcolato ed esatto; media su tutti i round di tutti i task, grafico `43_diagnostiche_shortlist.svg`):

- Fisso: `pi_r3_s20` hit-rate 0.815, sin_max 0.29; `lz_r3_m60` 1.000, 3e-8; `pi_r3_s5` 0.557, 0.72; `lz_r3_m15` 0.992, mediana 0.0065 (esatto, hit-rate 1, nel 35% dei round).
- Variabile: `pi_r4_s20` 0.808, 0.25; `lz_r4_m80` 1.000, 3e-8; `pi_r4_s5` 0.597, 0.74; `lz_r4_m20` 1.000, mediana 8e-5 (hit-rate 1 nel 93% dei round).
- La dimensione dell'unione delle shortlist è la stessa (rapporto con l'unione esatta tra 1.00 e 1.01): la PI non perde candidati per una shortlist più piccola, li sbaglia.

Su 752 feature il vantaggio di Lanczos è quindi netto in qualità: a 15 matvec (`lz_r3_m15`) ha hit-rate 0.99 e la PI con lo stesso budget (`pi_r3_s5`) 0.56; con 4 volte meno matvec di `pi_r3_s20` (15 contro 60) ha un hit-rate più alto (0.99 contro 0.82). A 20 matvec nel variabile Lanczos è già esatto e `lz_r4_m20` e `lz_r4_m80` producono lo stesso MCC in tutti i fold. Nei dataset piccoli di 41 questa differenza non si vedeva perché con m ≥ n_base Lanczos è comunque esatto ma la PI converge agli stessi sottospazi; qui con n_base = 752 la PI a pochi passi non converge.

La differenza di shortlist si traduce però in sequenze di colonne diverse solo in parte: tra `lz_r3_m60` e `pi_r3_s20` il prefisso comune è mediamente di 2.7 colonne (mediana 2), l'insieme di 60 colonne ha Jaccard medio 0.35, e le sequenze sono identiche nel 23% dei task (16% per m = 15 vs s = 5; nel variabile 18% e 15%). Il primo elemento coincide nell'82% (fisso, m = 60) e 96% (variabile). Nonostante sequenze così diverse la traiettoria dell'MCC interno medio è la stessa (grafico `43_traiettorie_mcc_interno.svg`): molte colonne diverse sono equivalenti per la qualità del modello.

== Costi

- Ricerca della shortlist per task (media su 130 task, 60 round): fisso `pi_r3_s20` 7.6 s, `lz_r3_m60` 5.2 s, `pi_r3_s5` 2.2 s, `lz_r3_m15` 1.4 s; variabile 6.8, 7.2, 2.2, 1.9 s. Lanczos a pari budget è più veloce nel fisso (5.2 contro 7.6 s a 60 matvec, 1.4 contro 2.2 s a 15) e pari nel variabile.
- Peso sul task: la ricerca vale lo 0.3-1.6% del tempo di un task (media 470-525 s, di cui la gran parte è il fit di Gurobi a ogni round e il gradiente esatto sui candidati della shortlist). Anche azzerando il costo della ricerca il guadagno complessivo sarebbe inferiore al 2%.
- Il fit finale (un solo QP su 812 colonne) dura 1-2 s. SVC_KT ha un solo fit: 0.03 s.
- Solver: circa 85-110 fallback a barriera per task (stato 12 NUMERIC del simplesso primale con warm start, frequentissimo su feature quasi collineari), nessun task fallito, nessuno in timeout.
- Diagnostiche: 25 s per task, escluse dal budget e dal `total_wall_time`.

== SVC_KT: nessuna dipendenza da C e da class_weight

Nel fisso la SVC_KT dà lo stesso MCC per tutti i 13 valori di C e per entrambe le varianti (`C_grid` costante in ogni fold: 0.607 sul fold 0 e così via). Non è un bug: verificato fittando la SVC con kernel `(X Y^T)^2` su tutto il dataset a C = 0.001, il valore più basso della griglia. La media della diagonale del kernel è 1.76 milioni, il massimo dei moltiplicatori duali è 4.3e-5, quindi nessuno arriva al bordo C = 0.001; l'accuratezza in training è 1.0. Il problema è linearmente separabile nello spazio di grado 2 (283128 dimensioni per 604 righe) e la SVC si comporta da margine rigido ovunque nella griglia: la scelta di C (sempre 0.001 per pareggio) e la ponderazione delle classi non hanno effetto. Il confronto con SVC_KT va quindi letto come un singolo punto, non come una macchina tunata.

== Traiettorie e tetto di 60 colonne

- Il tetto è vincolante: su 130 task per metodo, 81-85 (fisso) e 88-90 (variabile) si fermano a 60 colonne senza aver raggiunto la regola di stop; nessun task va in timeout.
- L'MCC interno medio (media sui task) cresce ancora al round 60: da 0.54 (0 colonne) a circa 0.88 (fisso) e 0.82 (variabile). Nelle ultime 10 colonne guadagna in media 0.016-0.028 e nel 78-98% dei task l'MCC finale è maggiore di quello 10 colonne prima. Il round del massimo interno ha mediana 54-58 su 60; nel 33-49% dei task il massimo è proprio all'ultimo round.
- L'MCC interno (0.82-0.88) è molto più alto di quello sul test esterno (0.60-0.65): il selezionatore vede solo i fold interni dello stesso train, e con 752 feature e 283128 candidati il bias di selezione è forte. Vale come avvertimento sulla scelta di C con MCC interno anche in assenza di patience.

Il risultato sul test esterno è quindi ottenuto con un modello ancora incompleto: quanto in alto arrivi la SVM senza tetto (e con patience, come in 42) non è stato misurato.

== Kernel variabile: grado raggiunto

Su 520 task (13 C × 5 fold × 2 varianti × 4 varianti di metodo), 499 restano a grado 2, 4 arrivano a grado 3, 10 a grado 4, 6 a grado 5 e 1 a grado 6: il tetto di 60 colonne fa sì che il ladder passi a gradi superiori solo in 21 task, e nessuno dei vincitori (grado massimo 2 in tutti i fold) supera il grado 2. Il kernel variabile qui è quindi in pratica il kernel fisso a grado 2 con ricerca bipartita/quadrata e r = 4, e Golub-Kahan (grado ≥ 3) è usato solo in questi 21 task, senza un confronto interpretabile. Le colonne dei vincitori sono tutte prodotti misti `a#b` (nessun quadrato puro nel variabile); nel fisso 82 colonne su 2400 sono quadrati puri.

Feature più frequenti tra le colonne dei vincitori: `meanPeriodPulses` (f5), `VFER_SNR_SEO` (f45), `tqwt_kurtosisValue_dec_35` (f750), `tqwt_entropy_log_dec_28` (f419), `mean_MFCC_6th_coef` (f61), `DFA` (f1): sono le stesse nei due paradigmi (f45, f419, f61, f750, f5 compaiono in entrambe le liste).

== Limiti di questo run

- Il tetto a 60 colonne, la regola di scelta di C nel kernel variabile (massimo MCC interno, perché `meta_exhaustive` non esiste su questo dataset), l'assenza di SVC primale (SVC_L) e approssimata (SVC_A) e l'assenza della SVM a scansione esaustiva sono scelte di protocollo non concordate prima del lancio; il test esterno non ha quindi tutte le baseline delle iterazioni 35 e 40, e la mancanza delle SVC nel testing è un difetto da correggere in un rilancio.
- Quanto detto sul confronto Lanczos - PI (MCC nel rumore, shortlist migliore ma inutile) non dipende da queste scelte; il confronto con le baseline sì.
- Il grado massimo del variabile è 2 in pratica: il Golub-Kahan non è stato messo alla prova.
- Dataset con leakage tra registrazioni dello stesso paziente: i valori assoluti dell'MCC sono ottimistici.

== Conclusione

Su un dataset con 752 feature base Lanczos è nettamente più preciso della PI (hit-rate 0.99-1.00 contro 0.56-0.82 con la PI, a budget uguale o quadruplo) e più veloce nella ricerca, ma questo non cambia la qualità dei modelli: l'MCC sul test esterno è nel rumore in tutte le celle e i costi della ricerca sono una frazione trascurabile del tempo di un task. Il risultato della linea Krylov (41) non viene smentito dall'estensione ad alta dimensione: la shortlist esatta non serve, e la power iteration a blocco con pochi passi ($s = 5$) basta. Restano aperti: rilanciare senza il tetto (o con patience), includere tutte le baseline e la SVM esaustiva, e spingere il ladder oltre il grado 2 per mettere alla prova Golub-Kahan.
