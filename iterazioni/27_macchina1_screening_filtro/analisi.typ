#set heading(numbering: "1.")

= Macchina 1: screening + filtro

Ventisettesima iterazione: prima delle macchine di assemblaggio finale della linea meta-kernel. Somma le due leve gia' testate in isolamento (screening pre-round, 22; filtro sul peso, 18) sullo stesso motore `ExhaustiveSearch` (nessun beam). A differenza delle iterazioni 18-26 (dove ogni leva era testata da sola con una griglia gia' ridotta per costo), qui la griglia e' *piena* su entrambe le dimensioni (screening 0.9-0.1, filtro 0.9-0.1, passo 0.1, $9 times 9 = 81$ combo) e la $C$ torna alla griglia completa a 13 valori - questa e' la macchina che deve generalizzare, non un esperimento isolato, quindi niente taglio preventivo.

Cambio di metodologia importante rispetto a 17-25: la selezione interna (`choose_combo`, dentro ogni singolo job screening/filtro/C) confronta ora contro `meta_exhaustive` (letto da `final_{name}_motore_migliore.json`, un solo riferimento fisso, non piu' una griglia SVC_KT per-$C$) - correzione esplicita in questa iterazione, vedi memoria `svc-kt-non-piu-baseline-meta-kernel`. `MAX_DEGREE` resta a 10 (stesso valore ereditato da 15/22/23/24/25, nessuna evidenza per alzarlo prima di aver visto tutti i 5 fold esterni). Checkpoint ogni 50 job completati, con resume-e-skip dei gia' fatti se il run si interrompe. `n_jobs=48` sul server (32 core condivisi, carico leggero al momento del lancio).

== Costo del run

#table(
  columns: 4,
  align: (left, center, center, center),
  [*dataset*], [*n. combo (per variante)*], [*tempo totale run*], [*note*],
  [churn], [81 x 13 C x 2 varianti], [19998s ($tilde$5.6h)], [`any_fallback` su TUTTI gli 81 combo, entrambe le varianti],
  [orange], [81 x 13 C x 2 varianti], [15284s ($tilde$4.2h)], [`any_fallback` su 80/81 (normale), 47/81 (sbilanciata)],
)

`any_fallback=True` quasi ovunque non e' un errore: significa che almeno un fold esterno, per quel combo, non ha trovato un candidato che soddisfa il criterio forte "domina `meta_exhaustive` su tutte le 7 metriche" ed e' caduto sul fallback per distanza minima (stesso meccanismo a 4 livelli di `choose_combo` gia' documentato). Su `churn` il fallback e' sistematico: `meta_exhaustive` a grado libero (10-13.8 nella baseline 15) resta un riferimento duro da dominare su *tutte* le metriche insieme, anche quando l'MCC risultante e' piu' alto (vedi sotto). Su `orange` sbilanciata il fallback e' molto meno frequente (47/81) - coerente con quanto gia' visto in 22/24/25: su questo dataset la selezione a grado variabile e' generalmente meno stabile, quindi piu' facile eguagliare/battere su tutte le metriche insieme.

Il cap di grado (10) viene raggiunto spesso su `churn` (270-269 volte su 405 combinazioni fold$times$combo, cioe' su una parte sostanziale della griglia) ma quasi mai su `orange` (29 volte su normale, 1 su sbilanciata) - stesso pattern gia' visto in tutte le iterazioni della sezione 20-25.

= Risultati principali

#align(center)[
  #image("churn/risultati_macchina1_screening_filtro/heatmap_mcc_normale.svg", width: 48%)
  #image("churn/risultati_macchina1_screening_filtro/heatmap_mcc_sbilanciata.svg", width: 48%)
]
#align(center)[
  #image("orange/risultati_macchina1_screening_filtro/heatmap_mcc_normale.svg", width: 48%)
  #image("orange/risultati_macchina1_screening_filtro/heatmap_mcc_sbilanciata.svg", width: 48%)
]

== Il miglior combo batte `meta_exhaustive` in 3 casi su 4, sempre nettamente su `orange`

#align(center)[
  #table(
    columns: 6,
    align: (left, left, left, center, center, center),
    [*dataset*], [*variante*], [*miglior combo*], [*MCC*], [*meta\_exhaustive*], [*speedup*],
    [churn], [normale], [scr0.9\_filt0.1, t=9110s], [*0.8412*], [MCC=0.8126, t=7951s], [0.87x (piu' lento)],
    [churn], [sbilanciata], [scr0.8\_filt0.2, t=821s], [0.8556], [MCC=*0.8592*, t=3271s], [3.99x],
    [orange], [normale], [scr0.8\_filt0.3, t=453s], [*0.4865*], [MCC=0.4248, t=7647s], [16.9x],
    [orange], [sbilanciata], [scr0.9\_filt0.6, t=185s], [*0.5098*], [MCC=0.4261, t=2918s], [15.8x],
  )
]

Su `churn` normale il miglior combo batte `meta_exhaustive` in MCC (+0.029) ma a un costo leggermente *superiore* (0.87x, non uno speedup) - il combo vincente (`scr0.9_filt0.1`) e' quasi lo screening/filtro piu' permissivo della griglia, quindi il pool tagliato resta grande e i due mecanismi non fanno risparmiare granché in questo punto specifico. Su `churn` sbilanciata la macchina resta leggermente sotto `meta_exhaustive` (-0.0036, sostanzialmente pareggio entro la variabilita' tra fold) ma con uno speedup reale di 4x. Su `orange` (entrambe le varianti) il quadro e' netto: la macchina batte `meta_exhaustive` di un margine importante (+0.06/+0.08 di MCC) a una frazione del tempo (15.8x-16.9x) - stesso effetto "regolarizzante" gia' visto per le due leve isolate (22, 18) su questo dataset, qui rafforzato dalla combinazione.

== Screening e filtro pesano quasi allo stesso modo, ma non sono ridondanti

#align(center)[
  #image("churn/risultati_macchina1_screening_filtro/scatter_costo_qualita_normale.svg", width: 48%)
  #image("orange/risultati_macchina1_screening_filtro/scatter_costo_qualita_sbilanciata.svg", width: 48%)
]

Guardando l'effetto medio marginale (MCC medio a percentile fisso, mediato su tutte le soglie filtro, e viceversa): l'ampiezza dell'effetto e' paragonabile tra le due leve (0.02-0.19 di MCC secondo la combinazione, nessuna delle due domina sistematicamente l'altra). Il percentile di screening migliore in media e' quasi sempre alto (0.8-0.9, poco aggressivo), mentre la soglia di filtro migliore in media e' quasi sempre bassa (0.1-0.2, molto aggressiva) - un'asimmetria che ha senso: lo screening taglia una volta a monte (un pool piu' grande da tagliare costa meno se il taglio e' delicato), il filtro agisce ripetutamente round dopo round (un filtro aggressivo elimina rumore accumulato via via, senza il rischio "taglio precoce" che aveva il filtro isolato quando doveva reggere da solo tutto il carico). Il combo congiunto migliore per dataset/variante, pero', non e' quasi mai l'incrocio dei due massimi marginali separati (es. su `churn` normale il best assoluto e' `scr0.9_filt0.1`, che combacia con l'intuizione, ma su `orange` sbilanciata e' `scr0.9_filt0.6`, filtro tutt'altro che aggressivo) - le due leve interagiscono, non sono indipendenti, quindi la griglia 2D piena era necessaria e non bastava testarle una alla volta.

== Pool vincente per la macchina 2 (PCA, iterazione 28)

Per ciascun dataset, unione dei valori di screening\_percentile/filter\_threshold che compaiono nei primi 5 combo per MCC, sulle due varianti insieme (criterio: "quali valori tornano spesso vicino al vertice", non solo il singolo massimo):

#table(
  columns: 3,
  align: (left, center, center),
  [*dataset*], [*screening\_percentile pool*], [*filter\_threshold pool*],
  [churn], [0.6, 0.7, 0.8, 0.9], [0.1, 0.2],
  [orange], [0.2, 0.3, 0.6, 0.7, 0.8, 0.9], [0.1, 0.3, 0.4, 0.6],
)

Il pool di `orange` e' piu' largo (6 percentili x 4 soglie = 24 combo) perche' le due varianti (normale, sbilanciata) preferiscono zone diverse della griglia (normale: percentili alti/soglie basse; sbilanciata: percentili misti/soglie medio-alte) - nessun punto singolo domina entrambe. Su `churn` il pool e' piu' compatto (4x2=8 combo) perche' le due varianti concordano quasi ovunque sui top-5. Questi pool sono i candidati diretti per popolare `WINNING_SCREENING_PERCENTILES`/`WINNING_FILTER_THRESHOLDS` in `28_macchina2_pca/svm_macchina2_pca.py` - da confermare/restringere in fase di lancio se il numero di job risultante fosse troppo alto per la finestra di tempo disponibile sul server.

= Conclusione

La prima macchina di assemblaggio, screening+filtro insieme con griglia piena e selezione interna corretta contro `meta_exhaustive`, si comporta come ci si aspettava dalla somma delle due leve isolate: su `orange` batte nettamente il riferimento a una frazione del tempo (15.8x-16.9x), su `churn` resta punto a punto con `meta_exhaustive` (sopra in una variante, leggermente sotto nell'altra) senza un vero guadagno di velocita' nel punto di lavoro migliore in assoluto - ma con combo quasi altrettanto buoni e molto piu' rapidi poco piu' in basso in classifica (es. `scr0.8_filt0.2` su `churn` normale, MCC 0.8237 a 919s, 8.6x piu' veloce). Le due leve non sono ridondanti: interagiscono, e la griglia 2D piena era la scelta giusta. Il pool vincente per dataset (sezione precedente) sblocca la macchina 2 (28, +PCA/PCA\_weighted).

= Test statistico: Friedman + Nemenyi sul pool vincente

Il pool della sezione precedente era euristico (unione dei valori vicino al vertice, "quali tornano spesso"). Per avere un criterio piu' rigoroso - e per capire se screening\_percentile/filter\_threshold si possano fissare come default (come gia' fatto per $lambda=3$ e la regola `correlation`), lasciando `C` come unico iperparametro davvero da stimare per le macchine 28+ - e' stato fatto un test di Friedman (9 trattamenti per parametro, blocchi appaiati su dataset x variante x l'altro parametro x outer fold) seguito da un post-hoc di Nemenyi (differenza critica CD a $alpha=0.05$, Demsar 2006) sull'MCC per-fold (non la media aggregata: qui serve il dettaglio per appaiare correttamente le osservazioni).

== screening\_percentile

#table(
  columns: 4,
  align: (left, center, center, left),
  [*blocchi*], [*statistica*], [*p-value*], [*pool (rank medio - CD)*],
  [aggregato (churn+orange), N=180], [399.07], [$2.97 times 10^(-81)$], [0.7, 0.8, 0.9],
  [solo churn, N=90], [317.56], [$7.49 times 10^(-64)$], [0.7, 0.8, 0.9],
  [solo orange, N=90], [119.83], [$3.59 times 10^(-22)$], [0.6, 0.7, 0.8, 0.9],
)

Il test e' fortemente significativo ovunque (p-value trascurabile): i 9 percentili NON sono equivalenti. Il pool aggregato ($\{0.7, 0.8, 0.9\}$) coincide esattamente con quello di `churn` da solo, ed e' un sottoinsieme di quello di `orange` da solo (che aggiunge solo $0.6$, comunque un valore adiacente) - il pool aggregato e' quindi robusto, non e' un artefatto dominato da un solo dataset. Percentili aggressivi ($<=0.5$) perdono sempre, ovunque, con margini ampi.

== filter\_threshold

#table(
  columns: 4,
  align: (left, center, center, left),
  [*blocchi*], [*statistica*], [*p-value*], [*pool (rank medio - CD)*],
  [aggregato (churn+orange), N=180], [500.37], [$5.85 times 10^(-103)$], [0.1, 0.2, 0.3],
  [solo churn, N=90], [362.61], [$1.84 times 10^(-73)$], [0.1, 0.2],
  [solo orange, N=90], [180.81], [$6.95 times 10^(-35)$], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
)

Anche qui il test e' fortemente significativo. Il pool aggregato ($\{0.1, 0.2, 0.3\}$) contiene quello (piu' stretto) di `churn` e coincide con i primi tre rank di `orange` - `orange` da solo ha semplicemente meno potere di distinguere tra soglie intermedie (CD piu' larga con N=90 invece di 180), non un pool davvero diverso: il rank medio su `orange` cresce comunque in modo monotono da $0.1$ a $0.9$, lo stesso ordine dell'aggregato.

#align(center)[
  #image("risultati_macchina1_screening_filtro/friedman_cd_screening.svg", width: 100%)
  #image("risultati_macchina1_screening_filtro/friedman_cd_filtro.svg", width: 100%)
]

== Raccomandazione

Entrambi i pool aggregati sono robusti guardando i due dataset separatamente (nessuna divergenza netta, solo differenza di potere statistico). Si puo' quindi restringere il pool euristico della sezione precedente (6 percentili x 5 soglie = 30 combo) al pool statisticamente giustificato: screening\_percentile $in \{0.7, 0.8, 0.9\}$, filter\_threshold $in \{0.1, 0.2, 0.3\}$ - $3 times 3 = 9$ combo, un terzo del costo, con una base statistica molto piu' solida della semplice unione euristica. Se si preferisce un singolo valore fisso invece di un pool (per liberare completamente `C` come unico iperparametro), il rank-1 aggregato e' $0.8$ per lo screening e $0.1$ per il filtro - entrambi comunque dentro il pool robusto sopra.
