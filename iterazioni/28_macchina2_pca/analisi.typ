#set heading(numbering: "1.")

= Macchina 2: PCA sopra screening + filtro

Ventottesima iterazione: seconda macchina di assemblaggio. Prende la macchina 1 (27, screening pre-round + filtro sul peso) e aggiunge PCA a inizio pipeline, in due varianti (`pca` classico e `pca_weighted`, soglia di varianza spiegata fissa a $0.99$). Pool di screening/filtro preso direttamente dal test di Friedman+Nemenyi della 27 (non piu' unione euristica): screening\_percentile $in \{0.7, 0.8, 0.9\}$, filter\_threshold $in \{0.1, 0.2, 0.3\}$, `screening_rule="correlation"` fisso, $lambda=3$ fisso, $C$ sulla griglia completa a 13 valori. Griglia totale: $3 times 3 times 2 = 18$ combo per variante per dataset (un terzo della griglia 81-combo della 27). Selezione interna sempre contro `meta_exhaustive`, `MAX_DEGREE_cap=10` ereditato invariato, `n_jobs=48`.

== Costo del run

#table(
  columns: 4,
  align: (left, center, center, center),
  [*dataset*], [*n. combo (per variante)*], [*tempo totale run*], [*speedup vs macchina 1 (27)*],
  [churn], [18 x 13 C x 2 varianti], [5425s ($tilde$90 min)], [3.69x],
  [orange], [18 x 13 C x 2 varianti], [282s ($tilde$4.7 min)], [54.24x],
)

Il run e' molto piu' corto della 27 su entrambi i dataset (griglia a un terzo, e la PCA riduce a monte la dimensionalita' del pool di colonne su cui gira la selezione incrementale). Su `orange` il guadagno e' enorme (54x): la combinazione "griglia piu' piccola + pool di partenza gia' compresso da PCA" si moltiplica.

`any_fallback=True` su tutti i 72 combo (18x2 varianti x2 dataset) - stesso pattern gia' visto in 18-27, non e' un errore (vedi spiegazione nella 27).

== Il cap di grado resta rilevante, ma quasi solo per `pca_weighted` su `churn`

#table(
  columns: 5,
  align: (left, left, center, center, center),
  [*dataset*], [*variante*], [*combo con almeno un cap-hit*], [*cap-hit totali (su 5 fold x combo)*], [*note*],
  [churn], [normale], [8/18 (tutti `pca_weighted`)], [14], [`pca` classico: 0 cap-hit],
  [churn], [sbilanciata], [11/18 (9 `pca_weighted`, 2 `pca`)], [36], [`pca_weighted` sistematico, `pca` solo 2 combo],
  [orange], [normale], [pochi], [2], [praticamente irrilevante],
  [orange], [sbilanciata], [-], [0], [mai],
)

Il grado medio resta ben sotto il cap in aggregato (`max_degree_mean` $tilde$5.8-6 contro cap 10), ma la distribuzione ha una coda: su `churn`, `pca_weighted` (che riduce piu' aggressivamente la dimensionalita', vedi sezione successiva) tende a compensare con gradi piu' alti per recuperare potere predittivo, e in una parte non trascurabile dei fold arriva fino al cap (es. `scr0.7_filt0.1_pca_weighted` sbilanciata: cap raggiunto in 5/5 fold, `max_degree_mean=10.0` esatto). `pca` classico, invece, resta quasi sempre lontano dal cap su `churn` e sempre lontano su `orange`. Questo e' un indizio concreto per la domanda "si puo' alzare il cap nella macchina finale?": con PCA, alzarlo aiuterebbe soprattutto `pca_weighted` su `churn` - ma dato che su `churn` `pca_weighted` perde comunque nettamente contro `pca` classico in MCC (sezione successiva), non e' chiaro se valga la pena aprire la strada, o se `pca_weighted` sia semplicemente la scelta sbagliata per questo dataset a prescindere dal cap.

= PCA\_weighted riduce di piu' la dimensionalita', ma non vince quasi mai

#align(center)[
  #image("churn/risultati_macchina2_pca/dimensionalita_churn.svg", width: 48%)
  #image("orange/risultati_macchina2_pca/dimensionalita_orange.svg", width: 48%)
]

Confermato quantitativamente quanto previsto prima del run: `pca_weighted` comprime di piu' su entrambi i dataset.

#table(
  columns: 4,
  align: (left, center, center, center),
  [*dataset*], [*n. feature base*], [*pca\_k\_common medio (pca)*], [*pca\_k\_common medio (pca\_weighted)*],
  [churn], [13], [10.0], [7.0],
  [orange], [15], [11.0], [7.6],
)

`pca_weighted` taglia 3-3.4 componenti in piu' di `pca` classico in media (23-30% di dimensionalita' in meno rispetto a `pca` gia' ridotto). Ma la dimensionalita' in ingresso piu' bassa non si traduce in un vantaggio finale: guardando il miglior combo per modalita' (tabella sotto), `pca_weighted` vince solo su `orange` (entrambe le varianti) - su `churn` perde nettamente contro `pca` classico in entrambe le varianti, coerente con quanto appena visto sul cap di grado (deve spingere il grado piu' in alto per recuperare segnale che la proiezione pesata ha compresso via, e in parte non ci riesce nemmeno restando sotto al cap).

#align(center)[
  #table(
    columns: 5,
    align: (left, left, left, left, center),
    [*dataset*], [*variante*], [*miglior `pca`*], [*miglior `pca\_weighted`*], [*vince*],
    [churn], [normale], [scr0.8\_filt0.1 (0.7144)], [scr0.9\_filt0.3 (0.5747)], [`pca`, +0.14],
    [churn], [sbilanciata], [scr0.9\_filt0.1 (0.6255)], [scr0.8\_filt0.3 (0.5851)], [`pca`, +0.04],
    [orange], [normale], [scr0.7\_filt0.1 (*0.0000*, degenere)], [scr0.9\_filt0.1 (0.3870)], [`pca\_weighted`, +0.39],
    [orange], [sbilanciata], [scr0.8\_filt0.1 (0.3185)], [scr0.9\_filt0.2 (0.5032)], [`pca\_weighted`, +0.18],
  )
]

== Anomalia: `pca` classico collassa su `orange` (MCC=0 su tutti i 9 combo, variante normale)

Non e' rumore ne' un fold degenere isolato: *tutti e 9* i combo screening/filtro con `pca_mode="pca"` su `orange` (variante normale) danno `svm_mcc_mean` esattamente $0$, con `n_degenerate_outer_folds=0` (quindi il meccanismo di guardia per i fold davvero degeneri non scatta) ma `chosen_C` sistematicamente sul valore piu' piccolo della griglia ($0.001$-$0.01$) e `n_survivors=0` in ogni fold controllato. Il modello collassa a predire sempre la classe maggioritaria (recall=precision=0, accuracy pero' resta $tilde 0.85$ perche' `orange` e' sbilanciato).

Ipotesi piu' plausibile: lo screening usa la regola `correlation` (correlazione tra colonna candidata e target), ma qui agisce su colonne derivate da componenti PCA gia' *ortogonali tra loro* per costruzione - la combinazione "PCA classico (nessun peso per rilevanza) + screening per correlazione" puo' produrre una situazione dove poche/nessuna combinazione sopravvive al taglio, forzando la selezione verso $C$ minuscoli e un fallback totale. Su `orange` sbilanciata lo stesso `pca` non collassa (MCC migliore 0.3185), quindi l'effetto e' specifico alla variante normale di questo dataset - probabilmente legato a come il ribilanciamento cambia le correlazioni osservate nello screening. Non e' stato toccato lo script (`svm_macchina2_pca.py`) per questa analisi: va verificato/segnalato prima di riusare `pca` classico (senza pesi) da solo in futuro, ma non blocca la macchina 28 perche' il pool vincente finale prende comunque il massimo tra `pca` e `pca_weighted` per dataset/variante.

= Confronto diretto con la macchina 1 (27, senza PCA)

#align(center)[
  #table(
    columns: 6,
    align: (left, left, left, center, center, center),
    [*dataset*], [*variante*], [*miglior 28 (con PCA)*], [*MCC 28*], [*MCC 27 (no PCA)*], [*delta / speedup*],
    [churn], [normale], [scr0.8\_filt0.1\_pca], [0.7144], [*0.8412*], [$-0.1269$, 28.00x piu' veloce],
    [churn], [sbilanciata], [scr0.9\_filt0.1\_pca], [0.6255], [*0.8556*], [$-0.2300$, 0.72x (piu' lento)],
    [orange], [normale], [scr0.9\_filt0.1\_pca\_weighted], [0.3870], [*0.4865*], [$-0.0995$, 4.76x],
    [orange], [sbilanciata], [scr0.9\_filt0.2\_pca\_weighted], [*0.5032*], [0.5098], [$-0.0066$, 3.68x],
  )
]

La PCA non aiuta mai la qualita' in punta di classifica: la macchina 27 (senza PCA) resta sempre uguale o migliore in MCC, con margini che vanno dal trascurabile (`orange` sbilanciata, $-0.0066$, sostanzialmente pareggio) al pesante (`churn` sbilanciata, $-0.23$). Il guadagno di velocita' e' reale ma incoerente: netto su `churn` normale (28x) e su `orange` (3.7-4.8x), ma la 28 e' addirittura *piu' lenta* della 27 su `churn` sbilanciata (0.72x) - il combo migliore in quella cella (`scr0.9_filt0.1_pca`) e' vicino al cap di grado (vedi sopra), quindi il costo della selezione a grado alto assorbe (e supera) il risparmio della dimensionalita' ridotta a monte.

Confrontato con `meta_exhaustive` (riferimento di qualita' assoluto): la 28 lo batte solo su `orange` sbilanciata (0.5032 contro 0.4261, +0.077) mentre perde ovunque altrove (di poco su `orange` normale, $-0.038$; nettamente su `churn`, $-0.10$/$-0.23$) - a fronte pero' di speedup molto grandi ovunque (24x-80x) rispetto a `meta_exhaustive`.

= Conclusione

La PCA, in questa forma (soglia di varianza fissa 0.99, screening/filtro ereditati identici dalla 27), e' uno scambio velocita'-qualita' netto e non un miglioramento gratuito: riduce sempre il tempo di selezione in modo sostanziale rispetto a `meta_exhaustive`, ma quasi sempre anche l'MCC rispetto alla macchina 1 pura - l'unica cella dove e' sostanzialmente indolore (e batte pure `meta_exhaustive`) e' `orange` sbilanciata. `pca_weighted` riduce la dimensionalita' piu' di `pca` classico su entrambi i dataset (confermato quantitativamente: 13$arrow.r$7 su `churn`, 15$arrow.r$7.6 su `orange`, contro 13$arrow.r$10 e 15$arrow.r$11 di `pca` classico) ma questo non si traduce in un vantaggio di MCC - anzi su `churn` `pca_weighted` e' nettamente peggiore, in parte perche' deve spingere il grado (e quindi il rischio di toccare il cap) piu' in alto per compensare. Su `orange` normale, `pca` classico ha un problema specifico e sistematico (collasso a MCC=0 su tutti i combo) probabilmente legato all'interazione tra screening per correlazione e componenti gia' ortogonali - da tenere a mente ma non bloccante, perche' `pca_weighted` copre quella cella.

Per l'iterazione 29 (+ stopping, beam/patience sopra alla 28): visto che la PCA non porta benefici netti di qualita' fuori da `orange` sbilanciata, ha senso valutare se vada portata avanti come leva opzionale (attivabile solo dove aiuta) piuttosto che sempre-attiva nella macchina finale - decisione da confermare quando saranno disponibili anche i dati di stopping e rimozione colonne, che potrebbero cambiare il quadro (es. un beam che tiene sotto controllo il pool potrebbe rendere il cap di grado meno un problema, permettendo a `pca_weighted` di esprimersi meglio su `churn` senza il freno del cap).
