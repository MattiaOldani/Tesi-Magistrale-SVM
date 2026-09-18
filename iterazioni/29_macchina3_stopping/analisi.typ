#set heading(numbering: "1.")

= Macchina 3: screening + filtro + criterio di stop

Ventinovesima iterazione: terza macchina di assemblaggio. Prende la macchina 1 (27: screening pre-round + filtro sul peso, pool gia' ristretto statisticamente a screening\_percentile $in \{0.7,0.8,0.9\}$, filter\_threshold $in \{0.1,0.2,0.3\}$) e aggiunge il criterio di stop `patience` (25: rollback al best round se l'MCC di validazione interna non migliora per N round consecutivi). `stop_mode` fissato a `patience` soltanto (gli altri due criteri di 25 erano nettamente dominati). Griglia patience ancora piena, Fibonacci $\{1,2,3,5,8,13,21,34,55\}$ - nessun taglio preventivo, e' proprio questa iterazione a doverlo stabilire. Griglia totale: $3 times 3 times 9 = 81$ combo per variante. Niente PCA (decisione esplicita: la 28 non ha dato beneficio netto). Selezione interna contro `meta_exhaustive`, stesso schema di 27/28.

== Costo del run: molto piu' rapido di 27, a parita' di combo testati

#table(
  columns: 4,
  align: (left, center, center, center),
  [*dataset*], [*n. combo (per variante)*], [*tempo totale run*], [*confronto con 27*],
  [churn], [81 x 13 C x 2 varianti], [7973s ($tilde$2.2h)], [27: 19998s - 2.5x piu' rapido],
  [orange], [81 x 13 C x 2 varianti], [6182s ($tilde$1.7h)], [27: 15284s - 2.5x piu' rapido],
)

Stesso numero di combo testati (81) di 27, ma la macchina 29 finisce in circa 2.5x meno tempo su entrambi i dataset - il criterio di stop taglia i round prima della convergenza naturale, quindi il costo medio per combo scende anche se la griglia non e' piu' piccola. Il criterio `patience` risulta il motivo di stop dominante rispetto al cap di grado, ma non lo sostituisce del tutto:

#table(
  columns: 4,
  align: (left, center, center, center),
  [*dataset/variante*], [*stop da patience*], [*stop da cap grado*], [*su un totale di*],
  [churn normale], [282], [105], [405 (81 combo x 5 fold)],
  [churn sbilanciata], [307], [74], [405],
  [orange normale], [248], [65], [405],
  [orange sbilanciata], [258], [3], [405],
)

A differenza di 25 (patience testata da sola, senza screening/filtro, dove il cap non veniva praticamente mai raggiunto), qui il cap interviene ancora abbastanza spesso su `churn` (105+74=179/810, $tilde$22%) - screening e filtro lasciano sopravvivere pool piu' ampi nei combo piu' permissivi (percentile 0.9, soglia 0.1), e in quei punti la patience da sola non basta sempre a fermarsi prima del cap. Su `orange` sbilanciata il cap e' quasi irrilevante (3/405).

= Risultati principali

#align(center)[
  #image("churn/risultati_macchina3_stopping/patience_marginale_normale.svg", width: 48%)
  #image("churn/risultati_macchina3_stopping/patience_marginale_sbilanciata.svg", width: 48%)
]
#align(center)[
  #image("orange/risultati_macchina3_stopping/patience_marginale_normale.svg", width: 48%)
  #image("orange/risultati_macchina3_stopping/patience_marginale_sbilanciata.svg", width: 48%)
]

== Il miglior combo batte `meta_exhaustive` su tutte le 4 celle, quasi sempre con speedup enorme

#align(center)[
  #table(
    columns: 6,
    align: (left, left, left, center, center, center),
    [*dataset*], [*variante*], [*miglior combo*], [*MCC*], [*meta\_exhaustive*], [*speedup*],
    [churn], [normale], [scr0.8\_filt0.1\_pat55, t=997s], [*0.8226*], [MCC=0.8126, t=7951s], [7.98x],
    [churn], [sbilanciata], [scr0.8\_filt0.2\_pat34, t=681s], [0.8512], [MCC=*0.8592*, t=3271s], [4.80x],
    [orange], [normale], [scr0.9\_filt0.1\_pat34, t=1205s], [*0.4899*], [MCC=0.4248, t=7647s], [6.34x],
    [orange], [sbilanciata], [scr0.9\_filt0.2\_pat21, t=384s], [*0.5015*], [MCC=0.4261, t=2918s], [7.59x],
  )
]

A differenza di 27 (dove `churn` normale era l'unica cella con speedup $<1$x, cioe' piu' lenta di `meta_exhaustive`), qui la macchina batte `meta_exhaustive` in velocita' su TUTTE e 4 le celle, quasi sempre di un fattore 5-8x - il criterio di stop risolve esattamente il problema del combo vincente permissivo che in 27 restava lentissimo (`scr0.9_filt0.1` su `churn` normale, 9110s). In qualita', la macchina resta sopra `meta_exhaustive` su 3 celle su 4 (sotto solo su `churn` sbilanciata, di poco: -0.008).

== 29 contro 27 (stessa macchina, con o senza patience)

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*dataset*], [*variante*], [*MCC 27 $arrow.r$ 29*], [*tempo 27 $arrow.r$ 29*], [*speedup*],
    [churn], [normale], [0.8412 $arrow.r$ 0.8226 (-0.019)], [9110s $arrow.r$ 997s], [9.14x],
    [churn], [sbilanciata], [0.8556 $arrow.r$ 0.8512 (-0.004)], [821s $arrow.r$ 681s], [1.20x],
    [orange], [normale], [0.4865 $arrow.r$ 0.4899 (+0.003)], [453s $arrow.r$ 1205s], [0.38x (piu' lento)],
    [orange], [sbilanciata], [0.5098 $arrow.r$ 0.5015 (-0.008)], [185s $arrow.r$ 384s], [0.48x (piu' lento)],
  )
]

Il quadro e' asimmetrico e istruttivo: su `churn` la patience e' un netto miglioramento pratico (soprattutto sulla cella normale, che era il vero collo di bottiglia della macchina 1 - qui risolto quasi del tutto, 9.1x piu' veloce, MCC quasi invariato). Su `orange` invece la macchina 29 e' *piu' lenta* della 27 pura su entrambe le varianti, perche' il combo screening/filtro vincente si sposta su una coppia piu' permissiva (`scr0.9_filt0.1`/`scr0.9_filt0.2`, simile al punto lento di `churn` in 27) proprio perche' ora la patience puo' permettersi di tenerlo sotto controllo - ma il costo assoluto resta comunque basso (1205s e 384s, nulla a che vedere con le 9110s di `churn`/27). In sintesi: la patience non riduce sempre il tempo del combo vincente specifico (che puo' spostarsi verso zone piu' permissive proprio perche' ora e' "sicuro" farlo), ma elimina il caso patologico peggiore e rende il tempo totale del run molto piu' prevedibile (vedi tabella costo del run sopra: 2.5x piu' rapido su entrambi i dataset, quello si' un confronto omogeneo sullo stesso numero di combo).

= Test statistico: Friedman + Nemenyi sulla patience

Stesso metodo gia' applicato in 27 a screening\_percentile/filter\_threshold: test di Friedman (9 trattamenti, uno per valore di patience) seguito da un post-hoc di Nemenyi (differenza critica CD a $alpha=0.05$, Demsar 2006) sull'MCC per-fold. Blocchi = (dataset, variante, screening\_percentile, filter\_threshold, fold) - qui i "parametri altri" tenuti fissi per isolare l'effetto marginale della patience sono due (screening e filtro insieme), non uno solo come in 27, quindi i blocchi aggregati sono $2 "dataset" times 2 "varianti" times 3 times 3 times 5 "fold" = 180$.

#table(
  columns: 4,
  align: (left, center, center, left),
  [*blocchi*], [*statistica*], [*p-value*], [*pool (rank medio - CD)*],
  [aggregato (churn+orange), N=180], [762.70], [$2.25 times 10^(-159)$], [21, 34, 55],
  [solo churn, N=90], [580.51], [$3.62 times 10^(-120)$], [21, 34, 55],
  [solo orange, N=90], [234.88], [$2.75 times 10^(-46)$], [13, 21, 34, 55],
)

Test fortemente significativo ovunque. Stesso schema gia' visto per screening/filtro in 27: il pool aggregato ($\{21,34,55\}$) coincide esattamente con quello di `churn` da solo, ed e' un sottoinsieme di quello di `orange` da solo (che aggiunge solo $13$, un valore adiacente in scala Fibonacci) - pool robusto, non un artefatto di un solo dataset. Valori di patience bassi ($<=3$) perdono nettamente ovunque, coerente con la nota gia' scritta nello script (il criterio "vuole" aspettare a lungo prima di arrendersi, un MCC di validazione rumoroso round per round penalizza una patience troppo aggressiva).

#align(center)[
  #image("risultati_macchina3_stopping/friedman_cd_patience.svg", width: 100%)
]

== Raccomandazione

Pool statisticamente giustificato per `WINNING_PATIENCE_VALUES` nella macchina 4 (30, rimozione colonne): patience $in \{21, 34, 55\}$ - 3 valori, invece dei 9 della griglia Fibonacci piena, stessa riduzione a un terzo gia' ottenuta in 27 per screening/filtro. Se si preferisce un singolo valore fisso, il rank-1 aggregato e' $34$ (comunque dentro il pool). Combinato con il pool gia' fissato di screening/filtro (3x3), la griglia della macchina 4 scende quindi a $3 times 3 times 3 = 27$ combo per la parte ereditata, prima di aggiungere la dimensione di rimozione colonne.

= Conclusione

La terza macchina di assemblaggio conferma lo schema gia' visto: aggiungere una leva di riduzione del costo alla macchina precedente non peggiora la qualita' in modo sostanziale (variazioni di MCC nell'ordine di $plus.minus 0.02$, sempre entro la variabilita' tra fold) e risolve concretamente il problema pratico piu' urgente lasciato aperto da 27 - il tempo enorme del combo vincente su `churn` normale (9110s $arrow.r$ 997s, 9.1x). Il costo totale del run scende di 2.5x a parita' di combo testati su entrambi i dataset. Il pool ridotto di patience ($\{21,34,55\}$) sblocca la macchina 4 (30, rimozione colonne fisica), che erediterà tre pool gia' fissati statisticamente (screening, filtro, patience) e aggiungerà una quarta dimensione di ricerca.
