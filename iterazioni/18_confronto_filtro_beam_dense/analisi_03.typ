#set heading(numbering: "1.")

= Filtro per peso: griglia densa e verdetto finale

Terza (e ultima) run della diciottesima iterazione. Tentativo originario: griglia intensiva $tau in {0.1, 0.2, ..., 0.9}$ (9 valori, sullo stesso schema della griglia densa di $B$ in 17), `MAX_DEGREE = 20` invariato su entrambi i dataset. Abortita a meta' del secondo outer fold dopo aver osservato nel log che $tau=0.1$ (e in misura minore $tau=0.2$) non convergono naturalmente: il pool per fase non si autolimita come alle soglie alte, cresce fase dopo fase (n\_candidates oltre 2000 gia' a degree 14-16, ancora in salita) verso un costo dello stesso ordine di grandezza - o peggiore - dell'outlier gia' visto nel secondo run (5h25m, 3046 round, cap raggiunto senza convergenza naturale).

Griglia effettivamente eseguita in questa run: $tau in {0.9, 0.7, 0.5, 0.3}$ - i quattro valori nuovi, scelti per non ripetere il calcolo dei quattro gia' completi nel secondo run ($tau in {0.8, 0.6, 0.4, 0.2}$, riusati senza ricalcolo). $tau=0.1$ escluso e documentato solo per costo (nessuna nuova evidenza qualitativa da scartare - la soglia semplicemente non arriva a convergere in una finestra pratica sul server condiviso), stesso precedente gia' visto in 15 (`svm_meta_exhaustive.py`, C=0.03162 escluso su `orange`: un solo punto di griglia da 11h+ contro minuti degli altri, memoria di progetto sul vincolo di durata dei run).

I due run sono stati uniti in un unico `filtro_peso_{name}.json` per dataset (`merge_filtro_runs.py`), producendo una griglia densa di 8 soglie su 9 (`0.9` a `0.2`), consumabile da `plot_confronto.py` come una singola run. Risultato: run3 completa in *7.4 minuti* su `churn` (nessuna esplosione, a differenza del tentativo a 9 soglie) e pochi minuti su `orange`.

== `churn`: risultati completi (8 soglie)

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*variante*], [*algoritmo*], [*MCC*], [*tempo di selezione*], [*cap raggiunto*],
    [normale], [classic], [0.6305 $plus.minus$ 0.0127], [10.3s], [--],
    [normale], [filtro $tau=0.90$], [0.6522 $plus.minus$ 0.0518], [44.7s $plus.minus$ 4.5], [2/5],
    [normale], [filtro $tau=0.80$], [0.6513 $plus.minus$ 0.0507], [26.0s $plus.minus$ 3.5], [2/5],
    [normale], [filtro $tau=0.70$], [0.6631 $plus.minus$ 0.0440], [47.5s $plus.minus$ 8.2], [2/5],
    [normale], [filtro $tau=0.60$], [0.7050 $plus.minus$ 0.0652], [34.2s $plus.minus$ 6.7], [3/5],
    [normale], [filtro $tau=0.50$], [0.7129 $plus.minus$ 0.0568], [81.1s $plus.minus$ 15.8], [2/5],
    [normale], [filtro $tau=0.40$], [0.7752 $plus.minus$ 0.0254], [86.3s $plus.minus$ 42.9], [5/5],
    [normale], [*filtro $tau=0.30$*], [*0.7954 $plus.minus$ 0.0165*], [1402.5s $plus.minus$ 1855.4], [5/5],
    [normale], [filtro $tau=0.20$], [0.7936 $plus.minus$ 0.0207], [5786.5s $plus.minus$ 7001.9], [5/5],
    [normale], [*beam $B=12$ (17)*], [*0.8221 $plus.minus$ 0.0242*], [607.4s], [--],
    [normale], [meta\_exhaustive], [0.8126 $plus.minus$ 0.0088], [7951.2s], [--],
    [sbilanciata], [classic], [0.6041 $plus.minus$ 0.0202], [14.0s], [--],
    [sbilanciata], [filtro $tau=0.90$], [0.6403 $plus.minus$ 0.0455], [97.2s $plus.minus$ 9.1], [3/5],
    [sbilanciata], [filtro $tau=0.80$], [0.6913 $plus.minus$ 0.0515], [61.5s $plus.minus$ 15.2], [2/5],
    [sbilanciata], [filtro $tau=0.70$], [0.6977 $plus.minus$ 0.0471], [118.4s $plus.minus$ 21.1], [3/5],
    [sbilanciata], [filtro $tau=0.60$], [0.6382 $plus.minus$ 0.0362], [68.6s $plus.minus$ 12.1], [3/5],
    [sbilanciata], [filtro $tau=0.50$], [0.6744 $plus.minus$ 0.0642], [131.7s $plus.minus$ 37.8], [2/5],
    [sbilanciata], [filtro $tau=0.40$], [0.7198 $plus.minus$ 0.0471], [163.2s $plus.minus$ 70.8], [4/5],
    [sbilanciata], [filtro $tau=0.30$], [0.7764 $plus.minus$ 0.0739], [757.9s $plus.minus$ 611.3], [5/5],
    [sbilanciata], [*filtro $tau=0.20$*], [*0.8336 $plus.minus$ 0.0273*], [2113.3s $plus.minus$ 851.5], [4/5],
    [sbilanciata], [beam $B=11$ (17)], [0.7912 $plus.minus$ 0.0400], [401.4s], [--],
    [sbilanciata], [*meta\_exhaustive*], [*0.8592 $plus.minus$ 0.0156*], [3270.8s], [--],
  )
]

Su `churn` normale la curva $tau arrow.r$ MCC e' sostanzialmente monotona fino a un plateau tra $tau=0.30$ e $tau=0.20$: i due valori sono equivalenti in qualita' (0.7954 contro 0.7936, entro le rispettive deviazioni standard), ma $tau=0.30$ ci arriva a circa un quarto del tempo medio (1402s contro 5787s) e con una variabilita' del tempo molto piu' contenuta - identifica quindi il vero punto di lavoro migliore del filtro su questa combinazione, gia' noto solo parzialmente dal secondo run. Nessuno dei due batte pero' il beam (0.8221 a 607s), che resta il vincitore netto.

Su `churn` sbilanciata la curva NON e' monotona: un minimo locale a $tau=0.60$ (0.6382, sotto sia $tau=0.70$ che $tau=0.50$), poi una risalita netta fino al massimo assoluto a $tau=0.20$ (0.8336). La griglia densa conferma che il vantaggio del filtro qui e' un punto isolato e non l'estremo di una regione piu' ampia: $tau=0.30$, il valore immediatamente successivo, cade gia' a 0.7764 - sotto il beam (0.7912).

== `orange`: risultati completi (8 soglie)

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*variante*], [*algoritmo*], [*MCC*], [*tempo di selezione*], [*cap raggiunto*],
    [normale], [classic], [0.3667 $plus.minus$ 0.0439], [33.4s], [--],
    [normale], [filtro $tau=0.90$], [0.3816 $plus.minus$ 0.0487], [59.4s $plus.minus$ 13.3], [0/5],
    [normale], [filtro $tau=0.80$], [0.3816 $plus.minus$ 0.0487], [33.0s $plus.minus$ 4.0], [0/5],
    [normale], [filtro $tau=0.70$], [0.3813 $plus.minus$ 0.0503], [62.6s $plus.minus$ 10.2], [0/5],
    [normale], [filtro $tau=0.60$], [0.4045 $plus.minus$ 0.0437], [36.9s $plus.minus$ 6.5], [0/5],
    [normale], [filtro $tau=0.50$], [0.4110 $plus.minus$ 0.0411], [83.8s $plus.minus$ 17.6], [0/5],
    [normale], [filtro $tau=0.40$], [0.4489 $plus.minus$ 0.0212], [58.0s $plus.minus$ 12.6], [0/5],
    [normale], [filtro $tau=0.30$], [0.4458 $plus.minus$ 0.0318], [196.7s $plus.minus$ 78.8], [0/5],
    [normale], [*filtro $tau=0.20$*], [*0.4659 $plus.minus$ 0.0261*], [341.3s $plus.minus$ 96.9], [0/5],
    [normale], [*beam $B=12$ (17)*], [*0.4743 $plus.minus$ 0.0416*], [419.0s], [--],
    [normale], [meta\_exhaustive], [0.4248 $plus.minus$ 0.0486], [7646.7s], [--],
    [sbilanciata], [classic], [0.4498 $plus.minus$ 0.0249], [66.9s], [--],
    [sbilanciata], [filtro $tau=0.90$], [0.4463 $plus.minus$ 0.0299], [95.9s $plus.minus$ 19.7], [0/5],
    [sbilanciata], [filtro $tau=0.80$], [0.4472 $plus.minus$ 0.0277], [52.8s $plus.minus$ 12.7], [0/5],
    [sbilanciata], [filtro $tau=0.70$], [0.4502 $plus.minus$ 0.0280], [99.8s $plus.minus$ 20.8], [0/5],
    [sbilanciata], [filtro $tau=0.60$], [0.4472 $plus.minus$ 0.0277], [60.1s $plus.minus$ 15.7], [0/5],
    [sbilanciata], [filtro $tau=0.50$], [0.4576 $plus.minus$ 0.0426], [108.2s $plus.minus$ 14.9], [0/5],
    [sbilanciata], [filtro $tau=0.40$], [0.4612 $plus.minus$ 0.0421], [69.9s $plus.minus$ 19.2], [0/5],
    [sbilanciata], [filtro $tau=0.30$], [0.4574 $plus.minus$ 0.0378], [118.2s $plus.minus$ 24.6], [0/5],
    [sbilanciata], [*filtro $tau=0.20$*], [*0.4669 $plus.minus$ 0.0214*], [146.7s $plus.minus$ 31.1], [0/5],
    [sbilanciata], [*beam $B=3$ (17)*], [*0.5040 $plus.minus$ 0.0177*], [37.2s], [--],
    [sbilanciata], [meta\_exhaustive], [0.4261 $plus.minus$ 0.0303], [2918.1s], [--],
  )
]

Su `orange`, in entrambe le varianti, il filtro non supera mai il beam a nessuna delle otto soglie testate, e il tetto sul grado non viene mai raggiunto (0/5 fold ovunque, come nei run precedenti). Il filtro batte comunque quasi sempre meta\_exhaustive, in una frazione minima del tempo.

== Costo al peggio: beam vs filtro

Beam: pool per fase fisso a $n_"base" times B$ (rigenerato ogni fase, non si accumula), round per fase $<= B$ (stop rigido), fasi $<=$ MAX\_DEGREE (30, riusato da 17). Costo limitato *per costruzione*: peggior caso teorico su `churn` (B=12) = 30 $times$ 12 $times$ 5 = 1800 solve incrementali, su `orange` (B=14) = 2100 - tutti warm-start, frazioni di secondo l'uno. Confermato empiricamente: nessun caso in questa run supera 620s (churn normale, B=12) / 419s (orange normale) su tutta la griglia C$times$variante.

Filtro: nessun cap strutturale su pool o round per fase, solo un cap sul NUMERO di fasi (20). I survivors non sono limitati in numero assoluto (solo una soglia relativa sul peso): se il filtro non e' abbastanza selettivo, il pool si accumula fase dopo fase invece di autolimitarsi. Peggior caso osservato: *19493.5s* (5h25m), un solo fold (churn normale, $tau=0.20$, secondo run), 3046 round, ancora in salita quando il cap sul grado l'ha fermato. Questo e' il motivo per cui il tentativo di scendere fino a $tau=0.1$ e' stato abbandonato: la stessa traiettoria era gia' visibile nel log a degree 14-16.

== Verdetto finale: il confronto beam vs filtro e' concluso

Con la griglia densa (8 soglie su 9, $tau=0.1$ escluso per costo) il confronto tra le due leve si puo' dire concluso - non emerge una regione di soglie ancora da esplorare, solo un quadro puntuale gia' stabile:

- *`churn` normale*: vince *beam* ($B=12$, 0.8221 @ 607s). Il filtro migliora rispetto al secondo run (nuovo punto di lavoro ottimo a $tau=0.30$: 0.7954 @ 1402s, un quarto del costo del precedente miglior noto $tau=0.20$), ma resta sotto beam.
- *`churn` sbilanciata*: vince *il filtro* ($tau=0.20$, 0.8336 @ 2113s) - supera beam (0.7912 @ 401s) di 0.042 MCC. La griglia densa conferma che e' un punto isolato: il valore adiacente $tau=0.30$ gia' scende sotto beam (0.7764).
- *`orange` normale*: vince *beam* (0.4743 @ 419s), margine piccolo ma il filtro non lo raggiunge a nessuna soglia.
- *`orange` sbilanciata*: vince nettamente *beam* ($B=3$, 0.5040 @ 37s) - nessuna soglia del filtro si avvicina al gomito stretto gia' osservato in 17.

*Beam vince 3 combinazioni dataset$times$variante su 4.* Il filtro vince solo `churn` sbilanciata, con un margine di qualita' significativo ma a un costo circa 5 volte superiore e strutturalmente meno prevedibile (deviazione standard del tempo spesso paragonabile o superiore alla media - persino nel suo punto di lavoro migliore su `churn` normale, $tau=0.30$: std 1855s su una media di 1402s). Non emerge un meccanismo dominante in assoluto, ma un compromesso chiaro per l'uso pratico: *beam e' la scelta di default piu' sicura* (costo limitato per costruzione, non solo in pratica, grazie al tetto esplicito $B$ per fase); *il filtro va preferito solo nel caso specifico, gia' isolato, in cui supera nettamente il beam in qualita'* (`churn` sbilanciata, $tau approx 0.20$) *ed e' accettabile pagarne il costo maggiore e meno prevedibile*.
