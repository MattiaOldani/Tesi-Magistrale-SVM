#set heading(numbering: "1.")

= Filtro per peso: seconda analisi (griglia rivista) e verdetto

Seconda run della diciottesima iterazione, con la griglia rivista dopo la prima analisi (`analisi_01.typ`): $tau in {0.8, 0.6, 0.4, 0.2}$, `MAX_DEGREE = 20` su entrambi `churn` e `orange` (alzato da 10 a 20 su `churn`, dove la prima run mostrava il tetto raggiunto troppo spesso). Stessa impostazione per il resto: ExhaustiveSearch (15) senza troncamento a meta' fase, filtro sul peso medio (sui 5 fold interni) applicato solo alle colonne appena selezionate al confine tra una fase e la successiva, nessuna rimozione delle colonne scartate dal modello finale. classic e meta\_exhaustive restano quelli di 15, beam\_B denso quello di 17 (nessun ricalcolo).

== Tempo totale: molto piu' lento su `churn`, quasi invariato su `orange`

La run completa (coda unica, 4 soglie $times$ 6 $C$ $times$ 2 bilanciato $times$ 5 fold) e' durata *5h 30min* su `churn` (contro i 9.3 minuti della prima run) e *10.0 minuti* su `orange` (contro i 5.0 minuti della prima). La causa e' quasi interamente $tau=0.20$ su `churn`: alzare il tetto a 20 non solo permette al filtro piu' permissivo di arrivare piu' lontano, ma con una soglia cosi' bassa il pool non si autocontiene piu' come alle soglie alte - un singolo fold (`normale`, fold 1) ha impiegato *5h 25min* da solo per una sola combinazione $C times lambda$, con 3046 round di selezione prima di fermarsi al tetto. Su `orange` il tetto non viene mai raggiunto a nessuna soglia (vedi sotto), quindi il costo resta contenuto come nella prima run.

== `churn`: risultati completi

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*variante*], [*algoritmo*], [*MCC*], [*tempo di selezione*], [*cap raggiunto*],
    [normale], [classic], [0.6305 $plus.minus$ 0.0127], [10.3s], [--],
    [normale], [filtro $tau=0.80$], [0.6513 $plus.minus$ 0.0507], [26.0s], [2/5],
    [normale], [filtro $tau=0.60$], [0.7050 $plus.minus$ 0.0652], [34.2s], [3/5],
    [normale], [filtro $tau=0.40$], [0.7752 $plus.minus$ 0.0254], [86.3s], [5/5],
    [normale], [*filtro $tau=0.20$*], [0.7936 $plus.minus$ 0.0207], [5786.5s $plus.minus$ 7001.9], [5/5],
    [normale], [*beam $B=12$ (17)*], [*0.8221 $plus.minus$ 0.0242*], [607.4s], [--],
    [normale], [meta\_exhaustive], [0.8126 $plus.minus$ 0.0088], [7951.2s], [--],
    [sbilanciata], [classic], [0.6041 $plus.minus$ 0.0202], [14.0s], [--],
    [sbilanciata], [filtro $tau=0.80$], [0.6913 $plus.minus$ 0.0515], [61.5s], [2/5],
    [sbilanciata], [filtro $tau=0.60$], [0.6382 $plus.minus$ 0.0362], [68.6s], [3/5],
    [sbilanciata], [filtro $tau=0.40$], [0.7198 $plus.minus$ 0.0471], [163.2s], [4/5],
    [sbilanciata], [*filtro $tau=0.20$*], [*0.8336 $plus.minus$ 0.0273*], [2113.3s $plus.minus$ 851.5], [4/5],
    [sbilanciata], [beam $B=11$ (17)], [0.7912 $plus.minus$ 0.0400], [401.4s], [--],
    [sbilanciata], [*meta\_exhaustive*], [*0.8592 $plus.minus$ 0.0156*], [3270.8s], [--],
  )
]

Sulla `normale`, alzare il tetto non cambia il quadro: anche a $tau=0.20$ (5/5 fold ancora al tetto) il filtro resta sotto sia beam $B=12$ che meta\_exhaustive, e il costo e' ormai esploso (5786s medi, con un fold outlier da oltre 5 ore) - il tetto piu' alto non compra abbastanza qualita' da giustificare il costo, e comunque non basta a far convergere naturalmente la soglia piu' permissiva. Sulla `sbilanciata` il quadro cambia: $tau=0.20$ sale a *0.8336*, superando nettamente beam (0.7912) e avvicinandosi a meta\_exhaustive (0.8592) - qui il tetto alzato ha effettivamente sbloccato qualita' che nella prima run era tagliata a meta'.

== `orange`: risultati completi

#align(center)[
  #table(
    columns: 5,
    align: (left, left, center, center, center),
    [*variante*], [*algoritmo*], [*MCC*], [*tempo di selezione*], [*cap raggiunto*],
    [normale], [classic], [0.3667 $plus.minus$ 0.0439], [33.4s], [--],
    [normale], [filtro $tau=0.80$], [0.3816 $plus.minus$ 0.0487], [33.0s], [0/5],
    [normale], [filtro $tau=0.60$], [0.4045 $plus.minus$ 0.0437], [36.9s], [0/5],
    [normale], [filtro $tau=0.40$], [0.4489 $plus.minus$ 0.0212], [58.0s], [0/5],
    [normale], [filtro $tau=0.20$], [0.4659 $plus.minus$ 0.0261], [341.3s], [0/5],
    [normale], [*beam $B=12$ (17)*], [*0.4743 $plus.minus$ 0.0416*], [419.0s], [--],
    [normale], [meta\_exhaustive], [0.4248 $plus.minus$ 0.0486], [7646.7s], [--],
    [sbilanciata], [classic], [0.4498 $plus.minus$ 0.0249], [66.9s], [--],
    [sbilanciata], [filtro $tau=0.80$], [0.4472 $plus.minus$ 0.0277], [52.8s], [0/5],
    [sbilanciata], [filtro $tau=0.60$], [0.4472 $plus.minus$ 0.0277], [60.1s], [0/5],
    [sbilanciata], [filtro $tau=0.40$], [0.4612 $plus.minus$ 0.0421], [69.9s], [0/5],
    [sbilanciata], [filtro $tau=0.20$], [0.4669 $plus.minus$ 0.0214], [146.7s], [0/5],
    [sbilanciata], [*beam $B=3$ (17)*], [*0.5040 $plus.minus$ 0.0177*], [37.2s], [--],
    [sbilanciata], [meta\_exhaustive], [0.4261 $plus.minus$ 0.0303], [2918.1s], [--],
  )
]

Su `orange` il tetto (`MAX_DEGREE=20`) non viene raggiunto *mai*, a nessuna soglia, in nessuna variante - il pool si autocontiene, come gia' osservato ovunque su questo dataset da 13 in poi. Il filtro batte meta\_exhaustive a quasi ogni soglia su entrambe le varianti, in una frazione minima del tempo, ma su nessuna variante raggiunge beam nella sua configurazione migliore.

== Verdetto: nessun vincitore universale, ma un quadro piu' chiaro di 17

Con la griglia rivista il confronto e' molto piu' pulito (il tetto non taglia piu' prematuramente nessuna soglia interessante), e il risultato e' che *beam e filtro si dividono le combinazioni dataset $times$ variante*, ciascuno vincendo dove l'altro perde:

- *`churn` normale*: vince *beam* ($B=12$, 0.8221 @ 607s) - piu' veloce E migliore di filtro $tau=0.20$ (0.7936 @ 5786s, quasi 10 volte piu' lento).
- *`churn` sbilanciata*: vince *il filtro* ($tau=0.20$, 0.8336 @ 2113s) - supera beam (0.7912 @ 401s) di 0.042 MCC, a un costo circa 5 volte superiore ma ancora una frazione di meta\_exhaustive (3271s).
- *`orange` normale*: sostanzialmente pareggio, leggero vantaggio *beam* (0.4743 @ 419s contro 0.4659 @ 341s del filtro $tau=0.20$) - differenza di MCC piccola rispetto alle deviazioni standard di entrambi, e il filtro e' anche piu' economico.
- *`orange` sbilanciata*: vince nettamente *beam* ($B=3$, 0.5040 @ 37s) - ne' il filtro ne' meta\_exhaustive si avvicinano al gomito stretto gia' osservato in 17.

Non emerge quindi un meccanismo dominante in assoluto: il filtro vince proprio nel caso (`churn` sbilanciata) dove serve piu' grado per emergere e il segnale di peso, guardando l'intera fase invece di troncarla a meta', riesce a spingersi piu' in la' di beam; beam vince ovunque il vantaggio viene da una potatura aggressiva e precoce (`orange` sbilanciata, `churn` normale). Il filtro resta pero' strutturalmente piu' costoso e piu' instabile in tempo (std spesso paragonabile o superiore alla media, un fold outlier di oltre 5 ore su `churn` normale $tau=0.20$) perche' - a differenza del beam - non ha un tetto esplicito sulla larghezza per fase: quando il segnale di peso non filtra abbastanza, il costo puo' esplodere in un singolo fold senza preavviso.

Come da piano concordato, il passo successivo e' una run "intensiva" con griglia densa $tau in {0.1, 0.2, ..., 0.9}$ (9 valori, sullo stesso schema della griglia fitta di $B$ in 17) per cercare un eventuale punto di lavoro ottimale del filtro non ancora individuato da questa griglia a 4 valori, prima di trarre una conclusione definitiva sul confronto.
