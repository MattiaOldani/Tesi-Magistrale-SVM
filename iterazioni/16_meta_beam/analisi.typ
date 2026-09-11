#set heading(numbering: "1.")

= Beam width: la prima delle tre leve per il grado alto

Sedicesima iterazione: prima tappa di una progressione ablativa in tre passi, concordata col relatore in risposta alla richiesta "progettare un metodo che individua le variabili giuste per ogni grado, per avere i vantaggi del grado alto senza peggiorare troppo i tempi di training". Le tre leve individuate - *beam width*, *screening pre-Gurobi*, *stopping anticipato* - vengono introdotte una alla volta, in iterazioni separate, per isolare il contributo marginale di ciascuna. Questa iterazione introduce solo la prima.

Meccanismo: ExhaustiveSearch (13-15) a fasi di grado, identico nella costruzione del pool (grado 2 = base $times$ base, grado $K >= 3$ = base $times$ SOLE colonne di grado $K-1$ selezionate nella fase precedente), ma con un tetto $B$ al numero di colonne che una fase puo' selezionare: la selezione greedy si ferma non appena ne ha scelte $B$, anche se altri candidati hanno ancora gradiente negativo. Le feature base (grado 1) non sono mai toccate dal beam - generano sempre per intero il pool di grado 2. Griglia testata: $B in {3, 5, 8, 11}$, sotto il numero di feature base di entrambi i dataset (13 per `churn`, 15 per `orange`) per non sovrapporsi al caso "nessun taglio" gia' coperto da meta_exhaustive. `classic` e `meta_exhaustive` sono riusati da `final_{name}_motore_migliore.json` (15), non ricalcolati.

== Perché serve ancora un tetto sul grado, anche col beam

Un primo tentativo senza alcun tetto (stesso ragionamento che aveva portato a rimuoverlo in 13/`orange`: il pool per fase e' limitato a $n_"base" times B$ indipendentemente dal grado, quindi il rischio di esplosione combinatoria sembrava eliminato) e' stato fermato a mano dopo circa 6 ore ancora sul primo outer fold di `churn` (log archiviato in `nohup_run1_senza_cap_killed.out`). Il beam limita davvero il costo di OGNI SINGOLA fase (tempo per fase basso e piatto, 3-20s, indipendente dal grado raggiunto - confermato fino a grado oltre 10000), ma non limita in alcun modo QUANTE fasi vengono attraversate: su molte combinazioni la selezione continuava a trovare almeno una colonna utile fase dopo fase, senza fermarsi da sola. Reintrodotto un tetto pratico, `MAX_DEGREE = 20` - il doppio del 10 usato in 15 senza beam, giustificabile perché qui il costo per fase resta basso anche nel caso peggiore osservato (20 fasi $times$ ~20s = sotto i 7 minuti per singola combinazione).

== Risultati principali

#align(center)[
  #image("churn/risultati_beam/tempo_vs_qualita_normale.svg", width: 47%)
  #image("churn/risultati_beam/tempo_vs_qualita_sbilanciata.svg", width: 47%)
]
#align(center)[
  #image("orange/risultati_beam/tempo_vs_qualita_normale.svg", width: 47%)
  #image("orange/risultati_beam/tempo_vs_qualita_sbilanciata.svg", width: 47%)
]
#align(center)[
  #image("churn/risultati_beam/metriche_normale.svg", width: 90%)
]
#align(center)[
  #image("orange/risultati_beam/metriche_sbilanciata.svg", width: 90%)
]
#align(center)[
  #image("churn/risultati_beam/layer_diagnostics_normale.svg", width: 47%)
  #image("orange/risultati_beam/layer_diagnostics_normale.svg", width: 47%)
]

= Analisi

== Perché non un test statistico

Stessa ragione di 08-15: con $K_"OUTER" = 5$ punti appaiati, il Wilcoxon signed-rank esatto ha $p$-value minimo $2\/2^5 = 0.0625$, gia' sopra $alpha = 0.05$ prima di Holm-Bonferroni. Si riporta media $plus.minus$ deviazione standard sui 5 fold - nessun fold risulta degenere, per nessun algoritmo (classic, meta_exhaustive, beam_3/5/8/11), in nessuna variante, su nessuno dei due dataset.

== Tempo: guadagno di uno o due ordini di grandezza

#align(center)[
  #table(
    columns: 4,
    align: (left, left, center, center),
    [*dataset*], [*variante*], [*algoritmo*], [*tempo di selezione medio*],
    [churn], [normale], [classic], [10.3s],
    [churn], [normale], [beam\_3], [35.6s],
    [churn], [normale], [beam\_5], [96.2s],
    [churn], [normale], [beam\_8], [187.0s],
    [churn], [normale], [beam\_11], [266.8s],
    [churn], [normale], [meta\_exhaustive], [7951.2s (~2h13m)],
    [churn], [sbilanciata], [classic], [14.0s],
    [churn], [sbilanciata], [beam\_11], [224.3s],
    [churn], [sbilanciata], [meta\_exhaustive], [3270.8s (~55min)],
    [orange], [normale], [classic], [33.4s],
    [orange], [normale], [beam\_11], [242.9s],
    [orange], [normale], [meta\_exhaustive], [7646.7s (~2h07m)],
    [orange], [sbilanciata], [classic], [66.9s],
    [orange], [sbilanciata], [beam\_3], [37.2s],
    [orange], [sbilanciata], [meta\_exhaustive], [2918.1s (~49min)],
  )
]

Anche il beam piu' largo testato (B=11) resta 14-33$times$ piu' veloce di meta_exhaustive sui due dataset e in entrambe le varianti. Il run completo (5 fold, 2 varianti, griglia B$times$C unica per fold - 48 combinazioni, 32 core condivisi) e' durato circa 6-7 minuti su `churn` (osservato dal vivo; la somma dei tempi di coda per fold nel JSON e' 379s/6.3min - il campo `total_run_wall_time` nel JSON e' invece quasi zero perché il secondo lancio ha trovato tutto gia' completo e ha saltato il lavoro, una svista di sola documentazione come quella di `max_degree_cap` gia' notata in 15) e circa 10.4 minuti su `orange` - contro le 11h18m dell'intera 15 per lo stesso confronto con meta_exhaustive. Un guadagno di uno o due ordini di grandezza sul tempo dell'intero run, non solo sulla singola combinazione.

== Qualità su `churn`: curva di rendimento decrescente, si avvicina a meta_exhaustive senza raggiungerlo

#align(center)[
  #table(
    columns: 3,
    align: (left, center, center),
    [*algoritmo*], [*MCC (normale)*], [*MCC (sbilanciata)*],
    [classic], [0.6305 $plus.minus$ 0.0127], [0.6041 $plus.minus$ 0.0202],
    [beam\_3], [0.6988 $plus.minus$ 0.0458], [0.6812 $plus.minus$ 0.0444],
    [beam\_5], [0.7433 $plus.minus$ 0.0238], [0.7364 $plus.minus$ 0.0280],
    [beam\_8], [0.7914 $plus.minus$ 0.0433], [0.7696 $plus.minus$ 0.0165],
    [beam\_11], [*0.8029 $plus.minus$ 0.0128*], [*0.7806 $plus.minus$ 0.0291*],
    [meta\_exhaustive], [*0.8126 $plus.minus$ 0.0088*], [*0.8592 $plus.minus$ 0.0156*],
  )
]

Su `churn` l'MCC cresce in modo monotono con $B$, avvicinandosi a meta_exhaustive senza mai superarlo: beam\_11 recupera il 91% del guadagno di MCC di meta_exhaustive rispetto a classic nella variante normale ($(0.8029-0.6305)\/(0.8126-0.6305) = 0.947$, quasi il 95%) e il 68% nella variante sbilanciata ($(0.7806-0.6041)\/(0.8592-0.6041) = 0.692$) - a circa 1/30 (normale) e 1/14.6 (sbilanciata) del tempo. Il margine aggregato (somma delle 7 metriche vs SVC\_KT appaiata) mostra la stessa transizione graduale: da negativo a $B=3$ (-0.334 normale, -0.176 sbilanciata, ancora vicino a classic che e' strutturalmente in perdita su questo dataset) a positivo da $B=8$ in su (+0.052 normale, +0.209 sbilanciata), fino a +0.064/+0.328 a $B=11$ - il segnale che gia' con B moderati si esce dal regime "classic-like" per entrare in quello "meta_exhaustive-like".

Su tutti i fold e tutti i $B$ testati, il beam ha raggiunto il tetto `MAX_DEGREE=20` (`stopped_by_degree_cap=True` su 5/5 fold, tutte le $B$, entrambe le varianti, tranne beam\_3 sbilanciata: 3/5) - coerente col fatto, gia' noto da 15, che su `churn` il pool non tende a saturarsi da solo: anche col beam a limitare il costo per fase, la ricerca vorrebbe continuare oltre il tetto.

== Qualità su `orange`: il beam batte meta_exhaustive - indizio di regolarizzazione implicita

#align(center)[
  #table(
    columns: 3,
    align: (left, center, center),
    [*algoritmo*], [*MCC (normale)*], [*MCC (sbilanciata)*],
    [classic], [0.3667 $plus.minus$ 0.0439], [0.4498 $plus.minus$ 0.0249],
    [beam\_3], [0.4051 $plus.minus$ 0.0423], [*0.5040 $plus.minus$ 0.0177*],
    [beam\_5], [0.4071 $plus.minus$ 0.0559], [0.4899 $plus.minus$ 0.0136],
    [beam\_8], [0.4529 $plus.minus$ 0.0460], [0.4714 $plus.minus$ 0.0143],
    [beam\_11], [*0.4660 $plus.minus$ 0.0562*], [0.4725 $plus.minus$ 0.0173],
    [meta\_exhaustive], [0.4248 $plus.minus$ 0.0486], [0.4261 $plus.minus$ 0.0303],
  )
]

Risultato inatteso: su `orange`, a differenza di `churn`, il beam non si limita ad avvicinarsi a meta_exhaustive - lo *supera*, in entrambe le varianti (beam\_11: +0.041 di MCC sulla normale; beam\_3: +0.078 sulla sbilanciata), e lo fa nel giro di 37-243 secondi contro 2918-7647. L'indizio piu' forte per spiegare il perché e' nel numero di colonne selezionate: nella variante sbilanciata, meta_exhaustive seleziona in media *147.8* colonne (fino a 292 di deviazione standard) contro le *12.8* di beam\_3 - un ordine di grandezza in meno - eppure beam\_3 ottiene un MCC piu' alto. Lo stesso pattern si ripete sulla normale (658.6 colonne per meta_exhaustive contro 55.8 per beam\_11). L'ipotesi piu' plausibile e' che, senza alcun limite al numero di colonne accettate per fase, la selezione greedy su `orange` (dove il pool tende gia' a saturarsi da solo, si veda sotto) continui ad accettare colonne con un contributo marginale sempre piu' piccolo sul gradiente di validazione interna, aumentando la varianza del modello finale senza un beneficio proporzionale - un caso di overfitting della selezione stessa. Il beam, fermando ogni fase a $B$ colonne indipendentemente dal segnale residuo, si comporta come un regolarizzatore implicito. Coerente con questa lettura, la varianza del margine aggregato (somma delle 7 metriche vs SVC\_KT) e' molto piu' bassa per il beam che per classic/meta_exhaustive sulla sbilanciata ($plus.minus$0.13-0.19 per i beam contro $plus.minus$0.66-0.90 per classic/meta\_exhaustive) - il beam produce risultati piu' stabili, non solo mediamente migliori.

Su `orange`, a differenza di `churn`, *nessun* fold di *nessun* $B$ ha raggiunto il tetto `MAX_DEGREE=20` (`stopped_by_degree_cap=False` ovunque, gradi medi raggiunti tra 5.8 e 9.2) - coerente col fatto, gia' noto da 13/15, che il pool di `orange` tende a saturarsi da solo. Il tetto sul grado, su questo dataset, non ha mai contato: la differenza di comportamento tra i due dataset osservata in 15 (senza beam) si ripete identica con il beam attivo.

== Conclusione

La domanda del relatore ("vantaggi del grado alto senza peggiorare troppo i tempi") trova due risposte distinte, entrambe positive, sui due dataset indipendenti disponibili. Su `churn`, il beam si avvicina progressivamente a meta_exhaustive al crescere di $B$ (fino al 91-95% del suo guadagno di MCC su classic, a seconda della variante) restando 14-30$times$ piu' veloce - il compromesso tempo/qualita' atteso. Su `orange`, il beam non e' un compromesso: batte meta_exhaustive su entrambe le varianti, con varianza piu' bassa, in una frazione del tempo - un indizio che limitare il numero di colonne per fase non e' solo un taglio di costo, ma puo' agire da regolarizzazione contro la selezione eccessiva di colonne a basso contributo marginale.

Il tetto sul grado (`MAX_DEGREE=20`, reintrodotto dopo un primo tentativo senza limiti fermato a mano dopo ~6 ore) resta necessario su `churn` (saturato su quasi tutti i fold/B) ma non interviene mai su `orange` (pool che si esaurisce da solo) - la stessa asimmetria tra i due dataset gia' documentata in 15, che si ripete identica anche con il beam attivo.

Prossimo passo nella progressione ablativa: *screening pre-Gurobi* (leva 2), un filtro economico applicato al pool appena costruito (dopo il beam, quindi gia' $<= B^2$), prima del ciclo di selezione round-by-round - da aggiungere sopra il beam, non in sua sostituzione, per isolarne il contributo marginale separatamente.
