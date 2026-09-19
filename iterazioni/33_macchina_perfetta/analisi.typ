#set heading(numbering: "1.")

= Macchina perfetta: pool ridotto (12 combo) e MAX_DEGREE senza cap pratico

Trentatreesima iterazione: base = macchina3 (29, screening+filtro+patience), pool ridotto via Friedman+Nemenyi sui dati della 29 stessa (screening invariato a 3 valori, filtro $\{0.1,0.2\}$, patience $\{34,55\}$ = 12 combo invece di 27), `MAX_DEGREE = 10**9` (praticamente illimitato, ma il tracking `stopped_by_degree_cap` resta attivo). Obiettivo: vedere se screening+filtro+patience insieme bastano a tenere trattabile la ricerca senza cap, cosa che `meta_exhaustive` puro non riusciva a fare su `churn`.

== Il grado massimo NON esplode - risultato principale

#align(center)[
  #image("churn/risultati_macchina_perfetta/max_degree_churn.svg", width: 95%)
]
#align(center)[
  #image("orange/risultati_macchina_perfetta/max_degree_orange.svg", width: 95%)
]

Su nessuna delle 12 combo, su nessuno dei 4 incroci dataset/variante, il grado massimo supera 10 (il vecchio cap), nonostante il cap sia ora assente. Range osservato: 3.2 (`orange` sbilanciata, combo piu' rapida) a 11.8 (`churn` normale, combo scr0.9_filt0.1_pat55). churn si ferma sempre per patience (5/5 su tutte le 12 combo), orange quasi mai (si ferma per convergenza naturale del gradiente, min(gradiente)>=0) - segnale che su orange la patience e' quasi ridondante, ma non fa danno tenerla come rete di sicurezza.

== Confronto con meta_exhaustive e con macchina3 (29)

#align(center)[
  #image("churn/risultati_macchina_perfetta/confronto_baseline_churn.svg", width: 95%)
]
#align(center)[
  #image("orange/risultati_macchina_perfetta/confronto_baseline_orange.svg", width: 95%)
]

#table(
  columns: 5,
  align: (left, left, center, center, center),
  [*dataset*], [*variante*], [*meta_exhaustive*], [*macchina3 (29, cap=10)*], [*macchina_perfetta (33, no cap)*],
  [churn], [normale], [MCC 0.8126, t=7951s, grado=10(cap)], [MCC 0.8226, t=997s], [MCC 0.8226, t=1219s, grado=8.60],
  [churn], [sbilanciata], [MCC 0.8592, t=3271s, grado=10(cap)], [MCC 0.8512, t=681s], [MCC 0.8543, t=1673s, grado=9.40],
  [orange], [normale], [MCC 0.4248, t=7647s, grado=13.8], [MCC 0.4899, t=1205s], [MCC 0.4935, t=1950s, grado=8.40],
  [orange], [sbilanciata], [MCC 0.4261, t=2918s, grado=9.6], [MCC 0.5015, t=384s], [MCC 0.4962, t=479s, grado=3.20],
)

Attenzione: il cap=10 di `meta_exhaustive` era VINCOLANTE su tutti i fold di churn (grado_max sempre esattamente 10, verificato su 15_exhaustive_churn) ma non su orange (11-18 a seconda del fold) - quindi il confronto su churn e' un po' sleale a favore nostro (battiamo un baseline artificialmente troncato), su orange e' ad armi pari e restiamo comunque nettamente sopra.

MCC medio sulle 4 celle (miglior combo per cella): meta_exhaustive 0.6307, macchina3 0.6663, macchina_perfetta 0.6667 - praticamente pari a macchina3 (differenza nel rumore), ma senza cap. Tempo medio: meta_exhaustive 5447s (90.8 min), macchina3 817s (13.6 min), macchina_perfetta 1330s (22.2 min) - piu' lenta di macchina3 (rimuovere il cap costa tempo, soprattutto su orange normale) ma sempre 4x piu' rapida di meta_exhaustive.

== Chi vince davvero: Friedman + Wilcoxon per fissare UN solo valore

Obiettivo: fissare un valore singolo (uguale sui 2 dataset) per screening/filtro/patience, cosi' che resti solo C come vero target di nested-CV.

#table(
  columns: 4,
  align: (left, left, center, center),
  [*iperparametro*], [*test*], [*risultato aggregato*], [*vincitore*],
  [screening (3 livelli)], [Friedman], [statistica=6.98, p=0.030 (CD non separa nettamente)], [0.9 (rank piu' basso, sia aggregato che orange; churn quasi indifferente 0.8 vs 0.9)],
  [filtro (2 livelli)], [Wilcoxon], [p=0.579 (non sign.)], [0.1 (leggero, non significativo)],
  [patience (2 livelli)], [Wilcoxon], [p=0.063 aggregato (borderline), p=0.023 su churn da solo (sign.)], [55],
)

Dettaglio per dataset (screening): churn rank medio 0.8=1.875, 0.9=1.950, 0.7=2.175 (CD=0.524, nessuno separato); orange 0.9=1.725 (chiaramente meglio), 0.8=2.125, 0.7=2.150 (Friedman p=0.011, significativo, ma CD ancora larga). Filtro: churn leggerissimo vantaggio 0.2 (0.8200 vs 0.8195, irrilevante), orange leggero vantaggio 0.1 (0.4812 vs 0.4745). Patience: orange praticamente pari (0.4779 vs 0.4778), churn nettamente 55 (0.8234 vs 0.8160, p=0.023).

*Valore fissato finale: screening=0.9, filtro=0.1, patience=55.*

Costo di fissare invece di scegliere il meglio per cella: MCC medio 0.6589 (vs 0.6667 best-per-cella, -1.2% relativo) - ma su una cella (orange sbilanciata) il tempo SALE parecchio (479s -> 1539s, perche' filtro=0.1 tiene piu' colonne di filtro=0.2 che era il best-per-cella li'). Tempo medio fissato: 1760s (29.3 min) contro 1330s (22.2 min) best-per-cella. Tradeoff accettabile: griglia da 12 combo a 1 sola, resta solo C per nested-CV, perdita di qualita' trascurabile.

== Prossimo passo

Aggiornare `34_run_meme/svm_macchina_perfetta.py` con screening=0.9, filtro=0.1, patience=55 fissi (niente piu' griglia 3x2x2), lasciando solo C x balanced come vera ricerca. execute.sh limitato per ora al dataset piu' leggero (musk) per validare che tutto giri bene prima di lanciare gli altri 3 (madelon, santander, p53mutants).
