= 41: Lanczos/Golub-Kahan contro power iteration a blocco - analisi

Confronto, a parità di budget di prodotti matrice-vettore (m = r × s), tra la PI a blocco di 38 (`pi_r{r}_s{s}`) e il sottospazio di Krylov con piena ri-ortogonalizzazione (`lz_r{r}_m{m}`: Lanczos per il grado 2 simmetrico, Golub-Kahan per il bipartito). Protocollo non-nested di 38 (K = 2..10, C = 1, balanced sì/no, 18 task per variante), r ∈ {3, 4}, s ∈ {2, 5, 10, 20} per il grado 2 e {3, 20} per il bipartito. Confronto task per task sulle stesse coppie (K, balanced), escludendo i task falliti o chiusi dal limite di tempo in una delle due varianti. Script: `analisi_41.py`, riassunto in `risultati_lanczos/riassunto_41.json`, grafici `lanczos_vs_pi_grado2.svg` e `lanczos_vs_pi_bipartito.svg`.

== Grado 2 (5 dataset, 0 fallimenti, 0 timeout)

Delta MCC medio (Lanczos - PI) sui 5 dataset, con vittorie task per task:

- r=3, m=6: +0.0028 (37 / 35 / 18 pari); m=15: -0.0015 (42 / 23 / 25); m=30: -0.0065 (22 / 33 / 35); m=60: -0.0065 (25 / 26 / 39).
- r=4, m=8: -0.0024 (30 / 38 / 22); m=20: -0.0041 (35 / 28 / 27); m=40: -0.0053 (28 / 34 / 28); m=80: -0.0017 (28 / 24 / 38).

Le differenze sono nel rumore. Per dataset i segni cambiano: german è leggermente a favore di Lanczos (fino a +0.0104 a r=3, m=15, p=0.043 unico segno netto), sonar a favore della PI (-0.0317 a r=3, m=30, p=0.036), cancer, churn e ionosphere sono pareggi (|delta| ≤ 0.01). Il tempo totale a parità di budget è identico (rapporto Lanczos/PI tra 0.94 e 1.06). Il tempo di ricerca vero e proprio è di centesimi di secondo per entrambi (max 0.3 s su sonar): il tempo dei task è dominato dai fit Gurobi, non dalla scelta della shortlist.

Caveat sul grado 2: con n_base piccolo (13-60 feature) e budget m ≥ n_base Lanczos è esatto (span completo), e la shortlist coincide con quella esatta; la PI a s alto converge comunque agli stessi sottospazi dominanti, quindi non c'è margine di guadagno.

== Bipartito (churn, orange: nella maggior parte dei task il confronto è ridotto a 5-10 task)

Churn ha 9 task su 18 falliti (fragilità numerica nota, già in 37/38) e 3 in timeout; orange ha 12 task su 18 chiusi dal limite di 30 minuti. Sui task comparabili (n = 5-10): delta MCC medio -0.0018 (r=3, m=9), -0.0004 (r=3, m=60), +0.0051 (r=4, m=12), +0.0013 (r=4, m=80). Vittorie 9/6, 7/7, 8/5, 7/3 (Lanczos / PI). Nessun p-value sotto 0.25. Tempo Lanczos/PI tra 0.67 e 1.41, con segno incoerente tra configurazioni: il tempo dipende dal numero di colonne selezionate e dai fit Gurobi, non dalla shortlist.

== Conclusione

Lanczos/Golub-Kahan non batte la PI a blocco a parità di budget: le differenze in MCC sono nel rumore (|delta medio| < 0.007 su grado 2, < 0.006 su bipartito), senza vittorie sistematiche e senza vantaggio di tempo, perché la ricerca della shortlist pesa frazioni di secondo contro i minuti dei fit. Secondo il criterio concordato la linea "subspace" si chiude qui: la PI a blocco di rango r resta il risultato definitivo, e la 41 documenta che il sottospazio di Krylov non aggiunge valore nei pool di queste dimensioni.
