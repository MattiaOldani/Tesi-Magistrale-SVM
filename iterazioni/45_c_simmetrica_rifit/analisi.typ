= 45: rifit con la regola simmetrica di C (kernel variabile) - analisi

Le iterazioni 15/13 (`meta_exhaustive`, baseline) e 33 (macchina finale: screening 0.9, filtro 0.1, patience 55) sceglievano $C$ con il criterio di sopravvivenza. Con la regola unica (MCC interno massimo tra le combinazioni riuscite) il $C$ cambia, e il fit finale esisteva solo al vecchio $C$. Questa iterazione rifitta i fit finali senza rifare la selezione: colonne ricostruite da `selected_names`, motore `cold_barrier_crossover`, stesse funzioni di 15-33.

*Cosa e' stato rifittato.* `meta_exhaustive`: tutti i $C$ riusciti di ogni cella (sorgenti: `15/churn/final_churn_motore_migliore.json`, `15/final_orange_motore_migliore.json`, griglia a 6 $C$). Macchina 33: tutte e 12 le combinazioni, tutti i $C$ riusciti (13 valori, quelli falliti in selezione esclusi). Server, 64 job, un solo job: `orange` 1440 fit in 1.9 minuti, `churn` 1043 fit in 14.5 minuti (il piu' lento, 4043 colonne), 0 fit falliti.

*Audit.* Dove il $C$ simmetrico coincide con quello vecchio (130 confronti per dataset) l'MCC del nuovo fit coincide con quello gia' salvato, scarto massimo 0.0: stesso motore, stesse colonne, stessi fold. Smoke test locale sullo stesso caso: scarto 0.0.

*Combinazione scelta.* `analisi_45_friedman.py`: con la regola simmetrica nessuno dei tre parametri ha un effetto significativo (screening Friedman $p=0.72$; filtro Wilcoxon $p=0.65$; patience $p=0.28$). L'MCC medio sulle 4 celle delle 12 combinazioni va da 0.6465 a 0.6589. La combinazione di 33 (0.9, 0.1, 55) ha 0.6507 (nona) ed e' la piu' lenta (1760 s contro 593-1485 s); la migliore per MCC e' (0.9, 0.2, 55): 0.6589 in 922 s. Scelta (decisione del 26 settembre 2026): (0.9, 0.2, 55). Alternativa piu' veloce con perdita nel rumore: (0.8, 0.2, 34), 0.6562 in 655 s. `analisi_45.py` usa `FIXED_COMBO` (default la nuova).

*Risultati (nested 5x5, ddof=1), combinazione (0.9, 0.2, 55).* `analisi_45.py`, output `analisi_45_<dataset>.json`.
- Baseline: `churn` 0.8225 (normale), 0.8534 (sbilanciata); `orange` 0.4394, 0.4101. Tetto sul grado 10 raggiunto in tutti i fold di `churn`.
- Macchina, 13 $C$: `churn` 0.8024, 0.8408; `orange` 0.4853, 0.5071. Ristretta ai 6 $C$ della baseline: uguale tranne `orange` sbilanciata (0.4691).
- Tempo di esecuzione (ricerca su tutta la griglia + fit finale): baseline 7993/3310 s (`churn`), 7664/2731 s (`orange`); macchina 979/1405 s e 841/481 s (13 $C$), 587/697 s e 400/179 s (6 $C$).
- Colonne: `churn` 1416 -> 276 e 1375 -> 365; `orange` 590 -> 119 e 185 -> 124. `orange` sbilanciata sceglie $C = 0.003$ in tutti i fold.

*Correzione di una lettura precedente.* L'analisi di 33 riportava che nessuna combinazione supera il grado 10. Sui JSON: senza tetto, 164 combinazioni riuscite su 1093 (`churn`, grado massimo 33) e 27 su 1384 (`orange`, grado massimo 17) lo superano; per la combinazione scelta (0.9, 0.2, 55) 22 su 91 (`churn`, massimo 26) e 5 su 119 (`orange`, massimo 14).
