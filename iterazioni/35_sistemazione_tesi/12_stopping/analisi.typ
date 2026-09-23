= 35/12: stopping (kernel variabile) - analisi

3 modalita' di stopping alternative al classico min(gradient)>=0 (patience/miglioramento_minimo/gradiente_quasi_zero, soglie/griglie di 25) aggiunte alla macchina meta_exhaustive, K=2..10 non nested, C=1, due varianti, churn+orange. Baseline: meta_exhaustive nested (24_rimozione_colonne), non ricalcolato.

*Modalita' migliore*: **patience vince nettamente** - MCC medio 0.5503 contro 0.4869 (gradiente_quasi_zero) e 0.4059 (miglioramento_minimo). Seleziona anche molte piu' feature in media (39.0 contro 4.3 e 1.2) - patience e' molto piu' tollerante (Fibonacci fino a 55 round senza miglioramento prima di fermarsi), quindi esplora piu' a fondo prima di arrendersi, a costo di tempo (56.9s medi contro 3.5-4.3s delle altre due modalita', comunque ordini di grandezza piu' veloce dello screening/filtro permissivi).

*Coerenza con la macchina combinata*: **conferma diretta** - "stopping patience" e' esattamente la modalita' vincente anche qui isolata, coerente al 100% con la scelta fatta in 29_macchina3_stopping e mantenuta in tutte le macchine successive.
