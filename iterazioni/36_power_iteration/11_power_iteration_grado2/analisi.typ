= 35/11: power iteration (grado 2) - analisi

Selezione via shortlist $K=ceil(sqrt(n_"base"))$ (power iteration, 20 passi) invece di scansione esaustiva del pool, grado 2, confrontata contro il bare (riferimento riusato da 35/03). Numeri di questa versione: dopo la scoperta e correzione di un bug nella maschera dei candidati (OR invece di AND tra gli indici shortlistati - vedi `prossima_iterazione.typ` riga 109, i candidati vanno costruiti SOLO da combinazioni esclusive delle feature shortlistate). Con OR il pool candidato si gonfiava verso quasi l'intero pool, annullando il vantaggio; con AND il costo scende davvero a $O(K^2)$.

*Velocità*: guadagno molto più ampio del previsto - **~63x più veloce** in variante normale (0.644s vs 40.55s medi, senza screening), **~29x** in sbilanciata (1.09s vs 31.16s). Con screening ulteriore: ancora più veloce (0.41s / 0.60s) ma la qualità peggiora (coerente con 35/07, lo screening danneggia).

*Qualità*: sotto la parità su quasi tutte le metriche - MCC 8/45 (normale) e 12/45 (sbilanciata) dei confronti diretti vinti contro il bare, senza screening. Con screening: ancora peggio (7/45 e 11/45). n_feat_medio selezionate 8.9 (normale) e 10.5 (sbilanciata), sensibilmente meno del bare.

*Interpretazione*: con la maschera corretta (AND) la shortlist e' davvero piu' stretta di quanto sembrasse con il bug OR - il compromesso velocita'/qualita' e' piu' netto: guadagno di velocita' enorme, ma la qualita' scende in modo piu' marcato di quanto stimato nella prima versione (bacata) di questa analisi. $K=sqrt(n_"base")$ resta probabilmente troppo aggressivo per recuperare tutte le colonne buone.

*Conclusione*: velocita' confermata e anche superiore alle attese iniziali, ma il costo in qualita' e' reale e non trascurabile - da tenere presente per la tesi come trade-off esplicito (velocita' vs qualita'), non come sostituto a costo zero della scansione esaustiva. Il banco di prova successivo (35/12, kernel variabile) mostra pero' che a gradi/dataset piu' pesanti il vantaggio di velocita' cresce ulteriormente (vedi analisi 35/12), il che puo' giustificare il compromesso quando il bare diventa impraticabile.
