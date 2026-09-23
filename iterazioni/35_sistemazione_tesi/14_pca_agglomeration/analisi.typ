= 35/14: PCA e feature agglomeration (kernel variabile) - analisi

4 modalita' (pca, pca_weighted, agglomeration, agglomeration_weighted), $k=1..n_"base"-1$ componenti/cluster, aggiunte alla macchina meta_exhaustive, K=2..10 non nested, C=1, due varianti, churn+orange. Baseline: meta_exhaustive nested (24_rimozione_colonne), non ricalcolato. Nessun vincitore da estrarre per esplicita richiesta - solo dati.

*Modalita' pesate vs non pesate*: `pca_weighted` (MCC medio 0.5064) batte nettamente `pca` (0.3249) - pesare le feature per |corr(feature,label)| prima della riduzione aiuta molto. Per agglomeration l'effetto e' piu' debole ma nella stessa direzione: `agglomeration_weighted` (0.3568) contro `agglomeration` (0.3166).

*PCA vs agglomeration*: a parita' di variante (pesata o no), PCA batte agglomeration (`pca_weighted` 0.5064 vs `agglomeration_weighted` 0.3568) - la proiezione lineare su componenti principali conserva piu' segnale utile del clustering gerarchico delle feature, almeno con la regola mean_and_std usata qui.

*Costo*: tempi comparabili tra le 4 modalita' (44-70s medi) - la riduzione dimensionale stessa (fit PCA/agglomeration) e' un costo fisso piccolo rispetto al ciclo di column generation che segue, che domina il tempo totale.
