= 35/12: power iteration (grado 3/4, tensore) - analisi

Generalizzazione tensoriale ($K=ceil(n_"base"^(1\/d))$, esponente $(d-1)$ nella power iteration), confrontata contro un bare calcolato IN QUESTO STESSO SCRIPT. Numeri di questa versione: dopo due correzioni in sequenza -
1) costruzione dei candidati on-demand (solo colonne shortlistate, non il pool intero) invece di materializzare tutto il pool a monte;
2) fix della maschera dei candidati da OR a AND (bug analogo a 35/11 - un monomio di grado $d$ entrava in shortlist se ANCHE UNA sola delle sue $d$ feature base era shortlistata, invece di richiedere che LO FOSSERO TUTTE, vedi `prossima_iterazione.typ` riga 109). Con OR il pool ricostruito ogni round restava quasi grande quanto l'intero pool (fino al 57% a grado 4 su cancer), annullando il vantaggio dell'on-demand.

*Velocità*: con entrambi i fix, il guadagno atteso si materializza pienamente e cresce con il grado - **~26x** (grado 3, normale), **~29x** (grado 3, sbilanciata), **~30x** (grado 4, normale), **~38x** (grado 4, sbilanciata). Molto lontano dagli 1.1-1.7x della versione bacata (pool intero + OR).

*Qualità*: sotto la parità sulla maggior parte delle metriche, in linea con quanto visto a grado 2 dopo il fix AND - MCC vinto in 15/45 (grado 3 normale), 14/41 (grado 3 sbilanciata), 12/39 (grado 4 normale), 14/41 (grado 4 sbilanciata). n_feat_medio selezionate molto inferiore al bare (es. grado 3 normale: 16.4 vs 208.6) - la shortlist converge su molte meno colonne totali, non solo su colonne "peggiori".

*Interpretazione*: il quadro e' coerente con 35/11 - la maschera AND, corretta rispetto alla teoria, produce uno shortlisting molto piu' stringente di quanto sembrasse con il bug OR. Il trade-off e' quindi netto: velocita' enorme (che cresce ancora col grado, come da argomento asintotico $O(K^d)$ vs $O(n^d)$), qualita' sistematicamente sotto il bare ma non collassata (il meccanismo seleziona comunque feature sensate, solo meno delle stesse del bare).

*Conclusione*: la generalizzazione tensoriale a grado 3/4 conferma il trade-off velocita'/qualita' di 35/11, con lo speedup che aumenta ulteriormente al crescere del grado - esattamente il regime dove il bare diventa impraticabile (es. sonar grado 4: 595665 candidati). Dato solido per la tesi come argomento a favore della power iteration quando il grado/dataset e' abbastanza grande da rendere la scansione esaustiva il vero collo di bottiglia.
