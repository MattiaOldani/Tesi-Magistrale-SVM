= 42: patience isolata sulla PI a grado 3 (kernel fisso) - analisi

A grado 3 la PI del kernel fisso perde contro la SVC con trucco del kernel (40) ed è alla pari della SVM a scansione completa a grado fisso (35/05): il limite non è la shortlist ma la selezione incrementale, che sceglie molte colonne (fino a 175 su sonar con 208 righe). Ipotesi testata: la patience (stop al miglior MCC di validazione interna, con ritorno al best round, come in 25/29) riduce il sovradattamento. È l'unica leva cambiata. Nested 5x5 come in 40, solo grado 3, stessa PI (r=4, deflazione del tensore), stessa regola, stessa griglia di 13 C, stessi fold e stessi limiti di tempo. Script `svm_42_patience_grado3.py`, `analisi_42.py`, riassunto in `risultati_patience/riassunto_42.json`.

== Come è isolata la leva

La traiettoria di selezione non dipende dalla patience (le colonne sono scelte nello stesso ordine, la patience decide solo dove tagliare). Si esegue quindi una sola ricerca per (fold esterno, variante, C), come in 40 (130 task per dataset), salvando la traiettoria (metriche di validazione interna a ogni round e ordine di selezione), e per ogni P in {1, 2, 3, 5, 8, 13, 21, 34, 55} si ricostruisce esattamente cosa avrebbe fatto la ricerca: stop al primo round in cui il MCC di validazione non migliora da P round, colonne = prefisso fino al best round (pareggi a favore del modello più piccolo). Scelta del vincitore in tre modalità nella stessa run: senza patience (riproduce 40), P fissato con C scelto, e (C, P) congiunti con il criterio di 40 (`choose_combo` contro la SVC_KT interna allo stesso C). Differenza rispetto a 25: il modello completo è candidato al ritorno al best round (in 25 restava escluso). Il rollback avviene anche quando la patience non scatta.

Controllo di riproducibilità (sul server): la ricerca senza patience riproduce le colonne selezionate di 40 in 65 casi su 65 per dataset (5 fold x 13 C), con lo stesso MCC interno. In locale la riproduzione non riesce (Gurobi su un'altra macchina cambia i moltiplicatori duali nei problemi degeneri), quindi il confronto ha senso solo sul server. L'MCC finale "senza patience" può differire da 40 di qualche centesimo (german normale 0.2489 contro 0.2411, ionosphere sbilanciata 0.6524 contro 0.6647) pur con le stesse colonne: il vincitore è scelto tra i sopravvissuti per tempo di calcolo minimo, e i tempi cambiano da una run all'altra. Questo dà un ordine di grandezza del rumore: circa 0.01-0.02 di MCC per dataset.

== Risultati (MCC test esterno, medie sui 5 fold)

PI con (C, P) scelti congiuntamente (nested, nessun dato del test usato) contro PI senza patience e SVC_KT:

- cancer: normale 0.9289 (0 colonne) contro 0.9216 e 0.8989; sbilanciata 0.9587 contro 0.9291 e 0.9252.
- churn: 0.7607 contro 0.7573 (SVC_KT 0.8437); sbilanciata 0.7075 contro 0.7063 (0.8265). La patience non cambia nulla e resta molto sotto la SVC_KT.
- german: 0.3757 contro 0.2489 (col. 2 contro 122; SVC_KT 0.3184); sbilanciata 0.3789 contro 0.2865 (SVC_KT 0.3197). Il caso più netto: la PI con patience supera la SVC_KT.
- ionosphere: normale 0.7174 contro 0.7709 (peggio, -0.054; SVC_KT 0.7001); sbilanciata 0.7474 contro 0.6524 (meglio, +0.095; SVC_KT 0.6919).
- sonar: normale 0.5327 contro 0.5166; sbilanciata 0.5336 contro 0.5407, entrambe molto sotto la SVC_KT (0.7365).

Aggregato sui 5 dataset, scelta congiunta: MCC 0.6631 (normale) e 0.6652 (sbilanciata) contro 0.6430 e 0.6230 senza patience (+0.020 e +0.042), e contro la SVC_KT -0.036 e -0.035 (era -0.057 e -0.077 senza patience). Sui fold esterni, PI contro SVC_KT: 10 vinti / 14 persi (normale, era 9/16) e 14 vinti / 11 persi (sbilanciata, era 8/17). Il numero di colonne scende di ordini di grandezza (german da 122 a 2 colonne, sonar da 175 a 9).

Curva per P fisso (attenzione: il P migliore è scelto guardando il test, quindi ottimistico e da leggere come forma della curva, non come risultato): l'effetto è positivo per P da 1 a 21, massimo intorno a P = 2-8 (+0.03/+0.05 sulla media), e si riduce per P ≥ 34 (nulla nella variante normale, +0.02/+0.03 nella sbilanciata), dove la patience scatta di rado.

== Conclusione

La patience è utile a grado 3 nel kernel fisso: dimezza circa il divario con la SVC_KT (da -0.06/-0.08 a -0.035) e porta la PI sopra la SVC_KT su tre dataset su cinque (cancer, german, ionosphere), riducendo i modelli di uno o due ordini di grandezza. Non chiude il divario su churn e sonar (-0.08/-0.12 e -0.20), dove la SVC_KT usa lo spazio completo dei monomi e la selezione incrementale, anche fermata al momento giusto, resta molto indietro. Limiti: solo 5 fold esterni e 5 dataset, rumore di 0.01-0.02 dalla scelta del vincitore per tempo, e la scelta congiunta di (C, P) sul sonar non ritrova il P migliore (0.53 contro 0.62 con P=2 fissato), quindi il criterio di scelta interno è rumoroso. Il risultato va riportato come "la patience riduce il sovradattamento della selezione incrementale a grado 3", non come chiusura del confronto con la SVC_KT.
