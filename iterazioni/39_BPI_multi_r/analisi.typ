= 39: PI bipartita multi-r - analisi

Validazione, sul protocollo non-nested di 38 (K=2..10, C=1, balanced sì/no, 18 task per variante), della variante multi-r del kernel variabile: rango 3 nella fase grado 2 (matrice quadrata) e rango 4 dalla fase grado ≥3 (SVD troncata bipartita), nello stesso run, contro `bare`, `pi_r3` e `pi_r4` a rango costante. Motivazione: nel 38 il grado 2 saturava già a r=3-4 mentre i gradi alti beneficiavano di r più alto.

== Risultati aggregati (medie sui 18 task, MCC finale, tempo mediano)

*churn* (fragilità numerica nota, già presente in 37/38: 9-11 task falliti su 18 per variante, `bare` compreso): `bare` 0.8293, `pi_r3` 0.7700 (45 s), `pi_r4` 0.7903 (248 s), `pi_multir` 0.7903 (249 s). In 13 task su 18 la selezione di `pi_multir` è identica a quella di `pi_r4` (su 13 feature di base il grado 2 con r=3 o r=4 porta allo stesso shortlist): la variante multi-r coincide di fatto con `pi_r4` e non aggiunge nulla.

*orange* (0 fallimenti, ma 7-12 task su 18 chiusi dal limite di tempo di 30 min, quindi confronto meno pulito): `bare` 0.5381 (1805 s), `pi_r3` 0.5389 (702 s), `pi_r4` 0.5455 (997 s), `pi_multir` 0.5451 (1150 s). Sui 6 task senza fallimenti né timeout per tutte le varianti: `bare` 0.5395, `pi_r3` 0.5265, `pi_r4` 0.5307, `pi_multir` 0.5300; `pi_multir` cade tra r3 e r4 sia in MCC sia in tempo (372 s contro 218 s e 479 s).

== Conclusione

La variante multi-r non porta un vantaggio misurabile rispetto al rango costante: a parità di MCC con `pi_r4` (differenze nel rumore) e senza guadagno di tempo netto. Non è quindi giustificato portarla nel confronto nested di 40: per il kernel variabile si usa solo la PI a rango singolo r=4 (`pi_singler`), e il flag `--multir` è stato tolto da `40_validazione_PI/kernel_variabile/execute.sh`.
