= 35/06: motore per il fit finale - analisi

Confronto tra 3 motori Gurobi (cold_barrier, cold_barrier_crossover, cold_dual) sul fit finale, colonne gia' selezionate da 35/05 - 150 celle per motore (5 outer fold x 2 varianti x 3 gradi x 5 dataset).

*Convergenza*: tutti e tre i motori convergono al 100% (150/150), su ogni dataset. A differenza del capitolo sul meta-kernel (dove il simplesso primale a freddo aveva un tasso di successo del 75%, portato al 100% con barrier+crossover), qui il fit finale non mostra la stessa fragilita' con nessuno dei tre motori - probabilmente perche' il grado massimo (4) e il conseguente range di valori delle colonne sono piu' contenuti rispetto al meta-kernel (dove il grado cresce senza limite pratico).

*Velocita'*: cold_barrier e cold_barrier_crossover sostanzialmente appaiati (156ms vs 158ms medi) - il crossover non compra ne' perde nulla qui, coerente con una convergenza gia' al 100% senza. cold_dual e' circa 2.8 volte piu' lento (445ms medi).

*Coerenza della soluzione*: differenza massima nell'obiettivo tra motori sulla stessa cella = 0.0008 - stesso ottimo raggiunto, come atteso per un problema convesso risolto correttamente da solutori diversi.

*Conclusione*: nessun motivo per cambiare `cold_barrier` (il default gia' in uso) per il fit finale su kernel fisso - a differenza del meta-kernel, qui non c'e' un problema di robustezza da risolvere. cold_dual va scartato (piu' lento, nessun vantaggio). Il "motore nuovo" per il fit finale resta quindi `cold_barrier`, invariato.
