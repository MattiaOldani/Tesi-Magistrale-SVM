= Conclusioni <cap-conclusioni>

La tesi ha costruito una SVM primale in cui la mappa di feature polinomiale non è nascosta in un kernel, ma esiste come insieme di colonne esplicite scelte una alla volta con la column generation. Lo schema è stato declinato in due macchine, a grado fissato (kernel fisso) e a grado che cresce con la ricerca (kernel variabile), esteso al kernel gaussiano troncato e confrontato con le SVC di scikit-learn e con due classificatori di riferimento.

== Risposte alle domande della tesi

Nel seguito sono presentate le risposte alle domande della tesi.

+ *A parità di grado, la SVM primale con selezione incrementale è competitiva con le SVC, e a quale costo?* Sì, nello stesso spazio di feature: sulla qualità la SVM vince, sul tempo perde. Le macchine a kernel variabile battono `SVC_KT` in circa due righe su tre e `SVC_A` ancora più spesso. Il duale è invece quasi sempre più veloce di un ordine di grandezza o più, tranne sui dataset con molte righe a grado basso. Il guadagno vero è il modello: la SVM raggiunge quella qualità con poche colonne esplicite, mentre `SVC_KT` usa implicitamente tutti i monomi.
+ *Quali componenti interne incidono sulla qualità e quali solo sul tempo?* La regola di selezione incide su entrambi: aggregare i gradienti dei fold interni con media e deviazione standard (`mean_and_std_3`) seleziona meno colonne e rende la ricerca trattabile, eliminando le esecuzioni troncate dal limite di tempo, con un effetto sull'MCC che dipende dal dataset. Il motore incide solo sul tempo: il simplesso primale con warm start (`warm_primal`) riduce il costo dei solve senza cambiare la soluzione.
+ *Nel kernel variabile la ricerca del grado migliore è praticabile, e quali tecniche ne riducono il costo senza perdere qualità?* Sì, con la formulazione a ricerca iterativa tra kernel fissi, che evita l'instabilità del kernel ricreato a ogni aggiunta. Senza limiti la ricerca è però costosa e produce modelli con centinaia di colonne. Lo screening per correlazione con l'etichetta prima di ogni fase, il filtro sul peso a fine fase e l'arresto con `patience` sull'MCC interno riducono il tempo da $2.5$ a $12.4$ volte e le colonne di un fattore da $2.2$ a $5.6$. La SVM a kernel variabile è la più regolare delle macchine: non richiede di scegliere il grado ed è la migliore delle due presentate nel confronto con `SVC_KT`.
+ *Aggiungere più colonne per round accelera la selezione senza perdere qualità, e quale motore la regge?* Il risultato principale è che le colonne utili sono poche: quelle con gradiente negativo calano rapidamente da un round all'altro, e anche aggiungendole tutte la selezione si ferma con una piccola parte del pool. Il kernel completo, che `SVC_KT` usa per intero, contiene quindi soprattutto colonne che non servono. Aggiungerle tutte insieme abbassa la qualità, aggiungerne un blocco moderato no: con un blocco fisso la qualità resta quella della macchina a una colonna. Il motore è scelto per l'affidabilità, non per la qualità: dopo un blocco grande il simplesso primale fa molti pivot o si rompe. Il metodo a barriera non si rompe, ma rinuncia al warm start. Il motore ibrido usa il simplesso e passa alla barriera solo quando il simplesso fallisce o, a kernel fisso, diventa troppo costoso, così non perde nessuna esecuzione.
+ *Il kernel gaussiano si può portare nella macchina primale, e con quale guadagno?* Sì. Troncato a un grado finito, il kernel RBF è una somma pesata dei kernel polinomiali, e le sue colonne sono gli stessi monomi con un peso per grado e un fattore per riga. La macchina primale lo usa senza cambiare struttura, e i pesi tengono le colonne piccole a qualunque grado. Il guadagno in qualità è netto, soprattutto a kernel fisso. Il prezzo è il tempo, da $2$ a $9$ volte quello della macchina polinomiale.

== Limiti riscontrati

Vengono analizzati i limiti riscontrati durante il lavoro di tesi.

*Lo spazio di feature.* La SVM polinomiale esplora solo i polinomi omogenei. Contro classificatori che lavorano in spazi diversi, come Random Forest e XGBoost, perde quasi ovunque. Il limite riguarda lo spazio e non la selezione: `SVC_KT`, che esplora lo stesso spazio per intero, è battuta dagli stessi metodi.

*Il tempo.* Il solver generico, scelto per poter aggiungere vincoli sulle colonne, è più lento dei solver specializzati, e il problema ridotto si risolve a ogni round, per ogni fold interno e per ogni valore di $C$. La selezione multipla riduce i round ma non il costo di ciascuno, e il kernel RBF moltiplica il costo con la ricerca di $gamma$.

*I dataset.* Sei dataset di dimensione medio-piccola, da $208$ a $3333$ righe e da $13$ a $60$ feature. Il comportamento su dataset con molte più feature, dove scansione del pool e power iteration conterebbero di più, non è stato misurato.

== Sviluppi futuri

Vengono infine presentati i possibili sviluppi futuri di questo lavoro.

*Colonne con gradiente positivo.* La selezione ammette solo colonne con gradiente negativo. Ammettere anche quelle con gradiente positivo e peso negativo renderebbe il criterio di arresto esatto rispetto all'intero pool. Alcune prove preliminari hanno mostrato su certi dataset un MCC più alto, ma sempre con più colonne e con un tempo di selezione maggiore.

*Generare la colonna invece di cercarla.* Oggi la colonna si sceglie tra i monomi del pool. Se si accettano come colonne anche le combinazioni $(v^T x)^2$, con $v$ un vettore qualsiasi, la colonna con il gradiente più negativo si trova risolvendo un problema agli autovalori, senza scorrere il pool. La scelta diventa esatta, ma le colonne sono dense e meno interpretabili dei monomi.

*Un solver per la struttura del problema.* Gli interventi al motore indicano che un guadagno ulteriore richiede di lavorare dentro il solver: un metodo a insieme attivo dedicato al primale in $(w, b)$ che sfrutti lo shrinking delle righe e il warm start in modo nativo. Resta da ridurre il costo del singolo round.

*La griglia degli iperparametri RBF.* Le macchine RBF scelgono spesso $C$ al bordo destro della griglia e quasi sempre $g = 1$. Una griglia più larga in $C$ o una scelta di $gamma$ più fine attorno a $g = 1$ potrebbe ridurre il distacco da `SVC_KT_RBF`.

*Altre mappe esplicite del kernel gaussiano.* Le random Fourier features @rahimi2007random usano colonne della forma $cos(omega^T x + b)$, con $omega$ estratto da una gaussiana, e danno anch'esse una macchina primale per il kernel RBF senza troncamento. Ogni colonna però mescola tutte le feature, quindi si perderebbero i nomi delle colonne e i vincoli sui singoli attributi, che la SVM RBF attuale invece conserva.

*Vincoli sulle colonne.* Uno dei vantaggi della mappa esplicita è la possibilità di porre vincoli sulle feature, come l'esclusione di attributi sensibili e delle loro combinazioni in PriSM @barbato2025prism o un budget sul numero di colonne. La macchina costruita lo permette, perché ogni colonna è una variabile esplicita del modello, ma questi vincoli non sono stati sperimentati. È il passo che porterebbe la selezione esplicita dove il kernel trick non può arrivare.
