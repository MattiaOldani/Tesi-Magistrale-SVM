#set heading(numbering: "1.")
#set page(numbering: "1")

#let placeholder(desc) = align(center)[
  #box(width: 80%, height: 5cm, stroke: (paint: gray, dash: "dashed"), inset: 8pt)[
    #align(center + horizon)[#text(fill: gray, size: 9pt)[#desc]]
  ]
]

= Dataset

#align(center)[
  #table(
    columns: 4,
    align: left,
    [*dataset*], [*punti*], [*feature*], [*note*],
    [`cancer`], [569], [30], [binario, moderatamente sbilanciato],
    [`churn`], [3150], [13], [fortemente sbilanciato],
    [`german`], [1000], [24], [binario],
    [`ionosphere`], [351], [34], [binario],
    [`sonar`], [208], [60], [binario, poche righe],
  )
]

Tutti e cinque i dataset sono problemi di classificazione binaria, scelti per coprire situazioni diverse (bilanciamento delle classi, numero di feature rispetto al numero di punti) su cui confrontare SVM incrementale e SVC di riferimento nelle sezioni seguenti. Un sesto dataset, Parkinson speech (756 righe, 752 feature continue), e' introdotto solo nell'ultima sezione del capitolo, dove serve a verificare il comportamento dei metodi di ricerca della shortlist con un numero molto elevato di feature base.

= La SVM primale con column generation

== Formulazione del modello

La SVM è, nella sua formulazione *soft margin*, un problema di ottimizzazione convessa definito come

$
  min_(w, b, xi) quad & 1/2 norm(w)^2 + C sum_(i=1)^m xi_i \
          "s.t." quad & y_i (w^T x_i + b) gt.eq 1 - xi_i, quad i = 1, ..., m \
                      & xi_i gt.eq 0, quad i = 1, ..., m
$

dove
- $(x_i, y_i)$, con $y_i in {-1, +1}$, sono gli $m$ punti di training;
- $w$ e $b$ definiscono l'iperpiano separatore;
- $xi_i$ sono le variabili di slack che permettono le violazioni del margine;
- $C$ pesa quanto le violazioni vengono penalizzate rispetto alla larghezza del margine ($1 \/ norm(w)$).

Nella formulazione classica questo problema viene risolto passando al *duale* perché in quest'ultimo i punti compaiono solo attraverso prodotti scalari $x_i^T x_j$, abilitando quello che viene chiamato *kernel trick*: sostituire il prodotto scalare con una funzione kernel $K(x_i, x_j)$ per lavorare implicitamente in uno spazio di feature più ricco, senza mai costruirlo esplicitamente.

Il lavoro di questa tesi resta invece nel *primale*. Il motivo è che il kernel trick nasconde la mappa di feature $phi(x)$ dentro il prodotto scalare: non è possibile decidere quali componenti di $phi(x)$ usare, perché non esistono mai come colonne esplicite. Restando nel primale, la mappa $phi(x)$ viene invece costruita esplicitamente come un insieme di colonne, e diventa possibile selezionarne un sottoinsieme, cioè fare *feature selection* integrata nel training invece che come pre-processing.

=== Espansione esplicita del kernel quadratico

La mappa di feature usata è quella del kernel polinomiale omogeneo di grado 2, $K(x, z) = (x^T z)^2$. Espandendo:

$ (x^T z)^2 = sum_(i,j) x_i x_j z_i z_j = sum_i x_i^2 z_i^2 + sum_(i < j) 2 x_i x_j z_i z_j $

che è esattamente il prodotto scalare $phi(x)^T phi(z)$ se si definisce

$ phi(x) = (..., x_i x_j, ...)_(i lt.eq j), quad "con scaling " sqrt(2) " sui termini incrociati " (i eq.not j) $

Ogni colonna di $phi(x)$ (una coppia ordinata $(i,j)$ di feature base, $i lt.eq j$) è quindi un candidato esplicito, selezionabile una alla volta. Questo è il pool su cui opera la column generation. Le feature base $x_i$ vengono sempre mantenute nel modello (non sono candidate: sono garantite fin dall'inizio), solo le colonne di secondo grado sono nel pool selezionabile.

Con $n$ feature base il pool ha $binom(n, 2) + n$ colonne candidate.

== Column generation

La *column generation* (CG) risolve il problema tenendo il modello ridotto a sole poche colonne (base + quelle già selezionate) e decide quale colonna aggiungere successivamente guardando solo se aiuterebbe l'obiettivo, senza mai costruire l'intero pool esplicitamente nel modello.

=== Gradiente e criterio di selezione

Risolto il problema ridotto (con Gurobi, vedi @sec-motore), si ottengono i moltiplicatori duali $alpha_i$ dei vincoli di margine (il campo `Pi` dei vincoli `hyperplane_*` in Gurobi). Per ogni colonna candidata $j$ ancora fuori dal modello, con valori $K_(dot,j) = (K_(1j), ..., K_(m j))$ sui punti di training, si calcola il *gradiente*

$ g_j = - sum_(i=1)^m y_i alpha_i K_(i j) $

$g_j$ misura quanto aggiungere la colonna $j$ (con peso $w_j$ inizialmente nullo) violerebbe le condizioni di ottimalità del problema corrente.

Infatti, $g_j gt.eq 0$ per ogni $j$ candidato significa che nessuna colonna fuori dal modello migliorerebbe l'obiettivo se aggiunta, ovvero il modello ridotto è già ottimo anche rispetto al pool intero, e la CG si ferma. Se invece esiste $g_j < 0$ per almeno un $j$, si aggiunge al modello la colonna con il gradiente *più negativo* (la violazione più forte), si aggiorna il modello con quella nuova colonna e si ripete.

Il ciclo è quindi:
+ risolvi il problema ridotto (colonne attuali);
+ calcola $g_j$ per ogni colonna candidata non ancora selezionata;
+ se $min_j g_j gt.eq 0$: l'ottimo è stato raggiunto;
+ altrimenti aggiungi la colonna $j^* = op("argmin")_j g_j$ al modello e ripeti.

Quando il gradiente viene calcolato su *più fold simultanei* (vedi @sec-regole), $g_j$ diventa un vettore (uno per fold) invece di uno scalare - la *regola di selezione* decide come aggregare quel vettore in un singolo punteggio per scegliere $j^*$, e quando fermarsi.

= Estensioni al modello base

== Scaler, K-fold e protocollo di valutazione

Al modello base sono state aggiunte due componenti standard, necessarie per qualunque confronto:
- uno `StandardScaler` (media 0, varianza 1), adattato SOLO sui dati di training di ogni fold e poi applicato sia a training che a test, evitando che l'informazione sulla scala dei dati di test filtri nella fase di training;
- una validazione a *K-fold*, con $K in {3, ..., 10}$. Lo split in fold non è lo `StratifiedKFold` di scikit-learn, ma un partizionamento fatto contando separatamente i punti della classe negativa e della classe positiva (dataset ordinato per etichetta) e assegnandoli a turno agli stessi $K$ blocchi - equivalente nello spirito a una stratificazione, ma con un'implementazione diretta che va preservata per la riproducibilità dei numeri di tesi.

Questa infrastruttura è quella che ha permesso di iniziare i test di confronto delle sezioni seguenti.

=== Protocollo di valutazione

Per ogni combinazione di iperparametri (o di regola/motore, nelle iterazioni precedenti) e per ogni $K in {3,...,10}$, si esegue la CG in ensemble sui $K$ fold e si registrano, mediate sui $K$ fold, 7 metriche di qualità (recall, precision, accuracy, FPR, f1, balanced accuracy, MCC) più il tempo totale (`total_wall_time`). Il riferimento di paragone è sempre *SVC_KT*: `sklearn.svm.SVC` con lo stesso kernel quadratico esplicito $(x^T z)^2$ ma senza selezione (usa tutte le colonne), valutato sugli stessi fold e - convenzione mantenuta per tutte le iterazioni - alla stessa $C$ della SVM con cui viene confrontato (SVC_KT non ha $lambda$, non essendo una column generation).

*Criterio di scelta*: una combinazione "sopravvive" se batte SVC_KT su TUTTE le metriche di qualità insieme, sulla maggioranza dei $K$ testati; tra le sopravvissute vince quella con il `total_wall_time` medio più basso. Se nessuna sopravvive (capita sistematicamente solo su `churn`), si sceglie per fallback quella che minimizza la distanza totale dal riferimento, sempre segnalata esplicitamente come tale.

Il confronto statistico diretto (Wilcoxon signed-rank a coppie, con correzione Holm-Bonferroni) resta il metodo di riferimento quando le alternative da confrontare sono poche (regole, motori): con $n=8$ valori di $K$ appaiati, il p-value minimo ottenibile è $2 \/ 2^8 approx 0.0078$, quindi Holm-Bonferroni richiede $binom(m, 2) lt.eq 6$ confronti (cioè $m lt.eq 4$ alternative) perché un qualunque confronto possa risultare significativo - con $m$ più grande (fino a 52 combinazioni $C times lambda$) ogni confronto risulta un pareggio per costruzione del test, non per assenza di segnale.

== Regole di selezione <sec-regole>

Il gradiente $g_j$ calcolato sopra è per un solo fold. Eseguendo la column generation su $K$ fold *simultaneamente* (stesso pool di colonne, stessa sequenza di aggiunte condivisa tra i fold, ma un modello Gurobi indipendente per fold), il gradiente per ogni colonna candidata diventa un vettore di $K$ valori - uno per fold - e serve una regola per trasformarlo in un unico punteggio per fold. Sono state confrontate 15 regole di questo tipo (medie, mediane, conteggio di componenti negative, combinazioni mean+std con vari $lambda$, ...), a parità di dataset e $K$, con un test di Wilcoxon signed-rank appaiato su ogni metrica di qualità, corretto Holm-Bonferroni per i confronti multipli ($binom(15, 2) = 105$ coppie).

La regola vincente, nettamente, è

$ "score"_j = op("mean")_k (g_j^((k))) + lambda dot op("std")_k (g_j^((k))) $

(*`mean_and_std`*, con $lambda=2$ nella selezione originale di 05): 14 vittorie su 14 confronti sull'f1, e tra le più veloci. La seconda migliore è *`min_across_folds`* (score $= min_k g_j^((k))$, la più conservativa: aggiunge una colonna solo se migliora l'obiettivo su OGNI fold), 13 vittorie su 14 - staccata di poco su qualità, ma sistematicamente più lenta. Il criterio di stop resta sempre $min_j "score"_j gt.eq 0$, applicato allo score aggregato invece che al gradiente di un solo fold.

#align(center)[
  #image("../img/03_regole_f1.svg")
  #image("../img/03_regole_wall_time.svg")
]

== Motore di ottimizzazione <sec-motore>

Ogni iterazione della CG richiede di risolvere il problema ridotto su ognuno dei $K$ fold. Sono stati confrontati 7 modi di farlo ("motori"):

#align(center)[
  #table(
    columns: 2,
    align: left,
    [*motore*], [*come risolve*],
    [`cold_barrier`],
    [Gurobi, `Method=2` (barrier), `Crossover=0`, modello ricostruito da zero a ogni colonna aggiunta],

    [`cold_barrier_crossover`], [Come sopra, con `Crossover=1` forzato],
    [`cold_primal`], [Gurobi, `Method=0` (simplesso primale), ricostruito da zero],
    [`cold_primal_numeric`], [Come sopra, con `NumericFocus=3`],
    [`cold_dual`], [Gurobi, `Method=1` (simplesso duale), ricostruito da zero],
    [`warm_primal`],
    [Gurobi, `Method=0`, modello *persistente*: la nuova colonna è aggiunta con `chgCoeff` sul modello esistente invece di ricostruirlo (warm-start)],

    [`svc_linear`], [`sklearn.svm.SVC(kernel="linear")` sulle stesse colonne esplicite, nessun kernel trick],
  )
]

Sulle metriche di qualità (recall, f1, ...) i 7 motori risultano *sempre in pareggio* tra loro (nessun confronto Wilcoxon significativo): con abbastanza colonne aggiunte convergono tutti alla stessa soluzione primale, cambia solo il percorso per arrivarci. L'unica differenza reale è sul tempo, dove `svc_linear` e `warm_primal` battono nettamente gli altri 5 (unico warm-start disponibile: solo `Method=0`, il simplesso, supporta `chgCoeff` senza dover ripartire da capo).

Tra questi due, la scelta finale è *`warm_primal`*, non `svc_linear`, nonostante il pareggio su qualità e tempo: `svc_linear` fallisce sistematicamente (raggiungimento del numero massimo di iterazioni) a $C$ alta sia su `german` sia su `churn`, mentre `warm_primal` non ha mai prodotto un fallimento su nessun dataset o valore di $C$ testato. È la scelta robusta per una macchina definitiva unica, anche a costo di non essere sempre il motore più veloce in assoluto (`svc_linear` resta più veloce su `sonar`).

#align(center)[
  #image("../img/04_motore_wall_time.svg")
]

== Stima degli iperparametri: C e lambda

Fissati regola (`mean_and_std`) e motore (`warm_primal`), restano due iperparametri liberi: $C$, il peso delle violazioni di margine nell'obiettivo, e $lambda$, il peso della deviazione standard nello score di selezione della regola. Sono stati stimati *congiuntamente* (una griglia $C times lambda$, non due stime separate) perché il valore ottimo di $lambda$ non è indipendente da $C$: cambiando $C$ cambia la scala dei moltiplicatori duali $alpha_i$ e quindi dei gradienti $g_j$ da cui $lambda$ dipende.

*Griglia di $C$*: 13 valori su scala logaritmica, base 10, passo di mezza decade, da $10^(-3)$ a $10^3$ ($C in {0.001, 0.00316, 0.01, ..., 316, 1000}$). È un infittimento della griglia standard usata comunemente per una SVC (potenze intere di 10 da $10^(-3)$ a $10^3$, 7 valori) - qui raddoppiata in risoluzione perché, fissati regola e motore, il costo per dataset si era ridotto abbastanza da potersi permettere una griglia più fine.

#align(center)[
  #image("../img/06_stima_C_mcc.svg")
]

*Griglia di $lambda$*: ${0, 1, 2, 3}$. Range determinato empiricamente in tre giri successivi: un primo giro $lambda in {1,...,5}$ e un secondo $lambda in {2,...,10}$ hanno entrambi mostrato la combinazione vincente cadere quasi sempre sul valore *massimo* testato (perché $lambda$ più alto rende la condizione di stop della CG più severa, quindi si selezionano meno colonne e il problema risolto è più piccolo e veloce - il criterio di spareggio finale premia sempre il $lambda$ più severo disponibile, quando la soglia di qualità è già soddisfatta). Continuare ad allargare la griglia non convergeva: il bordo si spostava sempre più in là. La griglia finale ${0,1,2,3}$ è stata scelta invece a priori, con una motivazione statistica: sotto ipotesi di normalità, $plus.minus 3 sigma$ copre il 99.85% della massa di probabilità - oltre $lambda=3$, la deviazione standard (stimata su appena $K$ valori, quindi già rumorosa) perde la sua interpretazione come "quante deviazioni standard di margine di sicurezza", e $lambda$ diventa una manopola arbitraria di severità della CG piuttosto che un parametro con un significato statistico preciso.

#align(center)[
  #image("../img/07_stima_lambda_heatmap_mcc.svg")
]

=== Variante normale e sbilanciata

Nella formulazione originale $C$ è un unico scalare, uguale per ogni punto: nell'obiettivo compare come $C sum_i xi_i$, quindi ogni violazione del margine costa esattamente $C$, sia che il punto appartenga alla classe maggioritaria sia che appartenga alla minoritaria. Su un dataset sbilanciato questo è un problema: siccome i punti della classe maggioritaria sono di più, la somma totale delle violazioni pesa quasi solo sul come vengono trattati loro - il solutore può "risparmiare" sull'obiettivo sacrificando sistematicamente la classe minoritaria (pochi punti, quindi poco slack totale anche se quasi tutti sbagliati), pur di tenere basso lo slack sulla classe maggioritaria.

Per contrastarlo, $C$ viene reso *per punto* invece che unico: $C_i = C dot omega(y_i)$, con un peso $omega$ per classe

$ omega(y) = m / (2 dot m_y) $

dove $m$ è il numero totale di punti e $m_y$ il numero di punti della classe $y$ (stessa convenzione dello `class_weight="balanced"` di scikit-learn). Se una classe è minoritaria, $m_y$ è piccolo e $omega(y) > 1$: ogni sua violazione costa più di $C$. Se è maggioritaria, $omega(y) < 1$: ogni sua violazione costa meno di $C$. L'obiettivo diventa $sum_i C_i xi_i = sum_i C dot omega(y_i) dot xi_i$, che ribilancia il peso complessivo delle due classi nella somma (a parità di $C$, il contributo totale che *potrebbe* venire dalle violazioni di una classe è comparabile a quello dell'altra, indipendentemente da quanti punti ha).

Le due varianti confrontate in ogni iterazione sono quindi:
- *normale*: $C_i = C$ per ogni punto (formulazione originale, nessun peso);
- *sbilanciata*: $C_i = C dot omega(y_i)$, pesi come sopra.

Entrambe le griglie di $C$ e $lambda$ sono state testate in entrambe le varianti, per capire se e quanto il ribilanciamento serva - `churn`, il dataset più sbilanciato (~5.4:1), è il caso dove la differenza tra le due dovrebbe essere più marcata.

// #placeholder[Tabella (non grafico): $(C, lambda)$ scelti per ogni dataset e variante, come quella già scritta in `07_stima_del_lambda/analisi.typ`, sezione "Risultati".]

= Validazione onesta: nested cross-validation

Tutti i risultati della sezione precedente condividono un limite: la combinazione $(C, lambda)$ (o la regola, o il motore) migliore è sempre scelta e valutata sugli STESSI $K$-fold - lo stesso dato serve sia a scegliere sia a riportare quanto va bene, un bias ottimistico (*winner's curse*) tanto più forte quante più combinazioni si confrontano (fino a 52 per $(C, lambda)$). Per validare onestamente il confronto SVM contro SVC_KT, l'ottava iterazione introduce una *nested cross-validation*: 5 fold ESTERNI (mai toccati dalla selezione) danno la stima onesta; dentro ogni training esterno gira un giro INTERNO di selezione (stesso algoritmo di `scegli_lambda.py`, ma con un solo $K$ interno fisso a 8) che sceglie $(C^*, lambda^*)$ solo su quei dati; il modello finale per ogni fold esterno è un singolo fit QP (nessuna CG incrementale) sulle colonne già decise, valutato una sola volta sul test esterno.

Con soli 5 fold esterni appaiati nessun test di significatività è possibile (il p-value esatto minimo del Wilcoxon, $2\/2^5=0.0625$, è già sopra $alpha=0.05$ prima di Holm-Bonferroni): si riporta quindi solo media $plus.minus$ deviazione standard sui 5 fold.

#align(center)[
  #table(
    columns: 6,
    align: left,
    [*dataset*], [*variante*], [*MCC stimato (in-sample)*], [*MCC onesto (nested)*], [*MCC SVC_KT onesto*], [*esito*],
    [cancer], [normale], [0.905], [$0.900 plus.minus 0.026$], [$0.660 plus.minus 0.052$], [confermato],
    [cancer], [sbilanciata], [0.900], [$0.904 plus.minus 0.032$], [$0.660 plus.minus 0.052$], [confermato],
    [churn], [normale], [0.632 (fallback)], [$0.598 plus.minus 0.035$], [$0.617 plus.minus 0.045$], [*ribaltato*],
    [churn],
    [sbilanciata],
    [0.622 (fallback)],
    [$0.617 plus.minus 0.021$],
    [$0.603 plus.minus 0.044$],
    [confermato (margine ridotto)],

    [german], [normale], [0.457], [$0.353 plus.minus 0.088$], [$0.282 plus.minus 0.093$], [confermato (ridimensionato)],
    [german],
    [sbilanciata],
    [0.471],
    [$0.336 plus.minus 0.101$],
    [$0.165 plus.minus 0.088$],
    [confermato (ridimensionato)],

    [ionosphere],
    [normale],
    [0.745],
    [$0.701 plus.minus 0.097$],
    [$0.667 plus.minus 0.140$],
    [confermato (margine ridotto)],

    [ionosphere], [sbilanciata], [0.755], [$0.660 plus.minus 0.080$], [$0.674 plus.minus 0.135$], [*ribaltato*],
    [sonar], [normale], [0.574], [$0.609 plus.minus 0.119$], [$0.503 plus.minus 0.127$], [confermato],
    [sonar], [sbilanciata], [0.574], [$0.625 plus.minus 0.133$], [$0.503 plus.minus 0.127$], [confermato],
  )
]

*cancer e sonar* confermano il vantaggio della SVM praticamente invariato (cancer) o addirittura più marcato (sonar, ma con deviazione standard grande, $0.12$-$0.13$ su MCC - compatibile con rumore statistico oltre che con un guadagno reale): il vantaggio è troppo ampio perché il winner's curse lo intacchi. *german* mostra invece un ridimensionamento chiaro e quantificabile (MCC onesto più basso di $0.10$-$0.13$ punti rispetto alla stima in-sample, in entrambe le varianti), pur restando la SVM nettamente avanti a SVC_KT. Su *churn (normale)* e *ionosphere (sbilanciata)* il nested *ribalta* la conclusione: SVC_KT onesto ottiene un MCC medio più alto (churn) o comparabile entro l'incertezza (ionosphere) - sono i due casi con meno margine nella stima in-sample (churn era già in fallback, ionosphere sbilanciata aveva solo 5 sopravvissute su 52) e vanno riportati in tesi come non confermati, non nascosti dietro il numero più favorevole di 07.

#align(center)[
  #image("../img/08_nested_bias_mcc.svg")
]

#align(center)[
  #image("../img/08_nested_metriche.svg")
]

== Altre baseline a grado fisso: primale-duale, gradi diversi e approssimazione del kernel

Il confronto precedente lascia due domande aperte: come si comporta la SVM rispetto a un solutore duale a parita' di spazio esplicito (isolando l'effetto del solo solver), e come si comporta rispetto a `SVC_KT` a gradi diversi da due, oltre che rispetto a una SVC che approssima il kernel invece di calcolarlo esattamente. Una ventiseiesima iterazione estende il protocollo nested a tre baseline aggiuntive, tutte valutate - non usate per la selezione, che resta guidata unicamente da `SVC_KT` a grado due come nell'ottava iterazione: una SVC primale sullo stesso spazio esplicito scelto dalla selezione incrementale (nessun kernel trick), una `SVC_KT` a gradi da due a cinque, e una SVC con approssimazione del kernel polinomiale tramite Tensor Sketch, il cui numero di componenti e' espresso come multiplo relativo del numero di colonne selezionate dalla SVM. Ciascuna baseline sceglie il proprio iperparametro di regolarizzazione con una ricerca indipendente sui soli dati di training di ciascun fold esterno, senza ereditare quello scelto per la SVM.

#align(center)[
  #image("../img/26_baseline_primal_bar_churn_normale.svg", width: 100%)
]

A parita' di spazio esplicito, il solutore duale batte il primale in otto casi su dieci (cinque dataset, due varianti), con margini piccoli ma sistematici - una conferma, dentro il protocollo nested e su piu' dataset, della stessa osservazione emersa in una fase precedente del lavoro confrontando i due solutori sullo stesso spazio di feature.

#align(center)[
  #image("../img/26_baseline_degree_curve_churn_normale.svg", width: 100%)
]

Estendendo `SVC_KT` a gradi superiori a due, il grado tre risulta quasi sempre il punto migliore per l'avversario (otto casi su dieci), con un andamento non monotono in tutti i dataset: la qualita' sale dal grado due al tre ma scende ai gradi quattro e cinque, coerente con l'instabilita' numerica a gradi alti gia' osservata nella selezione a grado variabile. Su quattro dei cinque dataset `SVC_KT` al proprio grado migliore supera la SVM a grado due fisso con margini ampi; sull'unico dataset restante (il credito tedesco) la SVM resta superiore a qualunque grado testato.

#align(center)[
  #image("../img/26_baseline_approx_curve_churn_normale.svg", width: 100%)
]

L'approssimazione del kernel richiede uno sketch molto piu' grande del numero di colonne che la selezione incrementale sceglie esplicitamente per arrivare a competere: sui due dataset dove supera la SVM lo fa solo al multiplier piu' alto testato, con la curva ancora in crescita. Su un dataset (il tumore al seno, noto in letteratura per essere quasi linearmente separabile) la selezione incrementale non ha scelto nessuna colonna quadratica su nessun fold, rendendo il confronto con questa specifica baseline non significativo in quel caso - la definizione relativa del numero di componenti degenera quando non ci sono colonne selezionate a cui essere relativa.

Nessuna di queste tre baseline aggiuntive cambia la conclusione principale del capitolo, che riguarda il vantaggio della selezione incrementale rispetto al kernel trick completo; completano pero' il quadro lasciato aperto dal solo confronto con `SVC_KT` a grado due, mostrando che il vantaggio della SVM non e' uniforme rispetto a ogni possibile avversario a grado fisso.

= Riordino della linea a kernel fisso: la SVM a piu' gradi, tunata, contro tutte le baseline

Le sezioni precedenti confrontavano la SVM - sempre ferma a grado due, con una column generation grezza (nessuna regola di selezione condivisa tra fold, motore Gurobi non ancora scelto) - contro le baseline a grado fisso. Un riordino successivo estende il confronto su tre fronti contemporaneamente: la SVM stessa viene testata a piu' gradi (non solo due), la sua meccanica interna (regola di selezione, motore di ottimizzazione) viene scelta con lo stesso rigore statistico gia' usato per gli iperparametri $C$ e $lambda$, e il confronto finale con le baseline viene ripetuto sulla macchina cosi' tunata - a parita' di protocollo (nested 5+5, stessi fold), cosi' da poter leggere direttamente l'effetto del tuning.

== Punto di partenza: la SVM grezza a piu' gradi

Il primo passo generalizza il protocollo nested visto sopra: la SVM (ancora con column generation grezza, motore `cold_barrier` senza crossover, nessuna regola condivisa tra i cinque fold interni) viene valutata a grado $2$, $3$ e $4$ - non piu' solo due - contro le tre baseline a grado fisso (`SVC_KT`, `SVC_L` nello stesso spazio esplicito, `SVC_A` con approssimazione Tensor Sketch), ciascuna a sua volta libera di scegliere il proprio grado e il proprio $C$ migliore indipendentemente. Il grado massimo e' stato fissato a quattro su tutti i dataset per coerenza (il pool di monomi cresce come $binom(n+d-1,d)$: a grado cinque arriva fino a 7.6 milioni di colonne su `sonar`, troppo per la costruzione esplicita).

#align(center)[
  #table(
    columns: 5,
    align: (left, left, left, left, right),
    [*dataset*], [*variante*], [*SVM (miglior grado)*], [*miglior baseline*], [*scarto MCC*],
    [cancer], [normale], [grado 3: 0.892], [SVC_L @ grado 2: 0.947], [$-0.056$],
    [cancer], [sbilanciata], [grado 3: 0.887], [SVC_L @ grado 2: 0.928], [$-0.041$],
    [churn], [normale], [grado 3: 0.804], [SVC_A(x20) @ grado 3: 0.844], [$-0.040$],
    [churn], [sbilanciata], [grado 3: 0.789], [SVC_A(x10) @ grado 3: 0.841], [$-0.052$],
    [german], [normale], [grado 2: 0.318], [SVC_L @ grado 2: 0.343], [$-0.025$],
    [german], [sbilanciata], [grado 2: 0.329], [SVC_KT @ grado 3: 0.320], [$+0.010$],
    [ionosphere], [normale], [grado 3: 0.678], [SVC_A(x5) @ grado 2: 0.824], [$-0.146$],
    [ionosphere], [sbilanciata], [grado 3: 0.678], [SVC_KT @ grado 2: 0.793], [$-0.115$],
    [sonar], [normale], [grado 2: 0.608], [SVC_KT @ grado 3: 0.736], [$-0.128$],
    [sonar], [sbilanciata], [grado 2: 0.588], [SVC_KT @ grado 3: 0.736], [$-0.149$],
  )
]

Il quadro e' netto: su nove combinazioni dataset/variante su dieci la migliore baseline a grado fisso resta superiore alla SVM grezza, spesso con margini ampi (fino a $0.15$ punti di MCC su `ionosphere` e `sonar`). L'unica eccezione e' `german` in variante sbilanciata, dove la SVM supera lievemente `SVC_KT` al proprio grado migliore. Questo e' il punto di partenza da migliorare: la macchina non e' ancora tunata, e il confronto a piu' gradi mostra che il vantaggio della selezione incrementale visto nelle sezioni precedenti su `german` non si generalizza automaticamente agli altri dataset una volta che le baseline stesse possono scegliere il proprio grado migliore.

== Come l'abbiamo migliorata: scelta della regola e del motore

Due scelte interne alla SVM erano rimaste fissate per comodita' nei capitoli precedenti - la regola che combina il gradiente dei cinque fold interni in un'unica decisione di selezione, e il motore Gurobi usato per risolvere il problema quadratico - e vengono ora scelte con lo stesso rigore usato per $C$ e $lambda$: un confronto statistico (Wilcoxon appaiato, correzione Holm-Bonferroni) su tutti e cinque i dataset insieme, K-fold semplice ($K=2 dots 10$, $C=1$ fisso, non nested - la scelta della meccanica interna non richiede il costo di una validazione nested completa, quella arriva dopo sulla macchina gia' decisa).

*Regola di selezione*: diciassette configurazioni confrontate - le undici regole storiche del capitolo (minimizza feature negative, mediana, massimizza singole metriche, min/max tra i fold) piu' `mean_and_std` (media piu' $lambda$ volte la deviazione standard del gradiente tra i cinque fold) a $lambda in {0,1,2,3}$, incluse le due nuove regole `maximize_mcc` e `maximize_baccuracy` pensate apposta per le due metriche piu' recenti del progetto. Il risultato e' netto: `mean_and_std` a $lambda=2$ o $lambda=3$ domina ogni altra regola su ogni metrica di qualita' (zero sconfitte su tutti i confronti diretti, sia in variante normale che sbilanciata) - nessuna delle regole nuove basate su MCC/balanced accuracy si avvicina. Tra $lambda=2$ e $lambda=3$, pari merito sulla qualita': lo spareggio va sulla velocita', dove $lambda=3$ vince nettamente. *Scelta: `mean_and_std`, $lambda=3$.*

*Motore di ottimizzazione*: sette motori confrontati (barrier con e senza crossover, simplesso primale e duale a freddo con e senza focus numerico extra, e `warm_primal` con vero warm-start incrementale), a regola ormai fissa. Sulla qualita' i sette motori sono statisticamente indistinguibili (atteso: stesso problema quadratico, stessa soluzione se risolto correttamente) - la differenza e' tutta su velocita' e robustezza. `warm_primal` e la SVC lineare duale risultano appaiati come i piu' veloci; ma `warm_primal` non fallisce mai su nessun dataset, mentre la SVC duale fallisce ripetutamente su `german` (margine quasi separabile, il solutore SMO non converge). *Scelta: `warm_primal`.*

== Come siamo messi alla fine: la macchina tunata contro le baseline

Con regola e motore fissati, il confronto nested a piu' gradi contro le tre baseline viene ripetuto sulla macchina tunata - stesso protocollo, stessi fold, stesse baseline, cosi' che ogni differenza rispetto alla tabella della sezione precedente sia attribuibile solo al tuning.

#align(center)[
  #table(
    columns: 5,
    align: (left, left, left, left, right),
    [*dataset*], [*variante*], [*SVM tunata (miglior grado)*], [*miglior baseline*], [*scarto MCC*],
    [cancer], [normale], [grado 2: 0.910], [SVC_L @ grado 2: 0.948], [$-0.038$],
    [cancer], [sbilanciata], [grado 3: 0.929], [SVC_L @ grado 2: 0.948], [$-0.018$],
    [churn], [normale], [grado 4: 0.799], [SVC_A(x50) @ grado 3: 0.847], [$-0.048$],
    [churn], [sbilanciata], [grado 4: 0.751], [SVC_KT @ grado 3: 0.827], [$-0.076$],
    [german], [normale], [grado 2: 0.396], [SVC_L @ grado 2: 0.387], [$+0.009$],
    [german], [sbilanciata], [grado 2: 0.367], [SVC_L @ grado 2: 0.358], [$+0.009$],
    [ionosphere], [normale], [grado 2: 0.702], [SVC_KT @ grado 2: 0.788], [$-0.086$],
    [ionosphere], [sbilanciata], [grado 3: 0.692], [SVC_KT @ grado 2: 0.793], [$-0.102$],
    [sonar], [normale], [grado 2: 0.588], [SVC_KT @ grado 3: 0.736], [$-0.149$],
    [sonar], [sbilanciata], [grado 2: 0.617], [SVC_KT @ grado 3: 0.736], [$-0.119$],
  )
]

Il tuning non produce un miglioramento uniforme, ma un quadro piu' favorevole nel complesso: su `german` la SVM ora supera la miglior baseline in *entrambe* le varianti (non solo la sbilanciata come prima), lo scarto resta identico e positivo nelle due ($+0.009$). Su `cancer` e `ionosphere` lo scarto negativo si riduce sensibilmente (cancer sbilanciata: da $-0.041$ a $-0.018$; ionosphere normale: da $-0.146$ a $-0.086$). Su `churn` e `sonar` il quadro resta sostanzialmente invariato o lievemente peggiore (churn sbilanciata: da $-0.052$ a $-0.076$) - il tuning di regola e motore aiuta a scegliere meglio *quali* colonne selezionare e a fittarle in modo piu' affidabile, ma non compensa uno svantaggio strutturale quando la baseline (tipicamente `SVC_KT` a grado tre) ha semplicemente piu' informazione disponibile a quel grado.

La conclusione onesta di questo riordino: la selezione incrementale a kernel fisso, anche dopo aver scelto con rigore statistico ogni sua componente interna, resta in una posizione di svantaggio rispetto al miglior avversario a grado fisso sulla maggioranza dei dataset testati - `german` e' l'eccezione strutturale gia' nota dalle iterazioni 06/07, ora confermata su entrambe le varianti. Il resto del capitolo (regole aggiuntive come screening/rimozione colonne, e in prospettiva l'approssimazione via power iteration del gradiente per accelerare la ricerca a gradi piu' alti senza pagarne il costo combinatorio) resta aperto come sviluppo successivo.

= Accelerare la ricerca: power iteration sul gradiente

Il collo di bottiglia della column generation a kernel fisso e' strutturale: il pool di monomi candidati a grado $d$ cresce come $binom(n+d-1,d) = O(n^d)$, e a ogni round della ricerca il gradiente di *ogni* candidato va ricalcolato per trovare il migliore - il costo per round e' $O(m dot n^d)$, gia' a grado quattro diventa proibitivo su dataset con molte feature (`sonar`, 60 feature base, arriva a 595665 candidati a grado quattro).

L'idea, sviluppata algebricamente (si veda `prossima_iterazione.typ`), e' evitare del tutto la costruzione e scansione del pool completo: il gradiente di un monomio di grado due e' una forma quadratica $z^top X^top "diag"(w) X z$ nel senso che il suo valore per la coppia $(i,j)$ e' l'elemento $(i,j)$ della matrice $X^top "diag"(w) X$ - la sua direzione dominante si trova con una *power iteration* classica ($z <- X^top(w * (X z))$, una ventina di passi, costo $O(m dot n)$ per passo, mai $O(m dot n^2)$), generalizzata a grado $d$ contraendo il gradiente su $d-1$ assi ($z <- X^top(w * (X z)^(d-1))$, stesso costo per passo, cambia solo l'esponente). Le $K=ceil(sqrt(n))$ feature con la coordinata di $z$ piu' grande in valore assoluto formano una shortlist; solo le combinazioni costruite ESCLUSIVAMENTE da quella shortlist (AND, non OR - un bug di implementazione scoperto e corretto durante questa iterazione aveva inizialmente incluso un candidato se anche una sola delle sue $d$ feature era in shortlist, vanificando quasi del tutto il vantaggio a grado alto) vengono costruite e valutate per davvero, on demand, mai il pool intero: $binom(K+d-1,d) = O(K^d)$ candidati invece di $O(n^d)$.

#align(center)[
  #image("../img/36_power_iteration_speedup_qualita.svg", width: 100%)
]

Il guadagno di velocita' e' netto e cresce con il grado, esattamente come previsto dalla teoria: da $63.0$ volte (grado due, variante normale) fino a $42.5$ volte (grado quattro, variante sbilanciata), aggregato sui cinque dataset del capitolo. Il prezzo e' in qualita': l'MCC medio della power iteration resta sistematicamente sotto quello della scansione esaustiva a ogni grado e variante (es. grado quattro normale: $0.6905$ contro $0.7642$) - un divario che non si restringe al crescere del grado, segno che non e' un problema di assestamento iniziale ma un limite strutturale del metodo.

#align(center)[
  #image("../img/36_power_iteration_hitrate.svg", width: 70%)
]

Una diagnostica indipendente conferma direttamente l'origine del divario: quanto spesso la shortlist (unione sui fold) contiene davvero la coppia di feature con il gradiente piu' negativo in assoluto, misurato con un ground truth a scansione completa? Aggregato sui cinque dataset, solo il $17.9%$ delle volte - varia da un minimo del $12.6%$ su `sonar` (il dataset con piu' feature base, dove la shortlist a $K=sqrt(n)$ e' relativamente piu' stretta) a un massimo del $29.1%$ su `german`. La power iteration a un solo autovettore dominante, come dichiarato onestamente nella nota che la propone, da' una *direzione*, non l'argmin esatto: su matrici con piu' direzioni forti comparabili (autovalori vicini) l'autovettore dominante mescola feature provenienti da coppie diverse, perdendo sistematicamente candidati che una regola piu' ricca (rango superiore a uno, invece di un solo autovettore) probabilmente recupererebbe - lo sviluppo naturale successivo, non ancora tentato in questa iterazione.

In sintesi: la power iteration funziona esattamente come promette sul fronte della velocita' (l'argomento asintotico si conferma empiricamente, non solo sulla carta), ma non e' - allo stato attuale - un sostituto della scansione esaustiva a costo zero. E' un compromesso esplicito velocita'/qualita', utile quando il grado o il numero di feature rendono la scansione completa impraticabile, non ancora una tecnica da preferire di default a parita' di risorse.

== Dal rango uno al rango r: chiudere il divario di qualita'

La diagnostica precedente indica con chiarezza la causa del divario: un solo autovettore dominante ignora completamente le altre direzioni forti della matrice del gradiente. L'estensione naturale, gia' anticipata come sviluppo successivo, e' non fermarsi alla prima direzione: si mantiene un sottospazio di dimensione $r$ invece di un singolo vettore, ri-ortonormalizzato a ogni passo con una decomposizione QR (*block power iteration*, lo stesso principio usato per calcolare le prime $r$ componenti di una PCA invece della sola prima), e la shortlist diventa l'unione delle coordinate piu' grandi su ciascuna delle $r$ colonne. A grado tre e quattro il gradiente e' un tensore, non una matrice, e non esiste un analogo diretto della QR ortogonale; si ricorre alla *deflazione sequenziale* del tensor power method (si trova una direzione, la si sottrae dal tensore implicitamente, si ripete), un meccanismo euristico senza le stesse garanzie del caso a matrice ma verificato numericamente su dati sintetici prima dell'uso: senza deflazione le componenti successive collassano tutte sulla stessa direzione, con la deflazione si separano nettamente.

#align(center)[
  #image("../img/38_block_power_iteration_rango_r_grado2.svg", width: 100%)
]

A grado due l'hit-rate cresce in modo monotono e marcato con $r$: dal $24.8%$ del rango uno fino all'$80.2%$ a $r=5$ (aggregato sui cinque dataset). Sulla pipeline reale l'effetto si vede immediatamente sull'MCC: gia' a $r=2$ la qualita' pareggia o supera la scansione esaustiva su quattro dei cinque dataset, e a $r=3$ su tutti e cinque. Il prezzo e' che lo speedup si restringe rapidamente al crescere di $r$ - da $4.0$ volte a $r=1$ a poco piu' di $1$ volta gia' a $r=3$, fino a scendere sotto $1$ (la power iteration diventa piu' lenta della scansione esaustiva) a $r=4$ e $r=5$. La spiegazione e' diretta: su dataset con poche decine di feature base la shortlist unita su $r$ colonne satura rapidamente l'insieme delle feature disponibili, il metodo degenera verso la scansione completa (esattamente il limite dichiarato nella nota teorica) molto prima di raggiungere $r=n$, e il costo aggiuntivo della power iteration stessa smette di ripagarsi.

#align(center)[
  #image("../img/38_block_power_iteration_rango_r_grado34.svg", width: 100%)
]

A grado tre e quattro il quadro e' qualitativamente identico ma quantitativamente piu' netto, coerente con pool di candidati molto piu' grandi: il rango uno parte da un hit-rate assai piu' basso ($4.8%$ a grado tre, $2.3%$ a grado quattro - la direzione dominante singola copre una frazione ancora minore di uno spazio piu' ampio) ma la deflazione recupera comunque terreno in modo sostanziale ($53.5%$ e $40.3%$ a $r=5$, rispettivamente). Sulla pipeline lo speedup resta molto piu' alto ancora a $r$ non banale: a $r=1$ circa $24$ volte su entrambi i gradi (con un divario di qualita' reale, MCC $0.709$/$0.678$ contro $0.778$/$0.772$ del bare), ma gia' a $r=3$-$4$ l'MCC pareggia quasi il bare mantenendo comunque uno speedup di $1.3$-$2$ volte - a differenza del grado due, dove alla stessa qualita' lo speedup era gia' pressoche' azzerato. Il vantaggio pratico del rango $r$ cresce dunque con la dimensione del pool originale: piu' grande il pool, piu' a lungo conviene alzare $r$ prima che la shortlist saturi.

Il rango $r$ non elimina il compromesso velocita'/qualita' della power iteration, ma lo rende esplicito e controllabile: invece di un singolo punto fisso (il rango uno, veloce ma impreciso), offre una curva continua tra scansione quasi-esatta e scorciatoia aggressiva, con il punto pratico migliore che dipende dalla scala del problema - piccolo su pool gia' piccoli, piu' alto su pool grandi dove c'e' ancora margine prima della saturazione.

== Validazione nested del rango $r$ e sottospazio di Krylov

I confronti precedenti sulla power iteration usano un protocollo diretto (un solo $C$, nessuna selezione degli iperparametri sull'insieme di test), adatto a misurare velocita' e hit-rate ma non a produrre un confronto sincero con le baseline. La validazione conclusiva ripete quindi il protocollo della nested cross-validation ($K_"out" = 5$, $K_"in" = 5$) sostituendo la scansione esaustiva con la power iteration a blocco: per ogni fold esterno e per ciascuna delle due varianti (normale e sbilanciata) il valore di $C$ e' scelto su 13 candidati ($10^(-3)$ ... $10^3$) con lo stesso criterio di sopravvivenza e distanza usato dalle macchine precedenti, e le metriche sono riportate sul solo test esterno.

#align(center)[
  #image("../img/40_validazione_PI_kernel_fisso_pi_vs_kt.svg", width: 100%)
]

Rispetto alla SVC con trucco del kernel (`SVC_KT`) allo stesso grado, la differenza media di MCC sui cinque dataset e' favorevole alla power iteration a grado due ($+0.039$ nella variante normale, $+0.043$ nella sbilanciata; 15 fold esterni su 25 a favore), sfavorevole a grado tre ($-0.058$ e $-0.078$; 9 e 8 fold su 25 a favore) e prossima alla parita' a grado quattro ($+0.009$ e $+0.022$). Il quadro per dataset non e' uniforme: a grado due la power iteration migliora `cancer` ($+0.18$/$+0.22$), `german` ($+0.16$/$+0.12$) e `sonar` ($+0.10$), peggiora `churn` ($-0.18$/$-0.13$) e `ionosphere` ($-0.06$/$-0.09$); a grado tre e' peggiore sulla maggior parte dei dataset (`sonar` $-0.22$/$-0.20$, `churn` $-0.09$/$-0.12$). Sui dati di `cancer` a gradi due e quattro la stessa `SVC_KT` mostra valori di MCC molto bassi ($0.72$ e $0.60$ nella variante normale, contro $0.94$ della SVC primale nello stesso spazio): i grandi scarti positivi su questo dataset riflettono in parte la fragilita' della baseline, non solo la qualita' della power iteration. Il costo della selezione cresce rapidamente con il grado (somma sui 13 valori di $C$ fino a circa $6000$ secondi per fold a grado quattro su `sonar`), mentre il fit finale e' un singolo problema di ottimizzazione di frazioni di secondo.

Sul piano della qualita' il risultato della validazione sincera e' quindi piu' cauto di quello del protocollo diretto: il rango $r$ chiude il divario di hit-rate, ma a parita' di protocollo nested la power iteration non supera in modo sistematico la baseline a kernel fisso.

Il quadro completo dei riferimenti, sugli stessi fold esterni e con la stessa griglia di $C$, comprende oltre alla SVC con trucco del kernel anche la SVM con scansione esaustiva della sezione precedente, la SVC primale nello stesso spazio delle colonne scelte (`SVC_L`) e la SVC approssimata con sketch polinomiale (`SVC_A`). La tabella riporta l'MCC medio sul test esterno, mediato prima sui fold esterni e poi sui cinque dataset; per `SVC_A` sono indicati il moltiplicatore piu' piccolo e il piu' grande della griglia e il valore migliore, quest'ultimo scelto a posteriori guardando il test e quindi ottimistico.

#align(center)[
  #table(
    columns: 8,
    align: (left, left, right, right, right, right, right, right),
    [*variante*], [*grado*], [*SVM esaustiva*], [*SVM PI*], [*SVC_KT*], [*SVC_L*], [*SVC_A x1 / x50*], [*SVC_A migliore*],
    [normale], [2], [0.641], [0.651], [0.612], [0.648], [0.247 / 0.481], [0.483],
    [normale], [3], [0.619], [0.642], [0.700], [0.633], [0.395 / 0.632], [0.656],
    [normale], [4], [0.611], [0.579], [0.570], [0.605], [0.268 / 0.468], [0.468],
    [sbilanciata], [2], [0.636], [0.644], [0.601], [0.646], [0.263 / 0.458], [0.460],
    [sbilanciata], [3], [0.624], [0.622], [0.700], [0.633], [0.419 / 0.673], [0.687],
    [sbilanciata], [4], [0.562], [0.591], [0.568], [0.596], [0.273 / 0.447], [0.454],
  )
]

La power iteration a rango $r$ e la scansione esaustiva danno risultati equivalenti a ogni grado (differenze di MCC comprese tra $-0.032$ e $+0.029$, di segno alterno), coerentemente con la stima dell'hit-rate. La SVC primale sullo stesso insieme di colonne ottiene valori vicini a quelli della SVM, in genere leggermente superiori (differenza tra la SVC primale e la SVM compresa tra $-0.01$ e $+0.03$): la differenza rispetto alla SVC con trucco del kernel dipende quindi dalla scelta delle colonne e non dal motore di ottimizzazione del fit finale. La SVC con trucco del kernel prevale a grado tre ($0.700$ contro $0.62$-$0.64$), mentre a grado due e a grado quattro le tre macchine sono confrontabili. La SVC approssimata e' la baseline piu' debole a ogni grado ed e' molto sensibile al moltiplicatore.

Sul fronte del costo, il tempo di selezione (somma sulle 13 valori di $C$, media su dataset e fold) passa nella variante normale da $874$ a $300$ secondi a grado tre, con un modello di $70$ colonne contro $296$ e un MCC medio piu' alto di $0.023$, mentre a grado due i due metodi sono equivalenti ($16.0$ e $16.7$ secondi) e a grado quattro il guadagno e' modesto ($2936$ contro $2480$ secondi, fattore $1.18$): a questo grado numerosi task sono chiusi dal limite di tempo per task, per cui il tempo della power iteration e' sottostimato. Lo speedup misurato in questo protocollo e' dunque inferiore a quello del protocollo diretto della sezione precedente.

Come ulteriore tentativo di migliorare la shortlist, il rango $r$ e' stato confrontato con il sottospazio di Krylov: la ricerca della direzione dominante mediante l'iterazione di Lanczos con piena ri-ortogonalizzazione, a parita' di budget di prodotti matrice-vettore $m = r s$.

#align(center)[
  #image("../img/41_lanczos_krylov_lanczos_vs_pi_grado2.svg", width: 100%)
]

Sui cinque dataset (18 task per variante, protocollo diretto) la differenza media di MCC tra Lanczos e power iteration e' compresa tra $-0.0065$ e $+0.0028$ nelle otto configurazioni provate ($r in {3,4}$, $m$ da $6$ a $80$), senza vittorie sistematiche (ad esempio $37$ contro $35$ a $r = 3$, $m = 6$; $22$ contro $33$ a $r = 3$, $m = 30$) e con tempo totale a parita' di budget indistinguibile (rapporto tra $0.94$ e $1.06$): il tempo della ricerca della shortlist e' dell'ordine dei centesimi di secondo, trascurabile rispetto ai problemi di ottimizzazione risolti a ogni round. I pool di questi dataset sono troppo piccoli perche' un metodo a convergenza piu' rapida possa fare la differenza: quando $m$ raggiunge il numero di feature di base la ricerca di Krylov e' esatta, e la power iteration a blocco converge comunque agli stessi sottospazi dominanti. Il sottospazio di Krylov non aggiunge quindi valore a questa scala, e il rango $r$ della power iteration a blocco resta la variante adottata.

== Il criterio di stop a grado tre: la patience

A grado tre la power iteration selezionava molte colonne (fino a $175$ su `sonar`, che ha $208$ righe) e, nella validazione nested, restava alla pari della scansione completa a grado fisso e sotto la SVC con trucco del kernel. Poiche' la shortlist non e' il fattore limitante, si e' isolato un solo cambiamento, il criterio di stop: la *patience*, cioe' fermare la selezione dopo $P$ round consecutivi in cui l'MCC di validazione interna non migliora e restituire il modello del miglior round. Tutto il resto (fold, regola, rango, griglia di $C$, limiti di tempo) e' identico alla validazione precedente. Poiche' la traiettoria di selezione non dipende dalla patience, una sola ricerca per fold, variante e $C$ e' sufficiente: il taglio per ogni $P in {1, 2, 3, 5, 8, 13, 21, 34, 55}$ e' ricostruito a posteriori, e la coppia $(C, P)$ e' scelta sui soli fold interni con lo stesso criterio di sopravvivenza usato altrove. Sul server la ricerca senza patience riproduce le colonne selezionate della validazione precedente in tutti i casi.

#align(center)[
  #image("../img/42_patience_grado3_mcc.svg", width: 100%)
]

Con la patience l'MCC medio sui cinque dataset sale da $0.643$ a $0.663$ nella variante normale e da $0.623$ a $0.665$ nella sbilanciata, e il divario con la SVC con trucco del kernel scende da $-0.057$ e $-0.077$ a circa $-0.035$ in entrambe. Il miglioramento e' concentrato: su `german` l'MCC passa da $0.249$ a $0.376$ (normale) e da $0.287$ a $0.379$ (sbilanciata), superando la SVC con trucco del kernel ($0.318$ e $0.320$), con $2$-$18$ colonne selezionate invece di oltre $120$; su `cancer` e `ionosphere` sbilanciata il guadagno e' di $0.03$ e $0.095$; su `churn` la patience non cambia il risultato. Su `sonar` il guadagno e' nullo o negativo con la scelta congiunta di $(C, P)$, e la SVC con trucco del kernel resta molto avanti ($0.74$ contro $0.53$). Complessivamente la power iteration con patience supera la SVC con trucco del kernel su tre dataset su cinque (`cancer`, `german`, `ionosphere`), ma non su `churn` e `sonar`.

#align(center)[
  #image("../img/42_patience_grado3_curva_P.svg", width: 100%)
]

La curva dell'MCC in funzione di $P$ (con $P$ fissato, quindi da leggere come andamento e non come risultato, dato che il valore migliore sarebbe scelto guardando il test) mostra un effetto positivo per $P$ da $1$ a $21$, con massimo per $P$ tra $2$ e $8$, che si attenua per $P >= 34$, quando la patience scatta di rado. Il risultato e' cauto: con cinque fold esterni e cinque dataset, e un rumore di $0.01$-$0.02$ di MCC dovuto alla scelta del vincitore per tempo di calcolo, la patience va presentata come un rimedio al sovradattamento della selezione incrementale a grado tre, non come la chiusura del confronto con la SVC con trucco del kernel.

== Un dataset ad alta dimensione: Lanczos e power iteration su Parkinson

I confronti precedenti tra sottospazio di Krylov e power iteration a blocco sono stati condotti su dataset con al piu' 60 feature base, dove la ricerca di Krylov e' gia' esatta con pochi prodotti matrice-vettore e la power iteration converge comunque agli stessi sottospazi. Per verificare se il quadro cambi quando le feature base sono molte, il confronto e' stato ripetuto con il protocollo nested ($K_"out" = 5$, $K_"in" = 5$, 13 valori di $C$, varianti normale e sbilanciata) sul dataset Parkinson speech (UCI): 756 righe, $752$ feature continue e due classi (564 e 192 esempi). Il dataset presenta tre registrazioni per paziente, ma i fold non sono costruiti per paziente, per cui le registrazioni dello stesso soggetto possono cadere in fold diversi: i valori assoluti di MCC sono quindi da intendersi come ottimistici, mentre il confronto tra metodi, condotto a parita' di fold, resta valido. Altri dataset candidati sono stati scartati: Madelon ha $500$ feature ma una SVC lineare, polinomiale di grado due e RBF ottengono MCC compreso tra $0.54$ e $0.57$ (poco piu' che casuale), mentre Musk v2 contiene $6598$ righe ricavate da soli $102$ molecole (i fold non sarebbero indipendenti).

Con $752$ feature base il pool dei candidati a grado due contiene $283128$ monomi. Sono state confrontate quattro configurazioni a rango $r = 3$, a coppie di pari budget di prodotti matrice-vettore: la power iteration con $s = 20$ passi contro Lanczos con $m = 60$ (60 prodotti), e la power iteration con $s = 5$ contro Lanczos con $m = 15$ (15 prodotti), insieme alla SVC con trucco del kernel a grado due come baseline. Per contenere il costo, la selezione incrementale e' stata arrestata a $60$ colonne per ciascun task.

#align(center)[
  #image("../img/43_lanczos_alte_feature_mcc_test_esterno.svg", width: 100%)
]

Sul test esterno le differenze sono contenute nella variabilita' tra fold. Nella variante normale l'MCC medio e' $0.637$ per la power iteration con $s = 5$, $0.625$ per Lanczos con $m = 15$, $0.612$ per Lanczos con $m = 60$ e per la SVC con trucco del kernel, $0.596$ per la power iteration con $s = 20$; nella sbilanciata $0.639$, $0.633$ ($m = 60$), $0.601$ ($m = 15$) e $0.591$ ($s = 20$), contro $0.612$ della baseline, con deviazioni standard sui cinque fold esterni comprese tra $0.04$ e $0.11$. A parita' di budget la differenza media di MCC tra Lanczos e power iteration ha segno diverso a seconda della coppia e della variante (da $-0.038$ a $+0.042$) e le vittorie fold per fold sono quasi equamente divise: con cinque fold accoppiati il test di Wilcoxon esatto non puo' scendere sotto $p = 0.0625$, per cui non e' possibile dichiarare alcuna differenza significativa. Anche il confronto con la SVC con trucco del kernel non separa i metodi (differenze medie tra $-0.020$ e $+0.027$).

#align(center)[
  #image("../img/43_lanczos_alte_feature_diagnostiche_shortlist.svg", width: 100%)
]

La differenza tra i due metodi si vede invece nella qualita' della shortlist. Misurata con la diagnostica esatta su tutti i round di tutti i task, la power iteration con $s = 20$ ha un hit-rate medio di $0.82$ (angolo principale massimo, in termini di seno, pari a $0.29$) e con $s = 5$ di $0.56$ (seno $0.72$); Lanczos con $m = 60$ e' esatto ($1.00$, seno $3 dot 10^(-8)$) e con soli $m = 15$ prodotti raggiunge $0.99$ (seno mediano $0.0065$). Con un quarto dei prodotti matrice-vettore, Lanczos ottiene dunque una shortlist migliore di quella della power iteration con $s = 20$: e' la conferma sperimentale del vantaggio atteso alle alte dimensioni, assente nei dataset piccoli.

#align(center)[
  #image("../img/43_lanczos_alte_feature_traiettorie_mcc_interno.svg", width: 100%)
]

Una shortlist piu' esatta non produce pero' modelli migliori. Le sequenze di colonne scelte da Lanczos e dalla power iteration divergono presto (il prefisso comune e' in media di $2.7$ colonne a $m = 60$, l'insieme delle $60$ colonne ha indice di Jaccard $0.35$ e solo il $23%$ dei task produce la stessa sequenza), ma la traiettoria dell'MCC di validazione interna in funzione del numero di colonne e' praticamente sovrapposta per tutti i metodi: molte colonne diverse sono equivalenti per la qualita' del modello. Anche il costo non offre un vantaggio pratico: la ricerca della shortlist richiede in media $1.4$-$7.6$ secondi per task (Lanczos e' piu' rapido a pari budget: $5.2$ contro $7.6$ secondi a $60$ prodotti), ma un task dura in media circa $500$ secondi, dominati dalla soluzione del problema di ottimizzazione a ogni round e dal calcolo esatto del gradiente sui candidati della shortlist; la ricerca pesa quindi tra lo $0.3%$ e l'$1.6%$ del tempo.

Due osservazioni condizionano la lettura del risultato. La prima riguarda la baseline: la SVC con trucco del kernel ha lo stesso MCC per tutti i valori di $C$ della griglia e per entrambe le varianti, perche' il problema e' linearmente separabile nello spazio quadratico (283128 dimensioni contro 604 righe di addestramento) e con la scala del kernel (diagonale media $1.8 dot 10^6$) nessun moltiplicatore duale raggiunge il bordo $C = 10^(-3)$: la macchina si comporta da margine rigido e va letta come un singolo punto, non come una macchina con iperparametri ottimizzati. La seconda riguarda il tetto di $60$ colonne, che e' stato raggiunto nel $62$-$65%$ dei task e limita la selezione mentre il modello sta ancora migliorando: l'MCC di validazione interna medio cresce da $0.54$ senza colonne a circa $0.88$ al sessantesimo round, guadagnando ancora in media $0.016$-$0.028$ nelle ultime dieci colonne. L'MCC interno ($0.88$) e' molto piu' alto di quello sul test esterno ($0.60$-$0.64$), segno del forte bias di selezione tra $283128$ candidati e $752$ feature. Il test esterno di questo confronto non comprende inoltre le altre baseline delle validazioni precedenti (SVC primale nello stesso spazio, SVC approssimata, SVM a scansione esaustiva), che sono da aggiungere per completare il quadro.

In sintesi, su un dataset con $752$ feature base Lanczos ottiene una shortlist molto piu' accurata della power iteration, con meno prodotti matrice-vettore e a costo inferiore, ma senza alcun effetto misurabile sulla qualita' del modello finale. Il risultato della sezione precedente sul sottospazio di Krylov non viene quindi smentito dall'estensione a dimensioni piu' alte: la shortlist esatta non e' necessaria, e la power iteration a blocco con pochi passi e' sufficiente.

Sulla base di questi risultati la tecnica adottata per la ricerca della shortlist e' la power iteration a blocco di rango $r$, con $s = 5$ passi: tra le configurazioni provate e' quella con il costo di ricerca piu' basso e con gli MCC medi piu' alti sul test esterno ($0.637$-$0.650$ nella variante normale a kernel fisso e variabile), senza differenze distinguibili dal rumore rispetto a $s = 20$ e a Lanczos. La scelta di $s = 5$ si basa su un solo dataset ad alta dimensione e non e' stata verificata sui dataset a poche feature con lo stesso protocollo, dove la shortlist e' comunque quasi sempre esatta.
