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

Tutti e cinque i dataset sono problemi di classificazione binaria, scelti per coprire situazioni diverse (bilanciamento delle classi, numero di feature rispetto al numero di punti) su cui confrontare SVM incrementale e SVC di riferimento nelle sezioni seguenti.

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
