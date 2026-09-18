#set page(margin: 1.5cm)
#set text(size: 11pt)

= Iterazione 32: feature agglomeration a inizio pipeline

Stessa posizione strutturale della PCA (23): pre-processing isolato sopra a meta_exhaustive puro, nessuna altra leva attiva. Obiettivo: capire se il clustering gerarchico delle feature base (`sklearn.cluster.FeatureAgglomeration`, linkage Ward) è un'alternativa migliore alla PCA, che non ha portato beneficio netto nell'assemblaggio (28). Due varianti: `agglomeration` (vanilla) e `agglomeration_weighted` (feature pesate per $|"corr"("feature", "label")|$ prima del clustering, stessa idea di `pca_weighted`). Griglia $k$: enumerazione diretta da 1 a $n_"base"-1$ (12 su churn, 14 su orange).

== Risultati per cella

#table(
  columns: 5,
  align: center + horizon,
  stroke: 0.5pt,
  table.header([*dataset*], [*variante*], [*miglior combo*], [*MCC*], [*tempo (s)*]),
  [churn], [normale], [agglomeration\_weighted @ k12], [0.7484], [1229.4],
  [churn], [sbilanciata], [agglomeration\_weighted @ k12], [0.8248], [2404.5],
  [orange], [normale], [agglomeration\_weighted @ k3], [0.3312], [26.1],
  [orange], [sbilanciata], [agglomeration\_weighted @ k3], [0.4631], [7.7],
)

Prima cosa che salta all'occhio: su `churn` il $k$ migliore è *12*, cioè $n_"base"-1$ - il massimo possibile della griglia. Significa che l'aggregazione vera e propria (fondere più feature in un cluster) non aiuta affatto su questo dataset: il punto migliore è quello che aggrega SOLO UNA coppia di feature su tredici, lasciando tutte le altre isolate. Su `orange` invece il quadro è opposto: il migliore è $k=3$ su 15 feature base, un'aggregazione molto aggressiva che comunque tiene (anche se non vince contro PCA, vedi sotto).

`agglomeration_weighted` batte `agglomeration` vanilla quasi ovunque (11/12 valori di $k$ su churn normale, 11/12 su sbilanciata, 12/14 su entrambe le varianti di orange) - stessa dinamica già vista tra `pca` e `pca_weighted`, pesare le feature per correlazione con il target prima della riduzione aiuta sistematicamente.

Contro meta_exhaustive: quasi mai in vantaggio in termini di qualità pura (0/24 su churn in entrambe le varianti, 0/28 su orange normale, solo 2/28 su orange sbilanciata) - qui la leva vince (se vince) sul tempo, non sulla qualità assoluta, esattamente come la PCA.

== Confronto diretto con PCA (23)

#table(
  columns: 5,
  align: center + horizon,
  stroke: 0.5pt,
  table.header([*dataset*], [*variante*], [*agglomeration (best)*], [*PCA (best)*], [*vince*]),
  [churn], [normale], [0.7484 (t=1229s)], [0.7685 (t=199s)], [PCA],
  [churn], [sbilanciata], [0.8248 (t=2405s)], [0.6995 (t=129s)], [AGG],
  [orange], [normale], [0.3312 (t=26s)], [0.4033 (t=50s)], [PCA],
  [orange], [sbilanciata], [0.4631 (t=8s)], [0.4898 (t=26s)], [PCA],
)

PCA vince 3 celle su 4, agglomeration vince solo su churn/sbilanciata (nettamente: +0.125 MCC) ma è anche l'unica cella dove agglomeration è drammaticamente più lenta della PCA (2405s contro 129s, quasi 19x). Guardando le medie sulle 4 celle (stesso metodo usato per tutte le righe "solo\_X" della tabella macchine):

- MCC medio: agglomeration 0.5919, PCA 0.5903 - praticamente pari, differenza nel rumore.
- Tempo medio: agglomeration 917s, PCA 101s - agglomeration è *~9x più lenta in media*.

Il motivo del tempo alto: sulle due celle di churn il $k$ migliore è 12 (aggregazione minima), quindi il pool di feature che entra nell'espansione quadratica resta quasi alla dimensione originale - non ottieni il beneficio computazionale che ci si aspetterebbe da una riduzione dimensionale, perché qui la riduzione non sta davvero riducendo nulla di significativo.

== Conclusione

Stesso verdetto della PCA, se non leggermente peggiore: qualità media sostanzialmente identica, ma costo medio quasi un ordine di grandezza più alto, guidato dai casi in cui il $k$ migliore coincide con "quasi nessuna riduzione" (churn). Non emerge un'alternativa chiaramente migliore alla PCA - entrambe soffrono dello stesso problema di fondo (nessun beneficio netto quando combinate con un motore che già seleziona le feature in modo mirato, screening+filtro+stopping fanno già il lavoro utile).

*Raccomandazione*: scartare, come la PCA. Non portarla avanti come leva di pre-processing per la macchina finale (33) - il pre-processing a monte, in entrambe le forme testate finora (PCA e agglomeration), non paga il suo costo computazionale contro il beneficio di qualità che offre.
