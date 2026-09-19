#set page(paper: "a4", flipped: true, margin: 1.5cm)
#set par(justify: true)
#set text(size: 12pt)

#let col-baseline = rgb("#ff0000").lighten(75%)
#let col-solo = rgb("#ff7700").lighten(75%)
#let col-macchina = rgb("#ffff00").lighten(75%)
#let col-definitiva = rgb("#00ff00").lighten(75%)

#let row(color, ..cells) = cells.pos().map(c => table.cell(fill: color)[#c])

= Tabella riassuntiva macchine (linea meta-kernel)
\

#table(
  columns: 10,
  align: center + horizon,
  stroke: 0.5pt,
  table.header(
    [*Macchina*],
    [*PCA/AGG*],
    [*Pre screening*],
    [*Stop/Beam*],
    [*Filtro*],
    [*Rimozione colonne*],
    [*MCC*],
    [*Accuracy*],
    [*Tempo*],
    [*Note*],
  ),

  ..row(
    col-baseline,
    [*meta_exhaustive*],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [0.6307],
    [0.9012],
    [90 min],
    [Enumerazione esaustiva del pool di colonne ad ogni round, limiti sul grado altrimenti esplosione.],
  ),

  ..row(
    col-solo,
    [*solo_PCA*],
    [#emoji.checkmark.box],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [0.5903],
    [0.8917],
    [101 s],
    [Testati PCA classico e PCA pesato: risultati che dipendono dal dataset. Speed-up generale 25x-153x.],
  ),

  ..row(
    col-solo,
    [*solo_AGG*],
    [#emoji.checkmark.box],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [0.5919],
    [0.8974],
    [917 s],
    [Clustering gerarchico Ward, variante pesata sempre migliore. Come PCA ma 9x più lento.],
  ),

  ..row(
    col-solo,
    [*solo_screening*],
    [#emoji.crossmark],
    [#emoji.checkmark.box],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [0.6499],
    [0.9109],
    [449 s],
    [Regola "correlation" domina, percentile migliore dipende dal dataset. Speed-up generale 3.6x-38.9x.],
  ),

  ..row(
    col-solo,
    [*solo_stopping*],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.checkmark.box],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [0.6466],
    [0.9068],
    [579 s],
    [Criterio "patience" (Fibonacci) domina. Speed-up generale 6x-30x.],
  ),

  ..row(
    col-solo,
    [*solo_beam*],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.checkmark.box],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [0.6479],
    [0.9101],
    [366 s],
    [Risultati che variano molto, bene e male.],
  ),

  ..row(
    col-solo,
    [*solo_rimozione*],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.checkmark.box],
    [0.5988],
    [0.8962],
    [1913 s],
    [Metodo "fine_fase" vince per consistenza ed è di fatto filtro+rimozione, ma perde comunque contro il filtro da solo. Metodo "dopo_colonna" va bene. Metodo "fine_run" quasi sempre peggiore/degenere.],
  ),

  ..row(
    col-solo,
    [*solo_filtro*],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.crossmark],
    [#emoji.checkmark.box],
    [#emoji.crossmark],
    [0.6348],
    [0.9030],
    [911 s],
    [Migliore: $tau=0.30$/$0.20$ su "churn", $tau approx 0.40$ su "orange", quindi soglia centrale. Costo poco prevedibile.],
  ),

  ..row(
    col-macchina,
    [*screening_filtro* (sf)],
    [#emoji.crossmark],
    [#emoji.checkmark.box],
    [#emoji.crossmark],
    [#emoji.checkmark.box],
    [#emoji.crossmark],
    [0.6733],
    [0.9164],
    [44 min],
    [Tempo enorme perché su un dataset la combinazione migliore è tremendamente lenta, altrimenti speed-up molto alto.],
  ),

  ..row(
    col-macchina,
    [*sf_PCA* (sfp)],
    [#emoji.checkmark.box],
    [#emoji.checkmark.box],
    [#emoji.crossmark],
    [#emoji.checkmark.box],
    [#emoji.crossmark],
    [0.5575],
    [0.8809],
    [6.7 min],
    [PCA_weighted riduce più di PCA normale. Sempre pari/peggio di sf. PCA classico degenere (MCC=0) su orange normale.],
  ),

  ..row(
    col-definitiva,
    [*sf_stopping* (sfs)],
    [#emoji.crossmark],
    [#emoji.checkmark.box],
    [#emoji.checkmark.box],
    [#emoji.checkmark.box],
    [#emoji.crossmark],
    [0.6663],
    [0.9143],
    [13.6 min],
    [Con patience ${21,34,55}$ abbiamo speed-up 4.8x-8x.],
  ),

  ..row(
    col-macchina,
    [*sf_beam* (sfb)],
    [#emoji.crossmark],
    [#emoji.checkmark.box],
    [#emoji.checkmark.box],
    [#emoji.checkmark.box],
    [#emoji.crossmark],
    [0.6629],
    [0.9143],
    [6.5 min],
    [Rapido ma non sicuro come patience.],
  ),

  ..row(
    col-macchina,
    [*sfs_rimozione* (sfsr)],
    [#emoji.crossmark],
    [#emoji.checkmark.box],
    [#emoji.checkmark.box],
    [#emoji.checkmark.box],
    [#emoji.checkmark.box],
    [N.D.],
    [N.D.],
    [N.D.],
    [Costo eccessivo, nessun beneficio di qualità nemmeno nell'assetto più permissivo.],
  ),

  ..row(
    col-definitiva,
    [*sfs_no_limits* (sfsnl)],
    [#emoji.crossmark],
    [#emoji.checkmark.box],
    [#emoji.checkmark.box],
    [#emoji.checkmark.box],
    [#emoji.crossmark],
    [0.6667],
    [0.9127],
    [22.2 min],
    [Cap di grado rimosso quindi più lenta di sfs ma 4x più rapida di meta_exh.],
  ),
)
