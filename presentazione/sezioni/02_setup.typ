#import "@preview/touying:0.7.3": *

#let blu = rgb(0, 51, 102)

= Setup sperimentale

== Dataset

#align(center + horizon, table(
  columns: 4,
  inset: (x: 1.2em, y: 0.55em),
  align: center + horizon,
  stroke: (x, y) => (
    left: (if x > 0 and y == 0 { white } else { blu }) + 1.5pt,
    right: if x == 3 { blu + 1.5pt },
    top: if y >= 2 { blu.lighten(50%) + 0.8pt },
    bottom: if y == 6 { blu + 1.5pt },
  ),
  fill: (_, y) => if y == 0 { blu } else if calc.even(y) { blu.lighten(90%) },
  table.header(
    text(fill: white)[*Dataset*],
    text(fill: white)[*Righe*],
    text(fill: white)[*Feature*],
    text(fill: white)[*Classi $-1$ / $+1$*],
  ),
  [`cancer`], [$569$], [$30$], [$212$ / $357$],
  [`churn`], [$3150$], [$13$], [$2655$ / $495$],
  [`german`], [$1000$], [$24$], [$700$ / $300$],
  [`ionosphere`], [$351$], [$34$], [$126$ / $225$],
  [`orange`], [$3333$], [$15$], [$2850$ / $483$],
  [`sonar`], [$208$], [$60$], [$111$ / $97$],
))

== Protocollo di valutazione

#let blocco(titolo, corpo) = block(
  width: 100%,
  height: 3.6em,
  fill: blu.lighten(85%),
  radius: 6pt,
  inset: 0.6em,
  align(center + horizon)[*#titolo* \ #corpo],
)

#align(center + horizon, grid(
  columns: (1fr, 1fr),
  column-gutter: 1.2em,
  row-gutter: 0.8em,
  uncover("2-", blocco[Nested K-fold][$5$ fold esterni $times$ $5$ fold interni]),
  uncover("3-", blocco[Metrica principale][MCC]),

  uncover("4-", blocco[Solver utilizzato][Gurobi]), uncover("5-", blocco[Metro di confronto][Scikit-learn: SVC_KT]),
))
