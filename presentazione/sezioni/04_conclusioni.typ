#import "@preview/touying:0.7.3": *

#let verde = rgb(20, 185, 120)
#let giallo = rgb(240, 190, 40)

#let blocco(colore, titolo, corpo) = block(
  width: 100%,
  height: 3.6em,
  fill: colore.lighten(if colore == giallo { 60% } else { 75% }),
  radius: 6pt,
  inset: 0.6em,
  align(center + horizon)[*#titolo* #if corpo != [] [\ #corpo]],
)

// Blocchi in due colonne, uno per click a partire dalla slide vuota; se sono dispari l'ultimo va al centro,
// oppure il primo occupa tutta la riga con primo-largo.
#let griglia(primo-largo: false, ..blocchi) = {
  let b = blocchi.pos().enumerate().map(((i, b)) => uncover(str(i + 2) + "-", b))
  if primo-largo {
    b.first() = grid.cell(colspan: 2, b.first())
  } else if calc.odd(b.len()) {
    b.last() = grid.cell(colspan: 2, box(width: 50% - 0.6em, b.last()))
  }
  align(center + horizon, text(size: 0.9em, grid(
    columns: (1fr, 1fr),
    column-gutter: 1.2em,
    row-gutter: 0.8em,
    ..b,
  )))
}

= Conclusioni

== Conclusioni

#griglia(
  primo-largo: true,
  blocco(verde)[Poche colonne][Il kernel completo non serve],
  blocco(verde)[Mappa esplicita][Qualità pari o superiore alla SVC],
  blocco(verde)[RBF esplicito][Da kernel infinito a mappa finita],
  blocco(giallo)[Tempo][Il duale resta più veloce],
  blocco(giallo)[Costo del solver][Gurobi più lento di LIBSVM],
)

== Sviluppi futuri

#griglia(
  blocco(verde)[Vincoli sulle colonne][Attributi sensibili e budget di colonne],
  blocco(verde)[Solver dedicato][Più veloce e con warm start nativo],
  blocco(verde)[Nuovi algoritmi di selezione dei candidati al posto del gradiente][],
)
