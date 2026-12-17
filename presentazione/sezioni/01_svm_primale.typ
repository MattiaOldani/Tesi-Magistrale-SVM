#import "@preview/touying:0.7.3": *
#import "@preview/fletcher:0.5.8" as fletcher: edge, node
#import "@preview/cetz:0.4.2"

#let diagramma = touying-reducer.with(reduce: fletcher.diagram, cover: fletcher.hide)
#let blu = rgb(0, 51, 102)
#let verde = rgb(20, 185, 120)
#let rosso = rgb(190, 60, 55)
#let grigio = luma(150)

= SVM primale incrementale

== Classificazione binaria

#let colonne = (3em, 3.5em, 2.5em, 3.5em, 2em)

#let dataset = table(
  columns: colonne,
  rows: 2em,
  align: center + horizon,
  stroke: blu + 1pt,
  fill: (x, y) => if y == 0 { blu } else if x == 4 and y == 1 { verde } else if x == 4 and y == 3 { rosso },
  ..([], $f_1$, $dots.c$, $f_m$, $y$).map(c => text(fill: white)[*#c*]),
  $x_1$, $0.17$, $dots.c$, $0.19$, [],
  $dots.v$, $dots.v$, $dots.down$, $dots.v$, $dots.v$,
  $x_n$, $0.23$, $dots.c$, $4.20$, [],
)

#let nuovo = table(
  columns: colonne,
  rows: 2em,
  align: center + horizon,
  stroke: blu + 1pt,
  fill: (x, _) => if x == 4 { grigio.lighten(60%) },
  $x$, $0.13$, $dots.c$, $0.15$, text(fill: grigio)[*?*],
)

// Il nodo ha dimensione nulla nel punto medio del lato sinistro, così la freccia punta lì.
#let classe(colore) = box(width: 0pt, height: 0pt, place(left + horizon, dx: 0.15em, box(
  width: 1.5em,
  height: 1.5em,
  fill: colore,
)))

#align(center + horizon, diagramma(
  spacing: (3em, 2em),
  node-stroke: 1.5pt,
  edge-stroke: 1.5pt,
  pause,
  node((0, 0), dataset, shape: rect, stroke: none, inset: 0pt),

  pause,

  node((1, 1), text(fill: white, size: 1.3em)[*SVM*], shape: circle, fill: blu, stroke: none, inset: 1em, name: <svm>),

  pause,

  edge((0, 0), (1, 0), "-|>"),
  node((1, 0), text(fill: white)[*Training*], fill: blu, stroke: none, corner-radius: 6pt, inset: 0.8em),
  edge((1, 0), (1, 1), "-|>"),

  pause,

  node((0, 1), nuovo, shape: rect, stroke: none, inset: 0pt),
  edge((0, 1), (1, 1), "-|>"),

  pause,

  // Quadrati simmetrici rispetto al centro della SVM (in fletcher la y fisica cresce verso l'alto).
  node((rel: (105pt, 32pt), to: <svm>), classe(verde), stroke: none, inset: 0pt, name: <positiva>),
  node((rel: (105pt, -32pt), to: <svm>), classe(rosso), stroke: none, inset: 0pt, name: <negativa>),
  edge(<svm>, <positiva>, "-|>"),
  edge(<svm>, <negativa>, "-|>"),
))

== Intuizione geometrica

#let grafico(passo) = cetz.canvas(length: 1.2cm, {
  import cetz.draw: *

  let pos(p) = circle(p, radius: 0.13, fill: verde, stroke: none)
  let neg(p) = rect((p.at(0) - 0.12, p.at(1) - 0.12), (p.at(0) + 0.12, p.at(1) + 0.12), fill: rosso, stroke: none)

  line((0, 0), (6.4, 0), mark: (end: "stealth"), stroke: 1pt)
  line((0, 0), (0, 6.4), mark: (end: "stealth"), stroke: 1pt)
  content((6.55, 0), $f_1$, anchor: "west")
  content((0, 6.55), $f_2$, anchor: "south")

  // Verdi sopra la retta x + y = 4.8 e fuori dalla curva di raggio 3.95, rossi sotto e dentro.
  for p in (
    (3.5, 3.5),
    (4.5, 2.5),
    (3, 4),
    (4.7, 4.3),
    (4, 4.8),
    (2.5, 4.5),
    (5, 2),
    (2.3, 3.7),
    (3.7, 2.1),
    (3, 3.1),
  ) { pos(p) }
  for p in (
    (1, 1),
    (2, 1),
    (0.8, 2.2),
    (1.5, 0.5),
    (2.9, 0.9),
    (0.5, 1.5),
    (2, 1.9),
    (1.6, 2.5),
    (0.6, 3.2),
    (3.3, 0.5),
  ) {
    neg(p)
  }

  if passo == 2 or passo == 3 {
    line((0, 4.8), (4.8, 0), stroke: blu + 2pt)
  }

  // Punto incognito, quadrato grigio come i rossi: unico errore della retta (cade dalla parte dei verdi), la curva lo classifica rosso.
  if passo >= 3 {
    rect((2.48, 2.48), (2.72, 2.72), fill: luma(150), stroke: none)
  }

  if passo == 4 {
    arc((3.95, 0), start: 0deg, stop: 90deg, radius: 3.95, stroke: black + 2pt)
  }
})

#align(center + horizon)[#only(1, hide(grafico(1)))#for k in range(1, 5) { only(k + 1, grafico(k)) }]

== Modello soft margin

#let cella(lato, it) = align(lato, math.equation(block: false, math.display(it.body)))
#let pl(it) = uncover("2-", cella(right, it))
#let p(it) = uncover("2-", cella(left, it))
#let dl(it) = uncover("3-", cella(right, it))
#let d(it) = uncover("3-", cella(left, it))
#let obiettivo(termine) = cella(left, $ sum_i alpha_i - 1/2 sum_(i, j) alpha_i alpha_j y_i y_j #termine $)

#align(center + horizon, grid(
  columns: 5,
  column-gutter: (0.6em, 4em, 0.6em),
  row-gutter: 1.2em,
  align: (right + horizon, left + horizon, center, right + horizon, left + horizon),
  grid.cell(colspan: 2, align: center, uncover("2-")[*Primale*]),
  [],
  grid.cell(colspan: 2, align: center, uncover("3-")[*Duale*]),
  pl($ min_(w, b, xi) $), p($ 1/2 norm(w)^2 + C sum_i xi_i $),
  [],
  dl($ max_alpha $),
  // La versione nascosta più larga tiene fisso lo spazio; le due varianti ci si sovrappongono.
  box[#hide(obiettivo[$K(x_i, x_j)$])#place(left + horizon, only(3, obiettivo(text(fill: rosso)[$x_i^T x_j$])))#place(
      left + horizon,
      only("4-", obiettivo(text(fill: verde)[$K(x_i, x_j)$])),
    )],
  pl($ "s.t." $), p($ y_i (w^T x_i + b) >= 1 - xi_i $),
  [],
  dl($ "s.t." $), d($ sum_i alpha_i y_i = 0 $),
  [], p($ xi_i >= 0 $),
  [],
  [], d($ 0 <= alpha_i <= C $),
))

== Obiettivo della tesi

#let blocco(colore, body) = block(
  width: 100%,
  fill: colore.lighten(75%),
  radius: 6pt,
  inset: 0.6em,
  align(center + horizon, body),
)

#align(center + horizon, grid(
  columns: (1fr, 1fr),
  column-gutter: 3em,
  row-gutter: 0.6em,
  align: center + horizon,
  uncover("2-")[*Approccio standard*], uncover("2-")[*Il nostro approccio*],
  uncover("3-", blocco(verde)[*Spazio duale*]), uncover("6-", blocco(verde)[*Spazio primale*]),
  uncover("4-", blocco(rosso)[*Kernel fisso nel training*]),
  uncover("7-", blocco(verde)[*Kernel espanso iterativamente*]),

  uncover("5-", blocco(rosso)[*Mappa implicita*]), uncover("8-", blocco(verde)[*Mappa esplicita*]),
  [], uncover("9-", blocco(rosso)[*Numero combinatorio di variabili* $ N = binom(m + d - 1, d) $]),
))
