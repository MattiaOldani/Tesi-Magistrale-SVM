#import "@preview/touying:0.7.3": *
#import "@preview/fletcher:0.5.8" as fletcher: edge, node
#import "@preview/cetz:0.4.2"

#let diagramma = touying-reducer.with(reduce: fletcher.diagram, cover: fletcher.hide)
#let tela = touying-reducer.with(reduce: cetz.canvas, cover: cetz.draw.hide.with(bounds: true))
#let blu = rgb(0, 51, 102)
#let verde = rgb(20, 185, 120)
#let rosso = rgb(190, 60, 55)

= SVM primale incrementale

== Classificazione binaria

#align(center + horizon, diagramma(
  spacing: (3.5em, 1.2em),
  node-stroke: 1.5pt,
  edge-stroke: 1.5pt,
  node((1, 0), text(fill: white, size: 1.3em)[*SVM*], shape: circle, fill: blu, stroke: none, inset: 1em),

  pause,

  node((0, 0), shape: rect, stroke: none, inset: 0pt, table(
    columns: 1,
    inset: (x: 1.2em, y: 0.5em),
    stroke: blu + 1.5pt,
    fill: (_, y) => if y == 0 { blu },
    text(fill: white)[*Punto $x$*],
    [$f_(1)$],
    [$f_(2)$],
    [$dots.v$],
    [$f_(n)$],
  )),
  edge((0, 0), (1, 0), "-|>"),

  pause,

  edge((1, 0), (2, -0.6), "-|>", stroke: verde + 1.5pt),
  edge((1, 0), (2, 0.6), "-|>", stroke: rosso + 1.5pt),
  node((2, -0.6), text(fill: white)[*Classe* $+1$], fill: verde, stroke: none, corner-radius: 6pt, inset: 0.7em),
  node((2, 0.6), text(fill: white)[*Classe* $-1$], fill: rosso, stroke: none, corner-radius: 6pt, inset: 0.7em),
))

== Soft margin

#grid(
  columns: (1fr, 1fr),
  align: center + horizon,
  grid.cell(
    x: 1,
    y: 0,
    $
      min_(w, b, xi) quad & 1/2 norm(w)^2 + C sum_(i=1)^m xi_i \
              "s.t." quad & y_i (w^T x_i + b) >= 1 - xi_i \
                          & xi_i >= 0
    $,
  ),
  grid.cell(x: 0, y: 0, tela(length: 1.2cm, {
    import cetz.draw: *

    let pos(p) = circle(p, radius: 0.13, fill: verde, stroke: none)
    let neg(p) = rect((p.at(0) - 0.12, p.at(1) - 0.12), (p.at(0) + 0.12, p.at(1) + 0.12), fill: rosso, stroke: none)

    line((0, 0), (6.4, 0), mark: (end: "stealth"), stroke: 1pt)
    line((0, 0), (0, 6.4), mark: (end: "stealth"), stroke: 1pt)
    content((6.55, 0), $f_1$, anchor: "west")
    content((0, 6.55), $f_2$, anchor: "south")
    for p in (
      (4, 4),
      (5, 3),
      (3.5, 4.5),
      (5.2, 4.8),
      (4.5, 5.3),
      (3, 5),
      (5.5, 2.5),
      (2.8, 4.2),
      (3.7, 2.5),
      (2.6, 2.9),
    ) { pos(p) }
    for p in ((1, 1), (2, 1), (0.8, 2.2), (1.5, 0.5), (2.6, 0.6), (0.5, 1.5), (1.8, 1.8), (1.5, 2.3), (3.4, 2.2)) {
      neg(p)
    }

    (pause,)
    line((0, 5), (5, 0), stroke: blu + 2pt)

    (pause,)
    line((0, 3.8), (3.8, 0), stroke: (paint: blu, thickness: 1pt, dash: "dashed"))
    line((0.2, 6), (6, 0.2), stroke: (paint: blu, thickness: 1pt, dash: "dashed"))

    (pause,)
    line((2.6, 2.9), (2.95, 3.25), stroke: (paint: black, thickness: 1.2pt))
    line((3.4, 2.2), (2.5, 1.3), stroke: (paint: black, thickness: 1.2pt))
    content((2.45, 3.2), text(size: 0.8em)[$xi_i$], anchor: "east")
    content((2.95, 1.35), text(size: 0.8em)[$xi_j$], anchor: "north-west")
  })),
)

== Primale e duale

#let eq(passo, lato, it) = uncover(passo, align(lato, math.equation(block: false, math.display(it.body))))
#let pl = eq.with("2-", right)
#let p = eq.with("2-", left)
#let dl = eq.with("3-", right)
#let d = eq.with("3-", left)

#align(center + horizon, grid(
  columns: 5,
  column-gutter: (0.6em, 4em, 0.6em),
  row-gutter: 1.2em,
  align: (right + horizon, left + horizon, center, right + horizon, left + horizon),
  grid.cell(colspan: 2, align: center)[*Primale*], [], grid.cell(colspan: 2, align: center)[*Duale*],
  pl($ min_(w, b, xi) $), p($ 1/2 norm(w)^2 + C sum_i xi_i $),
  [],
  dl($ max_alpha $), d($ sum_i alpha_i - 1/2 sum_(i, j) alpha_i alpha_j y_i y_j #text(fill: red)[$x_i^T x_j$] $),
  pl($ "s.t." $), p($ y_i (w^T x_i + b) >= 1 - xi_i $),
  [],
  dl($ "s.t." $), d($ sum_i alpha_i y_i = 0 $),
  [], p($ xi_i >= 0 $),
  [],
  [], d($ 0 <= alpha_i <= C $),
))

== Kernel trick

#align(center + horizon)[
  $
    max_alpha quad sum_i alpha_i - & 1/2 sum_(i, j) alpha_i alpha_j y_i y_j #text(fill: red)[$x_i^T x_j$] \
                                   \
                                   \
                            #pause & #text(size: 2em)[$arrow.b$] \
                                   \
                                   \
    max_alpha quad sum_i alpha_i - & 1/2 sum_(i, j) alpha_i alpha_j y_i y_j #text(fill: verde)[$K(x_i, x_j)$]
  $
]

== Il nostro approccio

#let blocco(colore, body) = block(
  width: 60%,
  fill: colore.lighten(75%),
  radius: 6pt,
  inset: 0.8em,
  align(center + horizon, body),
)

#align(center + horizon, stack(
  spacing: 0.8em,
  uncover("2-", blocco(verde)[*Spazio primale*]),
  uncover("3-", blocco(verde)[*Mappa esplicita*]),
  uncover("4-", blocco(rosso)[*Numero combinatorio di colonne* #v(0.2em) $display(N = binom(n + d - 1, d))$]),
))

== Column generation

#align(center + horizon, diagramma(
  spacing: (2em, 2.5em),
  node-stroke: 1.5pt + blu,
  edge-stroke: 1.5pt,
  node-corner-radius: 6pt,
  node-inset: 0.8em,

  pause,

  node((0, 0), [*Solve della SVM*], fill: blu.lighten(85%)),

  pause,

  edge((0, 0), (1, 0), "-|>"),
  node((1, 0), [*Calcolo del gradiente* \ $g_j = - sum_i y_i alpha_i phi_j (x_i)$], fill: blu.lighten(85%)),

  pause,

  edge((1, 0), (2, 0), "-|>"),
  node((2, 0), $min_j g_j < 0$, shape: fletcher.shapes.diamond, fill: blu.lighten(85%)),

  pause,

  edge((2, 0), (2, -1), "-|>", stroke: verde + 1.5pt, label: [SI], label-side: right),
  node(
    (2, -1),
    [*Aggiungi la colonna* \ $op("argmin")_j g_j$ *al modello*],
    fill: verde.lighten(75%),
    stroke: verde + 1.5pt,
  ),

  pause,

  edge((2, -1), (0, -1), (0, 0), "-|>", stroke: verde + 1.5pt),

  pause,

  edge((2, 0), (2, 1), "-|>", stroke: rosso + 1.5pt, label: [NO], label-side: left),
  node((2, 1), [*Fine*], fill: rosso.lighten(75%), stroke: rosso + 1.5pt),

  pause,

  node(
    (2, -1),
    [*Aggiungi le colonne* \ $op("argmin")_j g_j$ *al modello*],
    fill: verde.lighten(75%),
    stroke: verde + 1.5pt,
  ),
))
