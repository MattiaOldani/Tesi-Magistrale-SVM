#import "@preview/simple-unimi-thesis:0.1.1": *

#show: project.with(
  university: "Università degli Studi di Milano",
  unilogo: image("capitoli/img/logo.svg", height: 60mm),
  faculty: [Facoltà di Scienze e Tecnologie],
  department: [Dipartimento di Informatica \ Giovanni degli Antoni],
  cdl: [Corso di Laurea Magistrale in Informatica],

  printedtitle: [SVM primale incrementale con column generation: \ un'alternativa esplicita al kernel trick],
  title: "SVM primale incrementale con column generation: un'alternativa esplicita al kernel trick",
  typeofthesis: "Tesi di Laurea Magistrale",

  author: (
    name: "Mattia Oldani",
    serial_number: "53690A",
  ),
  language: "it",

  supervisors: (
    "Prof. Alberto Ceselli",
  ),
  cosupervisors: (
    "Dott. Michele Barbato",
  ),

  academicyear: "2025/2026",
)

// #show: frontmatter

// #dedication[#include "capitoli/00_dedica.typ"]

#{
  set page(footer: context align(center, counter(page).display()))
  outline(title: list[Indice], indent: 1em, target: target)
}

#show: mainmatter

#set page(
  header: context {
    let here-page = here().page()
    if query(heading.where(level: 1)).any(h => h.location().page() == here-page) { return }
    let before = query(heading.where(level: 1).before(here()))
    upper(text(style: "italic", "Capitolo " + counter(heading.where(level: 1)).display() + " – " + before.last().body))
  },
  footer: context align(center, counter(page).display()),
)

#show heading.where(level: 1): set heading(supplement: [Capitolo])

#show figure: set block(breakable: true)
#show figure.where(kind: "algoritmo"): set block(breakable: false)
#show figure: it => block(it, below: 1.6em, breakable: it.kind != "algoritmo")

#show figure.caption: set text(size: 0.9em)
#show figure.caption: it => if (
  it.body == []
) [*#it.supplement #context it.counter.display(it.numbering)*] else [*#it.supplement #context it.counter.display(it.numbering)#it.separator*#it.body]

#include "capitoli/01_introduzione.typ"
#include "capitoli/02_SVM_CG.typ"
#include "capitoli/03_setup_sperimentale.typ"
#include "capitoli/04_dynamic_primal_kernel.typ"
#include "capitoli/05_esperimenti_kernel_fisso.typ"
#include "capitoli/06_esperimenti_kernel_variabile.typ"
#include "capitoli/07_kernel_rbf.typ"
#include "capitoli/08_confronto_classificatori.typ"
#include "capitoli/09_conclusioni.typ"

#show: backmatter

#set page(header: none, footer: context align(center, counter(page).display()))

#bibliography(full: true, "bibliografia.bib")

// #include "capitoli/00_ringraziamenti.typ"
