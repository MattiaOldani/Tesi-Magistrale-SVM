#import "@preview/simple-unimi-thesis:0.2.0": *
#import "@preview/touying:0.7.3": *

#let indice-sezione(..args, body) = touying-slide-wrapper(self => {
  let body = {
    show outline.entry: it => {
      link(it.element.location(), it.indented(it.prefix(), "▶ " + it.body()))
      v(1em)
    }
    v(1em)
    text(fill: white, size: 21pt, components.progressive-outline(
      title: none,
      indent: 1em,
      depth: 1,
      alpha: 20%,
      ..args,
    ))
  }
  let self = utils.merge-dicts(
    self,
    config-page(header: (self.store.header)(self, is-outline: true), fill: self.colors.primary),
    config-common(freeze-slide-counter: true),
  )
  touying-slide(self: self, body)
})

#show: unimi-presentation.with(
  config-common(new-section-slide-fn: indice-sezione),
  config-info(
    title: [SVM primale incrementale con column generation: un'alternativa esplicita al kernel trick],
    course: [Corso di Laurea Magistrale in Informatica],
    author: [Mattia Oldani],
    serial-number: [53690A],
    date: datetime.today(),
  ),
)

#set text(lang: "it")

#title-slide()

#include "sezioni/01_svm_primale.typ"
#include "sezioni/02_setup.typ"
#include "sezioni/03_kernel_fisso.typ"
#include "sezioni/04_kernel_variabile.typ"
#include "sezioni/05_kernel_rbf.typ"
#include "sezioni/06_conclusioni.typ"

#focus-slide("Grazie per l'attenzione!")
