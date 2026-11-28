---
title: Scalar theory of grating diffraction
description: An interactive textbook on scalar grating diffraction, field propagation and numerical optical experiments.
site:
  hide_outline: true
  hide_authors: true
---

:::{div}
:class: textbook-hero
**AN INTERACTIVE OPTICS TEXTBOOK**

Explore scalar grating diffraction, from optical fields and diffraction orders to propagation, numerical experiments and the connection to imaging.

Choose a route below. Move between theory, real observations and numerical exploration whenever a question leads you there.
:::

::::{div}
:class: learning-routes

:::{div}
:class: learning-route

## Read

Develop the physical ideas, mathematical models and worked examples.

[Start with the foundations](0_0_Foundations_of_Scalar_Optics.ipynb)
:::

:::{div}
:class: learning-route

## Watch

Observe real optical experiments, then compare animations and optional lectures.

[Open the Video Library](video-library.md)
:::

:::{div}
:class: learning-route

## Explore

Choose a physical question and investigate it with existing numerical experiments.

[Browse interactive experiments](interactive-experiments.md)
:::

::::

Reading, browsing this index and selecting videos require no Python session. Numerical controls run after you activate Python on the selected lesson.

[How to use the three routes](reader-guide.md#three-learning-routes)

## About this book

Scalar theory of grating diffraction explores how optical fields interact with apertures and periodic structures. The 52 notebooks span Chapters 0–9, a closing synthesis and five appendices, connecting physical intuition with mathematical descriptions and numerical experiments.

The sequence develops scalar wave fields and diffraction orders, then explores evanescent waves, three-dimensional geometry, intensity, interference and field propagation. Numerical grating experiments bring these ideas together, and the closing synthesis connects diffraction to imaging.

Read the explanations and figures at your own pace, or activate the Python examples to explore how the fields change. Mathematical derivations and worked examples accompany the physical pictures.

[Meet the author and read about the approach in the Preface](preface.md). For navigation, exercises and live examples, see the [Reader's Guide](reader-guide.md).

## Reading map

**Choose how Python runs:** the [browser Python edition](https://ahariharan-hub.github.io/grating-physics-book/pyodide/) performs calculations on your computer. The [Binder edition](https://ahariharan-hub.github.io/grating-physics-book/) uses a remote Python session. Both editions contain the same lessons and require no Python installation.

Begin with Chapter 0 for a conceptual introduction, then follow the chapters in order or use the sidebar to revisit a topic. Each chapter link below opens its overview or first lesson.

::::{div}
:class: textbook-chapter-list
:::{div}
:class: textbook-chapter
### Foundations and diffraction orders

- [Chapter 0 · Foundations of scalar optics](0_0_Foundations_of_Scalar_Optics.ipynb) — Fields, boundary conditions, propagation and physical gratings in eight introductory lessons.
- [Chapter 1 · Plane waves and wavevectors](1_0_Plane_Waves_and_Wavevectors.ipynb) — Wavelength, finite beams, wavefronts and three-dimensional wavevectors.
- [Chapter 2 · A plane wave meets a grating](2_0_Plane_Wave_Meets_a_Grating.ipynb) — Illumination, the surface field and allowed diffraction orders.
- [Chapter 3 · Why diffraction orders appear](3_0_Why_Diffraction_Orders_Appear.ipynb) — Phase matching, phase cycles and path differences.
:::

:::{div}
:class: textbook-chapter
### Field geometry, intensity and interference

- [Chapter 4 · Evanescent diffraction orders](4_0_Evanescent_Diffraction_Orders.ipynb) — Decay lengths, grazing orders and energy flow.
- [Chapter 5 · Grating diffraction in three dimensions](5_0_Grating_Diffraction_in_Three_Dimensions.ipynb) — Conical diffraction, coordinate systems, order lattices and pupils.
- [Chapter 6 · Amplitude and intensity](6_0_Amplitude_and_Intensity_of_a_Scalar_Wave.ipynb) — Time averaging, relative intensity and detector signals.
- [Chapter 7 · Interference and beam overlap](7_0_Introduction_to_Interference_and_Beam_Overlap.ipynb) — Coherence, diffraction-order interference and finite-beam recombination.
:::

:::{div}
:class: textbook-chapter
### Propagation and numerical experiments

- [Chapter 8 · Scalar field propagation](8_0_Introduction_to_Field_Propagation.ipynb) — Physical pictures, Rayleigh–Sommerfeld propagation, angular spectra and Fresnel/Fraunhofer approximations.
- [Chapter 9 · Complex exit fields and numerical experiments](9_0_From_a_Physical_Model_to_a_Numerical_Experiment.ipynb) — Defining and sampling complex exit fields, then comparing thin and thick masks.
- [Closing synthesis · From diffraction to imaging](Closing_0_From_Diffraction_to_Imaging.ipynb) — Bring the field and diffraction viewpoints together and connect them to imaging.
:::
::::

## Appendices and practical resources

- [A1 · Scalar Fourier-modal scattering](Appendix_1_Fourier_Modal_Method_for_Scalar_Grating_Scattering.ipynb)
- [A2 · Finite-illumination diffraction](Appendix_2_Numerical_Diffraction_of_Finite_Grating_Illumination.ipynb)
- [A3 · Historical context and original sources](Appendix_3_Historical_Context_and_Original_Sources.ipynb)
- [A4 · Using FFTs in Python](Appendix_4_How_to_Use_FFTs_in_Python.ipynb)
- [A5 · Formulae sheet](Appendix_5_Formulae_Sheet.ipynb)

For running notebooks, using the interactive controls and approaching exercises, see the [Reader's Guide](reader-guide.md). The [Downloads](Downloads.md) page provides Python experiments and local setup instructions.

## About the project

The lessons are authored as Jupyter notebooks and rendered with MyST and Jupyter Book. Python supports the numerical examples and interactive visualizations. The [Preface](preface.md) introduces the author and the approach behind the book.

[Browse the public book sources](https://github.com/ahariharan-hub/grating-physics-book).
