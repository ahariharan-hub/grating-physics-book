---
title: Interactive Experiments
site:
  hide_authors: true
---

Choose a question, predict the outcome, then open the existing lesson at its numerical experiment. These are simulations and calculations, separate from the real apparatus videos.

[Read the foundations](0_0_Foundations_of_Scalar_Optics.ipynb) · [Watch experiments](video-library.md) · [Using Python controls](reader-guide.md#running-the-interactive-examples)

Browsing this page requires no Python. On the selected lesson, activate Python and run the cells in order before changing controls. Most entries use widgets; the order-lattice entry uses editable code.

## Fields and propagation

:::{div}
:class: experiment-entry

(experiment-beams)=
### Finite beams and spreading

**Predict:** Predict which beam spreads more.

Move the screen and change beam width or wavelength.

[Open numerical experiment](/ideal-plane-waves-versus-finite-optical-beams/#id-4-compare-ideal-and-finite-beams-graphically) · [Lesson 1.2 Ideal Plane Waves versus Finite Optical Beams](/ideal-plane-waves-versus-finite-optical-beams/)

Widget controls. Paraxial Gaussian model; not an exact laboratory reconstruction.

**Related viewing:** [Real beams have finite width](/video-library/#e01-library)

:::

:::{div}
:class: experiment-entry

(experiment-propagation)=
### Reconstruct a propagated field

**Predict:** Predict how the field changes with distance.

Move through the propagated slit field and compare profiles.

[Open numerical experiment](/propagation-of-scalar-optical-fields/#id-4-reconstruct-the-propagated-field) · [Lesson 0.4 Propagation of a known scalar optical field](/propagation-of-scalar-optical-fields/)

Widget controls. Propagation of a prescribed scalar boundary field.

**Related viewing:** [Build a field from plane waves](/video-library/#v01-library) · [Follow the near-to-far-field transition](/video-library/#e12-library)

:::

:::{div}
:class: experiment-entry

(experiment-evanescent)=
### From propagation to evanescent decay

**Predict:** Predict whether a component oscillates or decays with depth.

Select orders, time and displayed depth; compare grazing and evanescent cases.

[Open numerical experiment](/decay-length-grazing-and-energy-flow/#set-up-the-field-explorer) · [Lesson 4.2 Decay length, grazing, and energy flow](/decay-length-grazing-and-energy-flow/)

Widget controls. Prescribed surface amplitude is not an excitation-efficiency prediction.

**Related viewing:** [Evanescent fields between prisms](/video-library/#e06-library)

:::

:::{div}
:class: experiment-entry

(experiment-patches)=
### Add Rayleigh-Sommerfeld contributions

**Predict:** Predict how complex contributions combine.

Move the screen and vary the phase slope.

[Open numerical experiment](/rayleigh-sommerfeld-propagation/#id-3-try-the-rs-i-patch-sum) · [Lesson 8.2 Rayleigh-Sommerfeld propagation and the Weyl bridge](/rayleigh-sommerfeld-propagation/)

Widget controls. Scalar RS patch sum; boundary field and detector assumptions matter.

**Related viewing:** [Diffraction through circular apertures](/video-library/#e13-library) · [From diffraction integrals to imaging](/video-library/#v04-library)

:::

:::{div}
:class: experiment-entry

(experiment-fresnel)=
### Inspect the Fresnel phase approximation

**Predict:** Predict where the neglected phase becomes important.

Move source and observation coordinates in the shared geometry.

[Open numerical experiment](/asm-fresnel-and-fraunhofer-propagation/#id-3-fresnel-keep-the-quadratic-path-variation) · [Lesson 8.3 ASM, Fresnel and Fraunhofer: understand the kernels first](/asm-fresnel-and-fraunhofer-propagation/)

Widget controls. A kernel-geometry view, not a full slit-apparatus model.

**Related viewing:** [Follow the near-to-far-field transition](/video-library/#e12-library) · [From diffraction integrals to imaging](/video-library/#v04-library)

:::

## Diffraction geometry

:::{div}
:class: experiment-entry

(experiment-orders)=
### Where do diffraction orders go?

**Predict:** Predict how the order directions change.

Change wavelength, period and incidence; compare reference surfaces.

[Open numerical experiment](/allowed-diffraction-orders/#the-same-orders-on-two-surfaces) · [Lesson 2.3 Allowed diffraction orders](/allowed-diffraction-orders/)

Widget controls. Order geometry does not predict efficiencies.

**Related viewing:** [White light becomes a spectrum](/video-library/#white-light-poliakoff-library) · [Measure wavelength with a grating](/video-library/#e02-library)

:::

:::{div}
:class: experiment-entry

(experiment-paths)=
### Path difference and phase

**Predict:** Predict which routes arrive in phase.

Compare integer and non-integer phase cycles and tilt illumination.

[Open numerical experiment](/phase-cycles-and-path-differences/#id-1-connect-phase-cycles-to-path-length) · [Lesson 3.3 Phase cycles and path differences](/phase-cycles-and-path-differences/)

Widget controls. Parallel-ray phase geometry, not a finite two-slit intensity calculation.

**Related viewing:** [Two slits, changing fringe spacing](/video-library/#e04-library)

:::

:::{div}
:class: experiment-entry

(experiment-lattice)=
### Two-dimensional order lattices

**Predict:** Predict the lattice translation or rotation.

Edit the period, incidence or lattice rotation and rerun the calculation.

[Open numerical experiment](/two-dimensional-gratings-and-diffraction-order-lat/#id-4-translate-rescale-and-rotate-the-lattice) · [Lesson 5.3 Two-Dimensional Gratings and Diffraction-Order Lattices](/two-dimensional-gratings-and-diffraction-order-lat/)

Edit parameters and rerun the calculation. Infinite periodic geometry omits finite-aperture peak envelopes.

**Related viewing:** [Build a two-dimensional spot lattice](/video-library/#e07-library)

:::

## Interference

:::{div}
:class: experiment-entry

(experiment-interference)=
### Split, redirect and overlap

**Predict:** Predict how overlap and fringes change.

Change mirror tilt and detector position.

[Open numerical experiment](/interference-and-mutual-coherence-of-two-plane-wav/#id-1-experimental-setup-split-redirect-and-overlap) · [Lesson 7.1 Interference and mutual coherence of two plane waves](/interference-and-mutual-coherence-of-two-plane-wav/)

Widget controls. Local detector model, not a complete Michelson port-energy balance.

**Related viewing:** [A dark output does not destroy energy](/video-library/#e09-library)

:::

:::{div}
:class: experiment-entry

(experiment-coherence)=
### Fringe visibility and coherence

**Predict:** Can different causes produce the same visibility?

Compare coherence magnitude with intensity imbalance.

[Open numerical experiment](/interference-and-mutual-coherence-of-two-plane-wav/#id-3-mutual-coherence-and-fringe-visibility) · [Lesson 7.1 Interference and mutual coherence of two plane waves](/interference-and-mutual-coherence-of-two-plane-wav/)

Widget controls. Prescribed correlation model; visibility alone does not identify its cause.

**Related viewing:** [When do interference fringes fade?](/video-library/#e10-library)

:::

## Sampling and imaging connections

:::{div}
:class: experiment-entry

(experiment-pupil)=
### Which orders can a pupil collect?

**Predict:** Predict which directions fall inside the acceptance region.

Explore source and order positions in normalized pupil coordinates.

[Open numerical experiment](/from-diffraction-coordinates-to-pupils/#id-3-put-source-points-and-grating-orders-on-the-same-axes) · [Lesson 5.4 From Wavevectors to Lithography Sigma Coordinates](/from-diffraction-coordinates-to-pupils/)

Widget controls. Collection geometry does not compute a complete image.

**Related viewing:** [Filter an image in the Fourier plane](/video-library/#e14-library)

:::

:::{div}
:class: experiment-entry

(experiment-sampling)=
### Sample a complex optical field

**Predict:** Predict when different orders alias.

Compare sample counts and the recovered spectrum.

[Open numerical experiment](/sampling-complex-fields-and-their-spectra/#optional-a-explore-sampling-within-one-period) · [Lesson 9.2 Sampling Complex Fields and Their Spectra](/sampling-complex-fields-and-their-spectra/)

Widget controls. Sampling a prescribed periodic complex field, not solving a material grating.

**Related viewing:** [Build intuition for Fourier transforms](/video-library/#v03-library)

:::
