WORKED-OUT PYTHON EXAMPLES

165 section-wise examples accompany 40 teaching notebooks, 0.1 through 9.7.
Notebooks through 9.4 have four programs each; 9.5 has eight calculation scripts,
9.6 has five rough-mask scripts, and 9.7 has four propagation scripts.
See INDEX.md for the complete catalogue. Seven specialist solver scripts are
also retained at this folder's top level for deeper material/propagation work.

STRUCTURE
  chapter_0/0_1_01_medium_wavelength.py
  chapter_0/0_1_02_phasor_and_real_field.py
  chapter_0/0_1_03_helmholtz_trial_residual.py
  chapter_0/0_1_04_finite_difference_helmholtz.py
  ...
  chapter_8/8_2_01_rectangular_rs_integral.py
  chapter_8/8_2_03_weyl_plane_wave_integral.py
  ...
  chapter_9/9_3_04_common_observation_plane.py

The prefix identifies chapter, notebook and example. The examples are individual
readable implementations, not four parameter settings of one hidden solver.
Every file has these Spyder-compatible # %% sections:
  INPUT PARAMETERS
  SETUP: coordinates, sampling and constants
  NUMERICAL CALCULATION
  CHECK AND INTERPRET
  GRAPHICS
  NUMERICAL SUMMARY

NumPy/SciPy arithmetic, loops, integration, finite differences, FFTs and reference
comparisons are visible in the files. Physical material scattering can use
wave_optics; reconstruction, coefficient projection and other teaching steps
remain explicit. _common.py only locates the backend and handles plotting.
No explorer, notebook kernel, sliders or lesson dispatcher is needed.
The supplied classroom-style example informed the sectioned layout; these are
new implementations for this course's models, units and conventions.

INSTALL AND RUN
1. Extract the entire ZIP and keep the folder structure together.
2. Open a terminal in the extracted Grating_Physics folder.
3. Install: python -m pip install -r requirements.txt
4. Run, for example:
   python Wave_solver_py_scripts/scripts/chapter_8/8_2_01_rectangular_rs_integral.py
Or open a file in Spyder and run it with F5. To study its implementation, execute
its # %% sections in order and inspect the intermediate arrays.

Set show_plot=False or add --no-show for headless calculations:
  python Wave_solver_py_scripts/scripts/chapter_0/0_1_01_medium_wavelength.py --no-show
To explicitly save a worked-example PNG:
  python Wave_solver_py_scripts/scripts/chapter_8/8_2_01_rectangular_rs_integral.py --no-show --save-dir figures
No figures are saved by default. Importing a new worked-example file executes
its numerical sections and checks, but its graphics block runs only when the
file is executed as a script. The seven older specialist scripts instead expose
compute()/plot() functions and retain their existing parameter blocks.

HOW TO LEARN FROM AN EXAMPLE
Read the model, units and assumptions in its docstring. Change one input, inspect
the grid and intermediate quantities, and compare the result with its analytical
or independently computed reference. Assertions check the stated case and
numerical accuracy; intentionally unresolved grids or different cases may fail
a check. Read that check before changing its tolerance or expected result.
Convergence comparisons use a numerical reference, not an exact solution.

The main notebooks have a Worked-out examples section naming their files.
Chapter introductions serve as indexes; they do not get four duplicate examples.
The numerical_explorer download remains a separate collection for exploration.

CHAPTER 9.3 PREREQUISITES AND SCOPE
Read 9.1 for the complex exit field, 9.2 for FFT normalization and carrier
removal, and 0.7 / Appendix 1 for the absorbing scalar grating model. The four
9.3 examples use a periodic freestanding layer in air and illustrative index
1.5+0.8i, not fitted chrome data or an isolated single slit. The object plane
is z=0, the physical exit is z=-h, and the common observation plane is -h-ell.
Only propagating orders are back-propagated. Increase M separately to assess
scattering convergence; exact replay checks reference-plane algebra only.

Requirements: NumPy, SciPy, Matplotlib, and ipywidgets because some existing
propagation helper imports use it. These examples create no widget interfaces
and need no Qt binding or Jupyter kernel. Length and wavelength conventions are
stated in each program; material indices are illustrative rather than calibrated.

9.5 NUMERICAL OPTIONS
The three finite chapter_9/9_5_*.py cases expose sampling_span, samples, display_span,
and padding_each_side in INPUT PARAMETERS. Lengths are nm. Sampling span and N
define dx; display span only crops plots; padding adds 0, N or 3N zeros on each
side before the origin-corrected FFT. Keep the entire physical mask in the
sampling span. A clipped mask produces a warning; padding cannot repair it.

9_5_04_infinite_periodic.py computes one-cell Fourier-series coefficients.
Its options are samples per cell, displayed orders and displayed cells; it does
not zero-pad the periodic cell. Notebook 9.5 links these scripts alongside the
interactive explorers instead of duplicating the calculation cells.

FINITE TONE INVERSION
For 9.5, bars mean the full complement 1-t, including a transparent exterior.
There is no physical footprint or edge margin. Bars spectra have a unit carrier
delta minus the openings FT. The FFT uses exit_field - incident for bars, so
curves and phase show only the localized regular part; the carrier weight uses
a separate axis. Spatial plots show the full exit field.

9_5_05_finite_compound_cell.py exposes a chosen cell as local_positions and
local_widths arrays, with editable cell length P and finite cell count K.

9_5_06_finite_chirped_array.py exposes initial_spacing and spacing_change.
All resulting centre separations must exceed the feature width. Setting the
spacing change to zero recovers the finite regular array.

9_5_07_infinite_compound_cell.py FFTs one chosen periodic compound cell. Edit
local_positions, local_widths and P; display_cells affects only the plot.

9_5_08_infinite_chirped_sections.py compares growing sections of one infinite
bounded chirp with independently chosen FFT padding. Curves are normalized
finite-section spectra, not an ordinary infinite Fourier transform.

NOTEBOOK 9.6: ROUGH THIN MASKS
The five scripts cover one fixed coherent mask, finite-trace edge PSD, finite
aperture versus repeated supercell, intensity averaging and pixel refinement.
Defaults match the notebook: seed 17, edge RMS 3 nm, correlation length 50 nm,
independent edges, transmitting reference bands and 2 nm field pixels. The
refinement example deliberately compares 20, 10, 5, 2 and 1 nm grids. Lengths
are nm; displayed optical frequencies are cycles/um. No partial coherence or
material-layer scattering is introduced. Use --no-show and --save-dir figures.
The averaging script uses q=3 for its running-mean diagnostic, deliberately
off axis; the notebook panel initially selects q=0. Both use the same ensemble.
