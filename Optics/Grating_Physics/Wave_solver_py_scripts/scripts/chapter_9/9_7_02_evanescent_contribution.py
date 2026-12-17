"""9.7 worked example: isolate evanescent contributions.
Lengths um; air output, outgoing -z, time factor exp(-i omega t).
Edit INPUT PARAMETERS; run the file or its # %% sections in order.
Use --no-show; --save-dir DIRECTORY saves the figure.
"""
from pathlib import Path
import sys
import numpy as np
_scripts_directory = str(Path(__file__).resolve().parents[1])
if _scripts_directory not in sys.path:
    sys.path.insert(0, _scripts_directory)
from _common import pyplot, finish
from wave_optics.amplitude_grating_2d import absorbing_screen_configuration
from wave_optics.scalar_grating_2d import solve_scalar_grating_2d

# %% INPUT PARAMETERS: physical inputs and numerical controls
lambda_0 = .633
d = 1.5
W_open = .75
h = .3
theta_deg = 0.
absorber_index = 1.5+.8j
ell = .25  # Distance below the physical exit, not below the object plane.
M = 24  # Scattering cutoff, independent of spatial sampling.
samples = 768
show_plot = '--no-show' not in sys.argv

# %% SETUP: solve the grating once and reconstruct all retained exit orders.
k = 2*np.pi/lambda_0
kx_i = k*np.sin(np.deg2rad(theta_deg))
configuration = absorbing_screen_configuration(
    wavelength=lambda_0, period_x=d, period_y=d, thickness=h,
    fill_x=W_open/d, fill_y=1., n_inclusion=1., n_background=absorber_index,
    kx_incident=kx_i, Mx=M, My=0)
solution = solve_scalar_grating_2d(configuration)
assert samples > 2*M
dx = d/samples
x = -d/2+np.arange(samples)*dx
basis = np.exp(1j*solution.kx[:, None]*x)
coefficients = solution.transmission
u_exit = coefficients @ basis
u_reference = (coefficients*np.exp(1j*solution.beta_output*ell)) @ basis

# %% NUMERICAL CALCULATION: propagate separate spectral subsets.
distances = [0., .05, .25, 1.]
prop = solution.output_kinds == 'propagating'
ev = solution.output_kinds == 'evanescent'
all_fields = np.array([(coefficients*np.exp(1j*solution.beta_output*s)) @ basis
                       for s in distances])
prop_fields = np.array([(coefficients[prop]*np.exp(1j*solution.beta_output[prop]*s)) @ basis[prop]
                        for s in distances])
ev_fields = all_fields-prop_fields
ev_direct = np.array([(coefficients[ev]*np.exp(1j*solution.beta_output[ev]*s)) @ basis[ev]
                      for s in distances])

# %% CHECK AND INTERPRET
np.testing.assert_allclose(ev_fields, ev_direct, atol=2e-14)
norms = np.linalg.norm(ev_fields, axis=1)
assert np.all(np.diff(norms) <= 1e-12)

# %% NUMERICAL SUMMARY
print('Evanescent field norms:', norms)
print('Subtract complex fields at the same plane, not their intensities.')

# %% GRAPHICS
if __name__ == '__main__':
    plt = pyplot(show_plot)
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    for s, field in zip(distances, ev_fields):
        ax.plot(x, abs(field), label=f'ell = {s:g} um')
    ax.set(xlabel='x (um)', ylabel='|U_all - U_propagating|')
    ax.legend()
    finish(fig, show_plot)
