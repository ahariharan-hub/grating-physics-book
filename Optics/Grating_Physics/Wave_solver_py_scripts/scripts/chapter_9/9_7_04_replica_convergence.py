"""9.7 worked example: refine the RS1 replica range.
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

from scipy.special import hankel1

def spatial_rs1(periods):
    offsets = np.fft.fftfreq(samples)*samples*dx
    neighbours = np.arange(-periods, periods+1)
    r = np.hypot(offsets[:, None]-neighbours[None, :]*d, ell)
    response = 1j*k*ell/(2*r)*hankel1(1, k*r)
    periodized = response @ np.exp(1j*kx_i*neighbours*d)
    periodized *= np.exp(-1j*kx_i*offsets)
    carrier = np.exp(1j*kx_i*x)
    return carrier*np.fft.ifft(np.fft.fft(u_exit/carrier)*np.fft.fft(periodized))*dx

# %% NUMERICAL CALCULATION: vary one numerical control at a time.
assert ell > 0
counts = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128])
errors = np.array([np.linalg.norm(spatial_rs1(P)-u_reference)/np.linalg.norm(u_reference)
                   for P in counts])

# %% CHECK AND INTERPRET
assert np.isfinite(errors).all()
# %% NUMERICAL SUMMARY
for P, error in zip(counts, errors):
    print(f'{2*P+1:3d} total periods: relative complex-field error {error:.3e}')
print('This varies integration range at fixed cell sampling and scattering cutoff.')
print('Errors may oscillate; refine sampling separately rather than assuming monotonicity.')

# %% GRAPHICS
if __name__ == '__main__':
    plt = pyplot(show_plot)
    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    ax.loglog(2*counts+1, errors, 'o-')
    ax.set(xlabel='Total included periods (2P + 1)', ylabel='Relative complex-field error')
    ax.grid(True, which='both', alpha=.2)
    finish(fig, show_plot)
