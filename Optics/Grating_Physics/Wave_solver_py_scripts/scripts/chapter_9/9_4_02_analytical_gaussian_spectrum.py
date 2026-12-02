"""9.4, worked example 2: Evaluate and independently validate the analytical spectrum.

Lengths um; medium wavelength; exp(-i omega t); downstream s=-z.
Scalar thin amplitude mask; Gaussian field uniform along y. No widgets.
Run in Python/Spyder; edit inputs, then inspect the # %% sections in order.
"""
from pathlib import Path
import sys
import numpy as np

_scripts_directory = str(Path(__file__).resolve().parents[1])
if _scripts_directory not in sys.path:
    sys.path.insert(0, _scripts_directory)
from _common import pyplot, finish

# %% INPUT PARAMETERS
period = 8.0
open_fraction = 0.5
waists = (32.0, 8.0, 2.0)
centre_fraction = 0.0
show_plot = True

# %% SETUP: coordinates, sampling and constants
G = 2*np.pi/period
centre = centre_fraction*period
u = np.linspace(-3.5, 3.5, 6001)
kx = u*G
spectra = []

# %% NUMERICAL CALCULATION
for waist in waists:
    m_max = int(np.ceil((max(abs(kx))+12/waist)/G))+1
    spectrum = np.zeros_like(kx, dtype=complex)
    for m in range(-m_max, m_max+1):
        q = kx-m*G
        t_m = open_fraction*np.sinc(m*open_fraction)
        spectrum += t_m*waist*np.sqrt(np.pi)*np.exp(-(waist*q/2)**2-1j*q*centre)
    spectra.append(spectrum)

# %% CHECK AND INTERPRET
# Integrate over actual openings: independent of the Fourier-series route.
probe = np.linspace(-3, 3, 31)*G
nodes, weights = np.polynomial.legendre.leggauss(96)
half_opening = open_fraction*period/2
for waist in waists:
    integral = np.zeros_like(probe, dtype=complex)
    j_max = int(np.ceil((abs(centre)+8*waist)/period))+1
    for j in range(-j_max, j_max+1):
        x = j*period + half_opening*nodes
        integrand = np.exp(-((x-centre)/waist)**2)[:, None]*np.exp(-1j*x[:, None]*probe)
        integral += half_opening*np.sum(weights[:, None]*integrand, axis=0)
    reference = np.zeros_like(probe, dtype=complex)
    m_max = int(np.ceil((max(abs(probe))+12/waist)/G))+1
    for m in range(-m_max, m_max+1):
        q = probe-m*G
        reference += (open_fraction*np.sinc(m*open_fraction)*waist*np.sqrt(np.pi)
                      * np.exp(-(waist*q/2)**2-1j*q*centre))
    error = max(abs(integral-reference))/(waist*np.sqrt(np.pi))
    assert error < 1e-10
    print(f'w0={waist:g}: width/spacing={period/(np.pi*waist):.3f}; quadrature error={error:.2g}')

# %% GRAPHICS
if __name__ == '__main__':
    plt = pyplot(show_plot)
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True, layout='constrained')
    for axis, waist, spectrum in zip(axes, waists, spectra):
        intensity = abs(spectrum)**2
        axis.plot(u, intensity/intensity.max())
        axis.set(title=f'w0/d={waist/period:g}', xlabel='kx/G', ylim=(0, 1.08))
        axis.grid(alpha=.2)
    axes[0].set_ylabel('Spectral intensity / own peak')
    # %% NUMERICAL SUMMARY
    print('Each contribution has amplitude half-width 2/w0; total overlap is coherent.')
    finish(figure, show_plot)
