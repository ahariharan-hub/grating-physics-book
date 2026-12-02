"""9.4, worked example 3: Compare phase tilt with the full tilted Gaussian field.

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
wavelength = 0.633
period = 8.0
open_fraction = 0.5
waist = 4.0
angle_deg = 5.0
show_plot = True

# %% SETUP: coordinates, sampling and constants
k = 2*np.pi/wavelength
theta = np.deg2rad(angle_deg)
zr = k*waist**2/2
x = np.linspace(-8*waist, 8*waist, 4001)
mask = (abs((x+period/2) % period-period/2) < open_fraction*period/2).astype(float)
kx = np.linspace(-3, 3, 901)*2*np.pi/period

# %% NUMERICAL CALCULATION
def fields_at(points, angle):
    s = points*np.sin(angle)
    xp = points*np.cos(angle)
    width = waist*np.sqrt(1+(s/zr)**2)
    inv_r = s/(s*s+zr*zr)
    full = np.sqrt(waist/width)*np.exp(-(xp/width)**2)*np.exp(
        1j*(k*s+k*xp*xp*inv_r/2-.5*np.arctan(s/zr)))
    phase_tilt = np.exp(-(points/waist)**2+1j*k*np.sin(angle)*points)
    return phase_tilt, full

phase_tilt, full = fields_at(x, theta)
# Explicit aperture quadrature avoids integrating across mask discontinuities.
nodes, weights = np.polynomial.legendre.leggauss(96)
half = open_fraction*period/2
spectra = [np.zeros_like(kx, dtype=complex) for _ in range(2)]
j_max = int(np.ceil(8*waist/(period*np.cos(theta))))+2
for j in range(-j_max, j_max+1):
    points = j*period+half*nodes
    kernel = np.exp(-1j*kx[:, None]*points)
    for spectrum, field in zip(spectra, fields_at(points, theta)):
        spectrum += kernel @ (half*weights*field)

# %% CHECK AND INTERPRET
normal_tilt, normal_full = fields_at(x, 0.)
assert np.allclose(normal_tilt, normal_full, atol=1e-14)
shifted_reference = np.zeros_like(kx, dtype=complex)
G = 2*np.pi/period
cutoff = int(np.ceil((max(abs(kx-k*np.sin(theta)))+12/waist)/G))+1
for m in range(-cutoff, cutoff+1):
    q = kx-k*np.sin(theta)-m*G
    shifted_reference += (open_fraction*np.sinc(m*open_fraction)*waist*np.sqrt(np.pi)
                          * np.exp(-(waist*q/2)**2))
assert np.max(abs(spectra[0]-shifted_reference))/(waist*np.sqrt(np.pi)) < 1e-10
print('Zero tilt recovers the waist field; phase-tilt quadrature agrees with the shifted spectrum.')

# %% GRAPHICS
if __name__ == '__main__':
    plt = pyplot(show_plot)
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout='constrained')
    reference_peak = max(abs(spectra[0])**2)
    for field, spectrum, label in zip((phase_tilt, full), spectra, ('Phase tilt', 'Full tilted beam')):
        axes[0].plot(x, mask*abs(field), label=label)
        # Subtract the common linear carrier to reveal the small corrections.
        residual = np.unwrap(np.angle(field*np.exp(-1j*k*np.sin(theta)*x)))
        residual[(mask == 0) | (abs(field) < .01)] = np.nan
        axes[1].plot(x, residual, label=label)
        axes[2].plot(kx/G, abs(spectrum)**2/reference_peak, label=label)
    axes[0].set(xlabel='x (um)', ylabel='Exit amplitude')
    axes[1].set(xlabel='x (um)', ylabel='Phase minus linear tilt (rad)')
    axes[2].set(xlabel='kx/G', ylabel='Intensity / phase-tilt peak')
    for axis in axes:
        axis.legend(fontsize=8); axis.grid(alpha=.2)
    # %% NUMERICAL SUMMARY
    print(f'Divergence={wavelength/(np.pi*waist):.4f} rad; incidence={angle_deg:g} deg.')
    print('Full field includes local width, curvature and 1D Gouy phase; differences can be small.')
    finish(figure, show_plot)
