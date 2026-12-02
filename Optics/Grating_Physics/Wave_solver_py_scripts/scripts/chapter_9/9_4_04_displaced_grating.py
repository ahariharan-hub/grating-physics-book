"""9.4, worked example 4: Move the grating relative to a fixed waist.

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
waist = 2.0
distances_zr = (-2.0, 0.0, 2.0)
show_plot = True

# %% SETUP: coordinates, sampling and constants
k = 2*np.pi/wavelength
zr = k*waist**2/2
G = 2*np.pi/period
x = np.linspace(-12, 12, 4001)
mask = (abs((x+period/2) % period-period/2) < open_fraction*period/2).astype(float)
kx = np.linspace(-3.5, 3.5, 4001)*G
fields, spectra = [], []

# %% NUMERICAL CALCULATION
cutoff = int(np.ceil((max(abs(kx))+12/waist)/G))+1
for ratio in distances_zr:
    s = ratio*zr
    width = waist*np.sqrt(1+ratio**2)
    inv_r = s/(s*s+zr*zr)
    # Common axial carrier exp(i*k*s) omitted from both fields and spectra.
    field = np.sqrt(waist/width)*np.exp(-(x/width)**2)*np.exp(
        1j*(k*x*x*inv_r/2-.5*np.arctan(ratio)))
    fields.append(mask*field)
    spectrum = np.zeros_like(kx, dtype=complex)
    for m in range(-cutoff, cutoff+1):
        q = kx-m*G
        spectrum += (open_fraction*np.sinc(m*open_fraction)*waist*np.sqrt(np.pi)
                     * np.exp(-(waist*q/2)**2-1j*q*q*s/(2*k)))
    spectra.append(spectrum)

# %% CHECK AND INTERPRET
# Independent incident-field integral checks spreading and the Gouy sign.
nodes, weights = np.polynomial.legendre.leggauss(256)
probe = np.array([-.6, 0., .4])
for ratio in distances_zr:
    s = ratio*zr
    width = waist*np.sqrt(1+ratio**2)
    points = 9*width*nodes
    field = np.sqrt(waist/width)*np.exp(-(points/width)**2)*np.exp(
        1j*(k*points**2*s/(2*(s*s+zr*zr))-.5*np.arctan(ratio)))
    integral = np.exp(-1j*probe[:, None]*points) @ (9*width*weights*field)
    reference = waist*np.sqrt(np.pi)*np.exp(-(waist*probe/2)**2-1j*probe**2*s/(2*k))
    assert np.allclose(integral, reference, atol=1e-10, rtol=1e-10)
assert np.allclose(abs(spectra[0]), abs(spectra[-1]), atol=1e-11)
print('Symmetric grating placements: equal spectral intensity, opposite phase for a centred beam.')

# %% GRAPHICS
if __name__ == '__main__':
    plt = pyplot(show_plot)
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout='constrained')
    reference_peak = max(abs(spectra[1])**2)
    for ratio, field, spectrum in zip(distances_zr, fields, spectra):
        style = '--' if ratio < 0 else '-'
        axes[0].plot(x, abs(field), style, label=f's/zR={ratio:g}')
        axes[1].plot(kx/G, abs(spectrum)**2/reference_peak, style, label=f's/zR={ratio:g}')
    axes[0].set(xlabel='x (um)', ylabel='Exit amplitude')
    axes[1].set(xlabel='kx/G', ylabel='Intensity / waist-case peak')
    for axis in axes:
        axis.legend(fontsize=8); axis.grid(alpha=.2)
    # %% NUMERICAL SUMMARY
    print(f'zR={zr:.6g} um. Individual incident spectral magnitudes do not change in free propagation.')
    finish(figure, show_plot)
