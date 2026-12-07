"""9.5: Finite chirped slit array.

Lengths nm; frequency cycles/nm; unit-amplitude plane wave, exp(-i omega t).
Edit inputs and run in Python/Spyder. No widgets or hidden numerical solver.
"""
from pathlib import Path
import sys
import numpy as np

_scripts_directory = str(Path(__file__).resolve().parents[1])
if _scripts_directory not in sys.path:
    sys.path.insert(0, _scripts_directory)
from _common import pyplot, finish

# %% INPUT PARAMETERS
tone = "openings"  # "openings" or "bars"
width = 200.0
centre = 0.0
openings = 7
initial_spacing = 600.0
spacing_change = 40.0  # d_j = d0 + j*spacing_change; set zero for regular spacing.
wavelength = 500.0  # In the medium.
angle_deg = 0.0
sampling_span = 6400.0
samples = 12800
display_span = 6400.0  # Plot crop only; does not change the FFT.
padding_each_side = 0  # 0, 1, 3: add this many N zeros on EACH side.
show_plot = True

# %% SETUP: coordinates, sampling and constants
if not (width > 0 and wavelength > 0 and sampling_span > 0 and display_span > 0):
    raise ValueError('Widths, wavelength and spans must be positive.')
if not isinstance(samples, int) or samples < 2:
    raise ValueError('samples must be an integer >= 2.')
if not isinstance(openings, int) or openings < 1:
    raise ValueError('openings must be a positive integer.')
separations = initial_spacing + np.arange(openings-1)*spacing_change
if not np.all(np.isfinite(separations)) or np.any(separations <= width):
    raise ValueError('Every centre separation must exceed width; check the initial spacing and chirp.')
if padding_each_side not in (0, 1, 3) or abs(angle_deg) >= 90:
    raise ValueError('Use padding 0, 1 or 3 and incidence strictly within +/-90 degrees.')
if tone not in ('openings','bars'):
    raise ValueError('Choose openings or bars tone.')
dx = sampling_span / samples
x = -sampling_span/2 + (np.arange(samples)+0.5)*dx
j = np.arange(openings)
raw_positions = j*initial_spacing + j*(j-1)*spacing_change/2
positions = centre + raw_positions - raw_positions[-1]/2
fi = np.sin(np.deg2rad(angle_deg))/wavelength

# %% NUMERICAL CALCULATION
mask = np.any(abs(x[:, None]-positions) < width/2, axis=1).astype(float)
if tone == 'bars':
    mask = 1-mask  # Transparent exterior, no artificial aperture.
feature_width = openings*width
incident = np.exp(2j*np.pi*fi*x)
exit_field = mask*incident
pad = padding_each_side*samples
background_field = incident if tone == 'bars' else np.zeros_like(incident)
regular_field = exit_field-background_field
padded_field = np.pad(regular_field, (pad, pad))
x_start = x[0]-pad*dx
fx = np.fft.fftshift(np.fft.fftfreq(len(padded_field), dx))
# Correct the physical origin, including the midpoint grid and padding.
spectrum = dx*np.exp(-2j*np.pi*fx*x_start)*np.fft.fftshift(np.fft.fft(padded_field))
q = fx-fi
exact = width*np.sinc(width*q)*np.exp(-2j*np.pi*q[:, None]*positions).sum(axis=1)

if tone == 'bars':
    exact = -exact  # Full bars spectrum also has a unit delta at fi.

# %% CHECK AND INTERPRET
clipped = np.any(abs(positions)+width/2 > sampling_span/2)
band = abs(fx) <= 0.015
error = np.max(abs(spectrum[band]-exact[band]))/feature_width
print(f'dx={dx:g} nm; FFT frequency spacing={1/(len(padded_field)*dx):g} cycles/nm')
print(f'Complex regular-part FFT error / total feature width, |fx| <= 0.015: {error:.6g}')
if clipped:
    print('WARNING: sampling span clips the physical mask; padding cannot restore omitted field.')
if tone == 'bars':
    print('Transparent exterior: FFT the localized exit_field - incident. The full spectrum also has delta(fx-fi).')
print('Centre separations from left to right (nm):', separations)
print('Sampling span and N set dx. Display span only crops the spatial plots.')
print('Zero-padding samples the same stored-record spectrum more densely; it adds no openings.')

# %% GRAPHICS
if __name__ == '__main__':
    plt = pyplot(show_plot)
    figure, axes = plt.subplots(2, 2, figsize=(11, 6), layout='constrained')
    axes[0, 0].plot(x, abs(exit_field))
    axes[1, 0].plot(x, np.where(mask > 0, np.angle(exit_field), np.nan), '.')
    axes[0, 0].set_ylabel('Exit amplitude')
    axes[1, 0].set_ylabel('Exit phase (rad)')
    for ax in axes[:, 0]:
        ax.set(xlabel='x (nm)', xlim=(-display_span/2, display_span/2))
    # Dense analytical curve remains independent of the FFT bins.
    dense_fx = np.linspace(-0.015, 0.015, 12001)
    dense_q = dense_fx-fi
    dense_exact = width*np.sinc(width*dense_q)*np.exp(-2j*np.pi*dense_q[:, None]*positions).sum(axis=1)
    if tone == 'bars':
        dense_exact = -dense_exact
    axes[0, 1].plot(dense_fx, abs(dense_exact), label='Analytical regular part' if tone == 'bars' else 'Analytical')
    axes[0, 1].plot(fx[band], abs(spectrum[band]), '.', label='FFT of background-subtracted field' if tone == 'bars' else 'Sampled FT')
    def visible_phase(values):
        return np.where(abs(values) > feature_width*1e-6, np.angle(values), np.nan)
    axes[1, 1].plot(dense_fx, visible_phase(dense_exact))
    axes[1, 1].plot(fx[band], visible_phase(spectrum[band]), '.')
    axes[0, 1].set_ylabel('Spectral amplitude (nm)')
    axes[1, 1].set_ylabel('Spectral phase (rad)')
    for ax in axes[:, 1]:
        ax.set(xlabel='fx (cycles/nm)', xlim=(-0.015, 0.015))
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    if tone == 'bars':
        carrier_axis=axes[0,1].twinx()
        carrier_axis.vlines(fi,0,1,color='#c76500',lw=2)
        carrier_axis.plot([fi],[1],'^',color='#c76500')
        carrier_axis.set(ylim=(0,1.3),ylabel='Carrier delta weight',yticks=[0,1])
    axes[0, 1].legend()
    figure.suptitle('Finite chirped slit array')
    # %% NUMERICAL SUMMARY
    print('Finite openings have a continuous spectrum. Bars add a unit carrier delta; curves show the regular part.')
    finish(figure, show_plot)
