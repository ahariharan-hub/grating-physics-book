"""9.4, worked example 1: Construct the Gaussian-illuminated exit field.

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
waist = 8.0
centre_fraction = 0.0          # Try 0.5: beam centred on an opaque strip.
peak_amplitude = 1.0
show_plot = True

# %% SETUP: coordinates, sampling and constants
centre = centre_fraction * period
x = np.linspace(centre - 8*waist, centre + 8*waist, 32001)
local_x = (x + period/2) % period - period/2

# %% NUMERICAL CALCULATION
mask = (abs(local_x) < open_fraction*period/2).astype(float)
incident = peak_amplitude * np.exp(-((x-centre)/waist)**2)
exit_field = (mask * incident).astype(complex)
phase = np.where(abs(exit_field) > 1e-8, np.angle(exit_field), np.nan)
incident_power = np.trapezoid(abs(incident)**2, x)
transmitted_power = np.trapezoid(abs(exit_field)**2, x)

# %% CHECK AND INTERPRET
exact_incident_power = peak_amplitude**2 * waist * np.sqrt(np.pi/2)
assert np.isclose(incident_power, exact_incident_power, rtol=1e-10)
assert 0 <= transmitted_power <= incident_power
assert np.all(exit_field[mask == 0] == 0)
print('Fixed peak amplitude: changing waist also changes incident power per unit y.')

# %% GRAPHICS
if __name__ == '__main__':
    plt = pyplot(show_plot)
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
    axes[0].plot(x, incident, label='Incident')
    axes[0].plot(x, abs(exit_field), label='Exit')
    axes[0].set(xlim=(centre-3*waist, centre+3*waist), xlabel='x (um)', ylabel='Amplitude')
    axes[0].legend()
    axes[1].plot(x, phase)
    axes[1].set(xlim=(centre-3*waist, centre+3*waist), xlabel='x (um)', ylabel='Exit phase (rad)')
    # %% NUMERICAL SUMMARY
    print(f'Incident integral: {incident_power:.6g}; transmitted: {transmitted_power:.6g}')
    print('Power proxy is integrated |U|^2 per unit y; this is a prescribed mask model.')
    finish(figure, show_plot)
