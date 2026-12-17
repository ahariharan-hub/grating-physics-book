"""9.6: one coherent rough thin mask, paired edges and tone.
Coordinates nm. White transmits (t=1); black blocks (t=0).
Edit INPUT PARAMETERS; run # %% sections in order. No partial-coherence model.
Use --no-show and optionally --save-dir DIRECTORY; no files saved by default.
"""
from pathlib import Path
import sys
import numpy as np
_scripts_directory = str(Path(__file__).resolve().parents[1])
if _scripts_directory not in sys.path:
    sys.path.insert(0, _scripts_directory)
from _common import pyplot, finish
from wave_optics.rough_grating_intro import rough_mask_geometry
from wave_optics.rough_mask_sampling import sample_rough_exit

# %% INPUT PARAMETERS: same synthetic mask as notebook 9.6; all lengths nm.
seed = 17
sigma = 3.
correlation_length = 50.
relationship = 'independent'  # 'correlated' or 'anti-correlated'
tone = 'openings'  # 'lines' complements within the same finite section.
show_plot = '--no-show' not in sys.argv

spacing = 2.

# %% SETUP: one fixed realization; normal coherent unit illumination.
geometry = rough_mask_geometry(seed, sigma, correlation_length, relationship)
# %% NUMERICAL CALCULATION: sample transmission; inspect central band width/centre.
sampled = sample_rough_exit(geometry, spacing, tone)
j = len(geometry['centres'])//2
width = geometry['right'][j]-geometry['left'][j]
centre = (geometry['right'][j]+geometry['left'][j])/2-geometry['centres'][j]

# %% CHECK AND INTERPRET: tone changes transmission, not the physical edges.
other = sample_rough_exit(geometry, spacing, 'lines' if tone=='openings' else 'openings')
assert np.array_equal(sampled['field']+other['field'], np.ones_like(sampled['field']))
assert np.allclose(width, geometry['width']+geometry['deviations'][j,1]-geometry['deviations'][j,0])
if relationship=='correlated': assert np.allclose(width, geometry['width'])
if relationship=='anti-correlated': assert np.allclose(centre, 0)

# %% NUMERICAL SUMMARY
print(f'Seed {seed}; tone {tone}; pairing {relationship}; edge RMS {sigma:g} nm.')
print(f'Paired-band width RMS variation: {np.std(width):.6g} nm; centre RMS: {np.std(centre):.6g} nm.')
print('One fixed geometry and coherent field; changing the seed selects another mask.')

# %% GRAPHICS
if __name__=='__main__':
    plt=pyplot(show_plot)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    axes[0].imshow(abs(sampled['field']),origin='lower',extent=sampled['bounds'],cmap='gray',vmin=0,vmax=1,aspect='auto')
    axes[0].set(xlabel='x (nm)',ylabel='y (nm)',title=f'Fixed mask, seed {seed}')
    axes[1].plot(geometry['y'],geometry['deviations'][j,0],label='Left edge')
    axes[1].plot(geometry['y'],geometry['deviations'][j,1],'--',label='Right edge')
    axes[1].set(xlabel='y (nm)',ylabel='Edge displacement (nm)',title='Paired central band')
    axes[1].legend()
    finish(fig,show_plot)
