"""9.6: estimate geometric edge PSD from finite synthetic traces.
Coordinates/displacements nm; one-sided PSD nm^3; frequencies cycles/nm.
This is geometric roughness, not optical intensity. Defaults match notebook 9.6.
Use --no-show and optionally --save-dir DIRECTORY.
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


# %% SETUP: one fixed realization; normal coherent unit illumination.
geometry = rough_mask_geometry(seed, sigma, correlation_length, relationship)
# %% NUMERICAL CALCULATION: demean, Hann taper, DFT and one-sided normalization.
from wave_optics.rough_edge_psd import edge_psd
traces=geometry['deviations'][...,:-1].copy()
traces-=traces.mean(axis=-1,keepdims=True)
dy=geometry['y'][1]-geometry['y'][0]
n=traces.shape[-1]
window=np.hanning(n)
window_power=np.mean(window**2)
frequency=np.fft.rfftfreq(n,dy)
psd=dy/(n*window_power)*abs(np.fft.rfft(traces*window,axis=-1))**2
psd[...,1:-1]*=2  # N is even; DC and Nyquist are not doubled.
target=2*np.sqrt(np.pi)*sigma**2*correlation_length*np.exp(-(np.pi*correlation_length*frequency)**2)

# %% CHECK AND INTERPRET: Parseval checks scaling, not statistical accuracy.
weighted_variance=np.mean((traces*window)**2,axis=-1)/window_power
assert np.allclose(psd.sum(axis=-1)/(n*dy),weighted_variance,rtol=1e-12,atol=1e-14)
assert np.allclose(psd,edge_psd(geometry)['psd'])

# %% NUMERICAL SUMMARY
print(f'Trace length {n*dy:g} nm; spacing {dy:g} nm; df={1/(n*dy):g} cycles/nm.')
print(f'Mean taper-weighted variance: {weighted_variance.mean():.8g} nm^2.')
print('Finite estimates fluctuate around a generation target; correlated edges are not independent samples.')

# %% GRAPHICS
if __name__=='__main__':
    plt=pyplot(show_plot)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    axes[0].plot(geometry['y'][:-1],traces[len(geometry['centres'])//2,0])
    axes[0].set(xlabel='y (nm)',ylabel='Displacement (nm)',title='One fixed edge trace')
    axes[1].loglog(frequency[1:],np.maximum(psd.mean(axis=(0,1))[1:],1e-14),label='Finite edge estimates')
    axes[1].loglog(frequency[1:],np.maximum(target[1:],1e-14),'--',label='Gaussian target')
    axes[1].set(xlabel='f_y (cycles/nm)',ylabel='One-sided edge PSD (nm^3)',xlim=(1/(n*dy),.1),ylim=(1e-8,1e4))
    axes[1].legend(); finish(fig,show_plot)
