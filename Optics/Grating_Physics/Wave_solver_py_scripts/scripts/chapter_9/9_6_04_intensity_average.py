"""9.6: average intensities of fixed coherent masks, not complex fields.
Lengths nm; same finite section/grid/tone/seed sequence as notebook 9.6.
R=1 is one mask; larger R samples different geometries, not a partially coherent source.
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

spacing = 2.
realizations = 5
p = 5
q = 3  # An off-axis component for the running-mean diagnostic.

# %% SETUP: one fixed realization; normal coherent unit illumination.
geometry = rough_mask_geometry(seed, sigma, correlation_length, relationship)
from wave_optics.rough_mask_spectrum import finite_field_spectrum
from wave_optics.rough_mask_average import MaskIntensityAverage
sampled=sample_rough_exit(geometry,spacing,tone)
area=(sampled['bounds'][1]-sampled['bounds'][0])*(sampled['bounds'][3]-sampled['bounds'][2])
assert isinstance(realizations,int) and 1<=realizations<=50

# %% NUMERICAL CALCULATION: preserve complex fields until each intensity is formed.
fields=[]
for r in range(realizations):
    g=rough_mask_geometry(seed+r,sigma,correlation_length,relationship)
    s=sample_rough_exit(g,spacing,tone)
    fx,fy,transformed=finite_field_spectrum(s['field'],s,padding=2)
    ix=abs(fx*g['period'])<=3.5; iy=abs(fy)<=.03
    fields.append(transformed[np.ix_(iy,ix)]/area)
fields=np.array(fields); fx=fx[ix]; fy=fy[iy]
intensities=abs(fields)**2
mean_intensity=np.mean(intensities,axis=0)
mean_field_intensity=abs(np.mean(fields,axis=0))**2

# %% CHECK AND INTERPRET: arithmetic mean reproduces the notebook's ensemble engine.
engine=MaskIntensityAverage(geometry,sampled)
reference=engine.summary(realizations,'finite')
assert np.allclose(mean_intensity,reference['mean'])
assert np.all(mean_intensity-mean_field_intensity>=-1e-14)
if realizations==1: assert np.allclose(mean_intensity,intensities[0])
fx_selected=p/(sampled['bounds'][1]-sampled['bounds'][0]); fy_selected=q/(sampled['bounds'][3]-sampled['bounds'][2])
ix=int(np.argmin(abs(fx-fx_selected))); iy=int(np.argmin(abs(fy-fy_selected)))
samples=intensities[:,iy,ix]; counts=np.arange(1,realizations+1)
running=np.cumsum(samples)/counts

# %% NUMERICAL SUMMARY
print(f'{realizations} coherent masks; seeds {seed} through {seed+realizations-1}.')
print(f'Max difference from notebook intensity mean: {np.max(abs(mean_intensity-reference["mean"])):.3e}')
print(f'Running mean at ({fx[ix]*1000:g}, {fy[iy]*1000:g}) cycles/um: {running[-1]:.6g}')
print('A small collection does not establish a converged population mean.')

# %% GRAPHICS
if __name__=='__main__':
    plt=pyplot(show_plot)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    axes[0].semilogy(fy*1000,np.maximum(intensities[0,:,ix],1e-12),label='First mask')
    axes[0].semilogy(fy*1000,np.maximum(mean_intensity[:,ix],1e-12),label='Intensity mean')
    axes[0].set(xlabel='f_y (cycles/um)',ylabel='|F/A|^2',ylim=(1e-9,1),title=f'Cut at f_x = {fx[ix]*1000:g} cycles/um')
    axes[0].legend()
    axes[1].plot(counts,running,'o-')
    axes[1].set(xlabel='Number of masks R',ylabel='Mean spectral weight',title=f'Selected component: p={p}, q={q}')
    finish(fig,show_plot)
