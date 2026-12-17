"""9.6: fixed geometry, refined pixels and selected complex coefficients.
Lengths nm. Supercell indices: fx=p/Lx, fy=q/Ly. Unit coherent illumination.
The finest grid is a numerical reference, not an exact solution.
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

spacings = (20.,10.,5.,2.,1.)
harmonics = np.array([(5,0),(5,1),(6,2)])  # Edit any integer pairs.

# %% SETUP: one fixed realization; normal coherent unit illumination.
geometry=rough_mask_geometry(seed,sigma,correlation_length,relationship)
lx=len(geometry['centres'])*geometry['period']; ly=geometry['y'][-1]-geometry['y'][0]
assert harmonics.ndim==2 and harmonics.shape[1]==2 and len(harmonics)>0
assert np.all(np.isfinite(harmonics)) and np.all(harmonics==np.round(harmonics))
assert len(spacings)>=2 and all(step>0 for step in spacings)

# %% NUMERICAL CALCULATION: direct physical-coordinate sums, not FFT-bin guesses.
coefficients=[]; grid_steps=[]; resolved=[]
for spacing in spacings:
    s=sample_rough_exit(geometry,spacing,tone); field=s['field']
    row=[]
    for p,q in harmonics:
        phase=np.exp(-2j*np.pi*(p*s['x'][None,:]/lx+q*s['y'][:,None]/ly))
        row.append(np.mean(field*phase))
    coefficients.append(row); grid_steps.append(max(s['dx'],s['dy']))
    resolved.append((abs(harmonics[:,0])<field.shape[1]/2)&(abs(harmonics[:,1])<field.shape[0]/2))
coefficients=np.asarray(coefficients); grid_steps=np.asarray(grid_steps)
reference_index=int(np.argmin(grid_steps))
errors=abs(coefficients-coefficients[reference_index])

# %% CHECK AND INTERPRET: compare with cached-grid notebook coefficients.
from wave_optics.rough_mask_spectrum import sampling_convergence,select_convergence_harmonics
check=select_convergence_harmonics(sampling_convergence(geometry,tone,spacings,harmonics),harmonics)
for j,pair in enumerate(harmonics):
    k=np.flatnonzero(np.all(check['harmonics']==pair,axis=1))[0]
    assert np.allclose(coefficients[:,j],check['coefficients'][:,k],atol=2e-14)
assert np.all(errors[reference_index]==0)

# %% NUMERICAL SUMMARY
print(f'Fixed mask seed {seed}; tone {tone}; section {lx:g} x {ly:g} nm.')
for j,(p,q) in enumerate(harmonics):
    print(f'C({p},{q}): frequencies ({p/lx*1000:g},{q/ly*1000:g}) cycles/um; differences {errors[:,j]}')
if not np.asarray(resolved).all(): print('WARNING: some selected orders reach/exceed a grid Nyquist limit and alias.')
print('Agreement is local to these coefficients; no global convergence claim.')

# %% GRAPHICS
if __name__=='__main__':
    plt=pyplot(show_plot)
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    keep=np.arange(len(grid_steps))!=reference_index
    for j,(p,q) in enumerate(harmonics):
        ax.loglog(grid_steps[keep],np.maximum(errors[keep,j],1e-16),'o-',label=f'C({p},{q})')
    ax.set_xticks(grid_steps,labels=[f'{step:g}' for step in grid_steps]); ax.invert_xaxis()
    ax.set(xlabel='Maximum pixel spacing (nm)',ylabel='|C - C_finest|',title='Same mask, different pixel grids')
    ax.legend(); ax.grid(True,alpha=.2); finish(fig,show_plot)
