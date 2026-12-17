"""9.6: continuous finite-aperture spectrum versus repeated-supercell coefficients.
Lengths nm; FFT frequencies cycles/nm, plotted cycles/um. Unit coherent input.
Weights |F/A|^2 and |C_pq|^2 are not diffraction efficiencies or detector intensity.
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
padding = 2  # Integer padding factor; finer frequency samples, same field.

# %% SETUP: one fixed realization; normal coherent unit illumination.
geometry = rough_mask_geometry(seed, sigma, correlation_length, relationship)
sampled=sample_rough_exit(geometry,spacing,tone)
field=sampled['field']; ny,nx=field.shape
xmin,xmax,ymin,ymax=sampled['bounds']; area=(xmax-xmin)*(ymax-ymin)

# %% NUMERICAL CALCULATION: physical pixel area and sample-origin phase.
assert isinstance(padding,int) and padding>=1
fx=np.fft.fftshift(np.fft.fftfreq(padding*nx,sampled['dx']))
fy=np.fft.fftshift(np.fft.fftfreq(padding*ny,sampled['dy']))
finite=np.fft.fftshift(np.fft.fft2(field,s=(padding*ny,padding*nx)))*sampled['dx']*sampled['dy']
finite*=np.exp(-2j*np.pi*(fy[:,None]*sampled['y'][0]+fx[None,:]*sampled['x'][0]))
sx=np.fft.fftshift(np.fft.fftfreq(nx,sampled['dx']))
sy=np.fft.fftshift(np.fft.fftfreq(ny,sampled['dy']))
coefficients=np.fft.fftshift(np.fft.fft2(field))/field.size
coefficients*=np.exp(-2j*np.pi*(sy[:,None]*sampled['y'][0]+sx[None,:]*sampled['x'][0]))

# %% CHECK AND INTERPRET: same section values, different physical continuation.
ix=np.array([np.argmin(abs(fx-f)) for f in sx]); iy=np.array([np.argmin(abs(fy-f)) for f in sy])
assert np.allclose(finite[np.ix_(iy,ix)]/area,coefficients,atol=2e-14)
assert np.isclose(np.sum(abs(coefficients)**2),np.mean(abs(field)**2))
from wave_optics.rough_mask_spectrum import finite_field_spectrum
assert np.allclose(finite,finite_field_spectrum(field,sampled,padding)[2],atol=1e-8)

# %% NUMERICAL SUMMARY
print(f'Finite section {xmax-xmin:g} x {ymax-ymin:g} nm; area {area:g} nm^2.')
print(f'Supercell spacings {1000/(xmax-xmin):g}, {1000/(ymax-ymin):g} cycles/um.')
print(f'Max common-frequency coefficient difference: {np.max(abs(finite[np.ix_(iy,ix)]/area-coefficients)):.3e}')
print('Zero outside gives a continuous spectrum; periodic continuation gives discrete lines.')

# %% GRAPHICS
if __name__=='__main__':
    plt=pyplot(show_plot)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,frequency,weights,label in [(axes[0],fx,abs(finite[np.argmin(abs(fy))]/area)**2,'Finite aperture'),
                                       (axes[1],sx,abs(coefficients[np.argmin(abs(sy))])**2,'Repeated supercell')]:
        use=abs(frequency*geometry['period'])<=3.5
        if ax is axes[0]: ax.semilogy(frequency[use]*1000,np.maximum(weights[use],1e-12))
        else:
            ax.set_yscale('log'); keep=use & (weights>1e-9)
            ax.bar(frequency[keep]*1000,weights[keep]-1e-9,bottom=1e-9,width=.6*1000/(xmax-xmin))
        ax.set(xlabel='f_x (cycles/um), f_y = 0',ylabel='Normalized spectral weight',ylim=(1e-9,1),title=label)
    finish(fig,show_plot)
