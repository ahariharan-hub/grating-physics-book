"""9.5: Choose a compound cell and repeat it finitely. Lengths nm; no widgets."""
from pathlib import Path
import sys
import numpy as np
_scripts_directory=str(Path(__file__).resolve().parents[1])
if _scripts_directory not in sys.path:sys.path.insert(0,_scripts_directory)
from _common import pyplot,finish

# %% INPUT PARAMETERS: edit the chosen cell here
P=1600.  # Cell length; local coordinates [-P/2,P/2]
local_positions=np.array([-300.,300.])
local_widths=np.array([200.,200.])
K=3
wavelength,angle=500.,0.
inverted=False  # Full screen complement: transparent exterior when True.
nominal_dx=.5
padding_each_side=0  # 0, 1 or 3 times N zeros on each side.
show_plot=True

# %% SETUP: validate without silently altering the geometry
if not np.isfinite(P) or P<=0 or not isinstance(K,int) or K<1:
    raise ValueError('Use positive cell length and integer cell count.')
if (local_positions.ndim!=1 or not len(local_positions) or local_widths.shape!=local_positions.shape
    or not np.all(np.isfinite(local_positions)) or not np.all(np.isfinite(local_widths))
    or np.any(local_widths<=0)):
    raise ValueError('Provide one positive width per finite local opening position.')
order=np.argsort(local_positions);local_positions=local_positions[order];local_widths=local_widths[order]
if np.any(abs(local_positions)+local_widths/2>P/2):raise ValueError('Keep all openings inside the cell.')
if np.any(np.diff(local_positions)<=(local_widths[:-1]+local_widths[1:])/2):raise ValueError('Keep opaque gaps between openings.')
if local_positions[0]-local_widths[0]/2+P<=local_positions[-1]+local_widths[-1]/2:raise ValueError('Keep a gap at the cell boundary.')
if wavelength<=0 or abs(angle)>=90 or nominal_dx<=0 or padding_each_side not in (0,1,3):raise ValueError('Check illumination and numerical parameters.')
offsets=(np.arange(K)-(K-1)/2)*P
positions=(offsets[:,None]+local_positions).ravel();widths=np.tile(local_widths,K)
length=400*np.ceil((K*P+800)/400);N=int(np.ceil(length/nominal_dx));dx=length/N
x=-length/2+(np.arange(N)+.5)*dx
fi=np.sin(np.deg2rad(angle))/wavelength

# %% NUMERICAL CALCULATION
base=np.any(abs(x[:,None]-positions)<widths/2,axis=1).astype(float)
transmission=1-base if inverted else base
incident=np.exp(2j*np.pi*fi*x);exit_field=transmission*incident
regular_field=exit_field-incident if inverted else exit_field
pad=padding_each_side*N;stored=np.pad(regular_field,(pad,pad))
f=np.fft.fftshift(np.fft.fftfreq(len(stored),dx))
A=dx*np.exp(-2j*np.pi*f*(x[0]-pad*dx))*np.fft.fftshift(np.fft.fft(stored))
def exact_spectrum(frequency):
    q=np.asarray(frequency)-fi
    cell=np.sum(local_widths*np.sinc(q[:,None]*local_widths)*np.exp(-2j*np.pi*q[:,None]*local_positions),axis=1)
    repetition=np.exp(-2j*np.pi*q[:,None]*offsets).sum(axis=1)
    return cell*repetition*(-1 if inverted else 1)

# %% CHECK AND INTERPRET
band=abs(f)<=.015
error=max(abs(A[band]-exact_spectrum(f[band])))/(K*sum(local_widths))
print(f'{K} cells; {len(local_positions)} features per cell; dx={dx:g} nm; normalized complex FFT error={error:.3g}')
print('Change local positions/widths for cell structure; change K/P for repetition.')
if inverted:print('The full bars spectrum also has a unit carrier delta; curves show only its regular part.')

# %% GRAPHICS
if __name__=='__main__':
    plt=pyplot(show_plot);fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    axes[0,0].plot(x,abs(exit_field));axes[1,0].plot(x,np.where(transmission>0,np.angle(exit_field),np.nan))
    for ax in axes[:,0]:
        for edge in np.r_[offsets-P/2,offsets[-1]+P/2]:ax.axvline(edge,color='.65',ls=':')
        ax.set_xlabel('x (nm)')
    dense=np.linspace(-.015,.015,12001);exact=exact_spectrum(dense)
    axes[0,1].plot(dense,abs(exact),label='Analytical regular part');axes[0,1].plot(f[band],abs(A[band]),'.',label='Sampled FT')
    threshold=K*sum(local_widths)*1e-6
    axes[1,1].plot(dense,np.where(abs(exact)>threshold,np.angle(exact),np.nan))
    axes[1,1].plot(f[band],np.where(abs(A[band])>threshold,np.angle(A[band]),np.nan),'.')
    if inverted:
        carrier=axes[0,1].twinx();carrier.vlines(fi,0,1,color='#c76500');carrier.set(ylim=(0,1.3),ylabel='Carrier delta weight',yticks=[0,1])
    for ax in axes[:,1]:ax.set(xlabel='fx (cycles/nm)',xlim=(-.015,.015))
    axes[0,0].set_ylabel('Exit amplitude');axes[1,0].set_ylabel('Exit phase (rad)')
    axes[0,1].set_ylabel('Regular spectral amplitude (nm)');axes[1,1].set_ylabel('Regular spectral phase (rad)')
    axes[0,1].legend()
    # %% NUMERICAL SUMMARY
    finish(fig,show_plot)
