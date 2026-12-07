"""9.5: Finite sections of an infinite bounded chirp; lengths nm.

No ordinary infinite FT is claimed. Compare normalized finite-section FTs.
"""
from pathlib import Path
import sys
import numpy as np
_scripts_directory=str(Path(__file__).resolve().parents[1])
if _scripts_directory not in sys.path:sys.path.insert(0,_scripts_directory)
from _common import pyplot,finish

# %% INPUT PARAMETERS
J=8  # Compare features -J..J and -2J..2J of the SAME infinite position rule.
dc,variation,transition=600.,150.,5.
width=200.
wavelength,angle=500.,0.
nominal_dx=.5
padding_each_side=0  # 0, 1 or 3 times N zeros per side; adds no features.
display_span=12000.
show_plot=True

# %% SETUP: build anchored positions, never recenter the growing sections
if not isinstance(J,int) or J<1:raise ValueError('J must be a positive integer.')
if not np.all(np.isfinite([dc,variation,transition,width])) or transition<=0 or width<=0 or dc-abs(variation)<=width:
    raise ValueError('Require positive transition scale and dc-|variation| > width.')
if wavelength<=0 or abs(angle)>=90 or nominal_dx<=0 or padding_each_side not in (0,1,3):raise ValueError('Check illumination/sampling parameters.')
fi=np.sin(np.deg2rad(angle))/wavelength
probes=np.linspace(-.006,.006,4001)
sections=[]

# %% NUMERICAL CALCULATION
for half_count in (J,2*J):
    right=np.cumsum(dc+variation*np.tanh(np.arange(half_count)/transition))
    left=-np.cumsum(dc+variation*np.tanh(-np.arange(1,half_count+1)/transition))
    centres=np.r_[left[::-1],0.,right]
    length=400*np.ceil((2*max(abs(centres))+width+800)/400)
    N=int(np.ceil(length/nominal_dx));dx=length/N
    x=-length/2+(np.arange(N)+.5)*dx
    mask=np.any(abs(x[:,None]-centres)<width/2,axis=1).astype(float)
    field=mask*np.exp(2j*np.pi*fi*x)
    pad=padding_each_side*N;stored=np.pad(field,(pad,pad))
    f=np.fft.fftshift(np.fft.fftfreq(len(stored),dx))
    A=dx*np.exp(-2j*np.pi*f*(x[0]-pad*dx))*np.fft.fftshift(np.fft.fft(stored))
    scale=len(centres)*width
    def exact(frequency,positions=centres):
        q=np.asarray(frequency)-fi
        return width*np.sinc(width*q)*np.exp(-2j*np.pi*q[:,None]*positions).sum(axis=1)
    band=abs(f)<=.006
    error=max(abs(A[band]-exact(f[band])))/scale
    sections.append(dict(centres=centres,x=x,mask=mask,field=field,f=f[band],A=A[band]/scale,
                         exact=exact(probes)/scale,scale=scale,error=error))

# %% CHECK AND INTERPRET
np.testing.assert_array_equal(sections[0]['centres'],sections[1]['centres'][J:-J])
for record in sections:print(f"{len(record['centres'])} features; normalized complex FFT error={record['error']:.3g}")
print('Growing the section adds real features; padding does not. x0 remains at 0.')
print('Spectra are normalized by represented total open width, not an ordinary infinite FT or a convergence guarantee.')

# %% GRAPHICS
if __name__=='__main__':
    plt=pyplot(show_plot);fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    for record,label in zip(sections,('Smaller section','Larger section')):
        axes[0,0].plot(record['x'],record['mask'],label=label)
        axes[0,1].plot(probes,abs(record['exact']),label=label)
    small=sections[0]
    axes[0,1].plot(small['f'],abs(small['A']),'.',ms=2,label='Smaller-section FFT')
    axes[1,0].plot(small['x'],np.where(small['mask']>0,np.angle(small['field']),np.nan))
    axes[1,1].plot(probes,np.where(abs(small['exact'])>1e-6,np.angle(small['exact']),np.nan))
    axes[1,1].plot(small['f'],np.where(abs(small['A'])>1e-6,np.angle(small['A']),np.nan),'.',ms=2)
    for ax in axes[:,0]:ax.set(xlabel='x (nm)',xlim=(-display_span/2,display_span/2))
    for ax in axes[:,1]:ax.set(xlabel='fx (cycles/nm)',xlim=(-.006,.006))
    axes[0,0].set_ylabel('Section transmission');axes[1,0].set_ylabel('Smaller-section exit phase (rad)')
    axes[0,1].set_ylabel('FT magnitude / represented open width');axes[1,1].set_ylabel('Smaller-section spectral phase (rad)')
    axes[0,0].legend();axes[0,1].legend()
    # %% NUMERICAL SUMMARY
    finish(fig,show_plot)
