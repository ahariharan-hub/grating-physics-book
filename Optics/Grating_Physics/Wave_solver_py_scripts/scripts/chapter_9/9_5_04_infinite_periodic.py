"""9.5: Infinite periodic grating, one-cell FFT and Bloch-shifted spectral lines.

Lengths nm, frequencies cycles/nm; unit-amplitude illumination, exp(-i omega t).
Compute the periodic mask coefficients, not an ordinary FFT of the tilted exit field.
Zero-padding the cell would change the represented mask and is deliberately omitted.
"""
from pathlib import Path
import sys
import numpy as np
_scripts_directory=str(Path(__file__).resolve().parents[1])
if _scripts_directory not in sys.path:
    sys.path.insert(0,_scripts_directory)
from _common import pyplot,finish

# %% INPUT PARAMETERS
wavelength,angle = 500.,0.
kx_inc=2*np.pi/wavelength*np.sin(np.deg2rad(angle))
f_i=kx_inc/(2*np.pi)
show_plot=True
tone="openings"  # "openings" or "bars" (complement within each period)
d,w4 = 600.,200.
samples4 = 1200  # Stored samples in ONE period; computation span is d
shown_orders = 8
display_cells = 5  # Display only; no physical truncation or zero-padding
dx4=d/samples4
x4=-d/2+(np.arange(samples4)+.5)*dx4
t4=(abs(x4)<w4/2).astype(float)
if tone not in ('openings','bars'): raise ValueError('Choose openings or bars.')
if tone=='bars': t4=1-t4
U4=t4*np.exp(1j*kx_inc*x4)
m4=np.arange(-shown_orders,shown_orders+1)
if not (0 < w4 < d and shown_orders < samples4/2):
    raise ValueError('Require 0 < w4 < d and shown_orders < N/2.')
c4_fft=np.fft.fft(t4)/samples4
c4_num=c4_fft[m4 % samples4]*np.exp(-2j*np.pi*m4*x4[0]/d)
c4_exact=(w4/d)*np.sinc(m4*w4/d)
if tone=='bars': c4_exact=(m4==0).astype(float)-c4_exact
f4=f_i+m4/d
print('One-cell Fourier coefficient error =',max(abs(c4_num-c4_exact)))


# %% GRAPHICS
if __name__ == "__main__":
    plt=pyplot(show_plot)
    x4_display=np.linspace(-display_cells*d/2,display_cells*d/2,3001)
    x4_local=(x4_display+d/2)%d-d/2
    t4_display=(abs(x4_local)<w4/2).astype(float)
    if tone=='bars': t4_display=1-t4_display
    U4_display=t4_display*np.exp(1j*kx_inc*x4_display)
    fig,axes=plt.subplots(2,2,figsize=(10,5),layout='constrained')
    axes[0,0].plot(x4_display,abs(U4_display))
    axes[0,0].axvspan(-d/2,d/2,color='lightblue',alpha=.4,label='Computed cell')
    axes[0,0].legend()
    axes[1,0].plot(x4_display,np.where(t4_display>0,np.angle(U4_display),np.nan))
    axes[0,1].vlines(f4,0,abs(c4_exact),label='Analytical line weights')
    axes[0,1].plot(f4,abs(c4_num),'o',label='One-cell FFT')
    axes[0,1].legend()
    good4=abs(c4_exact)>1e-8
    phase4=np.angle(c4_num); phase4[np.isclose(abs(phase4),np.pi)]=np.pi
    axes[1,1].plot(f4[good4],np.where(c4_exact[good4]<0,np.pi,0),'o')
    axes[1,1].plot(f4[good4],phase4[good4],'+')
    for ax in axes[:,0]: ax.set_xlabel('x (nm)')
    for ax in axes[:,1]: ax.set_xlabel('fx = fi + m/d (cycles/nm)')
    axes[0,0].set_ylabel('Exit amplitude'); axes[1,0].set_ylabel('Exit phase (rad)')
    axes[0,1].set_ylabel('Coefficient magnitude'); axes[1,1].set_ylabel('Coefficient phase (rad)')
    finish(fig,show_plot)
