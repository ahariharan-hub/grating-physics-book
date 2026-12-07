"""9.5: Infinite repetition of an editable compound cell; one-cell FFT.

Lengths nm, frequencies cycles/nm; unit plane wave; exp(-i omega t).
The FFT acts on the periodic mask, and incidence shifts the spectral lines.
"""
from pathlib import Path
import sys
import numpy as np
_scripts_directory=str(Path(__file__).resolve().parents[1])
if _scripts_directory not in sys.path:sys.path.insert(0,_scripts_directory)
from _common import pyplot,finish

# %% INPUT PARAMETERS
P=1600.
local_positions=np.array([-300.,300.])
local_widths=np.array([200.,200.])
samples=3200
shown_orders=12
display_cells=5  # Display only; physical repetition is infinite.
wavelength,angle=500.,0.
inverted=False
show_plot=True

# %% SETUP: one complete physical cell, no zero-padding
if not np.isfinite(P) or P<=0:raise ValueError('Cell length must be positive.')
if (local_positions.ndim!=1 or not len(local_positions) or local_widths.shape!=local_positions.shape
    or not np.all(np.isfinite(local_positions)) or not np.all(np.isfinite(local_widths)) or np.any(local_widths<=0)):
    raise ValueError('Provide finite positions and one positive width per feature.')
order=np.argsort(local_positions);local_positions=local_positions[order];local_widths=local_widths[order]
if np.any(abs(local_positions)+local_widths/2>P/2):raise ValueError('Every feature must fit inside the cell.')
if np.any(np.diff(local_positions)<=(local_widths[:-1]+local_widths[1:])/2):raise ValueError('Keep opaque gaps between openings.')
if local_positions[0]-local_widths[0]/2+P<=local_positions[-1]+local_widths[-1]/2:raise ValueError('Keep a gap at the cell boundary.')
if not isinstance(samples,int) or samples<2 or not isinstance(shown_orders,int) or not 0<=shown_orders<samples/2:raise ValueError('Check samples and shown orders.')
if not isinstance(display_cells,int) or display_cells<1 or wavelength<=0 or abs(angle)>=90:raise ValueError('Check display and illumination parameters.')
dx=P/samples;x=-P/2+(np.arange(samples)+.5)*dx
mask=np.any(abs(x[:,None]-local_positions)<local_widths/2,axis=1).astype(float)
if inverted:mask=1-mask
fi=np.sin(np.deg2rad(angle))/wavelength

# %% NUMERICAL CALCULATION
m=np.arange(-shown_orders,shown_orders+1)
raw=np.fft.fft(mask)/samples
coefficients=raw[m % samples]*np.exp(-2j*np.pi*m*x[0]/P)
q=m/P
exact=np.sum(local_widths*np.sinc(q[:,None]*local_widths)*np.exp(-2j*np.pi*q[:,None]*local_positions),axis=1)/P
if inverted:exact=(m==0).astype(float)-exact
frequencies=fi+m/P

# %% CHECK AND INTERPRET
error=max(abs(coefficients-exact))
print(f'One computed cell: P={P:g} nm; N={samples}; dx={dx:g} nm; max complex coefficient error={error:.3g}')
print('Stems show dimensionless line weights, not delta heights. Display cells add no physical edges.')
print('Tilt shifts the line positions; it does not change the mask coefficients.')

# %% GRAPHICS
if __name__=='__main__':
    plt=pyplot(show_plot);fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    view_x=np.linspace(-display_cells*P/2,display_cells*P/2,12001)
    local=(view_x+P/2)%P-P/2
    view_mask=np.any(abs(local[:,None]-local_positions)<local_widths/2,axis=1).astype(float)
    if inverted:view_mask=1-view_mask
    exit_field=view_mask*np.exp(2j*np.pi*fi*view_x)
    axes[0,0].plot(view_x,abs(exit_field));axes[0,0].axvspan(-P/2,P/2,color='lightblue',alpha=.4,label='Computed cell')
    axes[0,0].legend()
    axes[1,0].plot(view_x,np.where(view_mask>0,np.angle(exit_field),np.nan))
    axes[0,1].vlines(frequencies,0,abs(exact),label='Analytical |c_m|')
    axes[0,1].plot(frequencies,abs(coefficients),'o',label='One-cell FFT');axes[0,1].legend()
    def phase(values):
        output=np.where(abs(values)>1e-8,np.angle(values),np.nan)
        output[np.isclose(abs(output),np.pi)]=np.pi
        return output
    axes[1,1].plot(frequencies,phase(exact),'o');axes[1,1].plot(frequencies,phase(coefficients),'+')
    for ax in axes[:,0]:ax.set_xlabel('x (nm)')
    for ax in axes[:,1]:ax.set_xlabel('fx = fi + m/P (cycles/nm)')
    axes[0,0].set_ylabel('Exit amplitude');axes[1,0].set_ylabel('Exit phase (rad)')
    axes[0,1].set_ylabel('Coefficient magnitude');axes[1,1].set_ylabel('Coefficient phase (rad)')
    # %% NUMERICAL SUMMARY
    finish(fig,show_plot)
