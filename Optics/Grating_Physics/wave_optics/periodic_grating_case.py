"""One-cell Fourier coefficients of an infinite periodic rectangular mask (nm)."""
import numpy as np
import ipywidgets as widgets
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from .plotting import figure_png
from .grating_intro import _close_widget_tree


def periodic_record(period=600., duty=1/3, wavelength=500., angle=0., samples=1200, orders=8, tone="openings"):
    """FFT the periodic mask, then shift its line positions by the incident carrier."""
    if not (period > 0 and 0 < duty < 1 and wavelength > 0 and abs(angle) < 90):
        raise ValueError('Require positive lengths, 0 < duty < 1, and |angle| < 90 degrees.')
    if int(samples) != samples or samples < 2 or int(orders) != orders or not 0 <= orders < samples/2:
        raise ValueError('Use integer samples and orders, with orders < samples/2.')
    if tone not in ("openings","bars"): raise ValueError("Choose openings or bars tone.")
    samples, orders = int(samples), int(orders)
    dx=period/samples
    x=-period/2+(np.arange(samples)+.5)*dx
    mask=(abs(x)<period*duty/2).astype(float)
    if tone=="bars": mask=1-mask
    m=np.arange(-orders,orders+1)
    # Midpoint origin correction; dx/period = 1/N.
    fft=np.fft.fft(mask)/samples
    numerical=fft[m % samples]*np.exp(-2j*np.pi*m*x[0]/period)
    exact=duty*np.sinc(m*duty)
    if tone=="bars": exact=(m==0).astype(float)-exact
    fi=np.sin(np.deg2rad(angle))/wavelength
    return dict(x=x,mask=mask,dx=dx,m=m,numerical=numerical,exact=exact,
                fi=fi,frequencies=fi+m/period,period=period,width=period*duty,tone=tone)


class PeriodicGratingExplorer:
    """Display repeated cells; compute coefficients on exactly one cell."""
    def __init__(self):
        self.controls=dict(
            tone=widgets.Dropdown(options=[("Transmitting openings","openings"),("Opaque bars / transmitting gaps","bars")],value="openings",description="Mask tone",style={"description_width":"initial"}),
            period=widgets.FloatSlider(value=600,min=300,max=1200,step=50,description='Pitch d (nm)',style={'description_width':'initial'}),
            duty=widgets.FloatSlider(value=1/3,min=.1,max=.9,step=1/30,description='Feature fraction',readout_format='.2f'),
            wavelength=widgets.FloatSlider(value=500,min=400,max=800,step=25,description='Wavelength (nm)',style={'description_width':'initial'}),
            angle=widgets.FloatSlider(value=0,min=-45,max=45,step=5,description='Incidence (deg)',style={'description_width':'initial'}),
            samples=widgets.Dropdown(options=[60,120,600,1200,2400],value=1200,description='Samples / cell',style={'description_width':'initial'}),
            orders=widgets.IntSlider(value=8,min=1,max=20,description='Shown orders'),
            cells=widgets.IntSlider(value=5,min=1,max=9,step=2,description='Display cells'))
        self.picture=widgets.Image(format='png')
        self.note=widgets.HTML()
        numerical=widgets.Accordion(children=[widgets.VBox([self.controls[k] for k in ('samples','orders','cells')])],selected_index=None)
        numerical.set_title(0,'Numerical and display options')
        self.ui=widgets.VBox([widgets.HBox([self.controls['period'],self.controls['duty']]),self.controls['tone'],
                              widgets.HBox([self.controls['wavelength'],self.controls['angle']]),numerical,self.note,self.picture])
        self.figure=Figure(figsize=(11,8),layout='constrained'); FigureCanvasAgg(self.figure)
        self._closed=False
        for control in self.controls.values(): control.observe(self._update,names='value')
        self._update()

    def _update(self,change=None):
        v={k:c.value for k,c in self.controls.items()}
        self.data=d=periodic_record(**{k:v[k] for k in ('period','duty','wavelength','angle','samples','orders','tone')})
        self.figure.clear(); axes=self.figure.subplots(3,2)
        span=v['cells']*v['period']; x=np.linspace(-span/2,span/2,2401)
        local=(x+v['period']/2)%v['period']-v['period']/2
        mask=(abs(local)<d['width']/2).astype(float)
        if v['tone']=='bars': mask=1-mask
        z=np.linspace(0,1000,201); k=2*np.pi/v['wavelength']; kx=2*np.pi*d['fi']; kz=-np.sqrt(k*k-kx*kx)
        axes[0,0].imshow(np.cos(kx*x[None,:]+kz*z[:,None]),extent=[x[0],x[-1],0,z[-1]],origin='lower',aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1)
        axes[0,0].scatter(x[::4],np.zeros_like(x[::4]),c=mask[::4],cmap='gray',vmin=0,vmax=1,s=5)
        axes[0,0].set(title='Incident wave above repeated mask',ylabel='z (nm)')
        axes[0,1].plot(x,2*np.pi*d['fi']*x)
        axes[0,1].set(title='Incident surface phase (unwrapped)',ylabel='Phase (rad)')
        axes[1,0].plot(x,mask)
        axes[1,0].axvspan(-v['period']/2,v['period']/2,color='lightblue',alpha=.4,label='Computed cell')
        axes[1,0].legend(); axes[1,0].set(ylabel='Exit amplitude')
        phase=np.where(mask>0,np.angle(np.exp(2j*np.pi*d['fi']*x)),np.nan)
        axes[2,0].plot(x,phase); axes[2,0].set(ylabel='Exit phase (rad)')
        f=d['frequencies']; exact=d['exact']; num=d['numerical']
        axes[1,1].vlines(f,0,abs(exact),label='Analytical |c_m|')
        axes[1,1].plot(f,abs(num),'o',ms=4,label='One-cell FFT')
        axes[1,1].legend(); axes[1,1].set(ylabel='Line coefficient magnitude')
        good=abs(exact)>1e-8
        # Canonicalize real coefficients to avoid equivalent +/-pi display flips.
        axes[2,1].plot(f[good],np.where(exact[good]<0,np.pi,0),'o',label='Analytical')
        good_num=abs(num)>1e-8
        phase_num=np.angle(num); phase_num[np.isclose(abs(phase_num),np.pi)]=np.pi
        axes[2,1].plot(f[good_num],phase_num[good_num],'+',label='FFT')
        axes[2,1].set(ylabel='Coefficient phase (rad)')
        for ax in axes[:,0]: ax.set_xlabel('x (nm)')
        axes[0,1].set_xlabel('x (nm)')
        for ax in axes[1:,1]: ax.set_xlabel('fx = fi + m/d (cycles/nm)')
        for ax in axes.flat: ax.grid(alpha=.15)
        error=max(abs(num-exact))
        self.note.value=(f'One computed cell: d = {v["period"]:g} nm; w = {d["width"]:g} nm; '
                         f'dx = {d["dx"]:g} nm. Max coefficient error = {error:.3g}. '
                         'Stems show line weights, not delta heights. Display cells add no physical edges. '
                         'The tilted exit field is Bloch-periodic; the FFT acts on the periodic mask.')
        self.picture.value=figure_png(self.figure)

    def close(self):
        if self._closed: return
        self._closed=True
        for control in self.controls.values(): control.unobserve(self._update,names='value')
        self.figure.clear(); self.picture.value=b''
        _close_widget_tree(self.ui)
