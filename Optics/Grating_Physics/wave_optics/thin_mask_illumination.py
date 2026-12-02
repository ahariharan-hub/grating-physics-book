"""Opt-in plane/Gaussian illumination extension of the chapter 9 exit-field view."""
import ipywidgets as widgets
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle
from .grating_intro import amplitude_grating, _close_widget_tree
from .plotting import figure_png


def waist_illuminated_mask(x, *, period=8., duty=.5, waist=8., centre=0., illumination='gaussian'):
    """Prescribed complex fields at z=0; all lengths share one unit."""
    if illumination not in ('plane','gaussian') or waist<=0:
        raise ValueError('Choose plane or Gaussian illumination and a positive waist.')
    x=np.asarray(x,dtype=float)
    mask=amplitude_grating(x,period,duty*period)
    local_x=(x+period/2)%period-period/2
    incident=np.ones_like(x) if illumination=='plane' else np.exp(-((x-centre)/waist)**2)
    copied=np.ones_like(x) if illumination=='plane' else np.exp(-((local_x-centre)/waist)**2)
    field=(mask*incident).astype(complex)
    phase=np.full(x.shape,np.nan)
    phase[np.abs(field)>1e-10]=0.
    return dict(x=x,transmission=mask,U_i=incident.astype(complex),U_exit=field,
                amplitude=abs(field),phase=phase,U_ordinary_pbc=(mask*copied).astype(complex),
                period_um=period,duty_cycle=duty,waist_um=waist,beam_center_um=centre,
                illumination=illumination)


def gaussian_mask_spectrum(kx, *, period=8., duty=.5, waist=8., centre=0.):
    """Analytical Fourier-series sum; Fourier convention exp(-i kx x)."""
    kx = np.asarray(kx, dtype=float)
    g = 2*np.pi/period
    limit = int(np.ceil((np.max(np.abs(kx))+12/waist)/g))+1
    result = np.zeros_like(kx, dtype=complex)
    for m in range(-limit, limit+1):
        q = kx-m*g
        result += duty*np.sinc(m*duty)*np.exp(-(waist*q/2)**2-1j*q*centre)
    return waist*np.sqrt(np.pi)*result


class ThinMaskIlluminationMixin:
    """Additional teaching mode; legacy 9.1 construction stays unchanged."""
    def _init_illumination_view(self):
        self._closed=False
        self._suspend_illumination=False
        style={'description_width':'125px'}
        layout=widgets.Layout(width='340px',max_width='100%')
        self.illumination=widgets.Dropdown(options=[('Plane wave','plane'),('Gaussian at waist','gaussian')],
            value='gaussian',description='Illumination',style=style,layout=layout)
        def slider(value,minimum,maximum,step,description):
            return widgets.FloatSlider(value=value,min=minimum,max=maximum,step=step,
                description=description,continuous_update=False,style=style,layout=layout)
        self.period=slider(8.,.5,20.,.5,'Period d (µm)')
        self.duty_cycle=slider(.5,.1,.9,.05,'Open fraction')
        self.waist=slider(8.,1.5,80.,.5,'Waist w₀ (µm)')
        self.centre=slider(0.,-.5,.5,.05,'Centre x_c / d')
        self._controls=(self.illumination,self.period,self.duty_cycle,self.waist,self.centre)
        self.reset=widgets.Button(description='Reset',layout=widgets.Layout(width='80px'))
        self.figure=Figure(figsize=(10,6.3),dpi=115,facecolor='white')
        FigureCanvasAgg(self.figure)
        self.picture=widgets.Image(format='png',layout=widgets.Layout(width='100%',max_width='1100px',height='auto'))
        self.readout=widgets.HTML()
        row=widgets.Box([*self._controls,self.reset],layout=widgets.Layout(display='flex',flex_flow='row wrap'))
        self.spectrum_figure=Figure(figsize=(10,3.8),dpi=115,facecolor='white')
        FigureCanvasAgg(self.spectrum_figure)
        self.spectrum_picture=widgets.Image(format='png',layout=widgets.Layout(width='100%',max_width='1100px',height='auto'))
        self.spectrum_note=widgets.HTML()
        self.tabs=widgets.Tab(children=[self.picture,widgets.VBox([self.spectrum_note,self.spectrum_picture])])
        self.tabs.set_title(0,'Fields')
        self.tabs.set_title(1,'Spectrum')
        self.ui=widgets.VBox([row,self.readout,self.tabs])
        for control in self._controls:control.observe(self._update_illumination,names='value')
        self.reset.on_click(self._reset_illumination)
        self._update_illumination()

    def _reset_illumination(self,_):
        self._suspend_illumination=True
        for control,value in zip(self._controls,['gaussian',8.,.5,8.,0.]):control.value=value
        self._suspend_illumination=False
        self._update_illumination()

    def _update_illumination(self,change=None):
        if self._closed or self._suspend_illumination:return
        gaussian=self.illumination.value=='gaussian'
        self.waist.disabled=not gaussian;self.centre.disabled=not gaussian
        period=self.period.value;waist=self.waist.value;centre=self.centre.value*period
        extent=max(3*period,2.5*waist)
        x=np.linspace(-extent,extent,8001)
        d=waist_illuminated_mask(x,period=period,duty=self.duty_cycle.value,waist=waist,
                                centre=centre,illumination=self.illumination.value)
        self.data=d
        wavelength=.633;k=2*np.pi/wavelength
        self.figure.clear()
        ax=self.figure.subplots(2,2)
        self.figure.subplots_adjust(left=.075,right=.98,bottom=.12,top=.92,hspace=.55,wspace=.28)
        # A real-field snapshot, using the same propagation convention as 9.1.
        xmap=np.linspace(-extent,extent,601);z=np.linspace(0,4*wavelength,151)
        X,Z=np.meshgrid(xmap,z)
        if gaussian:
            zr=np.pi*waist**2/wavelength;s=-Z
            w=waist*np.sqrt(1+(s/zr)**2)
            amplitude=np.sqrt(waist/w)*np.exp(-((X-centre)/w)**2)
            phase=k*s+k*(X-centre)**2*s/(2*(s*s+zr*zr))-.5*np.arctan(s/zr)
            incident=amplitude*np.cos(phase)
        else:incident=np.cos(-k*Z)*np.ones_like(X)
        ax[0,0].imshow(incident,origin='lower',aspect='auto',extent=(-extent,extent,0,4*wavelength),
                       cmap='RdBu_r',vmin=-1,vmax=1,interpolation='nearest')
        opening=self.duty_cycle.value*period
        centres=period*np.arange(-int(np.ceil(extent/period))-1,int(np.ceil(extent/period))+2)
        for j in centres:
            ax[0,0].add_patch(Rectangle((j+opening/2,-.14*wavelength),period-opening,.14*wavelength,
                                        facecolor='.2',edgecolor='none',clip_on=True))
        ax[0,0].annotate('',xy=(.84*extent,.6*wavelength),xytext=(.84*extent,2*wavelength),
                         arrowprops={'arrowstyle':'->','color':'.2'})
        ax[0,0].text(.84*extent,2.15*wavelength,'−z',ha='center',fontsize=9)
        ax[0,0].set(xlim=(-extent,extent),ylim=(-.16*wavelength,4*wavelength),xlabel='x (µm)',
                    ylabel='z (µm)',title='Incident Re(U) at t = 0; mask at z = 0')
        for axis in [ax[0,1],ax[1,0],ax[1,1]]:
            for j in centres:axis.axvspan(j-opening/2,j+opening/2,color='#dff4fc',zorder=0)
            axis.set(xlim=(-extent,extent),xlabel='x (µm)');axis.grid(axis='y',alpha=.15)
        ax[0,1].plot(x,d['transmission'],color='.25',linewidth=1,label='Mask t(x)')
        ax[0,1].plot(x,abs(d['U_i']),color='#c76b24',linewidth=1.8,label='Incident amplitude')
        ax[0,1].set(title='Same mask; chosen illumination',ylabel='Transmission / amplitude',ylim=(-.08,1.18))
        ax[0,1].legend(fontsize=8,loc='upper left')
        ax[1,0].plot(x,d['amplitude'],color='#27806a',linewidth=1.7,label='Actual exit amplitude')
        ax[1,0].plot(x,abs(d['U_ordinary_pbc']),'--',color='#a1439b',linewidth=1.2,label='Central-cell copy')
        for edge in [-period/2,period/2]:ax[1,0].axvline(edge,color='.5',linestyle=':',linewidth=1)
        ax[1,0].set(title='Exit field: multiply mask and illumination',ylabel='Exit amplitude',ylim=(-.08,1.18))
        ax[1,0].legend(fontsize=8,loc='upper left')
        ax[1,1].plot(x,d['phase'],color='#14758c',linewidth=1.6)
        ax[1,1].set(title='Phase at the waist: uniform in the openings',ylabel='Exit phase (rad)',ylim=(-.5,.5))
        ax[1,1].text(.03,.08,'Phase hidden where the field is zero or negligible',
                     transform=ax[1,1].transAxes,fontsize=8,color='.35')
        self.picture.value=figure_png(self.figure)
        self._draw_analytical_spectrum(gaussian,period,waist,centre)
        ratio=waist/period
        detail=(f'w₀/d = {ratio:.2f}; 2w₀/d = {2*ratio:.2f} periods across the beam diameter; '
                f'x_c = {centre:+.2f} µm; divergence ≈ {wavelength/(np.pi*waist):.3f} rad.' if gaussian
                else 'Plane-wave amplitude is 1 in every cell; the central-cell copy coincides with the actual field.')
        self.readout.value=('<p>Normal incidence; λ = 0.633 µm; peak amplitude A₀ = 1; phase reference at z = 0. '+detail+
            '<br>Blue bands are openings. Dashed purple repeats the central cell with identical complex values. '
            'The Gaussian field generally cannot be reconstructed by that cell copy.</p>')

    def _draw_analytical_spectrum(self,gaussian,period,waist,centre):
        self.spectrum_figure.clear()
        axis=self.spectrum_figure.subplots()
        self.spectrum_figure.subplots_adjust(left=.09,right=.98,bottom=.19,top=.88)
        width=period/(np.pi*waist)
        extent=max(3.5,3*width)
        orders=np.arange(-int(np.ceil(extent)),int(np.ceil(extent))+1)
        for m in orders:axis.axvline(m,color='.85',linewidth=.7,zorder=0)
        if gaussian:
            count=max(2401,int(2*extent/width*24)+1)
            u=np.linspace(-extent,extent,count)
            field=gaussian_mask_spectrum(u*2*np.pi/period,period=period,
                duty=self.duty_cycle.value,waist=waist,centre=centre)
            intensity=abs(field)**2
            self.data.update(kx=u*2*np.pi/period,U_exit_spectrum=field)
            axis.plot(u,intensity/intensity.max(),color='#27806a',label='Coherent exit spectrum')
            axis.plot(u,np.exp(-2*(u/width)**2),'--',color='#c76b24',label='Incident spectrum (own peak = 1)')
            note=(f'Amplitude half-width / order spacing = d/(πw₀) = {width:.3f}. '
                  'Exit intensity is normalized to its own peak; this is not diffraction efficiency. '
                  'Overlapping contributions are summed as complex fields.')
            axis.set(ylabel='Relative spectral intensity',title='Analytical spectrum of the starting field')
        else:
            weights=(self.duty_cycle.value*np.sinc(orders*self.duty_cycle.value))**2
            axis.stem(orders,weights,basefmt=' ',linefmt='C0-',markerfmt='C0o')
            note='Plane wave: discrete line weights |t_m|². These are not a continuous spectral density.'
            axis.set(ylabel='Discrete weight |t_m|²',title='Plane-wave diffraction orders')
        axis.set(xlabel='Transverse wavevector k_x / G; G = 2π/d',xlim=(-extent,extent))
        if gaussian:axis.legend(fontsize=9)
        axis.grid(axis='y',alpha=.2)
        self.spectrum_note.value='<p>'+note+'</p>'
        self.spectrum_picture.value=figure_png(self.spectrum_figure)

    def _close_illumination_view(self):
        if self._closed:return
        self._closed=True
        for control in self._controls:control.unobserve(self._update_illumination,names='value')
        self.reset.on_click(self._reset_illumination,remove=True)
        self.spectrum_picture.value=b'';self.spectrum_figure.clear();self.spectrum_figure=None
        self.picture.value=b'';self.figure.clear();self.figure=None;self.data=None
        _close_widget_tree(self.ui)
