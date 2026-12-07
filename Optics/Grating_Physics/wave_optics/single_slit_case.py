"""Finite equal-width slit arrays: analytical FT and sampled FFT comparison.

Lengths nm, frequencies cycles/nm, unit-amplitude illumination, exp(-i omega t).
Finite openings or opaque bars in a uniform screen; no propagation/scattering solve.
"""
import ipywidgets as widgets
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.ticker import MaxNLocator

from .exit_field_models import single_slit, opening_spectrum, chirped_openings
from .fourier_representations import spatial_grid, padded_record, fft_representation
from .fourier_teaching_views import phase_visible
from .grating_intro import _close_widget_tree
from .plotting import figure_png


def slit_record(width=200., centre=0., wavelength=500., angle=0., length=1600., samples=3200,
                separation=None, count=None, tone="openings", chirp=0.):
    """Store a centred finite array; infer one/two slits for legacy calls."""
    if not np.all(np.isfinite([width, centre, wavelength, angle, length])):
        raise ValueError('Physical parameters must be finite.')
    if width <= 0 or wavelength <= 0 or abs(angle) >= 90:
        raise ValueError('Use positive width/wavelength and |angle| < 90 degrees.')
    if count is None:
        count = 1 if separation is None else 2
    if isinstance(count,(bool,np.bool_)) or not np.isfinite(count) or int(count)!=count or count<1:
        raise ValueError('Opening count must be a positive integer.')
    count=int(count)
    if count>1 and (separation is None or not np.isfinite(separation) or separation<=width):
        raise ValueError('Multiple slits require centre separation greater than their width.')
    if tone not in ('openings','bars'):
        raise ValueError('Choose openings or bars tone.')
    centres,_ = chirped_openings(count,0. if count==1 else separation,chirp,width,centre)
    x, dx = spatial_grid(length, samples)
    carrier = np.sin(np.deg2rad(angle))/wavelength
    transmission = sum(single_slit(x, width, xc) for xc in centres)
    if tone=='bars': transmission=1-transmission
    background=1. if tone=='bars' else 0.
    support_half=(max(centres)-min(centres)+width)/2
    incident = np.exp(2j*np.pi*carrier*x)
    return dict(x=x, dx=dx, transmission=transmission, incident=incident,
                field=transmission*incident, diffracted_field=(transmission-background)*incident,
                background=background, carrier=carrier, width=width,
                centre=centre, wavelength=wavelength, angle=angle, length=length,
                centres=centres, count=len(centres), tone=tone, feature_width=count*width, chirp=chirp,
                clipped=bool(abs(centre)+support_half > length/2))


def finite_mask_spectrum(fx,record):
    """Regular spectrum only; full bars spectrum also has a unit delta at the carrier."""
    d=record
    spectrum=opening_spectrum(fx,d['centres'],np.full(d['count'],d['width']),d['carrier'])
    if d['tone']=='bars': spectrum=-spectrum
    return spectrum


class SingleSlitExplorer:
    """Four physical controls; numerical/display choices are an optional panel."""

    def __init__(self, *, slits=1, variable_count=False, chirped=False):
        if not isinstance(slits,int) or isinstance(slits,bool) or not 1<=slits<=15:
            raise ValueError('Choose an integer slit count from 1 to 15.')
        self._slits = slits
        self._variable_count=variable_count
        self._chirped=chirped
        self._closed = False
        self._suspended = False
        self._key = None
        self._record = None
        style = {'description_width': '145px'}
        def slider(value, low, high, step, description):
            return widgets.FloatSlider(value=value, min=low, max=high, step=step,
                description=description, continuous_update=False, style=style,
                layout=widgets.Layout(width='355px', max_width='100%'))
        def menu(options, value, description):
            return widgets.Dropdown(options=options, value=value, description=description,
                style=style, layout=widgets.Layout(width='355px', max_width='100%'))
        self.controls = dict(
            tone=menu([('Transmitting openings','openings'),('Opaque bars in transparent screen','bars')],'openings','Mask tone'),
            width=slider(200.,100.,600.,25.,'Slit width w (nm)'),
            centre=slider(0.,-400.,400.,25.,'Slit centre x₀ (nm)'),
            wavelength=slider(500.,400.,800.,25.,'Wavelength (nm)'),
            angle=slider(0.,-45.,45.,5.,'Incidence (degrees)'),
            length=slider(1600.,800.,3200.,400.,'Sampling span (nm)'),
            samples=menu([256,512,1600,3200],3200,'Stored samples N'),
            display=slider(1600.,800.,3200.,400.,'Display span (nm)'),
            padding=menu([('None',0),('N zeros each side',1),('3N zeros each side',3)],0,'Zero-padding'))
        if slits>1:
            self.controls['centre'].description = 'Pair centre (nm)' if slits==2 else 'Array centre (nm)'
            self.controls['separation'] = slider(600.,250.,1200.,25.,'Separation d (nm)')
            self.controls['length'].value = 3200.
            self.controls['display'].value = 3200.
            self.controls['samples'].options = [256,512,1600,3200,6400]
            self.controls['samples'].value = 6400
        if variable_count:
            self.controls['count']=widgets.IntSlider(value=slits,min=1,max=15,step=1,
                description='Physical features M',continuous_update=False,style=style,
                layout=widgets.Layout(width='355px',max_width='100%'))
            self.controls['auto_fit']=widgets.Checkbox(value=True,
                description='Fit sampling and display to array (dx = 0.5 nm)',
                layout=widgets.Layout(width='100%'))
            self.controls['length'].max=24000.
            self.controls['display'].max=24000.
        if chirped:
            self.controls['chirp']=slider(0.,-100.,100.,5.,'Spacing change (nm)')
            self.controls['separation'].description='Initial spacing d0 (nm)'
        self.invert = widgets.Checkbox(value=False,description='Invert screen tone (openings / bars)',indent=False,
            layout=widgets.Layout(width='355px',max_width='100%'))
        self.invert.observe(self._invert_changed,names='value')
        self._defaults = {k:c.value for k,c in self.controls.items()}
        self.reset = widgets.Button(description='Reset all', icon='undo')
        self.normal = widgets.Button(description='Normal incidence', layout=widgets.Layout(width='160px'))
        self.readout = widgets.HTML()
        self.figure = Figure(figsize=(11,10),dpi=105,facecolor='white')
        FigureCanvasAgg(self.figure)
        self.picture = widgets.Image(format='png',layout=widgets.Layout(width='100%',max_width='1150px'))
        def row(names):
            return widgets.Box([self.controls[k] for k in names],
                layout=widgets.Layout(display='flex',flex_flow='row wrap'))
        numerical=row(('length','samples','display','padding'))
        if variable_count: numerical=widgets.VBox([self.controls['auto_fit'],numerical])
        self.advanced = widgets.Accordion(children=[numerical], selected_index=None)
        self.advanced.set_title(0,'Numerical representation and display (optional)')
        self.ui = widgets.VBox([
            widgets.HTML('<b>'+('Finite chirped array' if chirped else 'Finite equally spaced array' if variable_count else
                                ('One slit' if slits==1 else f'{slits} slits'))+'; finite features in a uniform screen</b>'),
            row(('width','centre','separation','count') if variable_count else
                (('width','centre') if slits==1 else ('width','centre','separation'))),
            *([row(('chirp',))] if chirped else []),
            self.invert,
            widgets.HTML('<b>Illuminate it with one coherent plane wave</b>'),row(('wavelength','angle')),
            widgets.HBox([self.normal,self.reset]),self.advanced,self.readout,self.picture])
        for control in self.controls.values(): control.observe(self._update,names='value')
        self.reset.on_click(self._reset)
        self.normal.on_click(self._normal)
        self._update()
        if variable_count:
            self._defaults.update({k:c.value for k,c in self.controls.items()})

    def _invert_changed(self, change):
        self.controls['tone'].value='bars' if change['new'] else 'openings'

    def _normal(self, _):
        self.controls['angle'].value = 0.

    def _reset(self, _):
        self._suspended = True
        if self._slits>1:
            self.controls['separation'].min = self._defaults['width']+50.
        if self._variable_count:
            self.controls['samples'].options=sorted(set(self.controls['samples'].options)|{self._defaults['samples']})
        for k,v in self._defaults.items(): self.controls[k].value = v
        self._suspended = False
        self._update()

    def _update(self, change=None):
        if self._closed or self._suspended: return
        if self._slits>1:
            # Keep two distinct openings while the shared width is adjusted.
            self._suspended = True
            self.controls['separation'].min = self.controls['width'].value+50.
            self._suspended = False
        self.invert.value=self.controls['tone'].value=='bars'
        self.controls['width'].description='Feature width w (nm)'
        if self._chirped:
            self.controls['chirp'].disabled=self.controls['count'].value<3
        try:
            current_count=self.controls['count'].value if self._variable_count else self._slits
            centres,_=chirped_openings(current_count,
                self.controls['separation'].value if self._slits>1 else 0.,
                self.controls['chirp'].value if self._chirped else 0.,
                self.controls['width'].value,self.controls['centre'].value)
        except ValueError as exc:
            from html import escape
            self._key=None;self._record=None;self.data=None;self.picture.value=b''
            self.readout.value='<b style="color:#a22">'+escape(str(exc))+'</b>'
            return
        if self._variable_count:
            self._suspended=True
            auto=self.controls['auto_fit'].value
            for name in ('length','samples','display'): self.controls[name].disabled=auto
            M=self.controls['count'].value
            self.controls['separation'].disabled=M==1
            if auto:
                half=max(abs(centres))+self.controls['width'].value/2+400.
                span=float(400*np.ceil(2*half/400))
                N=int(round(span/.5))
                self.controls['length'].value=span
                self.controls['display'].value=span
                self.controls['samples'].options=sorted({256,512,1600,3200,6400,N})
                self.controls['samples'].value=N
            self._suspended=False
        v = {k:c.value for k,c in self.controls.items()}
        physical_keys = ('width','centre','wavelength','angle','length','samples','tone')
        if self._slits>1: physical_keys += ('separation',)
        if self._variable_count: physical_keys += ('count',)
        if self._chirped: physical_keys += ('chirp',)
        key = tuple(v[k] for k in physical_keys)
        if key != self._key:
            parameters={k:v[k] for k in physical_keys}
            parameters.setdefault('count',self._slits)
            self._record = slit_record(**parameters)
            self._key = key
        d = self._record
        pad = v['padding']*len(d['x'])
        padded,start = padded_record(d['diffracted_field'],d['dx'],d['x'][0],pad,pad)
        result = fft_representation(padded,d['dx'],start)
        carrier = d['carrier']
        # Fixed laboratory axes make physical narrowing and spectral shifts visible.
        physical_span=max(d['centres'])-min(d['centres'])+v['width']
        frequency_samples=max(1601,int(np.ceil(.03*physical_span*24))|1)
        fx = np.linspace(-.015,.015,min(frequency_samples,16001))
        widths = np.full(d['count'],v['width'])
        analytical = finite_mask_spectrum(fx,d)
        selected = (result['fx']>=fx[0]) & (result['fx']<=fx[-1])
        bins = result['fx'][selected]
        numerical = result['continuous'][selected]
        at_bins = finite_mask_spectrum(bins,d)
        error = float(max(abs(numerical-at_bins),default=0)/d['feature_width'])
        self.data = dict(record=d, fft=result, fx=fx, analytical=analytical,
                         bin_fx=bins, numerical=numerical, relative_complex_error=error,
                         computation_length=len(padded)*d['dx'], display_length=v['display'])
        half = v['display']/2
        xfine = np.linspace(-half,half,6001)
        mask = sum(single_slit(xfine,v['width'],xc) for xc in d['centres'])
        if d['tone']=='bars': mask=1-mask
        exact_field = mask*np.exp(2j*np.pi*carrier*xfine)
        self.figure.clear()
        axes = self.figure.subplots(3,2)
        setup, incident_phase = axes[0]
        amplitude, spectrum_amplitude = axes[1]
        field_phase, spectrum_phase = axes[2]
        wave_x = np.linspace(-half,half,1201)
        z = np.linspace(0,4*v['wavelength'],181)
        k = 2*np.pi/v['wavelength']
        kz = -np.sqrt(k*k-(2*np.pi*carrier)**2)
        setup.imshow(np.cos(2*np.pi*carrier*wave_x[None,:]+kz*z[:,None]),
            origin='lower',aspect='auto',extent=(-half,half,0,z[-1]),cmap='RdBu_r',vmin=-1,vmax=1)
        setup.fill_between(xfine,-.15*v['wavelength'],0,where=mask==0,color='.15')
        start_arrow = np.array([-.15*v['display'],3*v['wavelength']])
        ray_length = 1.5*v['wavelength']/np.cos(np.deg2rad(v['angle']))
        end_arrow = start_arrow+ray_length*np.array([2*np.pi*carrier,kz])/k
        setup.annotate('',xy=end_arrow,xytext=start_arrow,arrowprops={'arrowstyle':'->','color':'black'})
        setup.set(title='Incident Re(Uᵢ), t = 0; mask at z = 0',ylabel='z (nm)',
                  ylim=(-.2*v['wavelength'],z[-1]))
        incident_phase.fill_between(xfine,0,1,where=mask>0,transform=incident_phase.get_xaxis_transform(),color='#dff4fc')
        incident_phase.plot(xfine,2*np.pi*carrier*xfine,color='#34778c')
        incident_phase.set(title='Incident phase; blue bands = transmitting regions',ylabel='Unwrapped phase (rad)')
        amplitude.plot(xfine,abs(exact_field),color='.3',label='Physical field (analytical)')
        amplitude.plot(d['x'],abs(d['field']),'.',ms=2,color='#226ea8',label='Stored samples')
        amplitude.set(title='Exit amplitude = mask transmission',ylabel='|U_exit|',ylim=(-.1,1.2))
        amplitude.legend(fontsize=7)
        field_phase.plot(xfine,phase_visible(exact_field),color='#14758c')
        field_phase.set(title='Exit phase; hidden where transmission is zero',ylabel='Phase (rad)',ylim=(-1.1*np.pi,1.1*np.pi))
        for ax in (setup,incident_phase,amplitude,field_phase):
            ax.set(xlabel='x (nm)',xlim=(-half,half))
        for ax in (amplitude,field_phase):
            for edge in (-v['length']/2,v['length']/2): ax.axvline(edge,color='#834da3',ls=':',lw=1)
        spectrum_amplitude.plot(fx,abs(analytical),color='#27806a',label='Analytical regular part' if d['background'] else 'Analytical continuous FT')
        spectrum_amplitude.plot(bins,abs(numerical),'o',ms=3,color='#226ea8',label='FFT of background-subtracted field' if d['background'] else 'Sampled FT (FFT bins)')
        spectrum_amplitude.set(title='Regular part; carrier delta shown separately' if d['background'] else f'{d["count"]} opening(s): continuous spectrum',
                               ylabel='|A(f_x)| (nm)',ylim=(-10,max(650*d['count'],1.15*d['feature_width'])))
        if d['background']:
            carrier_axis=spectrum_amplitude.twinx()
            carrier_axis.vlines(carrier,0,1,color='#c76500',lw=2)
            carrier_axis.plot([carrier],[1],'^',color='#c76500')
            carrier_axis.set(ylim=(0,1.3),ylabel='Carrier delta weight (dimensionless)',yticks=[0,1])
            carrier_axis.tick_params(axis='y',colors='#c76500')
        spectrum_amplitude.legend(fontsize=7)
        spectrum_phase.plot(fx,phase_visible(analytical),color='#14758c')
        good = abs(at_bins)>1e-6*v['width']*d['count']
        numerical_phase = phase_visible(numerical)
        spectrum_phase.plot(bins[good],numerical_phase[good],'o',ms=3,color='#226ea8')
        spectrum_phase.set(title='Regular-part phase; negligible values hidden' if d['background'] else 'Spectral phase; negligible values hidden',ylabel='Phase (rad)',ylim=(-1.1*np.pi,1.1*np.pi))
        for ax in (spectrum_amplitude,spectrum_phase):
            ax.axvline(carrier,color='.5',ls=':',lw=1)
            ax.set(xlabel='f_x (cycles/nm)',xlim=(fx[0],fx[-1]))
        for ax in axes.flat:
            ax.grid(alpha=.15)
            ax.xaxis.set_major_locator(MaxNLocator(5))
        self.figure.tight_layout(pad=1.5)
        self.picture.value = figure_png(self.figure)
        self.normal.disabled = v['angle']==0
        note = ('<b style="color:#a22">Sampling span cuts through the physical mask: '
                'the numerical record omits transmitted field.</b> ' if d['clipped'] else
                'The sampling span contains all finite features. ')
        tone_note=('<p><b>Opaque bars in a transparent screen.</b> '
                   'The full spectrum is a unit carrier delta minus the openings spectrum. '
                   'FFT dots and spectral phase show the regular part after subtracting the incident plane wave; '
                   'the orange marker uses its own axis for delta weight. The transparent exterior extends beyond the display.</p>'
                   if d['background'] else '<p><b>Transmitting openings in an opaque screen.</b></p>')
        if self._chirped:
            gaps=np.diff(d['centres'])
            tone_note+=('Separations (nm), left to right: '+', '.join(f'{gap:g}' for gap in gaps)+'.<br>' if len(gaps) else 'One feature: spacing and chirp have no effect.<br>')
        self.readout.value = (tone_note+f'<p>Unit-amplitude plane wave; kx_inc = {2*np.pi*carrier:+.5f} rad/nm. '
            f'N = {len(d["x"])}; dx = {d["dx"]:.3f} nm; sampling span = {v["length"]:g} nm; '
            f'FFT span = {self.data["computation_length"]:g} nm; display span = {v["display"]:g} nm. '
            +note+f'Complex regular-part spectral error / total feature width in plotted bins = {error:.2g}. '
            'Dots are numerical evaluation points of a continuous spectrum, not physical diffraction orders. '
            'The dotted spectral line marks fᵢ; purple spatial lines mark sampling bounds.</p>')

    def close(self):
        if self._closed: return
        self._closed = True
        for control in self.controls.values(): control.unobserve(self._update,names='value')
        self.invert.unobserve(self._invert_changed,names='value')
        self.reset.on_click(self._reset,remove=True)
        self.normal.on_click(self._normal,remove=True)
        self.picture.value = b''
        self.figure.clear()
        self._record = None
        self.data = None
        _close_widget_tree(self.ui)


class DoubleSlitExplorer(SingleSlitExplorer):
    """Same physical-to-numerical chain, adding only centre separation d."""

    def __init__(self):
        super().__init__(slits=2)


class FiniteArrayExplorer(SingleSlitExplorer):
    """Case 3: vary physical opening count while retaining the same field rule."""

    def __init__(self):
        super().__init__(slits=5,variable_count=True)


class ChirpedArrayExplorer(SingleSlitExplorer):
    """Finite linear chirp; delta=0 recovers the regular-array model and plots."""
    def __init__(self):
        super().__init__(slits=7,variable_count=True,chirped=True)
