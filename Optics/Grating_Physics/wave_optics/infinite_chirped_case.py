"""Finite-section diagnostics for a two-sided infinite bounded chirp (nm)."""
import numpy as np
import ipywidgets as widgets
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from .exit_field_models import custom_grating,opening_spectrum
from .fourier_representations import grid_from_nominal_spacing,padded_record,fft_representation
from .fourier_teaching_views import phase_visible
from .plotting import figure_png
from .grating_intro import _close_widget_tree


def bounded_chirp_positions(J=8,dc=600.,delta=150.,transition=5.,width=200.):
    """Return features -J..J, anchored at x_0=0 independently of section size.

    Gaps x_(j+1)-x_j = dc + delta*tanh(j/transition) exist for every integer j.
    """
    if isinstance(J,(bool,np.bool_)) or not np.isfinite(J) or int(J)!=J or J<1:
        raise ValueError('Section half-count J must be a positive integer.')
    if (not np.all(np.isfinite([dc,delta,transition,width])) or transition<=0 or width<=0
        or dc-abs(delta)<=width):
        raise ValueError('Require transition scale > 0 and dc - |spacing variation| > feature width.')
    J=int(J)
    right=np.cumsum(dc+delta*np.tanh(np.arange(J)/transition))
    left=-np.cumsum(dc+delta*np.tanh(-np.arange(1,J+1)/transition))
    return np.r_[left[::-1],0.,right]


def section_record(J=8,dc=600.,delta=150.,transition=5.,width=200.,wavelength=500.,angle=0.,spacing=.5,padding=0):
    """Compute finite-section FT; do not identify it with the ideal infinite FT."""
    centres=bounded_chirp_positions(J,dc,delta,transition,width)
    if not np.all(np.isfinite([wavelength,angle,spacing])) or wavelength<=0 or abs(angle)>=90 or spacing<=0:
        raise ValueError('Use positive wavelength/dx and |angle| < 90 degrees.')
    if padding not in (0,1,3):raise ValueError('Choose padding 0, 1 or 3.')
    length=400*np.ceil((2*max(abs(centres))+width+800)/400)
    if length/spacing>2000000:raise ValueError('Choose a coarser spacing for this section size.')
    x,dx=grid_from_nominal_spacing(length,spacing)
    mask=custom_grating(x,centres,np.full(len(centres),width))
    fi=np.sin(np.deg2rad(angle))/wavelength
    field=mask*np.exp(2j*np.pi*fi*x)
    pad=padding*len(x)
    padded,start=padded_record(field,dx,x[0],pad,pad)
    fft=fft_representation(padded,dx,start)
    return dict(centres=centres,x=x,dx=dx,field=field,mask=mask,fi=fi,fft=fft,
                scale=len(centres)*width,length=length)


class InfiniteChirpedExplorer:
    """Separate physical section enlargement from numerical zero-padding."""
    def __init__(self):
        style={'description_width':'initial'}
        def slider(value,low,high,step,description):
            return widgets.FloatSlider(value=value,min=low,max=high,step=step,description=description,
                                       continuous_update=False,style=style)
        self.controls=dict(
            dc=slider(600,300,1200,25,'Central spacing dc (nm)'),
            delta=slider(150,-300,300,25,'Spacing variation (nm)'),
            transition=slider(5,1,20,1,'Transition scale Jc'),
            width=slider(200,100,600,25,'Feature width (nm)'),
            J=widgets.IntSlider(value=8,min=2,max=25,step=1,description='Section half-count J',continuous_update=False,style=style),
            display=slider(12000,4000,30000,2000,'Fixed display span (nm)'),
            wavelength=slider(500,400,800,25,'Wavelength (nm)'),
            angle=slider(0,-45,45,5,'Incidence (deg)'),
            spacing=widgets.Dropdown(options=[.5,1.,2.,5.],value=.5,description='Nominal dx (nm)',style=style),
            padding=widgets.Dropdown(options=[('None',0),('N zeros each side',1),('3N zeros each side',3)],value=0,description='Zero-padding',style=style))
        self.note=widgets.HTML();self.picture=widgets.Image(format='png',layout=widgets.Layout(width='100%',max_width='1150px'))
        self.figure=Figure(figsize=(11,6),layout='constrained');FigureCanvasAgg(self.figure)
        numerical=widgets.Accordion(children=[widgets.HBox([self.controls['spacing'],self.controls['padding']])],selected_index=None)
        numerical.set_title(0,'Sampling and padding (adds no features)')
        self.ui=widgets.VBox([
            widgets.HTML('<b>Infinite bounded chirp: compare represented sections</b><br>Openings tone. Features continue in both directions; no periodic computation cell.'),
            widgets.HBox([self.controls[k] for k in ('dc','delta','transition')]),
            widgets.HBox([self.controls[k] for k in ('width','J','display')]),
            widgets.HBox([self.controls[k] for k in ('wavelength','angle')]),
            numerical,self.note,self.picture])
        self._closed=False
        for control in self.controls.values():control.observe(self._update,names='value')
        self._update()

    def _update(self,change=None):
        if self._closed:return
        self.data=None
        try:
            v={k:c.value for k,c in self.controls.items()}
            args={k:v[k] for k in ('dc','delta','transition','width','wavelength','angle','spacing','padding')}
            small=section_record(J=v['J'],**args);large=section_record(J=2*v['J'],**args)
            # Fixed frequency probes and per-opening normalization for fair section comparisons.
            f=np.linspace(-.006,.006,4001)
            exact=[]
            for record in (small,large):
                exact.append(opening_spectrum(f,record['centres'],np.full(len(record['centres']),v['width']),record['fi'])/record['scale'])
            fft=small['fft'];band=abs(fft['fx'])<=.006
            bins=fft['fx'][band];numerical=fft['continuous'][band]/small['scale']
            at_bins=opening_spectrum(bins,small['centres'],np.full(len(small['centres']),v['width']),small['fi'])/small['scale']
            error=max(abs(numerical-at_bins),default=0)
            self.data=dict(small=small,large=large,fx=f,exact=exact,bin_fx=bins,numerical=numerical,error=error)
            self._draw(v)
            self.note.value=(f'Compare features [-{v["J"]}, +{v["J"]}] ({len(small["centres"])} openings) '
                f'with [-{2*v["J"]}, +{2*v["J"]}] ({len(large["centres"])} openings); x0 stays at 0. '
                f'Sampling span: {small["length"]:g} / {large["length"]:g} nm; '
                f'dx = {small["dx"]:g} / {large["dx"]:g} nm. '
                f'Spacing limits: {v["dc"]-v["delta"]:g} nm on the left, {v["dc"]+v["delta"]:g} nm on the right. '
                f'Normalized complex FFT error for smaller section = {error:.3g}. '
                'Spectra are finite-section FTs divided by represented total open width, not the infinite FT. '
                'Section growth adds physical features; padding only adds frequency samples. No convergence is asserted.')
        except ValueError as exc:
            from html import escape
            self.picture.value=b'';self.note.value='<b style="color:#a22">'+escape(str(exc))+'</b>'

    def _draw(self,v):
        d=self.data;small=d['small'];large=d['large'];half=v['display']/2
        self.figure.clear();axes=self.figure.subplots(2,2)
        x=np.linspace(-half,half,12001)
        for record,label,color in ((large,'Larger represented section','#bcbcbc'),(small,'Smaller represented section','#226ea8')):
            mask=custom_grating(x,record['centres'],np.full(len(record['centres']),v['width']))
            axes[0,0].plot(x,mask,label=label,color=color,lw=1)
        axes[0,0].set(title='Represented mask, cropped to a fixed display',ylabel='Transmission',ylim=(-.1,1.2))
        axes[0,0].legend(fontsize=7)
        smaller_mask=custom_grating(x,small['centres'],np.full(len(small['centres']),v['width']))
        axes[1,0].plot(x,np.where(smaller_mask>0,np.angle(np.exp(2j*np.pi*small['fi']*x)),np.nan))
        axes[1,0].set(title='Smaller section: exit phase',ylabel='Phase (rad)')
        f=d['fx']
        for exact,label in zip(d['exact'],('Smaller section, normalized','Larger section, normalized')):
            axes[0,1].plot(f,abs(exact),label=label)
        axes[0,1].plot(d['bin_fx'],abs(d['numerical']),'.',ms=2,label='Smaller-section FFT bins')
        axes[0,1].set(title='Normalized finite-section spectra',ylabel='|A_J| / [(2J+1)w]',ylim=(-.02,1.05))
        axes[0,1].legend(fontsize=7)
        axes[1,1].plot(f,phase_visible(d['exact'][0]),label='Smaller section')
        axes[1,1].plot(d['bin_fx'],phase_visible(d['numerical']),'.',ms=2)
        axes[1,1].set(title='Smaller section: spectral phase',ylabel='Phase (rad)')
        for ax in axes[:,0]:ax.set(xlabel='x (nm)',xlim=(-half,half))
        for ax in axes[:,1]:ax.set(xlabel='fx (cycles/nm)',xlim=(-.006,.006))
        for ax in axes.flat:ax.grid(alpha=.15)
        self.picture.value=figure_png(self.figure)

    def close(self):
        if self._closed:return
        self._closed=True
        for control in self.controls.values():control.unobserve(self._update,names='value')
        self.figure.clear();self.picture.value=b'';_close_widget_tree(self.ui)
