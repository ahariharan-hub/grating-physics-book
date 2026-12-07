"""Editable finite and infinite periodic compound cells for notebook 9.5 (nm, cycles/nm)."""
import numpy as np
import ipywidgets as widgets
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from .exit_field_models import opening_geometry,custom_grating,opening_spectrum
from .fourier_representations import grid_from_nominal_spacing,padded_record,fft_representation
from .fourier_teaching_views import phase_visible
from .plotting import figure_png
from .grating_intro import _close_widget_tree


def compound_geometry(period,positions,widths,cells):
    """Positions are local to [-P/2,P/2]; no clipping or geometry correction."""
    if not np.isfinite(period) or period<=0:
        raise ValueError('Cell length P must be positive.')
    if isinstance(cells,(bool,np.bool_)) or not np.isfinite(cells) or int(cells)!=cells or cells<1:
        raise ValueError('Cell count K must be a positive integer.')
    positions,widths=opening_geometry(positions,widths)
    if np.any(abs(positions)+widths/2>period/2):
        raise ValueError('Every opening must fit inside the cell [-P/2, P/2].')
    if positions[0]-widths[0]/2+period <= positions[-1]+widths[-1]/2:
        raise ValueError('Keep an opaque gap between neighbouring cells as well.')
    offsets=(np.arange(int(cells))-(int(cells)-1)/2)*period
    centres=(offsets[:,None]+positions).ravel()
    return positions,widths,offsets,centres,np.tile(widths,int(cells))


def compound_spectrum(fx,period,positions,widths,cells,carrier=0.,tone='openings'):
    """Regular part = single-cell spectrum times finite repetition factor."""
    positions,widths,offsets,_,_=compound_geometry(period,positions,widths,cells)
    if tone not in ('openings','bars'): raise ValueError('Choose openings or bars.')
    cell=opening_spectrum(fx,positions,widths,carrier)
    q=np.asarray(fx)-carrier
    array=np.exp(-2j*np.pi*q[...,None]*offsets).sum(axis=-1)
    return cell*array*(-1 if tone=='bars' else 1)


def periodic_compound_record(period,positions,widths,wavelength=500.,angle=0.,samples=3200,orders=12,tone='openings'):
    """One-cell coefficients, including complex phase for asymmetric cell designs."""
    positions,widths,_,_,_=compound_geometry(period,positions,widths,1)
    if not np.all(np.isfinite([wavelength,angle])) or wavelength<=0 or abs(angle)>=90:
        raise ValueError('Use positive wavelength and |angle| < 90 degrees.')
    if (isinstance(samples,(bool,np.bool_)) or not np.isfinite(samples) or int(samples)!=samples or samples<2
        or isinstance(orders,(bool,np.bool_)) or not np.isfinite(orders) or int(orders)!=orders or not 0<=orders<samples/2):
        raise ValueError('Use integer samples and orders, with orders < samples/2.')
    if tone not in ('openings','bars'):raise ValueError('Choose openings or bars.')
    samples,orders=int(samples),int(orders)
    dx=period/samples;x=-period/2+(np.arange(samples)+.5)*dx
    mask=custom_grating(x,positions,widths)
    if tone=='bars':mask=1-mask
    m=np.arange(-orders,orders+1)
    coefficients=np.fft.fft(mask)/samples
    numerical=coefficients[m % samples]*np.exp(-2j*np.pi*m*x[0]/period)
    exact=opening_spectrum(m/period,positions,widths)/period
    if tone=='bars':exact=(m==0).astype(float)-exact
    fi=np.sin(np.deg2rad(angle))/wavelength
    return dict(x=x,dx=dx,mask=mask,positions=positions,widths=widths,m=m,exact=exact,
                numerical=numerical,fi=fi,frequencies=fi+m/period,error=max(abs(numerical-exact)))


class CompoundCellExplorer:
    """Add/remove arbitrary rectangular features; repeat the designed cell K times."""
    def __init__(self, *, periodic=False):
        self._periodic=periodic
        style={'description_width':'initial'}
        self.controls=dict(
            period=widgets.BoundedFloatText(value=1600,min=100,max=10000,description='Cell length P (nm)',style=style),
            cells=widgets.IntSlider(value=3,min=1,max=15,description='Physical cells K',continuous_update=False,style=style),
            wavelength=widgets.FloatSlider(value=500,min=400,max=800,step=25,description='Wavelength (nm)',continuous_update=False,style=style),
            angle=widgets.FloatSlider(value=0,min=-45,max=45,step=5,description='Incidence (deg)',continuous_update=False,style=style),
            inverted=widgets.Checkbox(value=False,description='Invert screen tone (openings / bars)',indent=False),
            spacing=widgets.Dropdown(options=[.25,.5,1.,2.,5.],value=.5,description='Nominal dx (nm)',style=style),
            padding=widgets.Dropdown(options=[('None',0),('N zeros each side',1),('3N zeros each side',3)],value=0,description='Zero-padding',style=style))
        if periodic:
            self.controls.pop('spacing');self.controls.pop('padding')
            self.controls['cells']=widgets.IntSlider(value=5,min=1,max=9,step=2,description='Display cells',continuous_update=False,style=style)
            self.controls['samples']=widgets.Dropdown(options=[120,400,800,1600,3200,6400],value=3200,description='Samples / cell',style=style)
            self.controls['orders']=widgets.IntSlider(value=12,min=1,max=30,description='Shown orders',continuous_update=False,style=style)
        self.rows=[];self._closed=False;self._suspended=True
        self.table=widgets.VBox();self.add=widgets.Button(description='Add opening',icon='plus')
        self.reset=widgets.Button(description='Reset cell',icon='undo')
        self.add.on_click(self._add);self.reset.on_click(self._reset)
        self.note=widgets.HTML();self.picture=widgets.Image(format='png',layout=widgets.Layout(width='100%',max_width='1150px'))
        self.figure=Figure(figsize=(11,9),layout='constrained');FigureCanvasAgg(self.figure)
        numerical_keys=('samples','orders','cells') if periodic else ('spacing','padding')
        numerical=widgets.Accordion(children=[widgets.Box([self.controls[k] for k in numerical_keys],layout=widgets.Layout(display='flex',flex_flow='row wrap'))],selected_index=None)
        numerical.set_title(0,'Numerical and display options (one computed cell)' if periodic else 'Numerical options (whole arrangement + empty margin)')
        self.ui=widgets.VBox([
            widgets.HTML('<b>'+('Design one infinitely repeated compound cell' if periodic else 'Design one compound cell')+'</b><br>Rectangular features, unit transmission; positions are relative to the cell centre.'),
            widgets.HBox([self.controls[k] for k in (('period',) if periodic else ('period','cells'))]),
            widgets.HTML('Opening centre (nm) &nbsp;&nbsp;&nbsp;&nbsp; Opening width (nm)'),
            self.table,widgets.HBox([self.add,self.reset]),
            widgets.HBox([self.controls['wavelength'],self.controls['angle']]),self.controls['inverted'],
            numerical,self.note,self.picture])
        self._append(-300.,200.);self._append(300.,200.)
        for control in self.controls.values():control.observe(self._update,names='value')
        self._suspended=False;self._update()

    def _append(self,position,width):
        position=widgets.FloatText(value=position,layout=widgets.Layout(width='180px'))
        width=widgets.FloatText(value=width,layout=widgets.Layout(width='180px'))
        remove=widgets.Button(description='Remove',layout=widgets.Layout(width='90px'))
        row=(position,width,remove)
        def delete(_):
            for control in row[:2]:control.unobserve(self._update,names='value')
            remove.on_click(delete,remove=True)
            self.rows.remove(row);self._refresh_table()
            for control in row:control.close()
            self._update()
        remove.on_click(delete)
        for control in row[:2]:control.observe(self._update,names='value')
        self.rows.append(row);self._refresh_table()

    def _refresh_table(self):
        old=self.table.children
        self.table.children=tuple(widgets.HBox(row) for row in self.rows)
        for container in old:container.close()

    def _add(self,_):
        # Put a small new feature in the largest available gap when possible.
        P=self.controls['period'].value
        intervals=sorted((r[0].value-r[1].value/2,r[0].value+r[1].value/2) for r in self.rows)
        edges=[-P/2]+[v for pair in intervals for v in pair]+[P/2]
        gaps=list(zip(edges[::2],edges[1::2]));left,right=max(gaps,key=lambda pair:pair[1]-pair[0])
        self._append((left+right)/2,max(1.,min(200.,(right-left)/2)))
        self._update()

    def _reset(self,_):
        self._suspended=True
        for row in self.rows:
            for control in row[:2]:control.unobserve(self._update,names='value')
            for control in row:control.close()
        self.rows=[]
        self.controls['period'].value=1600.
        self._append(-300.,200.);self._append(300.,200.)
        self._suspended=False;self._update()

    def _update(self,change=None):
        if self._closed or self._suspended:return
        self.data=None
        try:
            v={k:c.value for k,c in self.controls.items()}
            P,K=v['period'],v['cells']
            local,widths,offsets,centres,all_widths=compound_geometry(P,[r[0].value for r in self.rows],[r[1].value for r in self.rows],K)
            tone='bars' if v['inverted'] else 'openings'
            # Include full cells for display, plus numerical empty margin for the regular part.
            length=400*np.ceil((K*P+800)/400)
            if length/v['spacing']>2000000:raise ValueError('Choose a coarser dx for this large arrangement.')
            x,dx=grid_from_nominal_spacing(length,v['spacing'])
            fi=np.sin(np.deg2rad(v['angle']))/v['wavelength']
            base=custom_grating(x,centres,all_widths)
            mask=1-base if v['inverted'] else base
            incident=np.exp(2j*np.pi*fi*x)
            regular=(-base if v['inverted'] else base)*incident
            pad=v['padding']*len(x)
            padded,start=padded_record(regular,dx,x[0],pad,pad)
            result=fft_representation(padded,dx,start)
            band=abs(result['fx'])<=.015
            bins=result['fx'][band];numerical=result['continuous'][band]
            exact_bins=compound_spectrum(bins,P,local,widths,K,fi,tone)
            scale=K*sum(widths)
            error=max(abs(numerical-exact_bins),default=0)/scale
            fx=np.linspace(-.015,.015,min(16001,max(2001,int(length*.03*24)|1)))
            exact=compound_spectrum(fx,P,local,widths,K,fi,tone)
            self.data=dict(positions=local,widths=widths,centres=centres,all_widths=all_widths,
                           offsets=offsets,x=x,dx=dx,field=mask*incident,regular_field=regular,
                           transmission=mask,fx=fx,analytical=exact,bin_fx=bins,numerical=numerical,error=error)
            self._draw(v,fi,scale,result)
            self.note.value=(f'Cell: [-{P/2:g}, +{P/2:g}] nm; {len(local)} features per cell; '
                f'{K} physical cells, {len(centres)} features total. Grey lines mark cell boundaries; orange outline marks the first cell. '
                f'Sampling/display span = {length:g} nm; N = {len(x)}; dx = {dx:g} nm; '
                f'complex regular-part FFT error / total feature width = {error:.3g}. '
                +('Transparent exterior; curves show the background-subtracted regular part, orange spectral marker is the unit carrier delta.' if v['inverted'] else 'Opaque exterior; the finite arrangement has a continuous spectrum.'))
        except ValueError as exc:
            from html import escape
            self.picture.value=b''
            self.note.value='<b style="color:#a22">Edit the cell: '+escape(str(exc))+'</b>'

    def _draw(self,v,fi,scale,result):
        d=self.data;P=v['period'];half=(d['x'][-1]-d['x'][0]+d['dx'])/2
        self.figure.clear();axes=self.figure.subplots(3,2)
        fine=np.linspace(-half,half,12001);base=custom_grating(fine,d['centres'],d['all_widths'])
        mask=1-base if v['inverted'] else base
        field=mask*np.exp(2j*np.pi*fi*fine)
        z=np.linspace(0,4*v['wavelength'],181);wx=np.linspace(-half,half,1601)
        k=2*np.pi/v['wavelength'];kz=-np.sqrt(k*k-(2*np.pi*fi)**2)
        axes[0,0].imshow(np.cos(2*np.pi*fi*wx[None,:]+kz*z[:,None]),extent=[-half,half,0,z[-1]],origin='lower',aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1)
        axes[0,0].fill_between(fine,-.15*v['wavelength'],0,where=mask==0,color='.15')
        axes[0,0].set(title='Incident wave above the designed mask',ylabel='z (nm)')
        axes[0,1].fill_between(fine,0,1,where=mask>0,transform=axes[0,1].get_xaxis_transform(),color='#dff4fc')
        axes[0,1].plot(fine,2*np.pi*fi*fine);axes[0,1].set(title='Surface phase; blue = transmitting',ylabel='Unwrapped phase (rad)')
        axes[1,0].plot(fine,abs(field),label='Physical field')
        axes[1,0].plot(d['x'],abs(d['field']),'.',ms=1,label='Samples')
        for edge in np.r_[d['offsets']-P/2,d['offsets'][-1]+P/2]:
            axes[1,0].axvline(edge,color='.65',ls=':',lw=1)
        from matplotlib.patches import Rectangle
        axes[1,0].add_patch(Rectangle((d['offsets'][0]-P/2,0),P,1,transform=axes[1,0].get_xaxis_transform(),fill=False,edgecolor='#d07800',lw=1.5,ls='--',label='First designed cell'))
        axes[1,0].legend(fontsize=7);axes[1,0].set(title='Finite repetition of the chosen cell',ylabel='Exit amplitude',ylim=(-.1,1.2))
        axes[2,0].plot(fine,phase_visible(field));axes[2,0].set(ylabel='Exit phase (rad)')
        axes[1,1].plot(d['fx'],abs(d['analytical']),label='Analytical regular part')
        axes[1,1].plot(d['bin_fx'],abs(d['numerical']),'.',ms=3,label='Sampled FT')
        axes[1,1].set(title='Cell structure x finite repetition factor',ylabel='Regular spectral amplitude (nm)',ylim=(-10,1.15*scale))
        axes[1,1].legend(fontsize=7)
        if v['inverted']:
            carrier=axes[1,1].twinx();carrier.vlines(fi,0,1,color='#c76500',lw=2)
            carrier.plot([fi],[1],'^',color='#c76500');carrier.set(ylim=(0,1.3),ylabel='Carrier delta weight',yticks=[0,1])
        axes[2,1].plot(d['fx'],phase_visible(d['analytical']))
        axes[2,1].plot(d['bin_fx'],phase_visible(d['numerical']),'.',ms=3)
        axes[2,1].set(ylabel='Regular spectral phase (rad)')
        for ax in (axes[0,0],axes[0,1],axes[1,0],axes[2,0]):ax.set(xlabel='x (nm)',xlim=(-half,half))
        for ax in axes[1:,1]:ax.set(xlabel='fx (cycles/nm)',xlim=(-.015,.015))
        for ax in axes.flat:ax.grid(alpha=.15)
        self.picture.value=figure_png(self.figure)

    def close(self):
        if self._closed:return
        self._closed=True
        for control in self.controls.values():control.unobserve(self._update,names='value')
        for row in self.rows:
            for control in row[:2]:control.unobserve(self._update,names='value')
        self.add.on_click(self._add,remove=True);self.reset.on_click(self._reset,remove=True)
        self.figure.clear();self.picture.value=b'';_close_widget_tree(self.ui)


class InfiniteCompoundCellExplorer(CompoundCellExplorer):
    """Reuse the custom editor; sample one cell and display infinite repetition."""
    def __init__(self):
        super().__init__(periodic=True)

    def _update(self,change=None):
        if self._closed or self._suspended:return
        self.data=None
        try:
            v={k:c.value for k,c in self.controls.items()}
            tone='bars' if v['inverted'] else 'openings'
            self.data=d=periodic_compound_record(v['period'],[r[0].value for r in self.rows],
                [r[1].value for r in self.rows],v['wavelength'],v['angle'],v['samples'],v['orders'],tone)
            self._draw(v)
            self.note.value=(f'One computed cell: P = {v["period"]:g} nm; {len(d["positions"])} features; '
                f'N = {v["samples"]}; dx = {d["dx"]:g} nm. Max complex coefficient error = {d["error"]:.3g}. '
                f'{v["cells"]} displayed cells only; the physical mask repeats indefinitely. '
                'Blue shading marks the computed cell. Stems show coefficient weights, not delta heights. '
                'The FFT acts on the periodic mask; incidence shifts line positions. No zero-padding or finite aperture is applied.')
        except ValueError as exc:
            from html import escape
            self.picture.value=b''
            self.note.value='<b style="color:#a22">Edit the cell: '+escape(str(exc))+'</b>'

    def _draw(self,v):
        d=self.data;P=v['period'];half=v['cells']*P/2
        x=np.linspace(-half,half,12001);local=(x+P/2)%P-P/2
        mask=custom_grating(local,d['positions'],d['widths'])
        if v['inverted']:mask=1-mask
        field=mask*np.exp(2j*np.pi*d['fi']*x)
        self.figure.clear();axes=self.figure.subplots(3,2)
        wx=np.linspace(-half,half,1601);z=np.linspace(0,4*v['wavelength'],181)
        k=2*np.pi/v['wavelength'];kx=2*np.pi*d['fi'];kz=-np.sqrt(k*k-kx*kx)
        axes[0,0].imshow(np.cos(kx*wx[None,:]+kz*z[:,None]),extent=[-half,half,0,z[-1]],origin='lower',aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1)
        axes[0,0].fill_between(x,-.15*v['wavelength'],0,where=mask==0,color='.15')
        axes[0,0].set(title='Incident wave above infinitely repeated cell',ylabel='z (nm)')
        axes[0,1].fill_between(x,0,1,where=mask>0,transform=axes[0,1].get_xaxis_transform(),color='#dff4fc')
        axes[0,1].plot(x,kx*x);axes[0,1].set(title='Surface phase; blue = transmitting',ylabel='Unwrapped phase (rad)')
        axes[1,0].plot(x,abs(field))
        axes[1,0].axvspan(-P/2,P/2,color='lightblue',alpha=.4,label='Computed supercell')
        for boundary in np.arange(-(v['cells']//2),v['cells']//2+2)*P-P/2:
            axes[1,0].axvline(boundary,color='.65',ls=':',lw=1)
        axes[1,0].legend(fontsize=7);axes[1,0].set(title='Periodic mask; display adds no edges',ylabel='Exit amplitude',ylim=(-.1,1.2))
        axes[2,0].plot(x,phase_visible(field));axes[2,0].set(ylabel='Exit phase (rad)')
        f=d['frequencies'];exact=d['exact'];num=d['numerical']
        axes[1,1].vlines(f,0,abs(exact),label='Analytical |c_m|')
        axes[1,1].plot(f,abs(num),'o',ms=4,label='One-cell FFT')
        axes[1,1].legend(fontsize=7);axes[1,1].set(title='Discrete spectral line weights',ylabel='Coefficient magnitude',ylim=(-.02,1.05))
        def phase(values):
            output=phase_visible(values)
            output[np.isclose(abs(output),np.pi)]=np.pi
            return output
        axes[2,1].plot(f,phase(exact),'o',label='Analytical')
        axes[2,1].plot(f,phase(num),'+',label='FFT')
        axes[2,1].legend(fontsize=7);axes[2,1].set(ylabel='Coefficient phase (rad)',ylim=(-1.1*np.pi,1.1*np.pi))
        for ax in (axes[0,0],axes[0,1],axes[1,0],axes[2,0]):ax.set(xlabel='x (nm)',xlim=(-half,half))
        for ax in axes[1:,1]:ax.set_xlabel('fx = fi + m/P (cycles/nm)')
        for ax in axes.flat:ax.grid(alpha=.15)
        self.picture.value=figure_png(self.figure)
