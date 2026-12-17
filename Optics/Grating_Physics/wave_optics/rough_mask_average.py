"""Optional intensity averages across fixed coherent rough-mask realizations."""
import io
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from .rough_grating_intro import rough_mask_geometry
from .rough_mask_sampling import sample_rough_exit
from .rough_mask_spectrum import finite_field_spectrum


class MaskIntensityAverage:
    """Keep a deterministic seed sequence; extend it only when more masks are requested."""
    def __init__(self, geometry, sampled):
        self.geometry = geometry
        self.tone = sampled['tone']
        self.spacing = max(sampled['dx'], sampled['dy'])
        self.shape, self.bounds = sampled['field'].shape, sampled['bounds']
        xmin, xmax, ymin, ymax = self.bounds
        self.area, self.ly = (xmax-xmin)*(ymax-ymin), ymax-ymin
        self.records = []

    def ensure(self, count):
        if not isinstance(count, (int, np.integer)) or not 1 <= count <= 50:
            raise ValueError('Choose an integer realization count from 1 to 50.')
        while len(self.records) < count:
            seed = self.geometry['seed']+len(self.records)
            g = rough_mask_geometry(seed, self.geometry['sigma'],
                self.geometry['correlation_length'], self.geometry['relationship'])
            s = sample_rough_exit(g, self.spacing, self.tone)
            if s['field'].shape != self.shape or s['bounds'] != self.bounds:
                raise ValueError('All realizations must share one grid and aperture.')
            record = {}
            for mode, padding in [('finite', 2), ('supercell', 1)]:
                fx, fy, transformed = finite_field_spectrum(s['field'], s, padding)
                ix, iy = abs(fx*g['period']) <= 3.5, abs(fy) <= .03
                record[mode] = dict(fx=fx[ix], fy=fy[iy],
                    field=transformed[np.ix_(iy, ix)]/self.area)
            self.records.append(record)

    def summary(self, count, mode='finite'):
        if mode not in ('finite', 'supercell'):
            raise ValueError('Choose finite or supercell representation.')
        self.ensure(count)
        records = [r[mode] for r in self.records[:count]]
        # Calculate intensity separately for every complex field before averaging.
        intensities = np.array([abs(r['field'])**2 for r in records])
        return dict(fx=records[0]['fx'], fy=records[0]['fy'],
                    first=intensities[0], mean=intensities.mean(axis=0),
                    intensities=intensities, count=count, mode=mode,
                    first_seed=self.geometry['seed'], period=self.geometry['period'], ly=self.ly)


def average_figure(data, order=1, *, logarithmic=True, fx_cut=None, fy_cut=0., limits=None,color_limits=None):
    """Two spectral maps, two cuts, and a running mean at their intersection."""
    from .rough_plot_controls import draw_spectral_map,draw_profile
    from .rough_mask_spectrum import _finish_spectrum_axes
    fig = Figure(figsize=(12,11),layout='constrained')
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(3,2,height_ratios=[1,1,.75])
    maps = [fig.add_subplot(grid[0,j]) for j in range(2)]
    profiles = [fig.add_subplot(grid[1,j]) for j in range(2)]
    running = fig.add_subplot(grid[2,:])
    fx,fy = data['fx']*1000,data['fy']*1000
    finite = data['mode']=='finite'
    ix = np.argmin(abs(fx-(order/data['period']*1000 if fx_cut is None else fx_cut)))
    iy = np.argmin(abs(fy-fy_cut))
    for ax,values,title in zip(maps,[data['first'],data['mean']],
                              [f'First mask: seed {data["first_seed"]}',f'Intensity mean: R = {data["count"]} masks']):
        image = draw_spectral_map(ax,fx,fy,values,finite,logarithmic,color_limits)
        ax.axvline(fx[ix],color='cyan',ls='--',lw=.8); ax.axhline(fy[iy],color='cyan',ls='--',lw=.8)
        ax.set(xlabel='f_x (cycles/um)',ylabel='f_y (cycles/um)',title=title)
    weight = '|U_tilde / A|^2' if finite else '|C_pq|^2'
    fig.colorbar(image,ax=maps,label=('10 log10 '+weight+' (dB)') if logarithmic else weight,shrink=.85)
    for panel,freq,title in ((0,fx,f'Horizontal cut: f_y = {fy[iy]:g}'),(1,fy,f'Vertical cut: f_x = {fx[ix]:g}')):
        ax = profiles[panel]
        floor = limits[2+panel][2] if limits and limits[2+panel] is not None and logarithmic else 1e-9
        for values in data['intensities']:
            cut = values[iy] if panel==0 else values[:,ix]
            ax.plot(freq,np.maximum(cut,floor) if logarithmic else cut,
                    '-' if finite else '.',color='0.8',lw=.6,ms=2)
        for name,color,offset,label in [('first','tab:blue',-.2,'First mask'),('mean','tab:orange',.2,'Intensity mean')]:
            values = data[name][iy] if panel==0 else data[name][:,ix]
            draw_profile(ax,freq,values,finite=finite,logarithmic=logarithmic,color=color,label=label,offset=offset,floor=floor)
        ax.set(xlabel=('f_x' if panel==0 else 'f_y')+' (cycles/um)',ylabel=weight,title=title,
               ylim=(1e-9,1) if logarithmic else (0,1))
        ax.legend(fontsize=8); ax.grid(True,alpha=.15)
    samples = data['intensities'][:,iy,ix]
    counts = np.arange(1,len(samples)+1)
    means = np.cumsum(samples)/counts
    errors = np.array([np.std(samples[:r],ddof=1)/np.sqrt(r) if r>1 else np.nan for r in counts])
    running.plot(counts,np.maximum(means,1e-300) if logarithmic else means,'o-',ms=3,color='tab:orange',label='Running intensity mean')
    if len(samples)>1:
        running.fill_between(counts,np.maximum(means-errors,1e-300 if logarithmic else 0),
                             np.maximum(means+errors,1e-300) if logarithmic else means+errors,
                             color='tab:orange',alpha=.2,label='Estimated +/- 1 standard error')
    running.set(xlabel='Number of realizations R',ylabel=weight,yscale='log' if logarithmic else 'linear',
                title=f'Selected component: f_x = {fx[ix]:g}, f_y = {fy[iy]:g} cycles/um')
    running.legend(fontsize=8); running.grid(True,alpha=.15)
    _finish_spectrum_axes(maps+profiles+[running],limits)
    fig.suptitle('Average individual intensities, not complex fields. Each mask is illuminated coherently.',fontsize=11)
    return fig


def intensity_average_explorer(field_ui):
    """Compute additional masks explicitly; display settings reuse calculated masks."""
    import ipywidgets as widgets
    from .rough_plot_controls import RoughPlotControls
    count = widgets.SelectionSlider(options=[1,3,5,10,20,50],value=5,description='Realizations R',
                                    continuous_update=False,style={'description_width':'initial'})
    view = widgets.ToggleButtons(options=[('Finite aperture','finite'),('Repeated supercell','supercell')],description='View')
    controls = RoughPlotControls(['First mask map','Mean map','f_x profile','f_y profile','Running mean'])
    refresh = widgets.Button(description='Use current mask parameters',icon='refresh',layout=widgets.Layout(width='290px'))
    compute = widgets.Button(description='Calculate average',icon='play')
    readout = widgets.HTML()
    image = widgets.Image(format='png',layout=widgets.Layout(width='100%',max_width='1350px'))
    state = {'engine':None,'summary':None}
    busy = False

    def render(change=None):
        if busy or state['summary'] is None:
            return
        settings = controls.settings()
        if settings is None:
            return
        # Keep the computed count when the requested count has not yet been calculated.
        data = state['engine'].summary(state['summary']['count'],view.value)
        state['summary'] = data
        pending = ' Requested R changed; click Calculate average.' if count.value!=data['count'] else ''
        readout.value = (f'<b>Displaying R = {data["count"]}; seeds {data["first_seed"]} through '
                         f'{data["first_seed"]+data["count"]-1}.</b> '
                         'Gray profiles: individual masks; blue: first mask; orange: intensity mean. '
                         'The running-mean band estimates +/- 1 standard error at the selected component.'+pending)
        buffer = io.BytesIO()
        average_figure(data,**settings).savefig(buffer,format='png',dpi=100)
        image.value = buffer.getvalue()
        image.layout.display = ''

    def use_current(button=None):
        nonlocal busy
        if hasattr(field_ui,'refresh_mask'):
            field_ui.refresh_mask()
        source = field_ui.sampling_state
        state['engine'] = MaskIntensityAverage(source['geometry'],source['sampled'])
        state['summary'] = None
        busy = True
        try:
            sampled = source['sampled']
            fx = np.fft.fftshift(np.fft.fftfreq(sampled['field'].shape[1],sampled['dx']))
            fy = np.fft.fftshift(np.fft.fftfreq(sampled['field'].shape[0],sampled['dy']))
            period = source['geometry']['period']
            controls.frequencies(fx[abs(fx*period)<=3.5],fy[abs(fy)<=.03],period)
        finally:
            busy = False
        image.value = b''
        image.layout.display = 'none'
        readout.value = 'Parameters imported. Choose R, then click Calculate average.'

    def update(button=None):
        compute.disabled = refresh.disabled = True
        try:
            state['summary'] = state['engine'].summary(count.value,view.value)
            render()
        finally:
            compute.disabled = refresh.disabled = False

    def count_changed(change=None):
        readout.value = 'Requested count changed. Click Calculate average to update the displayed average.'

    count.observe(count_changed,names='value')
    view.observe(render,names='value')
    controls.observe(render)
    compute.on_click(update); refresh.on_click(use_current)
    use_current()
    ui = widgets.VBox([count,view,controls.widget,widgets.HBox([compute,refresh]),readout,image])
    ui.average_state = state
    ui.plot_controls = controls
    return ui
