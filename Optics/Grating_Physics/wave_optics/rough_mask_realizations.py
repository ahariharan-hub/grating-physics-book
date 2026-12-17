"""Compare fixed coherent mask realizations without ensemble averaging."""
import io
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from .rough_grating_intro import rough_mask_geometry
from .rough_mask_sampling import sample_rough_exit
from .rough_mask_spectrum import finite_field_spectrum


def compare_realizations(geometry, sampled, first_seed=None):
    """Change seeds only; preserve parameters, aperture, tone and grid."""
    seed = geometry['seed'] if first_seed is None else int(first_seed)
    spacing = max(sampled['dx'], sampled['dy'])
    xmin, xmax, ymin, ymax = sampled['bounds']
    area = (xmax-xmin)*(ymax-ymin)
    records = []
    for selected in (seed, seed+1, seed+2):
        g = rough_mask_geometry(selected, geometry['sigma'], geometry['correlation_length'],
                                geometry['relationship'])
        s = sample_rough_exit(g, spacing, sampled['tone'])
        if s['field'].shape != sampled['field'].shape or s['bounds'] != sampled['bounds']:
            raise ValueError('Realization comparison must preserve the the sampling panel grid and aperture.')
        spectra = {}
        for label, padding in [('finite', 2), ('supercell', 1)]:
            fx, fy, transformed = finite_field_spectrum(s['field'], s, padding)
            ix = abs(fx*geometry['period']) <= 3.5
            iy = abs(fy) <= .03
            spectra[label] = dict(fx=fx[ix], fy=fy[iy],
                                  field=transformed[np.ix_(iy, ix)]/area)
        records.append(dict(seed=selected, geometry=g, spectra=spectra))
    return dict(records=records, sigma=geometry['sigma'],
                correlation_length=geometry['correlation_length'],
                relationship=geometry['relationship'], tone=sampled['tone'],
                bounds=sampled['bounds'], shape=sampled['field'].shape,
                dx=sampled['dx'], dy=sampled['dy'], period=geometry['period'])


def realization_figure(data, order=1, view='finite', *, logarithmic=True,
                       fx_cut=None, fy_cut=0., limits=None, color_limits=None):
    """Three fixed masks and spectra, with two independently selected profiles."""
    from .rough_plot_controls import draw_spectral_map, draw_profile
    from .rough_mask_spectrum import _finish_spectrum_axes
    if view not in ('finite','supercell'):
        raise ValueError('Choose finite or supercell representation.')
    fig = Figure(figsize=(12,10),layout='constrained')
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(3,6,height_ratios=[1,1,.85])
    profiles = [fig.add_subplot(grid[2,:3]),fig.add_subplot(grid[2,3:])]
    maps = []
    finite = view == 'finite'
    for j,record in enumerate(data['records']):
        g = record['geometry']
        ax = fig.add_subplot(grid[0,2*j:2*j+2])
        ax.set_facecolor('0.12' if data['tone']=='openings' else 'white')
        for left,right in zip(g['left'],g['right']):
            ax.fill_betweenx(g['y'],left,right,color='white' if data['tone']=='openings' else '0.12',linewidth=0)
        xmin,xmax,ymin,ymax = data['bounds']
        ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax),xlabel='x (nm)',ylabel='y (nm)',title=f'Mask seed {record["seed"]}')
        ax = fig.add_subplot(grid[1,2*j:2*j+2]); maps.append(ax)
        spectrum = record['spectra'][view]
        fx,fy = spectrum['fx']*1000,spectrum['fy']*1000
        intensity = abs(spectrum['field'])**2
        ix = np.argmin(abs(fx-(order/data['period']*1000 if fx_cut is None else fx_cut)))
        iy = np.argmin(abs(fy-fy_cut))
        image = draw_spectral_map(ax,fx,fy,intensity,finite,logarithmic,color_limits)
        ax.axvline(fx[ix],color='cyan',lw=.7,ls='--'); ax.axhline(fy[iy],color='cyan',lw=.7,ls='--')
        ax.set(xlabel='f_x (cycles/um)',ylabel='f_y (cycles/um)',title='Finite aperture' if finite else 'Repeated supercell')
        for panel,freq,values in ((0,fx,intensity[iy]),(1,fy,intensity[:,ix])):
            floor = limits[3+panel][2] if limits and limits[3+panel] is not None and logarithmic else 1e-9
            draw_profile(profiles[panel],freq,values,finite=finite,logarithmic=logarithmic,
                         color=f'C{j}',label=f'Seed {record["seed"]}',offset=(j-1)*.27,groups=3,floor=floor)
    weight = '|U_tilde / A|^2' if finite else '|C_pq|^2'
    fig.colorbar(image,ax=maps,label=('10 log10 '+weight+' (dB)') if logarithmic else weight,shrink=.85)
    for ax,label,title in zip(profiles,('f_x','f_y'),
                              (f'Horizontal cut: f_y = {fy[iy]:g}',f'Vertical cut: f_x = {fx[ix]:g}')):
        ax.set(xlabel=label+' (cycles/um)',ylabel=weight,title=title,ylim=(1e-9,1) if logarithmic else (0,1))
        ax.legend(fontsize=8); ax.grid(True,alpha=.15)
    _finish_spectrum_axes(maps+profiles,limits)
    fig.suptitle('Same parameters, tone, aperture and grid. Only the seed changes; no averaging.',fontsize=11)
    return fig


def realization_explorer(field_ui):
    """Seed changes compute new masks; display controls reuse stored spectra."""
    import ipywidgets as widgets
    from .rough_plot_controls import RoughPlotControls
    source = dict(field_ui.sampling_state)
    seed = widgets.BoundedIntText(value=source['geometry']['seed'],min=0,max=999999,description='First seed')
    refresh = widgets.Button(description='Use current mask parameters',icon='refresh',layout=widgets.Layout(width='290px'))
    view = widgets.ToggleButtons(options=[('Finite aperture','finite'),('Repeated supercell','supercell')],description='View')
    controls = RoughPlotControls(['Seed 1 map','Seed 2 map','Seed 3 map','f_x profile','f_y profile'])
    readout = widgets.HTML()
    image = widgets.Image(format='png',layout=widgets.Layout(width='100%',max_width='1350px'))
    state = {'comparison':None}
    busy = False

    def update(change=None):
        nonlocal busy
        if busy:
            return
        busy = True
        try:
            if state['comparison'] is None or state['comparison']['records'][0]['seed'] != seed.value:
                state['comparison'] = compare_realizations(source['geometry'],source['sampled'],seed.value)
                spectrum = state['comparison']['records'][0]['spectra']['supercell']
                controls.frequencies(spectrum['fx'],spectrum['fy'],source['geometry']['period'])
            data = state['comparison']
            settings = controls.settings()
            if settings is None:
                return
            readout.value = (f'<b>Seeds {seed.value}, {seed.value+1}, {seed.value+2}.</b> '
                f'RMS {data["sigma"]:g} nm; correlation length {data["correlation_length"]:g} nm; '
                f'pairing {data["relationship"]}; tone {data["tone"]}. '
                'Blue lines mark both cuts. Each column is a fixed coherently illuminated mask.')
            buffer = io.BytesIO()
            realization_figure(data,view=view.value,**settings).savefig(buffer,format='png',dpi=100)
            image.value = buffer.getvalue()
        finally:
            busy = False

    def use_current(button=None):
        nonlocal source,busy
        if hasattr(field_ui,'refresh_mask'):
            field_ui.refresh_mask()
        source = dict(field_ui.sampling_state)
        state['comparison'] = None
        busy = True
        seed.value = source['geometry']['seed']
        busy = False
        update()

    for control in (seed,view):
        control.observe(update,names='value')
    controls.observe(update)
    refresh.on_click(use_current)
    update()
    ui = widgets.VBox([widgets.HBox([seed,refresh]),view,controls.widget,readout,image])
    ui.realization_state = state
    ui.plot_controls = controls
    return ui
