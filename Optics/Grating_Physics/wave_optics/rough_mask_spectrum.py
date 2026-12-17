"""Finite-aperture spectra of ideal and rough coherent binary-mask fields."""
import io
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def finite_field_spectrum(field, sampled, padding=2):
    """Approximate integral U exp(-2 pi i (fx x+fy y)) dx dy.

    Trailing zero padding preserves the first physical sample coordinate.
    Correct that origin explicitly so the returned spectrum is complex-valued
    in the stated reference frame, not just correct in magnitude.
    """
    ny, nx = field.shape
    fx = np.fft.fftshift(np.fft.fftfreq(padding*nx, d=sampled['dx']))
    fy = np.fft.fftshift(np.fft.fftfreq(padding*ny, d=sampled['dy']))
    spectrum = np.fft.fftshift(np.fft.fft2(field, s=(padding*ny, padding*nx)))
    spectrum *= sampled['dx']*sampled['dy']
    spectrum *= np.exp(-2j*np.pi*fy*sampled['y'][0])[:, None]
    spectrum *= np.exp(-2j*np.pi*fx*sampled['x'][0])[None, :]
    return fx, fy, spectrum


def rough_spectrum_comparison(geometry, sampled):
    """Same aperture, grid and common area normalization; no peak matching."""
    x = sampled['x']
    row = np.any((x[None, :] > geometry['ideal_left'][:, None]) &
                 (x[None, :] < geometry['ideal_right'][:, None]), axis=0)
    if sampled['tone'] == 'lines':
        row = ~row
    ideal = np.broadcast_to(row, sampled['field'].shape).astype(np.complex128)
    fields, coefficients = {}, {}
    # Keep only the frequency window used by the lesson after each full FFT.
    for label, field in [('ideal', ideal), ('rough', sampled['field'])]:
        fx, fy, transformed = finite_field_spectrum(field, sampled)
        ix = np.flatnonzero(abs(fx*geometry['period']) <= 3.5)
        iy = np.flatnonzero(abs(fy) <= .03)
        fields[label] = transformed[np.ix_(iy, ix)]
        sx, sy, unpadded = finite_field_spectrum(field, sampled, padding=1)
        jx = np.flatnonzero(abs(sx*geometry['period']) <= 3.5)
        jy = np.flatnonzero(abs(sy) <= .03)
        coefficients[label] = unpadded[np.ix_(jy, jx)]
    xmin, xmax, ymin, ymax = sampled['bounds']
    area = (xmax-xmin)*(ymax-ymin)
    return dict(fx=fx[ix], fy=fy[iy], ideal=fields['ideal'], rough=fields['rough'],
                area=area, period=geometry['period'], tone=sampled['tone'],
                dx=sampled['dx'], dy=sampled['dy'], shape=sampled['field'].shape,
                seed=geometry['seed'], super_fx=sx[jx], super_fy=sy[jy],
                super_ideal=coefficients['ideal']/area,
                super_rough=coefficients['rough']/area,
                lx=xmax-xmin, ly=ymax-ymin,
                sampled_ideal=ideal, sampled_rough=sampled['field'],
                x=sampled['x'], y=sampled['y'])


def _finish_spectrum_axes(axes, limits):
    for ax, bounds in zip(axes, limits or []):
        if bounds is not None:
            ax.set_xlim(bounds[:2])
            ax.set_ylim(bounds[2:])


def spectrum_figure(data, order=1, *, supercell=False, logarithmic=True,
                    fx_cut=None, fy_cut=0., limits=None, color_limits=None):
    """Shared-scale maps and independently selected horizontal/vertical cuts."""
    fig = Figure(figsize=(12, 8), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    fx = data['super_fx' if supercell else 'fx']*1000
    fy = data['super_fy' if supercell else 'fy']*1000
    ix = int(np.argmin(abs(fx-(order/data['period']*1000 if fx_cut is None else fx_cut))))
    iy = int(np.argmin(abs(fy-fy_cut)))
    dfx, dfy = fx[1]-fx[0], fy[1]-fy[0]
    extent = (fx[0]-dfx/2, fx[-1]+dfx/2, fy[0]-dfy/2, fy[-1]+dfy/2)
    intensities = {}
    vmin, vmax = color_limits or ((-80, 0) if logarithmic else (0, 1))
    label = '|C_pq|^2' if supercell else '|U_tilde / A|^2'
    for ax, name, title in zip(axes[0], ['ideal', 'rough'], ['Ideal reference', 'One rough realization']):
        intensity = abs(data['super_'+name] if supercell else data[name]/data['area'])**2
        intensities[name] = intensity
        colors = 10*np.log10(np.maximum(intensity, 1e-300)) if logarithmic else intensity
        if supercell:
            xx, yy = np.meshgrid(fx, fy)
            visible = colors >= vmin if logarithmic else np.ones(intensity.shape, dtype=bool)
            image = ax.scatter(xx[visible], yy[visible], c=colors[visible], s=12,
                cmap='magma', vmin=vmin, vmax=vmax, edgecolors='none')
            ax.set_facecolor('black')
            ax.set(xlim=extent[:2], ylim=extent[2:])
        else:
            image = ax.imshow(colors, origin='lower', extent=extent, interpolation='nearest',
                              aspect='auto', cmap='magma', vmin=vmin, vmax=vmax)
        ax.axhline(fy[iy], color='deepskyblue', lw=.8, ls='--')
        ax.axvline(fx[ix], color='deepskyblue', lw=.8, ls='--')
        ax.set(xlabel='f_x (cycles/um)', ylabel='f_y (cycles/um)', title=title)
    fig.colorbar(image, ax=list(axes[0]), shrink=.85,
                 label='10 log10 '+label+' (dB)' if logarithmic else label)
    for name, colour, style in [('ideal', '0.25', '-'), ('rough', 'tab:orange', '--')]:
        for panel, frequency, values in [(0, fx, intensities[name][iy]), (1, fy, intensities[name][:, ix])]:
            ax = axes[1, panel]
            floor = (limits[panel+2][2] if limits and limits[panel+2] is not None else 1e-9) if logarithmic else 0.
            if supercell:
                step = frequency[1]-frequency[0]
                offset = (-.17 if name == 'ideal' else .17)*step
                visible = values > floor
                ax.bar(frequency[visible]+offset, values[visible]-floor, bottom=floor,
                       width=.3*step, color=colour, label=name.capitalize(), zorder=3)
            else:
                ax.plot(frequency, np.maximum(values, floor) if logarithmic else values,
                        color=colour, ls=style, label=name.capitalize())
    for m in range(-3, 4):
        axes[1, 0].axvline(m/data['period']*1000, color='0.8', lw=.6, zorder=0)
    axes[1, 0].set(xlabel='f_x (cycles/um)', title=f'Horizontal cut: f_y = {fy[iy]:g} cycles/um')
    axes[1, 1].set(xlabel='f_y (cycles/um)', title=f'Vertical cut: f_x = {fx[ix]:g} cycles/um')
    for ax in axes[1]:
        ax.set(yscale='log' if logarithmic else 'linear', ylim=(1e-9, 1) if logarithmic else (0, 1), ylabel=label)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=.15)
    _finish_spectrum_axes(list(axes.flat), limits)
    fig.suptitle('Repeated supercell: paired bars share a harmonic frequency; blue lines mark the cuts.'
                 if supercell else 'Finite aperture: same grid and normalization; blue lines mark the cuts.', fontsize=11)
    return fig


def representation_figure(data, order=1, *, logarithmic=True, fx_cut=None, fy_cut=0., limits=None):
    """Finite-section cuts and supercell samples at common selected frequencies."""
    fig = Figure(figsize=(12, 4), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    field = data['sampled_rough']
    fx_cut = order/data['period']*1000 if fx_cut is None else fx_cut
    ix = np.argmin(abs(data['super_fx']*1000-fx_cut))
    iy = np.argmin(abs(data['super_fy']*1000-fy_cut))
    fx_cut, fy_cut = data['super_fx'][ix], data['super_fy'][iy]
    cut_x = np.sum(field*np.exp(-2j*np.pi*fy_cut*data['y'])[:, None], axis=0)*data['dy']
    cut_y = np.sum(field*np.exp(-2j*np.pi*fx_cut*data['x'])[None, :], axis=1)*data['dx']
    for ax, values, spacing, sc_freq, sc_values, label in [
        (axes[0], cut_x, data['dx'], data['super_fx'], data['super_rough'][iy],
         f'f_x at f_y = {fy_cut*1000:g}'),
        (axes[1], cut_y, data['dy'], data['super_fy'], data['super_rough'][:, ix],
         f'f_y at f_x = {fx_cut*1000:g}')]:
        frequency = np.fft.fftshift(np.fft.fftfreq(8*len(values), d=spacing))
        transformed = np.fft.fftshift(np.fft.fft(values, n=8*len(values)))*spacing/data['area']
        use = (frequency >= sc_freq[0]) & (frequency <= sc_freq[-1])
        ax.plot(frequency[use]*1000, np.maximum(abs(transformed[use])**2, 1e-300) if logarithmic else abs(transformed[use])**2,
                color='tab:orange', label='Finite-section spectrum / A')
        ax.plot(sc_freq*1000, np.maximum(abs(sc_values)**2, 1e-300) if logarithmic else abs(sc_values)**2,
                'o', ms=4, mfc='none', color='tab:blue', label='Supercell coefficient weight')
        ax.set(xlabel=label+' (cycles/um)', ylabel='Common normalized weight',
               yscale='log' if logarithmic else 'linear', ylim=(1e-9, 1) if logarithmic else (0, 1))
        ax.legend(fontsize=8)
        ax.grid(True, alpha=.15)
    _finish_spectrum_axes(axes, limits[2:] if limits else None)
    fig.suptitle('Same section: C_pq = U_tilde_section(p/Lx, q/Ly) / A. The physical continuation differs.', fontsize=10)
    return fig


def rough_spectrum_explorer(field_ui):
    """Plot controls reuse cached spectra; axis edits apply together on request."""
    import ipywidgets as widgets
    style = {'description_width': 'initial'}
    refresh = widgets.Button(description='Use current mask and grid', icon='refresh', layout=widgets.Layout(width='240px'))
    fx_cut = widgets.Dropdown(description='Vertical cut: f_x', style=style)
    fy_cut = widgets.Dropdown(description='Horizontal cut: f_y', style=style)
    view = widgets.ToggleButtons(options=['Finite aperture', 'Repeated supercell', 'Compare representations'], description='View')
    scale = widgets.ToggleButtons(options=['Log', 'Linear'], description='Scale')
    readout, error = widgets.HTML(), widgets.HTML()
    image = widgets.Image(format='png', layout=widgets.Layout(width='100%', max_width='1350px'))
    state = {'comparison': None}
    busy = False
    rows = []
    for name, defaults in [('Ideal map', (-14,14,-30,30)), ('Rough map', (-14,14,-30,30)),
                           ('f_x profile', (-14,14,1e-9,1)), ('f_y profile', (-30,30,1e-9,1))]:
        auto = widgets.Checkbox(value=True, description='Auto', indent=False, layout=widgets.Layout(width='80px'))
        boxes = [widgets.FloatText(value=v, description=label, style=style, layout=widgets.Layout(width='165px'))
                 for v,label in zip(defaults, ('x min','x max','y min','y max'))]
        rows.append((auto, boxes))
    color_auto = widgets.Checkbox(value=True, description='Auto color range', indent=False)
    color_min = widgets.FloatText(value=-80, description='Color min', style=style)
    color_max = widgets.FloatText(value=0, description='Color max', style=style)
    apply = widgets.Button(description='Apply limits', icon='check')
    panels = [widgets.VBox([widgets.Label(name),
                           widgets.HBox([auto, *boxes], layout=widgets.Layout(flex_flow='row wrap'))])
              for name,(auto,boxes) in zip(('Ideal map','Rough map','f_x profile','f_y profile'),rows)]
    limits_ui = widgets.Accordion(children=[widgets.VBox([
        widgets.HTML('Map axes: cycles/um. Profile y axes: spectral weight (also in Log mode). '
                     'Comparison view uses the two profile limits. Color limits: dB in Log, weight in Linear.'),
        *panels, widgets.HBox([color_auto, color_min, color_max],
                             layout=widgets.Layout(flex_flow='row wrap')), apply, error])], selected_index=None)
    limits_ui.set_title(0, 'Individual axes and color limits')

    def update(change=None):
        if busy or state['comparison'] is None:
            return
        data = state['comparison']
        logarithmic = scale.value == 'Log'
        limits = []
        for i,(auto,boxes) in enumerate(rows):
            bounds = tuple(box.value for box in boxes)
            if not auto.value and (not np.isfinite(bounds).all() or bounds[0]>=bounds[1] or bounds[2]>=bounds[3]
                                   or (i>=2 and logarithmic and bounds[2]<=0)):
                error.value = '<b>Limits need finite min &lt; max; logarithmic profile y limits must be positive.</b>'
                return
            limits.append(None if auto.value else bounds)
        colors = None if color_auto.value else (color_min.value,color_max.value)
        if colors is not None and (not np.isfinite(colors).all() or colors[0]>=colors[1]):
            error.value = '<b>Color limits need finite min &lt; max.</b>'
            return
        error.value = ''
        readout.value = (f'<b>Mask seed {data["seed"]}; tone: {data["tone"]}.</b> '
            f'Grid {data["shape"][1]} x {data["shape"][0]}; dx = {data["dx"]:g}, dy = {data["dy"]:g} nm. '
            f'Section {data["lx"]:g} x {data["ly"]:g} nm.<br>'
            'Cut selectors are in cycles/um on the common supercell frequency grid. '
            'Log: dB maps and logarithmic profile y axes. Linear: untransformed weights. No peak matching.')
        kwargs = dict(logarithmic=logarithmic, fx_cut=fx_cut.value, fy_cut=fy_cut.value, limits=limits)
        fig = (representation_figure(data, **kwargs) if view.value == 'Compare representations' else
               spectrum_figure(data, supercell=view.value == 'Repeated supercell', color_limits=colors, **kwargs))
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=100)
        image.value = buffer.getvalue()

    def use_current(button=None):
        nonlocal busy
        if hasattr(field_ui, 'refresh_mask'):
            field_ui.refresh_mask()
        snapshot = field_ui.sampling_state
        if snapshot['sampled'] is None:
            raise ValueError('Construct a valid sampled field in the sampling panel first.')
        data = rough_spectrum_comparison(snapshot['geometry'], snapshot['sampled'])
        state['comparison'] = data
        busy = True
        try:
            for control, frequencies, default in [(fx_cut, data['super_fx']*1000,1000/data['period']),
                                                   (fy_cut, data['super_fy']*1000,0)]:
                target = control.value if control.value is not None else default
                control.options = [(f'{f:g}',float(f)) for f in frequencies]
                control.value = float(frequencies[np.argmin(abs(frequencies-target))])
        finally:
            busy = False
        update()

    refresh.on_click(use_current)
    apply.on_click(update)
    for control in (view, scale, fx_cut, fy_cut):
        control.observe(update, names='value')
    use_current()
    ui = widgets.VBox([refresh, readout, view, scale, widgets.HBox([fx_cut,fy_cut]), limits_ui, image])
    ui.spectrum_state = state
    return ui


def sampling_convergence(geometry, tone='openings', spacings=(20., 10., 5., 2., 1.), harmonics=None):
    """Fixed geometry and frequency coordinates; finest grid is a reference only."""
    from .rough_mask_sampling import sample_rough_exit
    spacings = np.asarray(spacings, dtype=float)
    if spacings.ndim != 1 or len(spacings) < 2 or not np.isfinite(spacings).all() or np.any(spacings <= 0):
        raise ValueError('Provide at least two positive finite grid spacings.')
    reference_index = int(np.argmin(spacings))
    lx = len(geometry['centres'])*geometry['period']
    ly = geometry['y'][-1]-geometry['y'][0]
    nominal = len(geometry['centres'])
    harmonics = _convergence_harmonics(
        [(nominal, 0), (nominal, 1), (nominal+1, 2)] if harmonics is None else harmonics)
    frequencies = np.linspace(-3, 3, 601)/geometry['period']
    coefficients, profiles, ideal_leakage, grids = [], [], [], []
    edge_views = []
    coefficient_grids = []
    edge = geometry['ideal_right'][len(geometry['centres'])//2]
    ymid = (geometry['y'][0]+geometry['y'][-1])/2
    for spacing in spacings:
        sampled = sample_rough_exit(geometry, spacing, tone)
        field, x, y = sampled['field'], sampled['x'], sampled['y']
        # Retain only a small, identical physical region for the pixel close-ups.
        ix = np.flatnonzero(abs(x-edge) <= 40)
        iy = np.flatnonzero(abs(y-ymid) <= 180)
        edge_views.append(dict(amplitude=abs(field[np.ix_(iy, ix)]),
            extent=(x[ix[0]]-sampled['dx']/2-edge, x[ix[-1]]+sampled['dx']/2-edge,
                    y[iy[0]]-sampled['dy']/2, y[iy[-1]]+sampled['dy']/2)))
        ex = np.exp(-2j*np.pi*harmonics[:, 0, None]/lx*x)
        ey = np.exp(-2j*np.pi*harmonics[:, 1, None]/ly*y)
        coefficients.append(np.einsum('hy,yx,hx->h', ey, field, ex, optimize=True)/field.size)
        coefficient_grids.append((np.fft.fft2(field)/field.size, x[0], y[0]))
        # A common frequency cut avoids interpolating spectra between grid sizes.
        profiles.append(np.exp(-2j*np.pi*frequencies[:, None]*x) @ field.sum(axis=0)/field.size)
        ideal_row = np.any((x[None, :] > geometry['ideal_left'][:, None]) &
                           (x[None, :] < geometry['ideal_right'][:, None]), axis=0)
        if tone == 'lines':
            ideal_row = ~ideal_row
        # Equal half-width strips: this second nominal-order coefficient is exactly zero.
        ideal_leakage.append(abs(np.mean(ideal_row*np.exp(-2j*np.pi*2/geometry['period']*x))))
        grids.append((len(x), len(y), sampled['dx'], sampled['dy']))
    coefficients, profiles = np.asarray(coefficients), np.asarray(profiles)
    errors = abs(coefficients-coefficients[reference_index])
    return dict(spacings=spacings, grids=np.asarray(grids), harmonics=harmonics,
                coefficients=coefficients, errors=errors, profiles=profiles,
                frequencies=frequencies, ideal_leakage=np.asarray(ideal_leakage),
                reference_index=reference_index, seed=geometry['seed'], tone=tone,
                coefficient_grids=coefficient_grids, lx=lx, ly=ly,
                edge_views=edge_views, edge_x=geometry['right'][len(geometry['centres'])//2]-edge,
                edge_y=geometry['y'], edge_ymid=ymid)


def _convergence_harmonics(harmonics):
    values = np.asarray(harmonics, dtype=float)
    if (values.ndim != 2 or values.shape[1] != 2 or len(values) == 0
            or not np.isfinite(values).all() or not np.equal(values, np.round(values)).all()
            or np.any(abs(values) >= 2**63)):
        raise ValueError('Enter integer pairs, for example: 5,0; 5,1; -6,2')
    return np.unique(values.astype(np.int64), axis=0)


def select_convergence_harmonics(data, harmonics):
    """Select harmonic coefficients from stored grids without resampling the mask."""
    pairs = _convergence_harmonics(harmonics)
    p, q = pairs.T
    coefficients = []
    resolved = []
    for transformed, x0, y0 in data['coefficient_grids']:
        ny, nx = transformed.shape
        origin = np.exp(-2j*np.pi*(p*x0/data['lx']+q*y0/data['ly']))
        coefficients.append(transformed[q % ny, p % nx]*origin)
        resolved.append((abs(p) < nx/2) & (abs(q) < ny/2))
    data = dict(data)
    data.update(harmonics=pairs, coefficients=np.asarray(coefficients), resolved=np.asarray(resolved))
    data['errors'] = abs(data['coefficients']-data['coefficients'][data['reference_index']])
    return data


def sampling_convergence_figure(data):
    """Show the pixel approximation first, then its effect on diffraction."""
    fig = Figure(figsize=(12, 8), layout='constrained')
    FigureCanvasAgg(fig)
    panels = fig.subplots(2, 3)
    axes = panels[1]
    grid_step = np.max(data['grids'][:, 2:], axis=1)
    selected = np.argsort(grid_step)[::-1][[0, len(grid_step)//2, -1]]
    for ax, i in zip(panels[0], selected):
        view = data['edge_views'][i]
        ax.imshow(view['amplitude'], origin='lower', extent=view['extent'], cmap='gray',
                  vmin=0, vmax=1, interpolation='nearest', aspect='auto')
        ax.plot(data['edge_x'], data['edge_y'], color='tab:orange', lw=1.5,
                label='Same prescribed edge')
        ax.set(xlim=(-30, 30), ylim=(data['edge_ymid']-160, data['edge_ymid']+160),
               xlabel='x relative to nominal edge (nm)', ylabel='y (nm)',
               title=f'{grid_step[i]:g} nm pixels')
        ax.legend(fontsize=7, loc='upper left')
    ref = data['reference_index']
    keep = np.arange(len(grid_step)) != ref
    for j, (m, n) in enumerate(data['harmonics']):
        axes[0].loglog(grid_step[keep], np.maximum(data['errors'][keep, j], 1e-16), 'o-',
                        ms=4, label=f'C({m},{n})')
    axes[0].set(xlabel='Maximum pixel spacing (nm)', ylabel='|C - C_finest|',
                title='Do the complex coefficients settle?')
    axes[0].legend(fontsize=8)
    axes[1].loglog(grid_step, np.maximum(data['ideal_leakage'], 1e-16), 'o-', ms=4)
    axes[1].set(xlabel='Maximum pixel spacing (nm)', ylabel='|C_ideal| at f_x = 2/d, f_y = 0',
                title='Does pixelation create a false ideal order?')
    for i, step in enumerate(grid_step):
        axes[2].semilogy(data['frequencies']*1000,
            np.maximum(abs(data['profiles'][i])**2, 1e-12),
            lw=1.8 if i == ref else .9, label=f'{step:g} nm'+(' (ref)' if i == ref else ''))
    axes[2].set(xlabel='f_x (cycles/um), f_y = 0', ylabel='|U_tilde / A|^2',
                title='Does the diffraction profile settle?', ylim=(1e-9, 1))
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.grid(True, which='both', alpha=.15)
    from matplotlib.ticker import NullFormatter
    for ax in axes[:2]:
        ax.set_xticks(grid_step, labels=[f'{step:g}' for step in grid_step])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.invert_xaxis()
    fig.suptitle(f'Fixed mask seed {data["seed"]}; tone {data["tone"]}. '
                 'Top: one edge, different pixels. Bottom: diffraction checks.\n'
                 'Refinement runs from coarse to fine; the finest grid is only a numerical reference.', fontsize=10)
    return fig


def rough_sampling_convergence_explorer(field_ui):
    """Run the compact grid comparison on a snapshot of the the sampling panel mask."""
    import ipywidgets as widgets
    refresh = widgets.Button(description='Use current mask and grid', icon='refresh',
                              layout=widgets.Layout(width='300px'))
    orders = widgets.Text(value='5,0; 5,1; 6,2', description='Pairs (p,q)',
                          style={'description_width': 'initial'}, layout=widgets.Layout(width='440px'))
    apply = widgets.Button(description='Compare selected orders', icon='check',
                           layout=widgets.Layout(width='230px'))
    error = widgets.HTML()
    readout = widgets.HTML()
    image = widgets.Image(format='png', layout=widgets.Layout(width='100%', max_width='1350px'))
    state = {'convergence': None}

    def update(button=None):
        refresh.disabled = apply.disabled = True
        try:
            try:
                pairs = _convergence_harmonics([piece.strip().strip('()').split(',')
                    for piece in orders.value.split(';') if piece.strip()])
            except (ValueError, TypeError, OverflowError):
                error.value = '<b>Enter integer pairs separated by semicolons: 5,0; 5,1; -6,2.</b>'
                return
            error.value = ''
            if button is refresh or state['convergence'] is None:
                if hasattr(field_ui, 'refresh_mask'):
                    field_ui.refresh_mask()
                source = field_ui.sampling_state
                data = sampling_convergence(source['geometry'], source['tone'], harmonics=pairs)
            else:
                data = state['convergence']
            data = select_convergence_harmonics(data, pairs)
            state['convergence'] = data
            rows = ''.join(f'<tr><td>{int(nx)} x {int(ny)}</td><td>{max(dx,dy):.3g}</td>'
                           f'<td>{max(error):.3e}</td></tr>'
                           for (nx,ny,dx,dy),error in zip(data['grids'], data['errors']))
            frequencies = '; '.join(f'C({p},{q}): ({1000*p/data["lx"]:g}, '
                f'{1000*q/data["ly"]:g})' for p,q in data['harmonics'])
            warning = ('<br><b>Some selected orders reach or exceed a grid Nyquist limit. '
                       'Those grid results are aliased; agreement alone does not establish accuracy.</b>'
                       if not data['resolved'].all() else '')
            readout.value = (f'Selected frequencies (f_x, f_y), cycles/um: {frequencies}.<br>'
                              '<table><tr><th>Grid</th><th>Max spacing (nm)</th>'
                              '<th>Max selected coefficient difference</th></tr>'+rows+'</table>'
                              'Reference row has zero difference by definition. '
                              'All cases reuse the same stored boundaries, aperture and tone.'+warning)
            buffer = io.BytesIO()
            sampling_convergence_figure(data).savefig(buffer, format='png', dpi=110)
            image.value = buffer.getvalue()
        finally:
            refresh.disabled = apply.disabled = False

    refresh.on_click(update)
    apply.on_click(update)
    update()
    ui = widgets.VBox([refresh, widgets.HBox([orders, apply]), error, readout, image])
    ui.convergence_state = state
    return ui
