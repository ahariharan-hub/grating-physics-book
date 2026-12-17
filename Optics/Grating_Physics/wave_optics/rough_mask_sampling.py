"""Finite-aperture sampling of a fixed rough-mask realization; no diffraction."""
import io
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def sample_rough_exit(geometry, spacing=2., tone='openings'):
    """Point-sample a binary field on midpoint pixels; lengths are in nm.

    Edge interpolation reuses the given geometry rather than regenerating it.
    The rectangular aperture is fixed; transmission outside it is prescribed zero.
    """
    if not np.isfinite(spacing) or spacing <= 0 or tone not in ('openings', 'lines'):
        raise ValueError('Use positive finite spacing and openings or lines tone.')
    lx = len(geometry['centres'])*geometry['period']
    y0, y1 = geometry['y'][0], geometry['y'][-1]
    ly = y1-y0
    nx, ny = int(np.ceil(lx/spacing)), int(np.ceil(ly/spacing))
    if nx*ny > 5_000_000:
        raise ValueError('Use a coarser grid (at most five million samples).')
    dx, dy = lx/nx, ly/ny
    x = -lx/2+(np.arange(nx)+.5)*dx
    y = y0+(np.arange(ny)+.5)*dy
    bands = np.zeros((ny, nx), dtype=bool)
    for left, right in zip(geometry['left'], geometry['right']):
        left_at_y = np.interp(y, geometry['y'], left)
        right_at_y = np.interp(y, geometry['y'], right)
        bands |= (x[None, :] > left_at_y[:, None]) & (x[None, :] < right_at_y[:, None])
    transmission = bands if tone == 'openings' else ~bands
    field = transmission.astype(np.complex128)
    phase = np.ma.masked_where(~transmission, np.zeros_like(field.real))
    return dict(x=x, y=y, dx=dx, dy=dy, field=field, phase=phase,
                bounds=(-lx/2, lx/2, y0, y1), tone=tone,
                transmitted_area=float(np.count_nonzero(transmission)*dx*dy))


def sampling_figure(geometry, sampled):
    """Amplitude, masked phase, and a pixel/geometry comparison at one edge."""
    fig = Figure(figsize=(12, 4.8), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    amplitude = abs(sampled['field'])
    image = axes[0].imshow(amplitude, origin='lower', extent=sampled['bounds'],
                            cmap='gray', vmin=0, vmax=1, interpolation='nearest', aspect='auto')
    axes[0].set_title('Sampled exit amplitude |U_0|')
    fig.colorbar(image, ax=axes[0], ticks=[0, 1], shrink=.8)
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    phase_colour, blocked_colour = '#2166ac', '#d9d9d9'
    cmap = ListedColormap([phase_colour])
    cmap.set_bad(blocked_colour)
    axes[1].imshow(sampled['phase'], origin='lower', extent=sampled['bounds'],
        cmap=cmap, vmin=-.5, vmax=.5, interpolation='nearest', aspect='auto')
    axes[1].set_title('Exit phase')
    axes[1].legend(handles=[
        Patch(facecolor=phase_colour, label='0 rad: transmitting'),
        Patch(facecolor=blocked_colour, edgecolor='0.5', label='Undefined: blocked')],
        loc='upper center', bbox_to_anchor=(.5, -.18), fontsize=9, frameon=False)
    j = len(geometry['centres'])//2
    edge = geometry['ideal_right'][j]
    ymid = (sampled['bounds'][2]+sampled['bounds'][3])/2
    # Crop the image to a fixed physical close-up and retain true pixel edges.
    ix = np.flatnonzero(abs(sampled['x']-edge) <= 35)
    iy = np.flatnonzero(abs(sampled['y']-ymid) <= 200)
    if not len(ix) or not len(iy):
        raise ValueError('Grid too coarse for this edge close-up.')
    crop = amplitude[np.ix_(iy, ix)]
    extent = (sampled['x'][ix[0]]-sampled['dx']/2,
              sampled['x'][ix[-1]]+sampled['dx']/2,
              sampled['y'][iy[0]]-sampled['dy']/2,
              sampled['y'][iy[-1]]+sampled['dy']/2)
    axes[2].imshow(crop, origin='lower', extent=extent, cmap='gray', vmin=0, vmax=1,
                   interpolation='nearest', aspect='auto')
    axes[2].plot(geometry['right'][j], geometry['y'], color='tab:orange',
                 lw=1.5, label='Prescribed boundary')
    axes[2].set(xlim=(edge-30, edge+30), ylim=(ymid-180, ymid+180),
                title='Same edge: pixels versus geometry')
    axes[2].legend(fontsize=8, loc='upper left')
    for ax in axes:
        ax.set(xlabel='x (nm)', ylabel='y (nm)')
    fig.suptitle('Fixed finite aperture; unit coherent illumination. '
                 'Phase is defined only where the field is nonzero.', fontsize=10)
    return fig


def rough_sampling_explorer(mask_ui):
    """Refine sampling of a snapshot; import geometry changes explicitly."""
    import ipywidgets as widgets
    spacing = widgets.Dropdown(options=[20., 10., 5., 2., 1.], value=2.,
        description='Target pixel spacing (nm)', style={'description_width': 'initial'})
    refresh = widgets.Button(description='Use current mask', icon='refresh')
    readout = widgets.HTML()
    image = widgets.Image(format='png', layout=widgets.Layout(width='100%', max_width='1350px'))
    state = {'geometry': mask_ui.mask_state['geometry'], 'tone': mask_ui.mask_state['tone'],
             'sampled': None}
    cache = {}

    def update(change=None):
        if state['geometry'] is None:
            raise ValueError('Choose a valid mask in the geometry explorer first.')
        key = spacing.value
        if key in cache:
            state['sampled'], readout.value, image.value = cache[key]
            return
        sampled = sample_rough_exit(state['geometry'], key, state['tone'])
        state['sampled'] = sampled
        ny, nx = sampled['field'].shape
        g = state['geometry']
        readout.value = (
            f'<b>Fixed mask seed {g["seed"]}; tone: {state["tone"]}.</b> '
            f'{nx} x {ny} midpoint samples; dx = {sampled["dx"]:.3g} nm, '
            f'dy = {sampled["dy"]:.3g} nm.<br>'
            f'Edge RMS {g["sigma"]:g} nm; correlation-length parameter '
            f'{g["correlation_length"]:g} nm. '
            'Changing the grid does not regenerate the edges. '
            'The field is zero outside the fixed rectangular aperture.')
        buffer = io.BytesIO()
        sampling_figure(g, sampled).savefig(buffer, format='png', dpi=110)
        image.value = buffer.getvalue()
        cache[key] = (sampled, readout.value, image.value)

    def use_current(button=None):
        state['geometry'] = mask_ui.mask_state['geometry']
        state['tone'] = mask_ui.mask_state['tone']
        cache.clear()
        update()

    spacing.observe(update, names='value')
    refresh.on_click(use_current)
    update()
    ui = widgets.VBox([widgets.HBox([spacing, refresh]), readout, image])
    ui.sampling_state = state
    ui.refresh_mask = use_current
    return ui
