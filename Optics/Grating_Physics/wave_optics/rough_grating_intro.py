"""Mask-only introductory geometry for the rough binary gratings in 9.6."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def rough_mask_geometry(seed=17, sigma=3., correlation_length=50., relationship='independent'):
    """Smooth edge deviations with selectable edge pairing; lengths in nm.

    Target stationary normalized correlation: exp(-(delta_y/xi)**2).
    Gaussian smoothing uses standard deviation xi/2. Finite displayed edges
    are demeaned and rescaled to RMS sigma, so their empirical correlations
    need not equal the target. A fixed padded draw is reused for every xi.
    """
    if (not np.isfinite([sigma, correlation_length]).all() or sigma < 0
            or not 5 <= correlation_length <= 200):
        raise ValueError('Use nonnegative RMS and a correlation length from 5 to 200 nm.')
    if relationship not in ('independent', 'correlated', 'anti-correlated'):
        raise ValueError('Choose independent, correlated or anti-correlated edges.')
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1000, 2001)
    period, width = 250., 125.
    centres = (np.arange(5)-2)*period
    dy = y[1]-y[0]
    # Keep both the raw noise shape and crop fixed when sliders change.
    pad = int(np.ceil(5*200/dy))
    noise = rng.normal(size=(len(centres), 2, len(y)+2*pad))
    noise = gaussian_filter1d(noise, correlation_length/(2*dy), axis=-1,
                             mode='reflect')[..., pad:-pad]
    noise -= noise.mean(axis=-1, keepdims=True)
    noise *= sigma/np.sqrt(np.mean(noise**2, axis=-1, keepdims=True))
    if relationship == 'correlated':
        noise[:, 1] = noise[:, 0]
    elif relationship == 'anti-correlated':
        noise[:, 1] = -noise[:, 0]
    ideal_left, ideal_right = centres-width/2, centres+width/2
    left, right = ideal_left[:, None]+noise[:, 0], ideal_right[:, None]+noise[:, 1]
    if np.any(left >= right) or np.any(right[:-1] >= left[1:]):
        raise ValueError('Roughness closes an opening or overlaps neighbouring openings.')
    return dict(y=y, period=period, width=width, centres=centres,
                ideal_left=ideal_left, ideal_right=ideal_right,
                left=left, right=right, deviations=noise, sigma=sigma,
                correlation_length=correlation_length, seed=seed,
                relationship=relationship,
                opening_width=right-left,
                centre_displacement=(noise[:, 0]+noise[:, 1])/2)


def rough_mask_transmission(data, x, tone='openings'):
    """Sample reference bands or their complement, without an extra aperture."""
    if tone not in ('openings', 'lines'):
        raise ValueError('Choose openings or lines tone.')
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('x must be a finite one-dimensional sampling array.')
    bands = np.any((x[None, None, :] > data['left'][:, :, None]) &
                   (x[None, None, :] < data['right'][:, :, None]), axis=0)
    return bands.astype(float) if tone == 'openings' else (~bands).astype(float)


def rough_mask_figure(data=None, *, fixed_trace_scale=False, tone='openings'):
    """Ideal/rough mask tones, preserving the pairing of the reference bands."""
    if tone not in ('openings', 'lines'):
        raise ValueError('Choose openings or lines tone.')
    data = rough_mask_geometry() if data is None else data
    fig = Figure(figsize=(12, 5), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3, gridspec_kw={'width_ratios': [1, 1, .9]})
    y = data['y']
    extent = (abs(data['centres']).max()+data['period']/2)
    for ax, rough, title in zip(axes[:2], [False, True], ['Ideal binary mask', 'One rough-edge realization']):
        ax.set_facecolor('0.12' if tone == 'openings' else 'white')
        for j in range(len(data['centres'])):
            left = data['left'][j] if rough else np.full_like(y, data['ideal_left'][j])
            right = data['right'][j] if rough else np.full_like(y, data['ideal_right'][j])
            ax.fill_betweenx(y, left, right,
                             color='white' if tone == 'openings' else '0.12', linewidth=0)
            if j == len(data['centres'])//2:
                ax.plot(left, y, color='tab:blue', lw=.8)
                ax.plot(right, y, color='tab:orange', lw=.8, ls='--')
        ax.set(xlim=(-extent, extent), ylim=(0, 1000), xlabel='x (nm)', ylabel='y (nm)', title=title)
    middle = len(data['centres'])//2
    for edge, colour, label in [(0, 'tab:blue', 'Left edge'), (1, 'tab:orange', 'Right edge')]:
        axes[2].plot(data['deviations'][middle, edge], y, color=colour,
                     ls='-' if edge == 0 else '--', label=label)
    axes[2].axvline(0, color='0.5', ls='--', lw=1)
    axes[2].set(xlabel='Edge displacement from its ideal line (nm)', ylabel='y (nm)',
                ylim=(0, 1000), title='Paired band: edge deviations')
    axes[2].legend(fontsize=8, loc='upper left')
    if fixed_trace_scale:
        limit = max(50., 1.05*float(np.max(abs(data['deviations']))))
        axes[2].set_xlim(-limit, limit)
    fig.suptitle('White: transmitting openings (t = 1). Dark: opaque mask (t = 0).', fontsize=11)
    return fig


def rough_mask_explorer():
    """Mask-only controls; slider changes preserve the underlying noise draw."""
    import io
    from collections import OrderedDict
    import ipywidgets as widgets
    style = {'description_width': 'initial'}
    sigma = widgets.FloatSlider(value=3., min=0, max=10, step=.5,
        description='Edge RMS (nm)', continuous_update=False, style=style)
    xi = widgets.FloatSlider(value=50., min=5, max=200, step=5,
        description='Correlation length (nm)', continuous_update=False, style=style)
    seed = widgets.BoundedIntText(value=17, min=0, max=9999, description='Seed', style=style)
    relationship = widgets.Dropdown(options=[('Independent', 'independent'),
        ('Perfectly correlated', 'correlated'), ('Perfectly anti-correlated', 'anti-correlated')],
        value='independent', description='Pairing within each reference band', style=style,
        layout=widgets.Layout(width='490px'))
    tone = widgets.Dropdown(options=[('Reference bands transmit', 'openings'),
        ('Reference bands are opaque (complement)', 'lines')], value='openings',
        description='Mask tone', style=style, layout=widgets.Layout(width='470px'))
    image = widgets.Image(format='png', layout=widgets.Layout(width='100%', max_width='1350px'))
    readout = widgets.HTML()
    state = {'geometry': None, 'tone': tone.value}
    cache = OrderedDict()

    def update(change=None):
        key = (seed.value, sigma.value, xi.value, relationship.value, tone.value)
        state['tone'] = tone.value
        if key in cache:
            state['geometry'], image.value, readout.value = cache[key]
            cache.move_to_end(key)
            return
        try:
            data = rough_mask_geometry(*key[:4])
        except ValueError as error:
            state['geometry'] = None
            image.value = b''
            readout.value = str(error)
            return
        state['geometry'] = data
        buffer = io.BytesIO()
        rough_mask_figure(data, fixed_trace_scale=True, tone=tone.value).savefig(
            buffer, format='png', dpi=100)
        image.value = buffer.getvalue()
        rms = np.sqrt(np.mean(data['deviations']**2))
        width_rms = np.sqrt(np.mean((data['opening_width']-data['width'])**2))
        centre_rms = np.sqrt(np.mean(data['centre_displacement']**2))
        gaps = data['left'][1:]-data['right'][:-1]
        gap_rms = np.sqrt(np.mean((gaps-(data['period']-data['width']))**2))
        paired = 'opening' if tone.value == 'openings' else 'opaque strip'
        between = 'opaque strip' if tone.value == 'openings' else 'opening'
        readout.value = (
            f'<b>One fixed realization; seed {seed.value}.</b> '
            f'Edge RMS = {rms:g} nm; correlation-length parameter = {xi.value:g} nm.<br>'
            f'Edge pairing: {relationship.label}. '
            f'Paired {paired} width RMS variation = {width_rms:.3g} nm; '
            f'centre-position RMS variation = {centre_rms:.3g} nm.<br>'
            f'Intervening {between} width RMS variation = {gap_rms:.3g} nm.<br>'
            'Nominal period 250 nm; mean reference-band width 125 nm. '
            'Changing tone complements transmission; it does not move or re-pair the edges. '
            'The same raw random draw is used while changing RMS or correlation length. '
            'Finite-edge correlation differs from the target curve; no supercell repetition is imposed.')
        cache[key] = (data, image.value, readout.value)
        if len(cache) > 16:
            cache.popitem(last=False)

    for control in (sigma, xi, seed, relationship, tone):
        control.observe(update, names='value')
    update()
    ui = widgets.VBox([widgets.HBox([sigma, xi, seed, relationship, tone],
        layout=widgets.Layout(flex_flow='row wrap')), readout, image])
    ui.mask_state = state
    return ui


def rough_section_figure(data, tone='openings'):
    """One fixed rough section interpreted as crop, aperture or periodic tile."""
    from matplotlib.patches import Rectangle
    if tone not in ('openings', 'lines'):
        raise ValueError('Choose openings or lines tone.')
    y = data['y']
    ly = y[-1]-y[0]
    lx = len(data['centres'])*data['period']
    fig = Figure(figsize=(12, 7), layout='constrained')
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(2, 3, height_ratios=[2.5, 1])
    axes = [fig.add_subplot(grid[0, j]) for j in range(3)]
    backgrounds = ['0.78', '0.12', '0.12' if tone == 'openings' else 'white']
    titles = ['Displayed crop: outside unspecified', 'Finite aperture: outside t = 0',
              'Supercell: repeat the same section']
    for ax, bg, title in zip(axes, backgrounds, titles):
        ax.set_facecolor(bg)
        shifts = [(0, 0)] if ax is not axes[2] else [
            (px*lx, py*ly) for px in (-1, 0, 1) for py in (-1, 0, 1)]
        for sx, sy in shifts:
            ax.add_patch(Rectangle((-lx/2+sx, sy), lx, ly,
                facecolor='0.12' if tone == 'openings' else 'white', edgecolor='none'))
            for left, right in zip(data['left'], data['right']):
                ax.fill_betweenx(y+sy, left+sx, right+sx,
                    color='white' if tone == 'openings' else '0.12', linewidth=0)
        if ax is axes[2]:
            for edge in (-lx/2, lx/2):
                ax.axvline(edge, color='tab:red', ls='--', lw=.8)
            for edge in (0, ly):
                ax.axhline(edge, color='tab:red', ls='--', lw=.8)
        ax.add_patch(Rectangle((-lx/2, 0), lx, ly, fill=False,
                              edgecolor='tab:orange', lw=1.5))
        ax.set(xlim=(-1.5*lx, 1.5*lx), ylim=(-ly, 2*ly),
               xlabel='x (nm)', ylabel='y (nm)', title=title)
        ax.tick_params(labelsize=8)
    seam = fig.add_subplot(grid[1, :])
    j = len(data['centres'])//2
    trace = data['deviations'][j, 1]
    seam.plot(np.r_[y, y+ly], np.r_[trace, trace], color='tab:blue')
    seam.scatter([ly, ly], [trace[-1], trace[0]], color='tab:red', s=22, zorder=3)
    seam.axvline(ly, color='tab:red', ls='--', lw=1)
    seam.set(xlabel='y across two repeated sections (nm)',
             ylabel='Right-edge displacement (nm)',
             title='Copying an arbitrary trace can create a jump at the join')
    seam.text(.99, .95, f'End-to-start mismatch: {trace[0]-trace[-1]:+.2f} nm',
              ha='right', va='top', transform=seam.transAxes, fontsize=9)
    fig.suptitle('Same realization and tone in all views. Orange: chosen section. '
                 'White: t = 1; dark: t = 0; gray: unspecified.', fontsize=10)
    return fig


def display_rough_section(mask_ui):
    """Snapshot the mask explorer, preserving its geometry and tone."""
    import io
    from IPython.display import Image, display
    data = mask_ui.mask_state['geometry']
    if data is None:
        raise ValueError('Choose a valid geometry in the mask explorer first.')
    fig = rough_section_figure(data, mask_ui.mask_state['tone'])
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=110)
    display(Image(data=buffer.getvalue()))
