"""Spatial-kernel RS1 quadrature for the y-invariant periodic lesson."""
from collections import OrderedDict
import io
import numpy as np
from scipy.special import hankel1
from .periodic_propagation import compare_exit_propagation, plot_exit_propagation


def periodic_rs1(u0, dx, wavelength, distance, *, replicas=64, kx_carrier=0.):
    """Integrate the reduced RS1 kernel over periodically repeated source data.

    replicas is the number of source periods per side in the periodized kernel.
    The convolution uses an FFT of the sampled spatial kernel, not the analytic
    ASM transfer function. At zero distance return the known boundary limit.
    """
    u0 = np.asarray(u0, dtype=np.complex128)
    if u0.ndim != 1 or len(u0) < 2 or not np.isfinite(u0).all():
        raise ValueError('Provide a finite one-dimensional field.')
    if (not np.isfinite([dx, wavelength, distance, kx_carrier]).all()
            or dx <= 0 or wavelength <= 0 or distance < 0):
        raise ValueError('Use positive finite spacing/wavelength and nonnegative distance.')
    if not isinstance(replicas, (int, np.integer)) or replicas < 0:
        raise ValueError('replicas must be a nonnegative integer.')
    if distance == 0:
        return u0.copy()
    count = len(u0)
    period = count*dx
    offsets = np.fft.fftfreq(count)*count*dx
    p = np.arange(-replicas, replicas+1)
    lateral = offsets[:, None]-p[None, :]*period
    r = np.hypot(lateral, distance)
    k = 2*np.pi/wavelength
    spatial = 1j*k*distance/(2*r)*hankel1(1, k*r)
    kernel = spatial @ np.exp(1j*kx_carrier*p*period)
    # Demodulate to periodic arrays before the cyclic quadrature.
    kernel *= np.exp(-1j*kx_carrier*offsets)
    carrier = np.exp(1j*kx_carrier*np.arange(count)*dx)
    return carrier*np.fft.ifft(np.fft.fft(u0/carrier)*np.fft.fft(kernel))*dx


def compare_rs1(solution, distance=.25, samples=768, replicas=64):
    """Compare a spatial RS1 quadrature against ASM and the order-sum reference."""
    result = compare_exit_propagation(solution, [distance], samples)
    c = solution.configuration
    rs_field = periodic_rs1(result['initial_field'], c.period_x/samples,
        c.wavelength, distance, replicas=replicas, kx_carrier=c.kx_incident)
    reference = result['order_fields'][0].copy()
    # Reuse the plotting structure: curves are ASM; marker fields are RS1.
    result['order_fields'] = rs_field[None, :]
    result['rs1_fields'] = rs_field[None, :]
    result['rs1_relative_error'] = float(np.linalg.norm(rs_field-reference)/max(
        np.linalg.norm(reference), 1e-15))
    result['replicas'] = replicas
    return result


def replica_convergence(solution, distance=.25, samples=768,
                        counts=(0, 1, 2, 4, 8, 16, 32, 64, 128)):
    """Vary only the RS1 replica range for one fixed source and detector plane."""
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError('Use a positive detector distance to test the RS1 integral.')
    counts = tuple(counts)
    if not counts:
        raise ValueError('Provide at least one replica count.')
    errors = [compare_rs1(solution, distance, samples, count)['rs1_relative_error']
              for count in counts]
    return dict(periods_per_side=np.asarray(counts), total_periods=2*np.asarray(counts)+1,
                relative_errors=np.asarray(errors), distance=distance, samples=samples,
                z_exit=-solution.configuration.thickness)


def plot_replica_convergence(result):
    """Compact static figure for the lesson's closing convergence example."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(7, 3.6), layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.loglog(result['total_periods'], result['relative_errors'], 'o-', markersize=4)
    ax.set(xlabel='Total included periods (2P + 1)',
           ylabel='Relative complex-field error',
           title=f'RS1 replica-range refinement: ell = {result["distance"]:g} um; '
                 f'{result["samples"]} samples per cell')
    ax.grid(True, which='both', alpha=.2)
    return fig


def display_replica_convergence(result):
    """Display a PNG independently of the notebook's Matplotlib backend."""
    from IPython.display import Image, display
    buffer = io.BytesIO()
    plot_replica_convergence(result).savefig(buffer, format='png', dpi=110)
    display(Image(data=buffer.getvalue()))


def interactive_rs1_propagation(exit_comparison):
    """Shared-distance ASM/RS1 comparison with explicit quadrature controls."""
    import ipywidgets as widgets
    style = {'description_width': 'initial'}
    distance = widgets.FloatSlider(value=.25, min=0, max=5, step=.01,
        description='Distance below exit (um)', continuous_update=False,
        style=style, layout=widgets.Layout(width='550px'))
    samples = widgets.Dropdown(options=[128, 256, 512, 768, 1024], value=768,
        description='Spatial samples', style=style)
    replicas = widgets.Dropdown(options=[0, 1, 2, 4, 8, 16, 32, 64, 128, 256], value=64,
        description='Periods per side', style=style)
    refresh = widgets.Button(description='Use current grating', icon='refresh')
    views = widgets.ToggleButtons(options=['Amplitude and phase', 'Intensity',
                                           'Implementation error'], description='View')
    readout = widgets.HTML()
    image = widgets.Image(format='png', layout=widgets.Layout(width='100%', max_width='1250px'))
    state = {'solution': exit_comparison.solution, 'result': None}
    data_cache, image_cache = OrderedDict(), OrderedDict()

    def update(change=None):
        key = (samples.value, replicas.value, distance.value)
        if key not in data_cache:
            data_cache[key] = compare_rs1(state['solution'], distance.value,
                                          samples.value, replicas.value)
            if len(data_cache) > 16:
                data_cache.popitem(last=False)
        result = data_cache[key]
        state['result'] = result
        note = ('Zero distance uses the boundary limit; it does not test the singular kernel.'
                if distance.value == 0 else
                'Increase periods per side and spatial samples separately to check convergence.')
        readout.value = (
            f'<b>z_D = {result["z_detector"][0]:g} um.</b> '
            f'{replicas.value} periods per side: {2*replicas.value+1} periods total. '
            f'RS1/order-sum relative complex-field difference: '
            f'{result["rs1_relative_error"]:.2e}.<br>{note}')
        image_key = (key, views.value)
        if image_key not in image_cache:
            fig = plot_exit_propagation(result, show=False, view=views.value)
            if views.value == 'Implementation error':
                fig.axes[0].set_title('ASM versus spatial RS1 quadrature')
            else:
                fig.suptitle('ASM curves; spatial RS1 quadrature dots', fontsize=10)
            buffer = io.BytesIO()
            fig.savefig(buffer, format='png', dpi=100)
            image_cache[image_key] = buffer.getvalue()
            if len(image_cache) > 24:
                image_cache.popitem(last=False)
        image.value = image_cache[image_key]

    def use_current(button):
        state['solution'] = exit_comparison.solution
        data_cache.clear()
        image_cache.clear()
        update()

    for control in (distance, samples, replicas, views):
        control.observe(update, names='value')
    refresh.on_click(use_current)
    update()
    ui = widgets.VBox([distance, widgets.HBox([samples, replicas, refresh]),
                       readout, views, image])
    ui.propagation_state = state
    return ui
