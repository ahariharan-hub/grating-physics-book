"""One-period scalar angular-spectrum propagation for Chapter 9.7."""
import numpy as np


def periodic_asm(u0, dx, wavelength, distance, *, n_out=1.0, kx_carrier=0.0):
    """Propagate a uniformly sampled Bloch-periodic field downstream by distance."""
    u0 = np.asarray(u0, dtype=np.complex128)
    parameters = np.asarray([dx, wavelength, distance, n_out, kx_carrier], dtype=float)
    if u0.ndim != 1 or len(u0) < 2 or not np.isfinite(u0).all():
        raise ValueError('Provide a finite one-dimensional complex field.')
    if (not np.isfinite(parameters).all() or dx <= 0 or wavelength <= 0
            or n_out <= 0 or distance < 0):
        raise ValueError('Use finite positive grid/material inputs and nonnegative distance.')
    x_local = np.arange(len(u0))*dx
    carrier = np.exp(1j*kx_carrier*x_local)
    kx = kx_carrier + 2*np.pi*np.fft.fftfreq(len(u0), d=dx)
    k = 2*np.pi*n_out/wavelength
    beta = np.sqrt((k*k-kx*kx).astype(np.complex128))
    return carrier*np.fft.ifft(np.fft.fft(u0/carrier)*np.exp(1j*beta*distance))


def compare_exit_propagation(solution, distances, samples=768):
    """Compare FFT ASM and an explicit order sum for an existing air-output solve.

    No material solve is performed. Returned arrays snapshot the supplied solution.
    """
    c = solution.configuration
    distances = np.asarray(distances, dtype=float)
    if c.My != 0 or c.fill_y != 1 or c.ky_incident != 0 or c.n_output != 1:
        raise ValueError('Use a y-invariant grating with air output.')
    if (distances.ndim != 1 or not distances.size
            or not np.isfinite(distances).all() or np.any(distances < 0)):
        raise ValueError('Distances must be a nonempty array of finite nonnegative values.')
    if not isinstance(samples, (int, np.integer)) or samples < 2:
        raise ValueError('samples must be an integer greater than one.')
    if np.max(np.abs(solution.orders[:, 0])) >= samples/2:
        raise ValueError('Increase samples to resolve every retained order below Nyquist.')
    dx = c.period_x/samples
    x = -c.period_x/2 + np.arange(samples)*dx
    basis = np.exp(1j*solution.kx[:, None]*x)
    coefficients = np.asarray(solution.transmission, dtype=np.complex128)
    u0 = coefficients @ basis
    fields = np.array([periodic_asm(u0, dx, c.wavelength, ell,
                                    kx_carrier=c.kx_incident) for ell in distances])
    reference = np.array([(coefficients*np.exp(1j*solution.beta_output*ell)) @ basis
                          for ell in distances])
    errors = np.linalg.norm(fields-reference, axis=1)/np.maximum(
        np.linalg.norm(reference, axis=1), 1e-15)
    # The equivalent object-plane field in 9.3 contains propagating orders only.
    keep = solution.output_kinds == 'propagating'
    prop_basis = basis[keep]
    prop_coefficients = coefficients[keep]
    prop_beta = solution.beta_output[keep]
    exit_prop_u0 = prop_coefficients @ prop_basis
    exit_prop_fields = np.array([
        periodic_asm(exit_prop_u0, dx, c.wavelength, ell,
                     kx_carrier=c.kx_incident) for ell in distances])
    return dict(x=x, distances=distances.copy(), z_exit=-c.thickness,
                z_detector=-c.thickness-distances, initial_field=u0,
                asm_fields=fields, order_fields=reference, relative_errors=errors,
                exit_propagating_fields=exit_prop_fields,
                evanescent_fields=fields-exit_prop_fields)


def plot_exit_propagation(result, *, show=True, view='Amplitude and phase'):
    """Display propagated complex fields first, with optional derived views."""
    views = ('Amplitude and phase', 'Intensity', 'Implementation error', 'Evanescent contribution')
    if view not in views:
        raise ValueError(f'Choose a view from {views}.')
    if show:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(12, 4))
    else:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        fig = Figure(figsize=(12, 4))
        FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2 if view == views[0] else 1, squeeze=False).ravel()
    fig.subplots_adjust(left=.07, right=.98, bottom=.16, top=.86, wspace=.28)
    x = result['x']
    step = max(1, len(x)//24)
    for j, ell in enumerate(result['distances']):
        colour = f'C{j % 10}'
        field, reference = result['asm_fields'][j], result['order_fields'][j]
        if view == 'Evanescent contribution':
            curves = [abs(result['evanescent_fields'][j])]
            markers = None
        elif view == 'Implementation error':
            curves = [abs(field-reference)]
            markers = None
        elif view == 'Intensity':
            curves, markers = [abs(field)**2], [abs(reference)**2]
        else:
            # Hide phase at field zeros; retain wrapped phase as in 9.3.
            phase = lambda u: np.where(abs(u) > 1e-6, np.angle(u), np.nan)
            curves, markers = [abs(field), phase(field)], [abs(reference), phase(reference)]
        for i, curve in enumerate(curves):
            axes[i].plot(x, curve, color=colour, label=f'ell = {ell:g} um')
            if markers is not None:
                axes[i].plot(x[::step], markers[i][::step], '.', color=colour)
    labels = {
        'Amplitude and phase': [('Amplitude |U|', 'Propagated field amplitude'),
                                ('Wrapped phase (rad)', 'Propagated field phase')],
        'Intensity': [('Relative intensity |U|^2', 'Intensity derived from the propagated field')],
        'Implementation error': [('Absolute complex-field difference', 'FFT ASM versus explicit order sum')],
        'Evanescent contribution': [('Evanescent field amplitude', 'Evanescent contribution: |U_all - U_propagating|')],
    }
    for ax, (ylabel, title) in zip(axes, labels[view]):
        ax.set(xlabel='x (um)', ylabel=ylabel, title=title)
    if view == 'Amplitude and phase':
        axes[1].set_ylim(-np.pi, np.pi)
    if view == 'Implementation error':
        axes[0].ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    if view in ('Amplitude and phase', 'Intensity'):
        fig.suptitle('ASM curves; explicit diffraction-order sum dots', fontsize=10)
    axes[0].legend(fontsize=8)
    if show:
        plt.show()
    return fig


def interactive_exit_propagation(exit_comparison):
    """Detector-distance controls reusing the existing grating explorer solution.

    Refresh imports the explorer's latest solution without solving the material
    problem again. Distance and sampling changes only repeat propagation.
    """
    import io
    import ipywidgets as widgets
    from collections import OrderedDict

    distance = widgets.FloatSlider(value=.25, min=0, max=5, step=.01,
        description='Distance below exit (um)', continuous_update=False,
        style={'description_width': 'initial'}, layout=widgets.Layout(width='550px'))
    samples = widgets.Dropdown(options=[128, 256, 512, 768, 1024], value=768,
        description='Spatial samples', style={'description_width': 'initial'})
    refresh = widgets.Button(description='Use current grating', icon='refresh')
    readout = widgets.HTML()
    image = widgets.Image(format='png', layout=widgets.Layout(width='100%', max_width='1250px'))
    tabs = widgets.ToggleButtons(options=['Amplitude and phase', 'Intensity', 'Implementation error', 'Evanescent contribution'],
                                 description='View')
    state = {'solution': exit_comparison.solution, 'result': None}
    # Revisited slider positions need no calculation or image rendering.
    cache = OrderedDict()

    def update(change=None):
        ell = distance.value
        distances = [0.] if ell == 0 else [0., ell]
        key = (samples.value, ell, tabs.value)
        if key in cache:
            state['result'], readout.value, image.value = cache[key]
            cache.move_to_end(key)
            return
        try:
            result = compare_exit_propagation(state['solution'], distances, samples.value)
        except ValueError as error:
            readout.value = str(error)
            image.value = b''
            return
        state['result'] = result
        c = state['solution'].configuration
        angle = np.rad2deg(np.arcsin(c.kx_incident/(2*np.pi/c.wavelength)))
        readout.value = (
            f'<b>z_e = {result["z_exit"]:g} um; z_D = {result["z_detector"][-1]:g} um.</b> '
            f'Incidence {angle:g} deg; solve cutoff M = {c.Mx}.<br>'
            f'Relative complex-field difference at detector: '
            f'{result["relative_errors"][-1]:.2e}. '
            'All solved exit orders are retained in the ASM check. '
            'ell = 0 is the physical exit-plane reference.')
        fig = plot_exit_propagation(result, show=False, view=tabs.value)
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=100)
        image.value = buffer.getvalue()
        cache[key] = (result, readout.value, image.value)
        if len(cache) > 16:
            cache.popitem(last=False)

    def use_current_grating(button):
        state['solution'] = exit_comparison.solution
        cache.clear()
        update()

    distance.observe(update, names='value')
    samples.observe(update, names='value')
    tabs.observe(update, names='value')
    refresh.on_click(use_current_grating)
    update()
    ui = widgets.VBox([distance, widgets.HBox([samples, refresh]), readout, tabs, image])
    # Keep calculated arrays accessible without expanding the teaching cell.
    ui.propagation_state = state
    return ui
