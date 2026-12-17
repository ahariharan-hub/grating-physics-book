"""Chapter 8 patch-sum picture adapted to the periodic exit field in 9.7."""
import io
import numpy as np
from scipy.special import hankel1
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from .propagation_interactive import _phasor


def contribution_data(solution, distance=.25, detector_x=0., periods=1, samples=256):
    """Direct strip quadrature, grouped into complete neighbouring periods."""
    c = solution.configuration
    if distance <= 0 or periods < 0 or samples < 2:
        raise ValueError('Use positive distance, nonnegative periods and at least two samples.')
    dx = c.period_x/samples
    local_x = -c.period_x/2+(np.arange(samples)+.5)*dx
    cells = np.arange(-periods, periods+1)
    source_x = cells[:, None]*c.period_x+local_x[None, :]
    exit_field = (solution.transmission @ np.exp(
        1j*solution.kx[:, None]*source_x.ravel())).reshape(source_x.shape)
    r = np.hypot(detector_x-source_x, distance)
    k = 2*np.pi/c.wavelength
    kernel = 1j*k*distance/(2*r)*hankel1(1, k*r)
    terms = exit_field*kernel*dx
    reference = np.sum(solution.transmission*np.exp(
        1j*solution.kx*detector_x+1j*solution.beta_output*distance))
    return dict(local_x=local_x, cells=cells, source_x=source_x,
                exit_field=exit_field, terms=terms, cell_sums=terms.sum(axis=1),
                total=terms.sum(), reference=reference)


def contribution_picture(solution, data, distance, detector_x, selected_cell=0, strip=128):
    """Reuse Chapter 8's head-to-tail complex-arrow construction."""
    c = solution.configuration
    j = int(np.flatnonzero(data['cells'] == selected_cell)[0])
    fig = Figure(figsize=(12, 7.5))
    FigureCanvasAgg(fig)
    geometry, cell_chain, field_axis, total_chain = fig.subplots(2, 2).ravel()
    fig.subplots_adjust(left=.07, right=.97, bottom=.1, top=.91, hspace=.55, wspace=.28)
    span = (max(abs(data['cells']))+.5)*c.period_x
    geometry.axhline(0, color='tab:blue', lw=2)
    geometry.axhline(-distance, color='0.5', ls='--')
    for cell in data['cells']:
        geometry.axvline((cell-.5)*c.period_x, color='0.85', lw=.6)
        geometry.text(cell*c.period_x, .06*distance, f'cell {cell:+d}', ha='center', fontsize=8)
    for index in np.linspace(0, data['source_x'].size-1, 13, dtype=int):
        source = data['source_x'].ravel()[index]
        geometry.plot([source, detector_x], [0, -distance], color='0.8', lw=.7)
    source = data['source_x'][j, strip]
    geometry.plot([source, detector_x], [0, -distance], color='tab:orange', lw=2)
    geometry.scatter([source], [0], color='tab:orange', zorder=4)
    geometry.scatter([detector_x], [-distance], color='tab:green', zorder=4)
    geometry.annotate('Q: selected exit strip', (source, 0), xytext=(4, 16),
                      textcoords='offset points', fontsize=8)
    geometry.annotate('P: detector point', (detector_x, -distance), xytext=(5, -17),
                      textcoords='offset points', fontsize=8)
    geometry.set(xlim=(-span-.1*c.period_x, span+.1*c.period_x),
                 ylim=(-1.4*distance, .45*distance), xlabel='x (um)', ylabel='z - z_e (um)',
                 title='Exit strips contribute to the same detector point')
    _phasor(cell_chain, data['terms'][j], strip)
    cell_chain.set_title(f'Strip contributions in cell {selected_cell:+d}\nOrange: selected strip; green: cell sum', fontsize=10)
    field_axis.plot(data['local_x'], abs(data['exit_field'][j]), color='tab:blue')
    field_axis.scatter(data['local_x'][strip], abs(data['exit_field'][j, strip]), color='tab:orange')
    field_axis.set(xlabel='Position within selected cell (um)', ylabel='Exit amplitude |U_exit|',
                   title='Starting field weights each strip contribution')
    _phasor(total_chain, data['cell_sums'], j)
    total_chain.set_title('Add contributions from neighbouring cells\nOrange: selected cell; green: total detector field', fontsize=10)
    return fig


def rs1_contribution_explorer(exit_comparison):
    """Illustrate the finite spatial sum before introducing the RS1 integral."""
    import ipywidgets as widgets
    c = exit_comparison.solution.configuration
    style = {'description_width': 'initial'}
    distance = widgets.FloatSlider(value=.25, min=.05, max=2, step=.05,
        description='Distance below exit (um)', continuous_update=False, style=style)
    detector = widgets.FloatSlider(value=0, min=-c.period_x/2, max=c.period_x/2,
        step=c.period_x/40, description='Detector x (um)', continuous_update=False, style=style)
    periods = widgets.Dropdown(options=[0, 1, 2, 4, 8], value=1,
        description='Periods per side', style=style)
    cell = widgets.Dropdown(options=[-1, 0, 1], value=0, description='Select cell', style=style)
    strip = widgets.IntSlider(value=128, min=0, max=255, description='Select strip',
        continuous_update=False, style=style)
    refresh = widgets.Button(description='Use current grating', icon='refresh')
    readout = widgets.HTML()
    image = widgets.Image(format='png', layout=widgets.Layout(width='100%', max_width='1250px'))
    state = {'solution': exit_comparison.solution, 'data': None, 'key': None}
    busy = False

    def update(change=None):
        nonlocal busy
        if busy:
            return
        busy = True
        try:
            chosen = cell.value
            cell.options = list(range(-periods.value, periods.value+1))
            cell.value = chosen if chosen in cell.options else 0
            key = (distance.value, detector.value, periods.value)
            if key != state['key']:
                state['data'] = contribution_data(state['solution'], *key)
                state['key'] = key
            data = state['data']
            fig = contribution_picture(state['solution'], data, distance.value,
                                       detector.value, cell.value, strip.value)
            buffer = io.BytesIO()
            fig.savefig(buffer, format='png', dpi=100)
            image.value = buffer.getvalue()
            total = data['total']
            readout.value = (
                f'<b>Finite illustration: {2*periods.value+1} periods, 256 strips per period.</b> '
                f'Total field = {total.real:.4f} {total.imag:+.4f}i; '
                f'|U| = {abs(total):.4f}; phase = {np.angle(total):.3f} rad.<br>'
                'Selecting a cell or strip highlights a contribution; every displayed cell is still summed. '
                'The quantitative comparison below uses a larger, adjustable replica range.')
        finally:
            busy = False

    def use_current(button):
        state['solution'] = exit_comparison.solution
        state['key'] = None
        detector.min = -state['solution'].configuration.period_x/2
        detector.max = state['solution'].configuration.period_x/2
        update()

    for control in (distance, detector, periods, cell, strip):
        control.observe(update, names='value')
    refresh.on_click(use_current)
    update()
    ui = widgets.VBox([widgets.HBox([distance, detector]),
        widgets.HBox([periods, cell, strip]), refresh, readout, image])
    ui.contribution_state = state
    return ui
