"""Finite-trace geometric PSD estimates; no optical diffraction transform."""
import io
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def edge_psd(data):
    """One-sided Hann-window periodograms in nm^3 for edge traces in nm.

    Drop the final endpoint to represent N samples over length N*dy. Remove
    each trace mean, then normalize by window mean square. This estimates a
    finite-record PSD; it is not an unbiased recovery of the target model.
    """
    dy = float(data['y'][1]-data['y'][0])
    traces = np.asarray(data['deviations'][..., :-1], dtype=float)
    traces = traces-traces.mean(axis=-1, keepdims=True)
    n = traces.shape[-1]
    window = np.hanning(n)
    window_power = np.mean(window**2)
    transformed = np.fft.rfft(traces*window, axis=-1)
    psd = dy/(n*window_power)*abs(transformed)**2
    if n % 2 == 0:
        psd[..., 1:-1] *= 2
    else:
        psd[..., 1:] *= 2
    frequency = np.fft.rfftfreq(n, d=dy)
    # Continuous one-sided Gaussian target for f > 0, cycles/nm convention.
    xi, sigma = data['correlation_length'], data['sigma']
    target = 2*sigma**2*xi*np.sqrt(np.pi)*np.exp(-(np.pi*xi*frequency)**2)
    target[0] /= 2
    return dict(frequency=frequency, psd=psd,
                mean_psd=psd.mean(axis=(0, 1)), target=target,
                traces=traces, window=window, dy=dy, length=n*dy,
                weighted_variance=np.mean((traces*window)**2, axis=-1)/window_power)


def edge_psd_figure(data, result):
    """One synthetic edge and the target versus estimated geometric PSD."""
    fig = Figure(figsize=(11, 4), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    middle = len(data['centres'])//2
    y = data['y'][:-1]
    axes[0].plot(y, result['traces'][middle, 0], color='tab:blue')
    axes[0].set(xlabel='Position along edge y (nm)', ylabel='Edge displacement (nm)',
                title='One finite synthetic edge trace')
    frequency = result['frequency']
    positive = frequency > 0
    axes[1].loglog(frequency[positive],
        np.maximum(result['psd'][middle, 0, positive], 1e-14),
        color='0.7', lw=.8, label='One edge estimate')
    axes[1].loglog(frequency[positive], np.maximum(result['mean_psd'][positive], 1e-14),
                  color='tab:blue', label='Mean of displayed edge estimates')
    visible = positive & (result['target'] > max(result['target'].max()*1e-8, 1e-14))
    if np.any(visible):
        axes[1].loglog(frequency[visible], result['target'][visible], '--',
                      color='tab:orange', label='Gaussian generation target')
    if data['sigma'] == 0:
        axes[1].text(.5, .5, 'Zero roughness: PSD = 0\n(not visible on a logarithmic scale)',
                      ha='center', va='center', transform=axes[1].transAxes)
    axes[1].set(xlabel='Edge spatial frequency f_y (cycles/nm)', ylabel='One-sided edge PSD (nm^3)',
                xlim=(1/result['length'], min(.2, frequency[-1])),
                title='Geometry spectrum, not optical intensity')
    axes[1].set_ylim(max(1e-10, result['target'].max()*1e-9),
                     max(1., result['mean_psd'].max()*3, result['target'].max()*3))
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(True, which='both', alpha=.15)
    fig.suptitle('Synthetic finite measurement window; mean removed and Hann taper applied. '
                 'No SEM noise model.', fontsize=10)
    return fig


def edge_psd_explorer(mask_ui):
    """Update the edge-PSD illustration from the current mask geometry."""
    import ipywidgets as widgets
    refresh = widgets.Button(description='Use current edge traces', icon='refresh',
                              layout=widgets.Layout(width='240px'))
    readout = widgets.HTML()
    image = widgets.Image(format='png', layout=widgets.Layout(width='100%', max_width='1250px'))
    state = {'geometry': None, 'estimate': None}

    def update(button=None):
        data = mask_ui.mask_state['geometry']
        if data is None:
            raise ValueError('Choose valid mask geometry first.')
        result = edge_psd(data)
        state['geometry'], state['estimate'] = data, result
        readout.value = (
            f'<b>Synthetic trace length {result["length"]:g} nm; '
            f'edge-sampling interval {result["dy"]:g} nm.</b> '
            f'Frequency spacing {1/result["length"]:g} cycles/nm; '
            f'Nyquist {1/(2*result["dy"]):g} cycles/nm.<br>'
            'The smooth curve is a statistical generation target; finite-trace estimates need not match it. '
            'Averaging paired edge estimates does not make correlated edges independent observations.')
        buffer = io.BytesIO()
        edge_psd_figure(data, result).savefig(buffer, format='png', dpi=110)
        image.value = buffer.getvalue()

    refresh.on_click(update)
    update()
    ui = widgets.VBox([refresh, readout, image])
    ui.psd_state = state
    return ui
