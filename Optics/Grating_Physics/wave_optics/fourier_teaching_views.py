"""Focused conceptual experiments for 9.5 and Appendix 4.

Each view varies a small set of quantities, uses actual model evaluations or
Fourier sums, and exposes its computed arrays in data. No propagation.
"""
import ipywidgets as widgets
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.ticker import MaxNLocator

from .grating_intro import _close_widget_tree
from .plotting import figure_png
from .exit_field_models import PhysicalMask, opening_spectrum, bloch_residual, single_slit
from .fourier_representations import spatial_grid, direct_ft, direct_dtft, direct_coefficients, direct_dft, padded_record


MASK_OPTIONS = [('Infinite simple periodic', 'periodic'), ('Single isolated slit', 'single'),
                ('Finite equally spaced', 'regular'), ('Infinite compound periodic', 'compound'),
                ('Finite compound cells', 'finite_compound'), ('Finite custom arrangement', 'custom')]


def phase_visible(values):
    values = np.asarray(values, dtype=complex)
    result = np.where(abs(values) > 1e-7*max(float(abs(values).max()), 1e-300), np.angle(values), np.nan)
    result[np.flatnonzero(abs(np.diff(result)) > np.pi)+1] = np.nan
    return result


def _dft_record(values, dx, start):
    """Use direct sums until the tutorial explicitly introduces FFT in section F."""
    fx = np.fft.fftfreq(len(values), d=dx)
    raw = direct_dft(values)
    phase = np.exp(-2j*np.pi*fx*start)
    return dict(raw=raw, fx=fx, coefficients=raw*phase/len(values), continuous=raw*phase*dx)


class FourierTeachingExplorer:
    """One small experiment selected at construction, not a combined dashboard."""

    def __init__(self, mode='windows'):
        if mode not in ('windows', 'geometry', 'bloch', 'array', 'fsft', 'dtft', 'bins', 'padding'):
            raise ValueError('Unknown teaching experiment.')
        self.mode, self._closed, self._suspended = mode, False, False
        self.controls = {}
        self._sample_key, self._records = None, None
        def dropdown(name, options, value, label):
            self.controls[name] = widgets.Dropdown(options=options, value=value,
                description=label, style={'description_width': '145px'},
                layout=widgets.Layout(width='355px', max_width='100%'))
        def integer(name, value, low, high, label):
            self.controls[name] = widgets.IntSlider(value=value, min=low, max=high,
                description=label, continuous_update=False,
                style={'description_width': '145px'},
                layout=widgets.Layout(width='355px', max_width='100%'))
        if mode == 'windows':
            integer('sample', 1, 1, 7, 'Sample window / p')
            integer('display', 5, 1, 11, 'Display window / p')
            dropdown('density', [60, 120, 300, 1200], 1200, 'Samples per pitch')
            integer('count', 3, 1, 9, 'Physical openings M')
        elif mode in ('geometry', 'bloch'):
            dropdown('kind', MASK_OPTIONS, 'periodic', 'Physical structure')
            integer('count', 3, 1, 7, 'Finite openings/cells')
            dropdown('angle', [0, 10, 25, -25], 0, 'Incidence (degrees)')
            if mode == 'bloch':
                dropdown('shift', [('Internal 400 nm', 400.), ('Simple pitch 600 nm', 600.),
                                   ('Compound period 3200 nm', 3200.)], 600., 'Physical translation')
        elif mode == 'array':
            dropdown('count', [1, 3, 5, 11, 21, 31], 3, 'Physical openings M')
        elif mode == 'fsft':
            dropdown('density', [60, 120, 300, 1200], 300, 'Samples per pitch')
            dropdown('offset', [0., 40., 80.], 0., 'Opening centre (nm)')
        elif mode == 'dtft':
            dropdown('dx', [5., 10., 20., 50., 100.], 20., 'Sample spacing (nm)')
        elif mode == 'bins':
            dropdown('periods', [1, 2, 3], 1, 'Complete cells K')
        elif mode == 'padding':
            integer('padding', 2, 0, 8, 'Zeros each side / N')
        self._defaults = {key: control.value for key, control in self.controls.items()}
        self.reset = widgets.Button(description='Reset', icon='undo')
        self.readout = widgets.HTML()
        self.figure = Figure(figsize=(10.5, 6), dpi=105, facecolor='white')
        FigureCanvasAgg(self.figure)
        self.picture = widgets.Image(format='png', layout=widgets.Layout(width='100%', max_width='1150px'))
        self.ui = widgets.VBox([widgets.Box([*self.controls.values(), self.reset],
            layout=widgets.Layout(display='flex', flex_flow='row wrap')),
            self.readout, self.picture])
        for control in self.controls.values():
            control.observe(self._update, names='value')
        self.reset.on_click(self._reset)
        self._update()

    def _reset(self, _):
        self._suspended = True
        for key, value in self._defaults.items():
            self.controls[key].value = value
        self._suspended = False
        self._update()

    def _update(self, change=None):
        if self._closed or self._suspended:
            return
        self.figure.clear()
        self.data = {}
        getattr(self, '_'+self.mode)()
        for ax in self.figure.axes:
            ax.grid(alpha=.15)
            ax.xaxis.set_major_locator(MaxNLocator(5))
        self.figure.tight_layout(pad=1.5)
        self.picture.value = figure_png(self.figure)

    def _value(self, name):
        return self.controls[name].value

    def _windows(self):
        p = 600.
        K, density, count = self._value('sample'), self._value('density'), self._value('count')
        sample_L, display_L = K*p, self._value('display')*p
        key = (K, density, count)
        if key != self._sample_key:
            x, dx = spatial_grid(sample_L, K*density)
            fx = np.linspace(-3/p, 3/p, 121)
            masks = [PhysicalMask('periodic'), PhysicalMask('regular', count=count), PhysicalMask('single')]
            self._records = [dict(mask=mask, x=x, dx=dx, values=mask.transmission(x),
                                  spectrum=direct_ft(mask.transmission(x), dx, x[0], fx)) for mask in masks]
            self._sample_key = key
        axes = self.figure.subplots(3, 2)
        self.figure.set_size_inches(10.5, 8)
        context = max(sample_L, display_L, (count+1)*p)/2 + p/2
        fine = np.linspace(-context, context, 6001)
        for row, record, title in zip(axes, self._records,
                                    ('Infinite periodic', f'Finite array: M = {count}', 'Single isolated slit')):
            for ax in row:
                ax.plot(fine, record['mask'].transmission(fine), color='.65', lw=1.3, label='Analytical context')
                ax.plot(record['x'], record['values'], '.', ms=2, color='#226ea8', label='Stored samples')
                ax.axvspan(-sample_L/2, sample_L/2, color='#d7eafa', alpha=.4)
                for boundary in (-sample_L/2, sample_L/2):
                    ax.axvline(boundary, color='#226ea8', lw=1)
                for boundary in (-display_L/2, display_L/2):
                    ax.axvline(boundary, color='#c76b24', ls='--', lw=1.5)
                if record['mask'].global_period is None:
                    centres, widths = record['mask'].openings()
                    ax.plot([min(centres-widths/2), max(centres+widths/2)], [.5, .5],
                            '|', color='#b22', ms=16, label='Outer opening edges')
                ax.set(ylim=(-.12, 1.3), ylabel='t(x)', xlabel='x (nm)')
            row[0].set(title=title+' — context', xlim=(-context, context))
            row[1].set(title='Actual display crop', xlim=(-display_L/2, display_L/2))
        axes[0, 0].legend(loc='upper right', fontsize=6, ncol=2)
        self.data = dict(records=self._records, N=len(self._records[0]['x']),
                         dx=self._records[0]['dx'], sample_L=sample_L, display_L=display_L)
        self.readout.value = (f'<p>N = {self.data["N"]}; dx = {self.data["dx"]:.3f} nm; '
            f'L_sample = {sample_L:.0f} nm; L_display = {display_L:.0f} nm. '
            'Grey curves beyond the blue bounds are evaluated physical context, not stored data. '
            'Left: context and window bounds. Right: the actual selected display crop. '
            'Changing display alone reuses the same sample and spectrum arrays. No padding is applied here.</p>')

    def _model(self):
        kind = self._value('kind')
        self.controls['count'].disabled = kind not in ('regular', 'finite_compound')
        mask = PhysicalMask(kind, count=self._value('count'))
        carrier = np.sin(np.deg2rad(self._value('angle')))/500.
        return mask, carrier

    def _geometry(self):
        mask, carrier = self._model()
        P = mask.global_period
        centres, widths = mask.openings()
        half = 1.6*P if P else max(abs(centres)+widths/2)+600
        x = np.linspace(-half, half, 6001)
        field = mask.field(x, carrier)
        ax = self.figure.subplots(3, 2)
        z = np.linspace(0, 1000, 121)
        xx = np.linspace(-half, half, 1201)
        kz = -np.sqrt((2*np.pi/500)**2-(2*np.pi*carrier)**2)
        ax[0, 0].imshow(np.cos(2*np.pi*carrier*xx[None, :]+kz*z[:, None]),
            origin='lower', aspect='auto', extent=(-half, half, 0, 1000), cmap='RdBu_r', vmin=-1, vmax=1)
        ax[0, 0].fill_between(x, -70, 0, where=mask.transmission(x)==0, color='.2')
        ax[0, 0].set(title='Plane wave above mask (t = 0)', ylabel='z (nm)', xlabel='x (nm)')
        ax[0, 1].plot(x, mask.transmission(x), color='.2', label='t(x)')
        ax[0, 1].plot(x, (field*np.exp(-2j*np.pi*carrier*x)).real, '--', label='Carrier removed')
        ax[0, 1].set(title='Transmission and periodic factor', ylabel='Amplitude')
        ax[0, 1].legend(fontsize=7)
        ax[1, 0].plot(x, abs(field)); ax[1, 0].set(title='Exit amplitude', ylabel='|U_exit|')
        ax[2, 0].plot(x, phase_visible(field)); ax[2, 0].set(title='Exit phase', ylabel='Phase (rad)')
        if P:
            orders = np.arange(-12, 13)
            fx, spectrum = carrier+orders/P, mask.coefficients(orders)
            ax[1, 1].stem(fx, abs(spectrum), basefmt=' ')
            ax[2, 1].plot(fx, phase_visible(spectrum), 'o')
            note = f'Global period P = {P:.0f} nm; one complete cell defines line weights.'
            for boundary in (-P/2, P/2):
                for a in ax[:, 0]: a.axvline(boundary, color='#834da3', ls=':')
        else:
            fx = carrier+np.linspace(-.01, .01, 2401)
            spectrum = mask.spectrum(fx, carrier)
            ax[1, 1].plot(fx, abs(spectrum)/sum(widths))
            ax[2, 1].plot(fx, phase_visible(spectrum))
            note = 'Finite mask: continuous FT; spectral amplitude divided by total open width.'
        ax[1, 1].set(title='Analytical spectrum', ylabel='|C_m| or |A| / open width')
        ax[2, 1].set(title='Spectral phase', ylabel='Phase (rad)')
        ax[1, 1].set_ylabel('|C_m| (dimensionless)' if P else '|A| / total open width')
        for a in (ax[2, 0], ax[2, 1]):
            a.set_ylim(-1.1*np.pi, 1.1*np.pi)
        for a in ax[:, 0]: a.set(xlim=(-half, half), xlabel='x (nm)')
        ax[0, 1].set(xlim=(-half, half), xlabel='x (nm)')
        for a in ax[1:, 1]: a.set_xlabel('f_x (cycles/nm)')
        self.figure.set_size_inches(10.5, 9)
        self.data = dict(mask=mask, x=x, field=field, fx=fx, spectrum=spectrum)
        self.readout.value = '<p>Unit amplitude; wavelength 500 nm; mask z = 0; transmission toward -z. '+note+' Phase origin x = 0; undefined phase hidden.</p>'

    def _bloch(self):
        mask, carrier = self._model()
        shift = self._value('shift')
        scale = 3200. if mask.kind in ('compound', 'finite_compound') else 600.
        x = np.linspace(-max(3., mask.count/2+1)*scale, max(3., mask.count/2+1)*scale, 8003)
        original, translated = mask.field(x, carrier), mask.field(x+shift, carrier)
        reference = np.exp(2j*np.pi*carrier*shift)*original
        residual = translated-reference
        axes = self.figure.subplots(2, 1, sharex=True)
        axes[0].plot(x, original.real, color='.65', lw=1, label='Re U(x)')
        axes[0].plot(x, translated.real, label='Re U(x + shift)')
        axes[0].plot(x, reference.real, '--', label='Re phase-corrected U(x)')
        axes[0].legend(fontsize=8, ncol=3)
        axes[0].set(ylabel='Real field', title='Evaluate the physical function at translated coordinates')
        axes[1].plot(x, abs(residual), color='#b22')
        axes[1].set(xlabel='x (nm)', ylabel='|Bloch residual|', ylim=(-.05, 2.1))
        self.data = dict(x=x, original=original, translated=translated, reference=reference, residual=residual)
        self.readout.value = (f'<p>Translation {shift:.0f} nm; maximum residual {max(abs(residual)):.3g}. '
            'Finite-array interior matches can coexist with termination errors. '
            'A small residual on a short interval cannot prove global periodicity. No np.roll is used.</p>')

    def _array(self):
        M, p, a = self._value('count'), 600., 200.
        fx = np.linspace(-3/p, 3/p, 3601)
        mask = PhysicalMask('regular', count=M)
        A = mask.spectrum(fx)
        x = np.linspace(-(M+1)*p/2, (M+1)*p/2, 5001)
        axes = self.figure.subplots(1, 2)
        axes[0].plot(x, mask.transmission(x)); axes[0].set(xlabel='x (nm)', ylabel='t(x)', title=f'{M} physical openings')
        axes[1].plot(fx*p, abs(A)/(M*a), label='Finite FT / (M a)')
        axes[1].plot(fx*p, abs(np.sinc(a*fx)), '--', color='.6', label='Single-opening envelope')
        for m in range(-3, 4): axes[1].axvline(m, color='#834da3', ls=':', lw=.7)
        axes[1].set(xlabel='f_x p', ylabel='Normalized amplitude', title='Continuous finite-array spectrum')
        axes[1].legend(fontsize=8)
        self.data = dict(fx=fx, spectrum=A, count=M)
        self.readout.value = ('<p>Pitch 600 nm and width 200 nm fixed; only physical opening count changes. '
            'Dotted positions are infinite-periodic order locations, not finite-array line weights. '
            'Unit-peak normalization compares widths, not power or Fourier-series coefficients.</p>')

    def _fsft(self):
        p, a, centre = 600., 200., self._value('offset')
        x, dx = spatial_grid(p, self._value('density'))
        values = single_slit(x, a, centre)
        orders = np.arange(-8, 9); harmonics = orders/p
        C = direct_coefficients(values, dx, x[0], orders, p)
        fx = np.linspace(-8/p, 8/p, 801)
        A = direct_ft(values, dx, x[0], fx)
        exact = a*np.sinc(a*fx)*np.exp(-2j*np.pi*fx*centre)
        axes = self.figure.subplots(2, 2)
        axes[0, 0].plot(x, values, '.'); axes[0, 0].set(title='One record; two physical continuations', xlabel='x (nm)', ylabel='Transmission')
        axes[0, 1].plot(fx, abs(A), label='Direct FT sum')
        axes[0, 1].plot(fx, abs(exact), '--', label='Analytical slit FT')
        axes[0, 1].plot(harmonics, p*abs(C), 'o', ms=3, label='p |C_m|')
        axes[0, 1].legend(fontsize=7); axes[0, 1].set(title='Same kernel; different interpretation', ylabel='Amplitude x nm', xlabel='f_x (cycles/nm)')
        axes[1, 0].stem(orders, abs(C), basefmt=' '); axes[1, 0].set(xlabel='Physical order m', ylabel='|C_m|')
        axes[1, 1].plot(fx, phase_visible(A)); axes[1, 1].set(xlabel='f_x (cycles/nm)', ylabel='FT phase (rad)')
        self.data = dict(x=x, values=values, C=C, A=A, fx=fx)
        self.readout.value = '<p>Direct sums, no FFT. C has field units; A has field x nm units. At harmonic coordinates A(m/p) = p C_m for this matching one-cell/isolated profile.</p>'

    def _dtft(self):
        dx = self._value('dx')
        # Fixed origin is deliberately not an integer multiple of every dx.
        x_start = -287.5
        x = x_start+np.arange(int(np.ceil(600/dx)))*dx
        values = single_slit(x, 200.)
        fx = np.linspace(-2.2/dx, 2.2/dx, 1401)
        omega = 2*np.pi*fx*dx
        X = direct_dtft(values, omega)
        As = dx*np.exp(-2j*np.pi*fx*x_start)*X
        exact = 200*np.sinc(200*fx)
        fine = np.linspace(-320, 320, 1601)
        axes = self.figure.subplots(2, 2)
        axes[0, 0].plot(fine, single_slit(fine), color='.6', label='Continuous slit')
        axes[0, 0].plot(x, values, '.', label='Samples')
        axes[0, 0].legend(fontsize=7); axes[0, 0].set(xlabel='x (nm)', ylabel='Amplitude')
        for ax in (axes[0, 1], axes[1, 1]):
            ax.axvspan(-1/(2*dx), 1/(2*dx), color='#d7eafa')
            for j in range(-2, 3): ax.axvline(j/dx, color='.7', ls=':', lw=.6)
        axes[0, 1].plot(fx, abs(As), label='Scaled sampled DTFT')
        axes[0, 1].plot(fx, abs(exact), '--', label='Analytical continuous FT')
        axes[0, 1].legend(fontsize=7); axes[0, 1].set(xlabel='f_x (cycles/nm)', ylabel='Amplitude x nm')
        axes[1, 0].plot(omega/np.pi, abs(X)); axes[1, 0].set(xlabel='omega / pi', ylabel='|X(omega)|', title='Index DTFT repeats every 2 pi')
        axes[1, 1].plot(fx, phase_visible(As)); axes[1, 1].set(xlabel='f_x (cycles/nm)', ylabel='Coordinate-referenced phase')
        self.data = dict(x=x, values=values, fx=fx, X=X, scaled=As, dx=dx)
        self.readout.value = (f'<p>dx = {dx:g} nm; Nyquist interval shaded blue. The slit and first-sample origin '
            'are fixed, density varies. Spectral magnitude repeats every 1/dx; coordinate-referenced replicas '
            'may acquire a phase factor. Sharp edges are not band-limited: refinement reduces, rather than magically eliminates, aliasing.</p>')

    def _bins(self):
        K, density, p = self._value('periods'), 60, 600.
        x, dx = spatial_grid(K*p, K*density)
        mask = PhysicalMask('periodic')
        values = mask.transmission(x)
        result = _dft_record(values, dx, x[0])
        fx = np.linspace(-4/p, 4/p, 1001)
        dtft = direct_ft(values, dx, x[0], fx)
        axes = self.figure.subplots(1, 2)
        axes[0].plot(x, values, '.'); axes[0].set(xlabel='x (nm)', ylabel='t(x)', title=f'{K} complete cells; dx fixed')
        axes[1].plot(fx*p, abs(dtft)/(K*p), color='.6', label='Finite-record DTFT / L')
        selected = abs(result['fx']*p) <= 4
        axes[1].plot(result['fx'][selected]*p, abs(result['coefficients'][selected]), 'o', ms=4, label='DFT bins / N')
        orders = np.arange(-4, 5)
        axes[1].plot(orders, abs(mask.coefficients(orders)), 'x', color='#b22', label='Physical FS reference')
        axes[1].set(xlabel='f_x p', ylabel='Amplitude', title='Order m occupies signed bin q = m K')
        axes[1].legend(fontsize=7)
        self.data = dict(x=x, values=values, result=result, dtft=dtft)
        self.readout.value = f'<p>N = {len(x)}, dx = {dx:g} nm, bin spacing = 1/({K*p:g} nm). Physical order spacing stays 1/(600 nm). This expands a periodic record; it is not zero-padding.</p>'

    def _padding(self):
        x, dx = spatial_grid(600., 60)
        values = single_slit(x, 200.)
        pad = self._value('padding')*len(x)
        padded, start = padded_record(values, dx, x[0], pad, pad)
        xp = start+np.arange(len(padded))*dx
        original, extended = _dft_record(values, dx, x[0]), _dft_record(padded, dx, start)
        fx = np.linspace(-.015, .015, 1001)
        curve = direct_ft(values, dx, x[0], fx)
        check = direct_ft(padded, dx, start, fx)
        axes = self.figure.subplots(2, 2)
        axes[0, 0].plot(x, values, '.', label='Original samples')
        axes[0, 0].set(title='Fixed original record', xlabel='x (nm)', ylabel='Amplitude')
        axes[0, 1].plot(xp, padded.real, '.', color='#c76b24', label='Complete DFT input')
        axes[0, 1].plot(x, values, '.', color='#226ea8', label='Original samples')
        axes[0, 1].set(title='Same dx; zeros around unchanged record', xlabel='x (nm)'); axes[0, 1].legend(fontsize=7)
        axes[1, 0].plot(fx, abs(curve), color='.6', label='Continuous finite-record DTFT')
        for result, label, style in ((original, 'Original DFT bins', 'o'), (extended, 'Padded DFT bins', '.')):
            selected = abs(result['fx']) <= .015
            axes[1, 0].plot(result['fx'][selected], abs(result['continuous'][selected]), style, label=label)
        axes[1, 0].legend(fontsize=7); axes[1, 0].set(xlabel='f_x (cycles/nm)', ylabel='Amplitude x nm')
        axes[1, 1].plot(fx, phase_visible(curve)); axes[1, 1].set(xlabel='f_x (cycles/nm)', ylabel='DTFT phase (rad)')
        self.data = dict(original=values, padded=padded, curve=curve, padded_curve=check,
                         x_start=start, dx=dx, result=extended)
        self.readout.value = (f'<p>{len(values)} original samples; {pad} zeros per side; total N = {len(padded)}. '
            f'Maximum complex DTFT change = {max(abs(check-curve)):.2g}. '
            'Only spectral-bin density changes. It adds neither openings nor spatial resolution.</p>')

    def close(self):
        if self._closed:
            return
        self._closed = True
        for control in self.controls.values():
            control.unobserve(self._update, names='value')
        self.reset.on_click(self._reset, remove=True)
        self.picture.value = b''
        self.figure.clear()
        self._records = None
        self.data = None
        _close_widget_tree(self.ui)
