"""Plane-wave exit fields for periodic, finite regular, and irregular masks.

Prescribed scalar thin masks at z=0; lengths in micrometres. No propagation
or FFT is performed. The finite masks are opaque outside their openings.
"""
import ipywidgets as widgets
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from .grating_intro import amplitude_grating, _close_widget_tree
from .plotting import figure_png


def finite_opening_spectrum(kx, centres, widths, *, incident_kx=0.):
    """Analytical FT of rectangular openings times exp(i incident_kx x).

    Convention: integral U(x) exp(-i kx x) dx. No FFT or window truncation.
    """
    q = np.asarray(kx, dtype=float)[..., None] - incident_kx
    centres, widths = np.asarray(centres), np.asarray(widths)
    return np.sum(widths * np.sinc(q * widths / (2 * np.pi)) *
                  np.exp(-1j * q * centres), axis=-1)


def _visible_phase(values, threshold=1e-8):
    """Hide undefined/negligible phases and break lines at wrap jumps."""
    values = np.asarray(values)
    amplitude = abs(values)
    phase = np.where(amplitude > threshold * max(float(amplitude.max()), 1e-300),
                     np.angle(values), np.nan)
    phase[np.flatnonzero(abs(np.diff(phase)) > np.pi) + 1] = np.nan
    return phase


def structure_exit_field(*, structure='periodic', period=8., duty=.25,
                         count=5, wavelength=.633, angle=0.,
                         opening_centres=None, opening_widths=None):
    """Construct an entire finite mask, or a displayed part of a periodic mask.

    In the irregular case, period is a spacing scale, not a physical period.
    Default unequal gaps are deterministic. Optional explicit centres and widths
    describe a custom finite layout; intervals must not overlap. The returned
    x window includes every finite opening plus margins.
    """
    if structure not in ('periodic', 'regular', 'aperiodic'):
        raise ValueError('Unknown mask structure.')
    if not np.all(np.isfinite([period, duty, wavelength, angle, count])):
        raise ValueError('Parameters must be finite.')
    if period <= 0 or wavelength <= 0 or not 0 < duty < 1:
        raise ValueError('Require positive lengths and 0 < duty < 1.')
    if int(count) != count or count < 3 or abs(angle) >= 90:
        raise ValueError('Require integer count >= 3 and |angle| < 90 degrees.')
    count = int(count)
    custom = opening_centres is not None or opening_widths is not None
    if custom:
        if structure != 'aperiodic' or opening_centres is None or opening_widths is None:
            raise ValueError('Provide both centres and widths for the custom finite mask.')
        centres = np.asarray(opening_centres, dtype=float)
        widths = np.asarray(opening_widths, dtype=float)
        if (centres.ndim != 1 or widths.shape != centres.shape or
                not 1 <= centres.size <= 101 or
                not np.all(np.isfinite(centres)) or not np.all(np.isfinite(widths)) or
                np.any(widths <= 0)):
            raise ValueError('Use 1–101 finite centres with one positive width per opening.')
        order = np.argsort(centres)
        centres, widths = centres[order], widths[order]
        if np.any(np.diff(centres) <= (widths[:-1] + widths[1:]) / 2):
            raise ValueError('Openings must be separated by opaque gaps.')
        count = centres.size
    elif structure == 'aperiodic':
        gaps = period * (1 + .6 * (np.arange(1, count) * np.sqrt(2) % 1))
        centres = np.r_[0., np.cumsum(gaps)]
        centres -= (centres[0] + centres[-1]) / 2
    else:
        centres = (np.arange(count) - (count - 1) / 2) * period
    if not custom:
        widths = np.full(count, period * duty)
    half_span = (max(3., (count - 1) / 2 + 1.5) * period
                 if structure == 'periodic' else max(abs(centres) + widths / 2) + period)
    kx = 2 * np.pi / wavelength * np.sin(np.deg2rad(angle))
    # Resolve both narrow openings and the incident transverse phase for display.
    dx_target = min(min(widths) / 24, wavelength / 16)
    points = int(np.ceil(2 * half_span / dx_target)) + 1
    if points > 200001:
        raise ValueError('This layout needs too many display samples; reduce its span or increase narrow widths.')
    x = np.linspace(-half_span, half_span, points)
    width = period * duty
    if structure == 'periodic':
        transmission = amplitude_grating(x, period, width)
    else:
        transmission = np.any(abs(x[:, None] - centres) < widths / 2, axis=1).astype(float)
    incident = np.exp(1j * kx * x)
    field = transmission * incident
    phase = np.where(transmission > 0, np.angle(field), np.nan)
    return dict(x=x, transmission=transmission, U_i=incident, U_exit=field,
                amplitude=abs(field), phase=phase, kx_i=kx, centres=centres,
                structure=structure, period_um=period, opening_width_um=width,
                opening_widths_um=widths, custom_geometry=custom,
                wavelength_um=wavelength, angle_degrees=angle, count=count)


class ThinMaskStructureMixin:
    """Opt-in 9.5 controls; earlier explorer modes keep their existing layout."""

    def _init_structure_view(self):
        self._closed = False
        self._structure_suspended = False
        self._custom_geometry = None
        self._opening_rows = []
        self._editor_generated_key = None
        style = {'description_width': '135px'}
        self.structure = widgets.ToggleButtons(
            options=[('Infinite periodic grating', 'periodic'), ('Finite equally spaced array', 'regular'),
                     ('Custom finite array', 'aperiodic')], value='periodic',
            description='', layout=widgets.Layout(width='100%'),
            style={'button_width': '230px'})

        def slider(value, low, high, step, description):
            return widgets.FloatSlider(value=value, min=low, max=high, step=step,
                description=description, continuous_update=False, style=style,
                layout=widgets.Layout(width='340px', max_width='100%'))

        self.period = slider(8., 2., 12., .5, 'Period d (µm)')
        self.duty_cycle = slider(.25, .1, .9, .05, 'Width / spacing')
        self.opening_width = slider(2., .8, 7.2, .1, 'Opening width (µm)')
        self.count = widgets.IntSlider(value=5, min=3, max=11, step=1,
            description='Opening count N', continuous_update=False, style=style,
            layout=widgets.Layout(width='340px', max_width='100%'))
        self.wavelength = slider(.633, .4, 1., .001, 'Wavelength (µm)')
        self.angle = slider(0., -60., 60., 5., 'Incidence (deg)')
        self._controls = (self.structure, self.period, self.duty_cycle,
                          self.count, self.wavelength, self.angle, self.opening_width)
        self.reset = widgets.Button(description='Reset all', icon='undo')
        self.normal_incidence = widgets.Button(description='Normal incidence',
            layout=widgets.Layout(width='160px'))
        self.normal_incidence.on_click(self._normal_structure_incidence)
        self.geometry_summary = widgets.HTML()
        self.rows_box = widgets.VBox()
        self.add_opening = widgets.Button(description='Add opening', icon='plus')
        self.apply_openings = widgets.Button(description='Apply mask', icon='check', button_style='primary')
        self.generated_openings = widgets.Button(description='Restore uneven example',
            layout=widgets.Layout(width='200px'))
        self.geometry_error = widgets.HTML()
        self.geometry_editor = widgets.VBox([
            widgets.HTML('<b>Edit individual openings</b> — positions and widths in µm. '
                         'Changes appear after Apply mask.'),
            widgets.HBox([widgets.Label('Opening', layout=widgets.Layout(width='75px')),
                          widgets.Label('Centre x (µm)', layout=widgets.Layout(width='145px')),
                          widgets.Label('Width (µm)', layout=widgets.Layout(width='145px'))]),
            self.rows_box,
            widgets.Box([self.add_opening, self.apply_openings, self.generated_openings],
                        layout=widgets.Layout(display='flex', flex_flow='row wrap')),
            self.geometry_error])
        self.geometry_controls = widgets.Box([self.period, self.opening_width, self.count],
            layout=widgets.Layout(display='flex', flex_flow='row wrap'))
        self.readout = widgets.HTML()
        self.picture = widgets.Image(format='png', layout=widgets.Layout(
            width='100%', max_width='1100px', height='auto'))
        self.figure = Figure(figsize=(12, 12), dpi=110, facecolor='white')
        FigureCanvasAgg(self.figure)
        self.ui = widgets.VBox([
            widgets.HTML('<b>1. Choose the mask</b>'), self.structure,
            self.geometry_controls, self.geometry_summary, self.geometry_editor,
            widgets.HTML('<b>2. Illuminate with a plane wave</b>'),
            widgets.Box([self.wavelength, self.angle, self.normal_incidence, self.reset],
                        layout=widgets.Layout(display='flex', flex_flow='row wrap', align_items='center')),
            self.readout, self.picture])
        for control in self._controls:
            control.observe(self._update_structure, names='value')
        self.reset.on_click(self._reset_structure)
        self.apply_openings.on_click(self._apply_structure_openings)
        self.generated_openings.on_click(self._use_generated_openings)
        self.add_opening.on_click(self._add_structure_opening)
        self._update_structure()

    def _normal_structure_incidence(self, _):
        self.angle.value = 0.

    def _mark_geometry_pending(self, change=None):
        if not self._closed:
            self.geometry_error.value = '<p>Edits pending — click Apply mask to update the plots.</p>'

    def _set_opening_rows(self, centres, widths):
        self._dispose_opening_rows()
        for centre, width in zip(centres, widths):
            self._append_opening_row(centre, width)
        self._refresh_opening_rows()

    def _append_opening_row(self, centre, width):
        position = widgets.FloatText(value=float(centre), layout=widgets.Layout(width='145px'))
        size = widgets.FloatText(value=float(width), layout=widgets.Layout(width='145px'))
        remove = widgets.Button(description='Remove', icon='minus', layout=widgets.Layout(width='100px'))
        label = widgets.Label(layout=widgets.Layout(width='75px'))
        row = widgets.HBox([label, position, size, remove])
        def remove_row(_):
            self._opening_rows.remove(record)
            self._dispose_opening_row(record)
            self._refresh_opening_rows()
            self._mark_geometry_pending()
        record = (row, position, size, remove, remove_row)
        remove.on_click(remove_row)
        position.observe(self._mark_geometry_pending, names='value')
        size.observe(self._mark_geometry_pending, names='value')
        self._opening_rows.append(record)

    def _refresh_opening_rows(self):
        for index, record in enumerate(self._opening_rows, 1):
            record[0].children[0].value = str(index)
            record[3].disabled = len(self._opening_rows) == 1
        self.rows_box.children = tuple(record[0] for record in self._opening_rows)
        self.add_opening.disabled = len(self._opening_rows) >= 101

    def _dispose_opening_row(self, record):
        row, position, size, remove, callback = record
        position.unobserve(self._mark_geometry_pending, names='value')
        size.unobserve(self._mark_geometry_pending, names='value')
        remove.on_click(callback, remove=True)
        _close_widget_tree(row)

    def _dispose_opening_rows(self):
        for record in self._opening_rows:
            self._dispose_opening_row(record)
        self._opening_rows = []

    def _add_structure_opening(self, _):
        if self._closed or len(self._opening_rows) >= 101:
            return
        if self._opening_rows:
            last = max(self._opening_rows, key=lambda row: row[1].value + row[2].value/2)
            width = max(.1, last[2].value)
            centre = last[1].value + last[2].value/2 + width/2 + self.period.value/2
        else:
            centre, width = 0., self.opening_width.value
        self._append_opening_row(centre, width)
        self._refresh_opening_rows()
        self._mark_geometry_pending()

    def _apply_structure_openings(self, _):
        if self._closed or self.structure.value != 'aperiodic':
            return
        from html import escape
        try:
            centres = [record[1].value for record in self._opening_rows]
            widths = [record[2].value for record in self._opening_rows]
            # Validate before replacing the current physical mask or its plot.
            structure_exit_field(structure='aperiodic', period=self.period.value,
                duty=self.duty_cycle.value, wavelength=self.wavelength.value,
                angle=self.angle.value, opening_centres=centres, opening_widths=widths)
        except ValueError as error:
            self.geometry_error.value = '<p style="color:#a22">' + escape(str(error)) + '</p>'
            return
        self._custom_geometry = dict(opening_centres=centres, opening_widths=widths)
        self.geometry_error.value = ''
        self._set_opening_rows(centres, widths)
        self._update_structure()

    def _use_generated_openings(self, _):
        self._custom_geometry = None
        self._editor_generated_key = None
        self.geometry_error.value = ''
        self._update_structure()

    def _reset_structure(self, _):
        self._structure_suspended = True
        self._custom_geometry = None
        self._editor_generated_key = None
        self.geometry_error.value = ''
        for control, value in zip(self._controls, ['periodic', 8., .25, 5, .633, 0., 2.]):
            control.value = value
        self._structure_suspended = False
        self._update_structure()

    def _update_structure(self, change=None):
        if self._closed or self._structure_suspended:
            return
        periodic = self.structure.value == 'periodic'
        irregular = self.structure.value == 'aperiodic'
        custom = irregular and self._custom_geometry is not None
        # Width is a physical length in the UI; duty remains an internal ratio.
        self._structure_suspended = True
        try:
            self.opening_width.min = .1*self.period.value
            self.opening_width.max = .9*self.period.value
            if change is not None and change.get('owner') is self.duty_cycle:
                self.opening_width.value = self.period.value*self.duty_cycle.value
            self.duty_cycle.value = self.opening_width.value/self.period.value
        finally:
            self._structure_suspended = False
        self.geometry_editor.layout.display = '' if irregular else 'none'
        self.geometry_controls.layout.display = 'none' if irregular else 'flex'
        self.count.layout.display = 'none' if periodic else ''
        self.count.disabled = periodic or custom
        self.period.disabled = custom
        self.duty_cycle.disabled = custom
        self.period.description = 'Spacing scale (µm)' if irregular else 'Period d (µm)'
        self.normal_incidence.disabled = self.angle.value == 0
        geometry = self._custom_geometry if custom else {}
        self.data = d = structure_exit_field(
            structure=self.structure.value, period=self.period.value,
            duty=self.duty_cycle.value, count=self.count.value,
            wavelength=self.wavelength.value, angle=self.angle.value, **geometry)
        if irregular and not custom:
            key = (self.period.value, self.opening_width.value, self.count.value)
            if self._editor_generated_key != key:
                self._set_opening_rows(d['centres'], d['opening_widths_um'])
                self._editor_generated_key = key
                self.geometry_error.value = ''
        description = ('Infinite repetition' if periodic else f'{d["count"]} openings')
        if not irregular:
            description += (f'; width {d["opening_width_um"]:.2f} µm; '
                            f'opaque gap {self.period.value-d["opening_width_um"]:.2f} µm; '
                            f'open fraction {self.duty_cycle.value:.0%}')
        self.geometry_summary.value = '<p>' + description + '</p>'
        x = d['x']
        self.figure.clear()
        axes = self.figure.subplots(3, 2)
        self.figure.subplots_adjust(left=.08, right=.98, bottom=.06, top=.95,
                                    hspace=.52, wspace=.28)
        setup_ax, incident_ax = axes[0]
        amplitude_ax, spectrum_ax = axes[1]
        phase_ax, spectrum_phase_ax = axes[2]
        spatial_axes = (setup_ax, incident_ax, amplitude_ax, phase_ax)
        for ax in spatial_axes:
            ax.set(xlim=(x[0], x[-1]), xlabel='x (µm)')
            ax.grid(alpha=.2)
        wavelength = d['wavelength_um']
        k = 2 * np.pi / wavelength
        kz = -np.sqrt(max(0., k*k - d['kx_i']**2))
        nx = min(5001, max(801, int((x[-1] - x[0]) * abs(d['kx_i']) * 8 / np.pi) + 1))
        xmap = np.linspace(x[0], x[-1], nx)
        z = np.linspace(0, 4 * wavelength, 181)
        snapshot = np.cos(d['kx_i'] * xmap[None, :] + kz * z[:, None])
        setup_ax.imshow(snapshot, origin='lower', aspect='auto', cmap='RdBu_r',
                        extent=(x[0], x[-1], 0, z[-1]), vmin=-1, vmax=1)
        setup_ax.fill_between(x, -.15 * wavelength, 0,
                              where=d['transmission'] == 0, color='.15', step='mid')
        start = np.array([-.12 * (x[-1] - x[0]), 3 * wavelength])
        distance = 1.5 * wavelength / max(abs(kz) / k, .1)
        end = start + distance * np.array([d['kx_i'], kz]) / k
        setup_ax.annotate('', xy=end, xytext=start,
                          arrowprops={'arrowstyle': '->', 'color': 'black'})
        setup_ax.text(start[0], start[1] + .15*wavelength, 'incident k',
                      ha='center', fontsize=9,
                      bbox={'facecolor': 'white', 'alpha': .8, 'edgecolor': 'none'})
        setup_ax.set(title='Incident Re(U) at t = 0; mask at z = 0',
                     ylabel='z (µm)', ylim=(-.18 * wavelength, z[-1]))
        if periodic:
            centres = d['period_um'] * np.arange(
                int(np.floor(x[0] / d['period_um'])) - 1,
                int(np.ceil(x[-1] / d['period_um'])) + 2)
            widths = np.full(len(centres), d['opening_width_um'])
        else:
            centres, widths = d['centres'], d['opening_widths_um']
        for centre, width in zip(centres, widths):
            for ax in (incident_ax, amplitude_ax, phase_ax):
                ax.axvspan(centre-width/2, centre+width/2, color='#dff4fc', zorder=0)
        incident_ax.plot(x, d['kx_i'] * x, color='#34778c')
        visible = (centres >= x[0]) & (centres <= x[-1])
        incident_ax.plot(centres[visible], d['kx_i'] * centres[visible], 'o', color='#34778c')
        incident_ax.set(title='Incident phase; blue bands = openings',
                        ylabel='Unwrapped phase (rad)')
        amplitude_ax.plot(x, d['amplitude'], color='#27806a')
        amplitude_ax.set(title='Spatial amplitude |U_exit(x)|', ylabel='Amplitude', ylim=(-.1, 1.2))
        phase_ax.plot(x, _visible_phase(d['U_exit']), color='#14758c')
        phase_ax.set(title='Exit phase; hidden where U = 0', ylabel='Phase (rad)',
                     ylim=(-1.15 * np.pi, 1.15 * np.pi))
        if periodic:
            orders = np.arange(-12, 13)
            kx = d['kx_i'] + orders * 2 * np.pi / d['period_um']
            spectrum = self.duty_cycle.value * np.sinc(orders * self.duty_cycle.value)
            spectrum_ax.stem(kx, abs(spectrum), basefmt=' ', linefmt='C0-', markerfmt='C0o')
            valid = abs(spectrum) > 1e-8 * abs(spectrum).max()
            spectrum_phase_ax.plot(kx[valid], np.angle(spectrum.astype(complex))[valid], 'o', color='#14758c')
            spectrum_ax.set(title='Discrete order amplitudes (m = −12…12)', ylabel='|C_m|')
            d['orders'] = orders
            spectrum_note = 'Periodic case: discrete Fourier-series coefficients, not a continuous spectral density.'
        else:
            span = max(d['centres'] + d['opening_widths_um']/2) - min(d['centres'] - d['opening_widths_um']/2)
            qmax = max(6 * np.pi / d['period_um'], 4 * np.pi / min(d['opening_widths_um']))
            samples = min(40001, max(2401, int(2 * qmax * span * 12 / np.pi) | 1))
            kx = d['kx_i'] + np.linspace(-qmax, qmax, samples)
            spectrum = finite_opening_spectrum(kx, d['centres'], d['opening_widths_um'],
                                               incident_kx=d['kx_i'])
            norm = np.sum(d['opening_widths_um'])
            spectrum_ax.plot(kx, abs(spectrum) / norm, color='#27806a')
            spectrum_phase_ax.plot(kx, _visible_phase(spectrum), color='#14758c', lw=1)
            spectrum_ax.set(title='Continuous spectral amplitude (normalized)',
                            ylabel='|Ũ(k_x)| / total open width')
            spectrum_note = ('Finite case: analytical continuous spectrum; amplitude divided by total open width. '
                             'Phase uses the displayed x = 0 origin.')
        d.update(spectrum_kx=kx, spectrum=spectrum)
        for ax in (spectrum_ax, spectrum_phase_ax):
            ax.set(xlabel='k_x (rad/µm)', xlim=(kx[0], kx[-1]))
            ax.grid(alpha=.2)
            ax.axvline(d['kx_i'], color='.5', ls=':', lw=1)
        spectrum_phase_ax.set(title='Spectral phase; negligible amplitudes hidden',
                              ylabel='Phase (rad)', ylim=(-1.15*np.pi, 1.15*np.pi))
        self.picture.value = figure_png(self.figure)
        if periodic:
            note = ('The mask continues beyond both plot edges. One cell repeats indefinitely; '
                    'at oblique incidence the exit field repeats with a phase advance '
                    'k<sub>x,i</sub>d. The plot edges are not aperture edges.')
        elif irregular:
            if custom:
                note = (f'Custom finite layout: {d["count"]} openings. Positions and widths are '
                        'set by the applied rows; the mask is opaque outside the openings. '
                        'A finite layout is not globally periodic, even if you enter equal spacing.')
            else:
                note = ('All N openings are shown; the mask is opaque outside them. '
                        'The generated unequal gaps have no common grating period. '
                        'Edit the rows to set each opening position and width independently.')
        else:
            note = ('All N openings are shown; the mask is opaque outside them. '
                    'Identical cells repeat a finite number of times. The complete mask is not periodic.')
        self.readout.value = (
            '<p>Coherent plane wave; A₀ = 1; mask at z = 0; transmission toward −z. '
            + note + '<br>No FFT or periodic numerical continuation is applied in this view. '
            + spectrum_note + ' These are starting-field spectra, not measured far-field intensities. '
            'Lengths and sampling here serve the field display; propagation convergence is a separate check.</p>')

    def _close_structure_view(self):
        if self._closed:
            return
        self._closed = True
        for control in self._controls:
            control.unobserve(self._update_structure, names='value')
        self.reset.on_click(self._reset_structure, remove=True)
        self.apply_openings.on_click(self._apply_structure_openings, remove=True)
        self.generated_openings.on_click(self._use_generated_openings, remove=True)
        self.add_opening.on_click(self._add_structure_opening, remove=True)
        self.normal_incidence.on_click(self._normal_structure_incidence, remove=True)
        self._dispose_opening_rows()
        self.rows_box.children = ()
        self.duty_cycle.close()
        self.picture.value = b''
        self.figure.clear()
        self.figure = None
        self.data = None
        _close_widget_tree(self.ui)
