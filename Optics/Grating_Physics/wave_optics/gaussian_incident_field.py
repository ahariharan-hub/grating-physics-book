"""Gaussian-beam theory explorer for Appendix 6."""
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display, clear_output


def incident_gaussian(x, *, wavelength=.633, waist=3., position=0., dimensions=1):
    """Gaussian beam on y=0, A0=1, xc=0; position is s/z_R.

    Lengths share one unit. The phase removes ks and retains curvature minus
    Gouy phase, for the exp(-i omega t) convention and s along propagation.
    """
    if dimensions not in (1, 2):
        raise ValueError('Use one or two confined transverse coordinates.')
    if wavelength <= 0 or waist <= 0:
        raise ValueError('Wavelength and waist radius must be positive.')
    x = np.asarray(x, dtype=float)
    k = 2*np.pi/wavelength
    zr = np.pi*waist**2/wavelength
    s = position*zr
    width = waist*np.sqrt(1+position**2)
    inverse_radius = s/(s*s+zr*zr)
    amplitude = (waist/width)**(dimensions/2)*np.exp(-(x/width)**2)
    curvature = .5*k*x*x*inverse_radius
    gouy = dimensions*.5*np.arctan(position)
    return dict(x=x, amplitude=amplitude, intensity=amplitude**2,
                curvature=curvature, phase=curvature-gouy,
                envelope=amplitude*np.exp(1j*(curvature-gouy)),
                width=width, waist=waist, wavelength=wavelength,
                zr=zr, s=s, gouy=gouy, dimensions=dimensions,
                divergence=wavelength/(np.pi*waist))


class GaussianIncidentExplorer:
    """Beam geometry or wavefront surfaces, amplitude and phase in one figure."""
    def __init__(self):
        style = {'description_width': '120px'}
        layout = widgets.Layout(width='340px', max_width='100%')
        self.waist = widgets.FloatSlider(value=3., min=1.5, max=8., step=.1,
            description='Waist radius (µm)', continuous_update=False, style=style, layout=layout)
        self.wavelength = widgets.FloatSlider(value=.633, min=.4, max=.8, step=.001,
            readout_format='.3f', description='Wavelength (µm)', continuous_update=False,
            style=style, layout=layout)
        self.position = widgets.FloatSlider(value=0., min=-2., max=2., step=.05,
            description='Plane s / z_R', continuous_update=False, style=style, layout=layout)
        self.probe_angle = widgets.FloatSlider(value=0., min=-10., max=10., step=.25,
            description='Probe angle (deg)', continuous_update=False, style=style, layout=layout)
        self.geometry = widgets.Dropdown(
            options=[('Beam and wavefronts', 'outline'), ('Wavefront surfaces (3D)', 'surfaces')],
            value='outline', description='Geometry view', style=style, layout=layout)
        self.magnify = widgets.Checkbox(value=True, description='Magnify crest offsets (display only)',
                                        layout=widgets.Layout(width='340px'))
        self.phase_view = widgets.Dropdown(
            options=[('Accumulated Gouy lag (upstream reference)', 'gouy'),
                     ('Signed Gouy phase (waist reference)', 'gouy_waist'),
                     ('Transverse phase', 'transverse')],
            value='gouy', description='Phase view', style=style, layout=layout)
        self.beam_model = widgets.Dropdown(
            options=[('Circular TEM₀₀ beam', 2), ('Gaussian x, uniform y', 1)],
            value=2, description='Beam model', style=style, layout=layout)
        self.reset = widgets.Button(description='Reset', layout=widgets.Layout(width='80px'))
        self.readout = widgets.HTML()
        self.output = widgets.Output()
        self.controls = [self.waist, self.wavelength, self.position, self.geometry,
                         self.magnify, self.phase_view, self.beam_model, self.probe_angle]
        control_row = widgets.Box([*self.controls, self.reset],
            layout=widgets.Layout(display='flex', flex_flow='row wrap', align_items='center'))
        self.ui = widgets.VBox([control_row, self.readout, self.output])
        self._resetting = False
        for control in self.controls:
            control.observe(self._update, names='value')
        self.reset.on_click(self._reset)
        self._update()

    def _reset(self, _):
        self._resetting = True
        for control, value in zip(self.controls, [3., .633, 0., 'outline', True, 'gouy', 2, 0.]):
            control.value = value
        self._resetting = False
        self._update()

    def _update(self, change=None):
        if self._resetting:
            return
        x = np.linspace(-40., 40., 1601)
        d = incident_gaussian(x, wavelength=self.wavelength.value,
            waist=self.waist.value, position=self.position.value, dimensions=self.beam_model.value)
        alpha = np.radians(self.probe_angle.value)
        probe_x = d['s']*np.tan(alpha)
        probe = incident_gaussian([probe_x], wavelength=d['wavelength'],
            waist=d['waist'], position=self.position.value, dimensions=d['dimensions'])
        d['probe_angle'] = alpha
        d['probe_x'] = probe_x
        d['probe_phase'] = float(probe['phase'][0])
        d['probe_curvature'] = float(probe['curvature'][0])
        d['probe_amplitude_ratio'] = float(np.exp(-(probe_x/d['width'])**2))
        # Same Gouy phase evolution, with the Gaussian and plane-wave phases
        # aligned asymptotically before the waist rather than at the waist.
        d['accumulated_gouy_lag'] = d['gouy'] + d['dimensions']*np.pi/4
        reference_offset = d['dimensions']*np.pi/4 if self.phase_view.value == 'gouy' else 0.
        # Keep a physically small crest displacement visible in the overview.
        # The wavelength-scale spatial zoom below is always unexaggerated.
        kzr = 2*np.pi*d['zr']/d['wavelength']
        crest_scale = min(100., .5*kzr/np.pi) if self.magnify.value else 1.
        d['crest_display_scale'] = crest_scale
        self.result = d
        self.readout.value = (
            f'z<sub>R</sub> = {d["zr"]:.2f} µm &nbsp;·&nbsp; s = {d["s"]:.2f} µm '
            f'&nbsp;·&nbsp; w(s) = {d["width"]:.2f} µm '
            f'&nbsp;·&nbsp; Gouy phase = {d["gouy"]:+.3f} rad '
            f'&nbsp;·&nbsp; accumulated lag = {d["accumulated_gouy_lag"]:.3f} rad '
            f'&nbsp;·&nbsp; divergence ≈ {d["divergence"]:.3f} rad '
            f'({np.degrees(d["divergence"]):.1f}°)<br>'
            f'Probe: x = {probe_x:+.2f} µm; amplitude / on-axis amplitude = '
            f'{d["probe_amplitude_ratio"]:.3g}; curvature phase = {d["probe_curvature"]:+.3f} rad')
        with plt.ioff(), plt.rc_context({'font.size':9, 'axes.spines.top':False,
                                       'axes.spines.right':False}):
            fig = plt.figure(figsize=(10.5, 3.8), layout='constrained')
            grid = fig.add_gridspec(1, 3)
            theta = d['divergence']
            phase_grid = grid[0, 2].subgridspec(2, 1, height_ratios=[1, 1]) if self.phase_view.value != 'transverse' else None
            phase_panel = fig.add_subplot(phase_grid[0]) if phase_grid is not None else fig.add_subplot(grid[0, 2])
            ax = [fig.add_subplot(grid[0, 0], projection='3d')
                  if self.geometry.value == 'surfaces' else fig.add_subplot(grid[0, 0]),
                  fig.add_subplot(grid[0, 1]), phase_panel]
            q = np.linspace(-2.3, 2.3, 400)
            width = d['waist']*np.sqrt(1+q*q)
            if self.geometry.value == 'surfaces':
                self.wavefronts = wavefront_surfaces(d['waist'], d['wavelength'], d['dimensions'],
                    paired=True, reference_offset=reference_offset)
                for surface in self.wavefronts:
                    reference_q = surface['reference']
                    shown_q = reference_q + crest_scale*(surface['s_over_zr']-reference_q)
                    ax[0].plot_surface(shown_q, surface['x'], surface['y'],
                        color='#27806a', alpha=.48, linewidth=0, shade=True)
                    ax[0].plot_surface(np.full_like(surface['x'],reference_q),surface['x'],surface['y'],
                        color='#2563a6',alpha=.10,shade=False)
                v = np.linspace(-1.5*d['waist'], 1.5*d['waist'], 2)
                X, Y = np.meshgrid(v, v)
                ax[0].plot_surface(np.full_like(X, self.position.value), X, Y,
                                   color='#c76b24', alpha=.18, shade=False)
                ax[0].set(xlabel=r'$s/z_R$', ylabel='x (µm)', zlabel='y (µm)',
                          title=f'Matched crests · offsets ×{crest_scale:.0f}', xlim=(-2.1,2.1))
                ax[0].view_init(elev=20, azim=-58)
                ax[0].tick_params(labelsize=7, pad=0)
                ax[0].set_box_aspect((1.6, 1, .8))
                probe_line = q*d['zr']*np.tan(alpha)
                visible = np.abs(probe_line) <= 3*d['waist']
                ax[0].plot(q[visible], probe_line[visible], np.zeros(np.sum(visible)),
                           '--', color='#9256a6', linewidth=1)
                if abs(probe_x) <= 3*d['waist']:
                    ax[0].scatter([self.position.value], [probe_x], [0], color='#9256a6', s=20)
                ax[0].set_ylim(-3*d['waist'], 3*d['waist'])
                downstream = np.linspace(0,2.3,80)
                for sign in [-1,1]:
                    ax[0].plot(downstream,sign*d['waist']*downstream,np.zeros_like(downstream),
                               ':',color='.4',linewidth=1)
                ax[0].text2D(.02,.02,f'θdiv ≈ {np.degrees(theta):.2f}° ({theta:.3f} rad)\nAxes scaled independently',
                             transform=ax[0].transAxes,fontsize=7)
                radius_r = np.sqrt(2)*d['waist']
                for qr, label in [(-1,r'$-z_R$'),(1,r'$+z_R$')]:
                    frame_x = np.array([-radius_r,radius_r,radius_r,-radius_r,-radius_r])
                    frame_y = np.array([-radius_r,-radius_r,radius_r,radius_r,-radius_r])
                    ax[0].plot(np.full(5,qr),frame_x,frame_y,'-.',color='.4',linewidth=.8)
                    ax[0].text(qr,-radius_r,-radius_r,label,fontsize=8,color='.35')
                ax[0].text2D(.45,.95,rf'$z_R={d["zr"]:.2f}$ µm',
                             transform=ax[0].transAxes,fontsize=8)
            else:
                ax[0].fill_between(q, -width, width, color='#2563a6', alpha=.13)
                ax[0].plot(q, width, color='#2563a6')
                ax[0].plot(q, -width, color='#2563a6')
                self.wavefronts = wavefront_surfaces(d['waist'], d['wavelength'], d['dimensions'],
                    paired=True, reference_offset=reference_offset)
                for surface in self.wavefronts:
                    middle = surface['x'].shape[0]//2
                    qs = surface['s_over_zr'][middle]
                    xs = surface['x'][middle]
                    inside = np.abs(xs) <= d['waist']*np.sqrt(1+qs*qs)
                    reference_q = surface['reference']
                    shown_q = reference_q + crest_scale*(qs-reference_q)
                    ax[0].plot(shown_q[inside], xs[inside], color='#27806a', linewidth=1.4)
                    ax[0].plot([reference_q,reference_q],[-d['waist']*np.sqrt(1+reference_q**2),
                               d['waist']*np.sqrt(1+reference_q**2)],'--',color='#2563a6',linewidth=1)
                ax[0].axvline(self.position.value, color='#c76b24', linestyle='--')
                ax[0].set(xlabel=r'$s/z_R$ (along propagation)', ylabel='x (µm)',
                          title=f'Matched crests · offsets ×{crest_scale:.0f}')
                ax[0].plot([],[],color='#27806a',label='Gaussian crests')
                ax[0].plot([],[],'--',color='#2563a6',label='Plane-wave crests')
                downstream = np.linspace(0,2.3,80)
                ax[0].plot(downstream,d['waist']*downstream,':',color='.35',linewidth=1,
                           label='Divergence asymptotes')
                ax[0].plot(downstream,-d['waist']*downstream,':',color='.35',linewidth=1)
                ax[0].plot([0,2.3],[0,0],color='.65',linewidth=.6)
                # Schematic angle arc in independently scaled plot coordinates.
                # Its numerical label, not its displayed opening, is physical.
                angle = np.linspace(0,np.pi/4,50)
                ax[0].plot(.75*np.cos(angle),.75*d['waist']*np.sin(angle),color='.35',linewidth=1)
                ax[0].text(.51,.03,f'θdiv ≈ {np.degrees(theta):.2f}°\n({theta:.3f} rad)\nAngle sketch; axes scaled',
                           transform=ax[0].transAxes,fontsize=7,va='bottom',
                           bbox={'facecolor':'white','edgecolor':'none','alpha':.8})
                ax[0].legend(fontsize=6.5,loc='upper left')
                # Clip the displayed probe line to the beam-diagram window;
                # calculate its selected sample independently of this window.
                ylimit = 1.1*float(np.max(width))
                probe_line = q*d['zr']*np.tan(alpha)
                visible = np.abs(probe_line) <= ylimit
                ax[0].plot(q[visible], probe_line[visible], '--', color='#9256a6', linewidth=1)
                if abs(probe_x) <= ylimit:
                    ax[0].scatter([self.position.value], [probe_x], color='#9256a6', s=24, zorder=4)
                ax[0].set_ylim(-ylimit, ylimit)
                radius_r = np.sqrt(2)*d['waist']
                for qr, label in [(-1,r'$-z_R$'),(1,r'$+z_R$')]:
                    ax[0].plot([qr,qr],[-1.6*d['waist'],1.6*d['waist']],
                               '-.',color='.4',linewidth=.8)
                    ax[0].scatter([qr,qr],[-radius_r,radius_r],s=12,color='.4',zorder=4)
                    ax[0].text(qr,-1.75*d['waist'],label,ha='center',fontsize=8,color='.35')
                bracket_y = 1.95*d['waist']
                ax[0].annotate('',xy=(1,bracket_y),xytext=(0,bracket_y),
                               arrowprops={'arrowstyle':'|-|','color':'.35','linewidth':.9})
                ax[0].text(.5,2.06*d['waist'],rf'$z_R={d["zr"]:.2f}$ µm',
                           ha='center',va='bottom',fontsize=8,color='.35',
                           bbox={'facecolor':'white','edgecolor':'none','alpha':.8})
            ax[1].plot(x, d['amplitude'], label='Amplitude', color='#2563a6')
            ax[1].plot(x, d['intensity'], label='Intensity', color='#c76b24')
            ax[1].set(xlim=(-25,25), xlabel='x (µm)', ylabel='Relative value', title='Transverse profile')
            ax[1].legend(fontsize=8)
            if abs(probe_x) <= 25:
                ax[1].scatter([probe_x], [float(probe['amplitude'][0])], color='#9256a6', s=24, zorder=4)
            if self.phase_view.value != 'transverse':
                qg = np.linspace(-5, 5, 400)
                half = d['dimensions']/2
                limit = d['dimensions']*np.pi/4
                limit_label = r'\pi/2' if d['dimensions']==2 else r'\pi/4'
                offset = limit if self.phase_view.value == 'gouy' else 0.
                lag = d['gouy'] + offset
                ax[2].plot(qg, half*np.arctan(qg)+offset, color='#27806a')
                ax[2].scatter([self.position.value], [lag], color='#c76b24', zorder=3)
                ax[2].axhline(limit+offset, color='.6', linestyle=':', linewidth=.8)
                ax[2].axhline(-limit+offset, color='.6', linestyle=':', linewidth=.8)
                if offset:
                    total_label = r'\pi' if d['dimensions']==2 else r'\pi/2'
                    ax[2].set(xlabel=r'$s/z_R$', ylabel=r'Lag $\chi$ (rad)',
                              title='Accumulated Gouy lag', yticks=[0,limit,2*limit],
                              yticklabels=['0', f'${limit_label}$', f'${total_label}$'])
                else:
                    ax[2].set(xlabel=r'$s/z_R$', ylabel=r'$\psi$ (rad)',
                              title='Gouy phase referenced to waist', yticks=[-limit,0,limit],
                              yticklabels=[f'$-{limit_label}$', '0', f'${limit_label}$'])
                carrier = fig.add_subplot(phase_grid[1])
                # Actual position at one frozen time, not an abstract phase axis.
                ds = np.linspace(-2*d['wavelength'],2*d['wavelength'],700)
                ss = d['s']+ds
                spatial = incident_gaussian(ss*np.tan(alpha), wavelength=d['wavelength'],
                    waist=d['waist'],position=ss/d['zr'],dimensions=d['dimensions'])
                xi = 2*np.pi*ss/d['wavelength']
                local_gouy = d['dimensions']*.5*np.arctan(ss/d['zr'])
                carrier.plot(ds, np.cos(xi), '--', color='#2563a6', label='Plane wave')
                carrier.plot(ds, np.cos(xi-local_gouy-offset), color='#27806a', label='Gaussian (on axis)')
                carrier.plot(ds, np.cos(xi+spatial['phase']-offset), color='#9256a6',
                             label='Gaussian (probe)', linewidth=1.4, linestyle=':')
                near = wavefront_surfaces(d['waist'],d['wavelength'],d['dimensions'],paired=True,
                    reference_offset=offset,centres=[self.position.value])[0]
                plane_crest = near['reference']*d['zr']-d['s']
                gaussian_crest = near['centre']*d['zr']-d['s']
                d['spatial_crest_shift'] = gaussian_crest-plane_crest
                self.readout.value += (
                    f'<br>Matched on-axis crest displacement: {d["spatial_crest_shift"]:+.4f} µm '
                    f'({d["spatial_crest_shift"]/d["wavelength"]:+.3f} λ). '
                    'Spatial zoom is true scale; overview crest offsets may be magnified.')
                carrier.annotate('', xy=(gaussian_crest,1.15), xytext=(plane_crest,1.15),
                                 arrowprops={'arrowstyle':'<->','color':'#c76b24'})
                carrier.axvline(0,color='.6',linewidth=.6)
                carrier.set(xlabel='Axial offset from selected plane (µm)',
                            ylabel='Normalized field', ylim=(-1.2,1.5))
                carrier.legend(fontsize=6.5, loc='lower left')
                carrier.grid(alpha=.18)
            else:
                active = np.abs(x) <= 2*d['width']
                ax[2].plot(x[active], d['phase'][active], label='Curvature − Gouy', color='#27806a')
                ax[2].plot(x[active], d['curvature'][active], '--', label='Curvature only', color='#2563a6')
                ax[2].set(xlabel='x (µm)', ylabel='Phase without ks (rad)', title='Transverse phase')
                ax[2].legend(fontsize=8)
                if abs(probe_x) <= 2*d['width']:
                    ax[2].scatter([probe_x], [d['probe_phase']], color='#9256a6', s=24, zorder=4)
            for panel in ax:
                panel.grid(alpha=.18)
            with self.output:
                clear_output(wait=True)
                display(fig)
            plt.close(fig)

    def close(self):
        for control in self.controls:
            control.unobserve(self._update, names='value')
        self.reset.on_click(self._reset, remove=True)
        self.ui.children[0].close()
        for child in [*self.controls, self.reset, self.readout, self.output, self.ui]:
            child.close()


def wavefront_surfaces(waist, wavelength, dimensions=1, *, paired=False,
                       time_cycles=0., reference_offset=0., centres=None):
    """Selected isophase surfaces of the same Gaussian field.

    Solve k*s + k*x²/(2R) - psi_1D = phi(0,s_center), retaining the axial
    carrier. For dimensions=1 surfaces are invariant along y. Edges are display limits.
    """
    zr = np.pi*waist**2/wavelength
    kzr = 2*np.pi*zr/wavelength
    surfaces = []
    for centre in ([-1.5, -.75, 0., .75, 1.5] if centres is None else centres):
        local_width = waist*np.sqrt(1+centre**2)
        x = np.linspace(-1.5*local_width, 1.5*local_width, 45)
        y = np.linspace(-1.5*waist, 1.5*waist, 7)
        X, Y = np.meshgrid(x, y)
        Q = np.full_like(X, centre)
        radius_squared = X*X + (Y*Y if dimensions==2 else 0)
        if paired:
            order = int(np.rint(kzr*centre/(2*np.pi)))
            level = 2*np.pi*(order+time_cycles)
            reference = level/kzr
            Q[:] = reference
        else:
            level = kzr*centre - dimensions*.5*np.arctan(centre)
            reference = centre
        for _ in range(8):
            residual = kzr*Q + radius_squared/waist**2*Q/(1+Q*Q) - dimensions*.5*np.arctan(Q) - reference_offset - level
            derivative = kzr + radius_squared/waist**2*(1-Q*Q)/(1+Q*Q)**2 - dimensions*.5/(1+Q*Q)
            Q -= residual/derivative
        axis_centre = float(Q[len(y)//2,len(x)//2])
        surfaces.append(dict(s_over_zr=Q, x=X, y=Y, level=level,
                             centre=axis_centre, reference=reference))
    return surfaces
