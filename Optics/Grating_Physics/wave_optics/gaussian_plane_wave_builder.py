"""Build a localized beam by coherently summing small-angle plane waves."""
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import clear_output, display


STEPS = [
    ('1. One plane wave', 1),
    ('2. Three waves: axis and a symmetric pair', 2),
    ('3. Add more equally weighted angles', 3),
    ('4. Give the angles Gaussian weights', 4),
    ('5. Propagate their coherent sum', 5),
    ('6. Inspect the emerging on-axis phase', 6),
]
NOTES = {
    1: 'One axial plane wave has uniform amplitude. It has no finite beam width.',
    2: 'A symmetric pair adds transverse fringes. A few directions do not yet give an isolated beam.',
    3: 'More equally weighted directions form a central lobe with sidelobes. Increase the number of pairs to separate the repeated copies.',
    4: 'Gaussian angular weights suppress sidelobes. At the waist all components have zero phase at the origin; away from the centre they interfere.',
    5: 'Each component now accumulates its own longitudinal phase. Their coherent sum spreads through diffraction.',
    6: 'After removing the axial carrier, angled components turn in the complex plane. Their vector sum acquires the Gaussian Gouy phase without adding a Gouy term.',
}


def build_plane_wave_sum(*, step=1, pairs=24, waist=3., wavelength=.633,
                         position=0.):
    """Finite quadrature of a one-transverse-coordinate angular spectrum.

    Normalize sum(weights)=1, so U(0,0)=1. Return the carrier-removed field.
    No Gaussian propagation formula or Gouy correction enters the sum.
    """
    if step not in range(1, 7) or pairs < 1 or waist <= 0 or wavelength <= 0:
        raise ValueError('Invalid construction parameters.')
    k = 2*np.pi/wavelength
    zr = np.pi*waist**2/wavelength
    if step == 1:
        kx = np.array([0.])
    elif step == 2:
        kx = np.array([-2/waist, 0., 2/waist])
    else:
        kx = np.linspace(-6/waist, 6/waist, 2*pairs+1)
    if np.any(np.abs(kx) >= k):
        raise ValueError('This construction uses propagating components only.')
    weights = np.exp(-waist**2*kx**2/4) if step >= 4 else np.ones_like(kx)
    weights /= np.sum(weights)
    delta_ks = -kx**2/(2*k)
    q = position if step >= 5 else 0.
    x = np.linspace(-4*waist, 4*waist, 401)
    planes = np.linspace(-2., 2., 181)
    transverse = np.exp(1j*np.outer(x, kx))
    phase = np.exp(1j*delta_ks*q*zr)
    field = transverse @ (weights*phase)
    axis_sum = np.sum(weights*phase)
    history = transverse @ (weights[:, None]*np.exp(1j*np.outer(delta_ks, planes*zr)))
    dkx = kx[1]-kx[0] if len(kx)>1 else np.nan
    return dict(k=k, kx=kx, weights=weights, delta_ks=delta_ks, zr=zr,
                waist=waist, wavelength=wavelength, position=q, x=x,
                field=field, axis_sum=axis_sum, planes=planes,
                history=history, phasors=weights*phase,
                copy_period=2*np.pi/dkx if len(kx)>1 else np.inf,
                incoherent_intensity=float(np.sum(weights**2)),
                propagation='paraxial', step=step)


class GaussianPlaneWaveBuilder:
    """Six guided stages, with localization, propagation and phasor views."""
    def __init__(self):
        style = {'description_width': '110px'}
        layout = widgets.Layout(width='340px', max_width='100%')
        self.step = widgets.Dropdown(options=STEPS, value=1, description='Construction',
                                     style=style, layout=widgets.Layout(width='520px', max_width='100%'))
        self.pairs = widgets.IntSlider(value=24, min=1, max=64, description='Angle pairs',
                                      continuous_update=False, style=style, layout=layout)
        self.waist = widgets.FloatSlider(value=3., min=1.5, max=6., step=.1,
            description='Target w₀ (µm)', continuous_update=False, style=style, layout=layout)
        self.position = widgets.FloatSlider(value=0., min=-2., max=2., step=.05,
            description='Plane s / z_R', continuous_update=False, style=style, layout=layout)
        self.previous = widgets.Button(description='Previous', layout=widgets.Layout(width='85px'))
        self.next = widgets.Button(description='Next', layout=widgets.Layout(width='70px'))
        self.reset = widgets.Button(description='Reset', layout=widgets.Layout(width='70px'))
        self.play = widgets.Play(value=40, min=0, max=80, step=1, interval=250,
                                 repeat=True, disabled=True,
                                 layout=widgets.Layout(width='120px'))
        self.note = widgets.HTML()
        self.readout = widgets.HTML()
        self.output = widgets.Output()
        self.controls = [self.step, self.pairs, self.waist, self.position]
        header = widgets.Box([self.step, self.previous, self.next, self.reset],
            layout=widgets.Layout(display='flex', flex_flow='row wrap'))
        controls = widgets.Box([*self.controls[1:], widgets.HTML('Sweep focus:'), self.play],
                              layout=widgets.Layout(display='flex', flex_flow='row wrap', align_items='center'))
        self.ui = widgets.VBox([header, self.note, controls, self.readout, self.output])
        self._resetting = False
        self._syncing_play = False
        for control in self.controls:
            control.observe(self._update, names='value')
        self.previous.on_click(self._previous)
        self.next.on_click(self._next)
        self.reset.on_click(self._reset)
        self.play.observe(self._from_play, names='value')
        self._update()

    def _from_play(self, change):
        if not self._resetting and not self._syncing_play and self.step.value >= 5:
            self.position.value = (change['new']-40)/20

    def _previous(self, _):
        self.step.value = max(1, self.step.value-1)

    def _next(self, _):
        self.step.value = min(6, self.step.value+1)

    def _reset(self, _):
        self._resetting = True
        self.play._playing = False
        for control, value in zip(self.controls, [1,24,3.,0.]):
            control.value = value
        self._resetting = False
        self._update()

    def _update(self, change=None):
        if self._resetting:
            return
        stage = self.step.value
        if change and change.get('owner') is self.step and stage == 6 and self.position.value == 0:
            # Avoid presenting the zero-phase waist as the first Gouy example.
            self._resetting = True
            self.position.value = 1.
            self._resetting = False
        self._syncing_play = True
        self.play.value = int(round((self.position.value+2)*20))
        self._syncing_play = False
        self.play.disabled = stage < 5
        if stage < 5:
            self.play._playing = False
        self.pairs.disabled = stage < 3
        self.position.disabled = stage < 5
        self.previous.disabled = stage == 1
        self.next.disabled = stage == 6
        self.note.value = '<p>'+NOTES[stage]+'</p>'
        d = build_plane_wave_sum(step=stage, pairs=self.pairs.value, waist=self.waist.value,
                                position=self.position.value)
        self.result = d
        phase = float(np.angle(d['axis_sum']))
        self.readout.value = (
            f'{len(d["kx"])} plane waves · λ = 0.633 µm · reference z<sub>R</sub> = {d["zr"]:.2f} µm '
            f'· on-axis envelope phase = {phase:+.3f} rad'
            + (f' · Gaussian prediction = {-0.5*np.arctan(d["position"]):+.3f} rad' if stage >= 4 else '')
            + '<br>Each construction is scaled so U(0,0) = 1; comparisons between stages do not hold power fixed.')
        with plt.ioff(), plt.rc_context({'font.size':9, 'axes.spines.top':False, 'axes.spines.right':False}):
            fig, ax = plt.subplots(1,3,figsize=(10.5,3.6),layout='constrained')
            directions = np.degrees(np.arcsin(d['kx']/d['k']))
            markerline, stemlines, baseline = ax[0].stem(directions,d['weights'],basefmt=' ')
            plt.setp(markerline, markersize=3, color='#2563a6')
            plt.setp(stemlines, linewidth=1, color='#2563a6')
            ax[0].set(xlabel='Component angle (deg)', ylabel='Field weight', title='Choose coherent plane waves')
            if len(directions)==1:
                ax[0].set_xlim(-12,12)
            ax[1].plot(d['x']/d['waist'],np.abs(d['field'])**2,color='#27806a',label='Coherent intensity')
            ax[1].axhline(d['incoherent_intensity'],color='.5',linestyle=':',label='Sum of intensities')
            if stage >= 4:
                q=d['position']; xx=d['x']/d['waist']
                reference=np.exp(-2*xx*xx/(1+q*q))/np.sqrt(1+q*q)
                ax[1].plot(xx,reference,'--',color='#c76b24',label='Paraxial Gaussian')
            ax[1].set(xlabel=r'$x/w_0$ (reference scale)',ylabel='Relative intensity',
                      title='Interference makes the profile',ylim=(-.03,1.08))
            ax[1].legend(fontsize=7)
            if stage < 6:
                ax[2].imshow(np.abs(d['history'])**2,origin='lower',aspect='auto',
                    extent=(-2,2,-4,4),cmap='magma',vmin=0,vmax=1)
                ax[2].axvline(d['position'],color='#45d8d0',linestyle='--',linewidth=1)
                ax[2].set(xlabel=r'$s/z_R$ (reference scale)',ylabel=r'$x/w_0$',title='Propagate the same sum')
            else:
                # Symmetric +/- angles have identical on-axis phase. Group
                # each pair into one vector; no component phase is changed.
                mid=len(d['phasors'])//2
                vectors=[d['phasors'][mid]]
                vectors += [d['phasors'][mid-j]+d['phasors'][mid+j] for j in range(1,mid+1)]
                ends=np.r_[0j,np.cumsum(vectors)]
                ax[2].quiver(ends[:-1].real,ends[:-1].imag,np.real(vectors),np.imag(vectors),
                    angles='xy',scale_units='xy',scale=1,color='#2563a6',width=.004)
                ax[2].quiver([0],[0],[d['axis_sum'].real],[d['axis_sum'].imag],
                    angles='xy',scale_units='xy',scale=1,color='#27806a',width=.008)
                path = d['history'][len(d['x'])//2]
                ax[2].plot(path.real,path.imag,':',color='.65',linewidth=1,
                           label='Tip path through focus',zorder=0)
                arc = np.linspace(0,phase,100)
                ax[2].plot(.32*np.cos(arc),.32*np.sin(arc),color='#c76b24',linewidth=2)
                ax[2].text(.03,.96, f'Extra phase: {np.degrees(phase):+.1f}°\n({phase:+.3f} rad)',
                           transform=ax[2].transAxes,va='top',color='#27806a',fontsize=10)
                ax[2].text(.04,.45,'Plane-wave reference →',transform=ax[2].transAxes,
                           fontsize=8,color='.4')
                reference=(1+1j*d['position'])**(-.5)
                ax[2].scatter([reference.real],[reference.imag],facecolors='none',edgecolors='#c76b24',s=55,
                               label='Gaussian prediction',zorder=4)
                ax[2].axhline(0,color='.6',linewidth=.8);ax[2].axvline(0,color='.6',linewidth=.8)
                ax[2].set(xlim=(-.15,1.15),ylim=(-.85,.85),xlabel='Real envelope',ylabel='Imaginary envelope',
                          title='Gouy phase = angle of the sum',aspect='equal')
                ax[2].legend(fontsize=7,loc='lower left')
            for panel in ax:
                panel.grid(alpha=.15)
            with self.output:
                clear_output(wait=True)
                display(fig)
            plt.close(fig)

    def close(self):
        self.play._playing = False
        self.play.unobserve(self._from_play,names='value')
        for control in self.controls:
            control.unobserve(self._update,names='value')
        for button, callback in [(self.previous,self._previous),(self.next,self._next),(self.reset,self._reset)]:
            button.on_click(callback,remove=True)
        for widget in [*self.controls,self.previous,self.next,self.reset,self.play,self.note,self.readout,self.output,
                       self.ui.children[0],self.ui.children[2],self.ui]:
            widget.close()


class GaussianBeamLab:
    """One appendix workspace, with construction and Gaussian-field tabs."""
    def __init__(self):
        from wave_optics.gaussian_incident_field import GaussianIncidentExplorer
        self.builder=GaussianPlaneWaveBuilder()
        self.explorer=GaussianIncidentExplorer()
        self.ui=widgets.Tab(children=[self.builder.ui,self.explorer.ui])
        self.ui.set_title(0,'Build from plane waves')
        self.ui.set_title(1,'Explore Gaussian beam')

    def close(self):
        self.builder.close();self.explorer.close();self.ui.close()
