"""9.4 Gaussian illumination: waist, oblique incidence, and displaced grating.

Choose example=1 (waist), 2 (phase tilt), 3 (physical tilt), 4 (displacement).
Lengths um, medium wavelength; exp(-i omega t); downstream s=-z.
Scalar thin mask; field uniform along y. No widgets or notebook kernel.
Run with --headless --all for all cases, or --example 3 --render-dir figures.
"""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _playground import np, run, BLUE, ORANGE, GREEN
from wave_optics.gaussian_thin_mask import incident_field, exit_spectrum, MODES

# EDIT PARAMETERS (sliders are pending until Apply)
example = 1
wavelength = .633
period = 8.
open_fraction = .5
waist = 8.
centre_fraction = 0.
angle_deg = 5.
distance_zr = 2.
interactive = True
plot_backend = 'QtAgg'


def compute(p):
    model = int(p['model'])
    if model not in range(1, 5):
        raise ValueError('Model must be 1, 2, 3, or 4.')
    mode = MODES[model-1]
    d, w, duty = float(p['period']), float(p['waist']), float(p['open_fraction'])
    lam, angle = float(p['wavelength']), float(p['angle_deg'])
    if not all(np.isfinite(float(v)) for v in p.values()):
        raise ValueError('Inputs must be finite.')
    if min(d, w, lam) <= 0 or not 0 < duty < 1:
        raise ValueError('Lengths must be positive; 0<open fraction<1.')
    divergence = lam/(np.pi*w)
    if divergence > .15:
        raise ValueError('Choose a wider beam: this explorer stays in the paraxial regime (divergence <=0.15 rad).')
    centre = float(p['centre_fraction'])*d
    ratio = float(p['distance_zr']) if mode == 'displaced' else 0.
    radius = w*np.sqrt(1+ratio**2)
    if mode == 'tilted_beam':
        radius /= np.cos(np.deg2rad(angle))
    extent = max(2*d, 3*radius)
    x = np.linspace(centre-extent, centre+extent, 5001)
    mask = (abs((x+d/2) % d-d/2) < duty*d/2).astype(float)
    beam = dict(waist=w, centre=centre, wavelength=lam, mode=mode,
                angle_deg=angle, distance_zr=ratio)
    incident = incident_field(x, **beam)
    exit_field = mask*incident
    g = 2*np.pi/d
    shift = 2*np.pi/lam*np.sin(np.deg2rad(angle))/g if model in (2, 3) else 0.
    width = d/(np.pi*w)
    span = max(3.5, 3*width)
    u = np.linspace(shift-span, shift+span, max(1601, int(2*span/width*18)+1))
    spectrum = exit_spectrum(u*g, period=d, duty=duty, **beam)
    reference = exit_spectrum(u*g, period=d, duty=duty, waist=w, centre=centre, wavelength=lam)
    # Incident phase is unwrapped before mask gaps are introduced.
    phase = np.unwrap(np.angle(incident))
    phase -= phase[len(x)//2]
    phase[(mask == 0) | (abs(incident) < .01)] = np.nan
    return dict(x=x, incident=incident, exit_field=exit_field, phase=phase,
        u=u, spectrum=spectrum, reference=reference, mode=mode, period=d,
        caption=f'{mode}: w0/d={w/d:.3g}; divergence={divergence:.3f} rad; wavelength={lam:g} um',
        status=('1 waist | 2 phase tilt | 3 physical tilt (includes Gouy) | 4 displaced grating\n'
                'Angle acts only in 2/3; s_g/z_R only in 4. Spectra normalized to own peaks, not efficiencies.'))


def draw(data, figure, axes, colorbars):
    x = data['x']
    axes[0].plot(x, abs(data['incident']), color=ORANGE, label='Incident')
    axes[0].plot(x, abs(data['exit_field']), color=GREEN, label='Exit')
    axes[0].set(title='Mask-plane amplitudes', xlabel='x (um)', ylabel='Amplitude')
    axes[1].plot(x, data['phase'], color=GREEN)
    axes[1].set(title='Exit phase relative to beam centre', xlabel='x (um)', ylabel='Unwrapped phase (rad)')
    for field, label, style, color in [(data['reference'], 'Waist reference', '--', BLUE),
                                       (data['spectrum'], 'Selected model', '-', GREEN)]:
        intensity = abs(field)**2
        axes[2].plot(data['u'], intensity/max(intensity.max(), 1e-30), style, color=color, label=label)
    axes[2].set(title='Coherent exit spectrum', xlabel='kx/G', ylabel='Intensity / own peak')
    axes[3].plot(x, data['exit_field'].real, color=BLUE, label='Real')
    axes[3].plot(x, data['exit_field'].imag, color=ORANGE, label='Imaginary')
    axes[3].set(title='Complex exit field at the mask', xlabel='x (um)', ylabel='Field')
    for axis in axes:
        axis.grid(alpha=.2)
    for axis in (axes[0], axes[2], axes[3]): axis.legend(fontsize=8)


parameters = dict(model=example, wavelength=wavelength, period=period,
    open_fraction=open_fraction, waist=waist, centre_fraction=centre_fraction,
    angle_deg=angle_deg, distance_zr=distance_zr)
controls = [('model', 'Model (1-4)', 1, 4, 1), ('period', 'd (um)', 2, 16, .5),
            ('waist', 'w0 (um)', 2, 40, .5), ('open_fraction', 'Open fraction', .1, .9, .05),
            ('centre_fraction', 'x_c/d', -.5, .5, .05), ('angle_deg', 'Angle (deg)', -15, 15, .5),
            ('distance_zr', 's_g/z_R', -3, 3, .1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--example', type=int, choices=range(1, 5))
    parser.add_argument('--render-dir', type=Path)
    args = parser.parse_args()
    if args.all and not args.headless:
        parser.error('--all requires --headless')
    for number in (range(1, 5) if args.all else [args.example or example]):
        p = dict(parameters, model=number)
        experiment = run(p, controls, compute, draw, (2, 2), '9.4 Gaussian illumination',
            interactive=interactive and not args.headless, plot_backend=plot_backend,
            plot_bottom=.43, status_y=.355, control_top=.25)
        if args.render_dir:
            args.render_dir.mkdir(parents=True, exist_ok=True)
            experiment.figure.savefig(args.render_dir/f'9_4_model_{number}.png', dpi=130)


if __name__ == '__main__':
    main()
