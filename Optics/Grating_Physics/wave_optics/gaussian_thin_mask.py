"""One-dimensional paraxial Gaussian illumination of a prescribed thin mask.

Lengths share one unit; exp(-i omega t), downstream s=-z. Fourier kernel
exp(-i kx x). Spectra are boundary-field amplitudes, not flux efficiencies.
"""
import numpy as np

MODES = ('waist', 'phase_tilt', 'tilted_beam', 'displaced')


def incident_field(x, *, waist=8., centre=0., wavelength=.633,
                   mode='waist', angle_deg=0., distance_zr=0.):
    """Unit waist peak amplitude; circular-beam spreading is not used here."""
    if mode not in MODES:
        raise ValueError('Unknown illumination model.')
    if not all(np.isfinite(v) for v in (waist, centre, wavelength, angle_deg, distance_zr)):
        raise ValueError('Beam inputs must be finite.')
    if waist <= 0 or wavelength <= 0 or abs(angle_deg) >= 75:
        raise ValueError('Use positive lengths and an angle strictly within +/-75 degrees.')
    x = np.asarray(x, dtype=float)
    k = 2*np.pi/wavelength
    theta = np.deg2rad(angle_deg)
    zr = k*waist**2/2
    transverse = x-centre
    if mode in ('waist', 'phase_tilt'):
        tilt = k*np.sin(theta) if mode == 'phase_tilt' else 0.
        return np.exp(-(transverse/waist)**2 + 1j*tilt*x)
    if mode == 'tilted_beam':
        s = transverse*np.sin(theta)
        transverse = transverse*np.cos(theta)
    else:
        s = distance_zr*zr
    width = waist*np.sqrt(1+(s/zr)**2)
    inv_r = s/(s*s+zr*zr)
    return (np.sqrt(waist/width)*np.exp(-(transverse/width)**2)
            * np.exp(1j*(k*s+k*transverse**2*inv_r/2-.5*np.arctan(s/zr))))


def aperture_integral(kx, *, period=8., duty=.5, waist=8., centre=0.,
                      wavelength=.633, mode='waist', angle_deg=0.,
                      distance_zr=0., nodes=64):
    """Independent FT by Gauss-Legendre integration over individual openings.

    Integrate to eight local beam radii. Refine nodes independently to check
    quadrature; this is not a sampling-window FFT.
    """
    if period <= 0 or not 0 < duty < 1 or nodes < 8:
        raise ValueError('Positive period, 0<duty<1, and at least eight nodes required.')
    kx = np.asarray(kx, dtype=float)
    # Validate field parameters even for an empty spectral request.
    incident_field(np.array([0.]), waist=waist, centre=centre, wavelength=wavelength,
                   mode=mode, angle_deg=angle_deg, distance_zr=distance_zr)
    theta = np.deg2rad(angle_deg)
    radius = waist*np.sqrt(1+distance_zr**2) if mode == 'displaced' else waist
    if mode == 'tilted_beam':
        # Solve |x'|/w(s)=8 for the projected tail boundary.
        divergence = wavelength/(np.pi*waist)
        denominator = np.cos(theta)**2-(8*divergence*np.sin(theta))**2
        if denominator <= 0:
            raise ValueError('Tilt and divergence give poorly confined mask-plane tails.')
        radius = waist/np.sqrt(denominator)
    extent = 8*radius
    j0 = int(np.floor((centre-extent)/period))-1
    j1 = int(np.ceil((centre+extent)/period))+1
    xi, weights = np.polynomial.legendre.leggauss(nodes)
    half = duty*period/2
    x = (np.arange(j0, j1+1)[:, None]*period+half*xi).ravel()
    factors = np.tile(half*weights, j1-j0+1)*incident_field(
        x, waist=waist, centre=centre, wavelength=wavelength, mode=mode,
        angle_deg=angle_deg, distance_zr=distance_zr)
    result = np.empty(kx.size, dtype=complex)
    flat = kx.ravel()
    for start in range(0, flat.size, 128):
        result[start:start+128] = np.exp(-1j*flat[start:start+128, None]*x) @ factors
    return result.reshape(kx.shape)


def exit_spectrum(kx, *, period=8., duty=.5, waist=8., centre=0.,
                  wavelength=.633, mode='waist', angle_deg=0., distance_zr=0., nodes=64):
    """Shifted Gaussian sum, or direct quadrature for the full tilted beam."""
    incident_field(np.array([0.]), waist=waist, centre=centre, wavelength=wavelength,
                   mode=mode, angle_deg=angle_deg, distance_zr=distance_zr)
    if not np.isfinite(period) or period <= 0 or not 0 < duty < 1:
        raise ValueError('Use a positive period and 0<duty<1.')
    if mode == 'tilted_beam':
        return aperture_integral(kx, period=period, duty=duty, waist=waist,
            centre=centre, wavelength=wavelength, mode=mode, angle_deg=angle_deg, nodes=nodes)
    kx = np.asarray(kx, dtype=float)
    k, g = 2*np.pi/wavelength, 2*np.pi/period
    tilt = k*np.sin(np.deg2rad(angle_deg)) if mode == 'phase_tilt' else 0.
    sg = distance_zr*k*waist**2/2 if mode == 'displaced' else 0.
    cutoff = int(np.ceil((np.max(abs(kx-tilt))+12/waist)/g))+1
    result = np.zeros_like(kx, dtype=complex)
    for m in range(-cutoff, cutoff+1):
        q = kx-tilt-m*g
        result += duty*np.sinc(m*duty)*np.exp(-(waist*q/2)**2-1j*q*centre-1j*q*q*sg/(2*k))
    return waist*np.sqrt(np.pi)*np.exp(1j*k*sg)*result
