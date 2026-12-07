"""Physical thin-mask functions independent of sampling/display coordinates.

Lengths are nm; Fourier frequencies are cycles/nm. At an ideal aperture edge
transmission is zero (strict interior), matching grating_intro.amplitude_grating.
No scattering or propagation solver is implied by these prescribed functions.
"""
from dataclasses import dataclass
import numpy as np


def _positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive.')
    return float(value)


def _count(value):
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or int(value) != value or value < 1:
        raise ValueError('Opening/cell count must be a positive integer.')
    return int(value)


def _coordinates(x):
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError('Coordinates must be finite.')
    return x


def opening_geometry(centres, widths):
    centres, widths = np.asarray(centres, dtype=float), np.asarray(widths, dtype=float)
    if (centres.ndim != 1 or centres.size == 0 or widths.shape != centres.shape
            or not np.all(np.isfinite(centres)) or not np.all(np.isfinite(widths))
            or np.any(widths <= 0)):
        raise ValueError('Provide finite centres and one positive width per opening.')
    order = np.argsort(centres)
    centres, widths = centres[order], widths[order]
    if np.any(np.diff(centres) <= (widths[:-1] + widths[1:])/2):
        raise ValueError('Openings must be separated by opaque gaps.')
    return centres, widths


def periodic_grating(x, p=600., a=200., x0=0.):
    p, a = _positive(p, 'pitch'), _positive(a, 'width')
    if a >= p or not np.isfinite(x0):
        raise ValueError('Require width < pitch and a finite offset.')
    distance = (_coordinates(x) - x0 + p/2) % p - p/2
    return (np.abs(distance) < a/2).astype(float)


def single_slit(x, a=200., x0=0.):
    a = _positive(a, 'width')
    if not np.isfinite(x0):
        raise ValueError('Offset must be finite.')
    return (np.abs(_coordinates(x) - x0) < a/2).astype(float)


def custom_grating(x, centres, widths):
    centres, widths = opening_geometry(centres, widths)
    x = _coordinates(x)
    t = np.zeros_like(x, dtype=bool)
    for xc, a in zip(centres, widths):
        t |= np.abs(x-xc) < a/2
    return t.astype(float)


def regular_openings(p=600., a=200., M=3, x0=0.):
    p, a, M = _positive(p, 'pitch'), _positive(a, 'width'), _count(M)
    if a >= p or not np.isfinite(x0):
        raise ValueError('Require width < pitch and finite offset.')
    return x0 + (np.arange(M)-(M-1)/2)*p, np.full(M, a)


def finite_regular_grating(x, p=600., a=200., M=3, x0=0.):
    return custom_grating(x, *regular_openings(p, a, M, x0))


COMPOUND_PERIOD = 3200.
# Cell [-1600,1600): transparent [-1600,-600), four transparent features
# [-400,-200), [0,200), [400,600), [800,1000); opaque elsewhere.
COMPOUND_CENTRES = (-1100., -300., 100., 500., 900.)
COMPOUND_WIDTHS = (1000., 200., 200., 200., 200.)


def compound_grating(x, x0=0.):
    if not np.isfinite(x0):
        raise ValueError('Offset must be finite.')
    local = (_coordinates(x)-x0+COMPOUND_PERIOD/2) % COMPOUND_PERIOD-COMPOUND_PERIOD/2
    return custom_grating(local, COMPOUND_CENTRES, COMPOUND_WIDTHS)


def compound_openings(M=3, x0=0.):
    shifts = x0 + (np.arange(_count(M))-(M-1)/2)*COMPOUND_PERIOD
    centres = (shifts[:, None]+np.array(COMPOUND_CENTRES)).ravel()
    return centres, np.tile(COMPOUND_WIDTHS, len(shifts))


def finite_compound_grating(x, M=3, x0=0.):
    return custom_grating(x, *compound_openings(M, x0))


def opening_spectrum(fx, centres, widths, carrier=0.):
    """FT integral with exp(-2 pi i fx x); result has field-times-nm units."""
    centres, widths = opening_geometry(centres, widths)
    q = np.asarray(fx, dtype=float)[..., None]-carrier
    if not np.all(np.isfinite(q)):
        raise ValueError('Frequencies must be finite.')
    return np.sum(widths*np.sinc(widths*q)*np.exp(-2j*np.pi*q*centres), axis=-1)


@dataclass(frozen=True)
class PhysicalMask:
    kind: str = 'periodic'
    pitch: float = 600.
    width: float = 200.
    count: int = 3
    centres: tuple = (-850., -240., 380., 1070.)
    widths: tuple = (150., 220., 180., 260.)

    def __post_init__(self):
        if self.kind not in ('periodic', 'single', 'regular', 'compound', 'finite_compound', 'custom'):
            raise ValueError('Unknown physical mask.')
        regular_openings(self.pitch, self.width, self.count)
        opening_geometry(self.centres, self.widths)

    @property
    def global_period(self):
        return self.pitch if self.kind == 'periodic' else (COMPOUND_PERIOD if self.kind == 'compound' else None)

    def openings(self):
        if self.kind in ('periodic', 'single'):
            return np.array([0.]), np.array([self.width])
        if self.kind == 'regular':
            return regular_openings(self.pitch, self.width, self.count)
        if self.kind == 'compound':
            return np.array(COMPOUND_CENTRES), np.array(COMPOUND_WIDTHS)
        if self.kind == 'finite_compound':
            return compound_openings(self.count)
        return opening_geometry(self.centres, self.widths)

    def transmission(self, x):
        if self.kind == 'periodic':
            return periodic_grating(x, self.pitch, self.width)
        if self.kind == 'compound':
            return compound_grating(x)
        return custom_grating(x, *self.openings())

    def field(self, x, carrier=0.):
        return self.transmission(x)*np.exp(2j*np.pi*carrier*np.asarray(x))

    def spectrum(self, fx, carrier=0.):
        if self.global_period is not None:
            raise ValueError('An infinite periodic mask has line weights; use coefficients().')
        return opening_spectrum(fx, *self.openings(), carrier=carrier)

    def coefficients(self, orders):
        if self.global_period is None:
            raise ValueError('No global period for this finite mask.')
        return opening_spectrum(np.asarray(orders)/self.global_period, *self.openings())/self.global_period


def bloch_residual(mask, x, shift, carrier=0.):
    """Translate the physical function, never the stored array with np.roll."""
    return mask.field(np.asarray(x)+shift, carrier)-np.exp(2j*np.pi*carrier*shift)*mask.field(x, carrier)


def chirped_openings(M=7,d0=600.,delta=0.,w=200.,x0=0.):
    """Finite equal-width array with linearly changing centre separations.

    Recenter the outer feature centres about x0; do not silently repair overlaps.
    d0 and delta have no geometric effect for M=1; delta has none for M=2.
    """
    M,w=_count(M),_positive(w,'width')
    if not np.all(np.isfinite([d0,delta,x0])):
        raise ValueError('Spacing, spacing change and centre must be finite.')
    gaps=d0+np.arange(M-1)*delta
    if np.any(gaps<=w):
        raise ValueError('Every centre separation must exceed feature width; reduce chirp or increase initial spacing.')
    j=np.arange(M,dtype=float)
    raw=j*d0+j*(j-1)*delta/2
    return x0+raw-raw[-1]/2,np.full(M,w)
