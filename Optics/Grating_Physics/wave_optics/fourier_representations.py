"""Explicit sampled Fourier sums used by 9.5 and Appendix 4.

Positions nm, frequencies cycles/nm; no propagation. Chunking limits temporary
memory without changing the exponential kernel shown in the notebooks.
"""
import numpy as np


def spatial_grid(L, N):
    if not np.isfinite(L) or L <= 0 or isinstance(N, (bool, np.bool_)) or int(N) != N or N < 2:
        raise ValueError('Use positive length and integer N >= 2.')
    dx = L/int(N)
    return -L/2+(np.arange(int(N))+.5)*dx, dx


def grid_from_nominal_spacing(L, nominal_dx):
    """Preserve L exactly; ceil sample count and report actual spacing <= request."""
    if not np.isfinite(nominal_dx) or nominal_dx <= 0:
        raise ValueError('Nominal spacing must be finite and positive.')
    return spatial_grid(L, max(2, int(np.ceil(L/nominal_dx))))


def _record(values, dx, x_start):
    values = np.asarray(values, dtype=complex)
    if values.ndim != 1 or len(values) < 1 or not np.all(np.isfinite(values)):
        raise ValueError('Provide a nonempty finite one-dimensional record.')
    if not np.isfinite(dx) or dx <= 0 or not np.isfinite(x_start):
        raise ValueError('Use positive dx and finite first-sample coordinate.')
    return values


def direct_dtft(values, omega):
    """Standard index-referenced DTFT; unscaled and 2 pi periodic."""
    values = _record(values, 1., 0.)
    omega = np.asarray(omega, dtype=float)
    if not np.all(np.isfinite(omega)):
        raise ValueError('Frequencies must be finite.')
    flat = omega.ravel()
    result = np.empty(flat.size, dtype=complex)
    for start in range(0, flat.size, 64):
        w = flat[start:start+64]
        result[start:start+len(w)] = np.exp(-1j*w[:, None]*np.arange(len(values))) @ values
    return result.reshape(omega.shape)


def direct_ft(values, dx, x_start, fx):
    values = _record(values, dx, x_start)
    fx = np.asarray(fx, dtype=float)
    return dx*np.exp(-2j*np.pi*fx*x_start)*direct_dtft(values, 2*np.pi*fx*dx)


def direct_coefficients(values, dx, x_start, orders, period):
    if not np.isfinite(period) or period <= 0 or not np.isclose(len(values)*dx, period):
        raise ValueError('Coefficient quadrature requires one complete physical period.')
    return direct_ft(values, dx, x_start, np.asarray(orders)/period)/period


def direct_dft(values):
    return direct_dtft(values, 2*np.pi*np.arange(len(values))/len(values))


def fft_representation(values, dx, x_start):
    values = _record(values, dx, x_start)
    F = np.fft.fft(values)
    fx = np.fft.fftfreq(len(values), d=dx)
    phase = np.exp(-2j*np.pi*fx*x_start)
    return dict(raw=F, fx=fx, coefficients=F*phase/len(values),
                continuous=F*phase*dx, x_start=x_start, dx=dx)


def padded_record(values, dx, x_start, left=0, right=0):
    values = _record(values, dx, x_start)
    if any(isinstance(v, (bool, np.bool_)) or int(v) != v or v < 0 for v in (left, right)):
        raise ValueError('Padding counts must be nonnegative integers.')
    return np.pad(values, (int(left), int(right))), x_start-int(left)*dx
