"""Independent physical scales and barrier diagnostics for the table builder."""
import math

import numpy as np

from sim.compactification import LENGTHS, KAPPA_SQUARED, M4_SQUARED, Q
from tools.build_landscape import MINIMUM, SADDLE, potential, solve, windings


def warp_modes(fields):
    """Fourier coefficients of f(x) in (3.31), before the full warp adjustment.

    Each radius-16 five-ball experiences the phase (-1)^n at its centre.
    Use the small-argument series of its normalized transform near zero.
    """
    x, y, u, v, _, _, z = np.exp(fields[:7]) * LENGTHS
    n = np.arange(1, int(0.10 * x / (4 * math.pi)) + 1)
    k = 4 * math.pi * n / x
    t = 16 * k
    profile = np.where(t < 0.1, 1 - t**2/14 + t**4/504 - t**6/33264,
                       15 * ((3 - t**2)*np.sin(t) - 3*t*np.cos(t)) / t**5)
    source = 32 * Q / (x * y * u * v * z)
    return -source * 2 * (-1.)**n * profile / k**2


def scales(fields, energy, hessian):
    """Eq. (4.30)–(4.34) at the positive reference point, lengths in l11."""
    x, _, u, v, f, w, z = np.exp(fields[:7]) * LENGTHS
    dx, dy, dw = fields[7:10]
    hubble = math.sqrt(energy * 1e-35 / 3)
    kx = math.tau / x
    gamma = -5 / 6 + dw * w / f
    # n_t/F alone exceeds the t=0,s=1 candidate beyond this range.
    modes = []
    for t in range(math.ceil(f / w) + 1):
        s = round(gamma * t)
        for n in range(s - 1, s + 2):
            if (n + t) % 2:
                modes.append((math.tau * math.hypot(t / f, (n - gamma*t) / w), t, n))
    susy, t, n = min(modes)
    assert susy < math.tau / max(u, v, z)
    # Hold alpha, beta, gamma fixed (4.11) when varying the seven radii.
    jac = np.eye(11, 7)
    jac[7, [0, 2]] = -dx, dx
    jac[8, [1, 3]] = -dy, dy
    jac[9, [4, 5]] = dw, -dw
    kinetic = np.eye(7) + 0.5
    transform = jac @ np.linalg.inv(np.linalg.cholesky(kinetic).T)
    masses = np.sqrt(np.linalg.eigvalsh(transform.T @ hessian @ transform) * 3 / energy)
    return hubble, kx, (susy, t, n), masses


def corrections(fields, radius=2400):
    """(5.53), (5.58) per unit coefficient. Return shifts of V/M4^4.

    Integrating the heat kernel gives Gamma(9/2)/(4 pi^(11/2)) r^-9.
    Away from zero winding this is harmonic in 11 dimensions, so each
    -Laplacian_parallel can be replaced by two normal derivatives.
    """
    x, y, _, _, f, _, z = np.exp(fields[:7]) * LENGTHS
    _, _, u, v, fs, w, zs = np.exp(fields[:7])
    dw = fields[9]
    weyl = math.exp(-sum(fields[:7])) / M4_SQUARED
    a = 4 * f / (x * y)
    bulk = weyl * (11 * a**4 / 4)**2 / (4 * 0.75**6)
    basis = windings(radius)
    q = np.array([u*u, v*v, zs*zs, fs*fs, w*w*(1+dw*dw), fs*w*dw]) @ basis
    cosine = np.sqrt(basis[2] * zs**2 / q)
    # d_z^k r^-9 = r^(-9-k) P_k(z/r).
    p = np.polynomial.Polynomial([1.])
    c = np.polynomial.Polynomial([0., 1.])
    factor = weyl * KAPPA_SQUARED * 256 * 8 * 16 * math.gamma(4.5) / (4 * math.pi**5.5 * z)
    terms = [bulk]
    for k in range(1, 9):
        p = (1 - c*c) * p.deriv() - (8 + k) * c * p
        if k in (4, 8):
            # The matched cubic uses M_UV=1, the seventh-order example uses 0.50.
            cutoff = 1. if k == 4 else 0.5
            terms.append(factor * (p(cosine) * q**(-(9+k)/2)).sum() / cutoff**(k-1))
    return np.array(terms)


def report():
    g, radius = 79968, 2400
    minimum, energy, eigen = solve(g, MINIMUM, 0, radius)
    saddle, top, _ = solve(g, SADDLE, 1, radius)
    _, _, hessian = potential(minimum, g, radius)
    hubble, kx, (susy, t, s), masses = scales(minimum, energy, hessian)
    modes = warp_modes(minimum)
    print(f'Long-axis profile with {len(modes)} modes, rms = {np.linalg.norm(modes)/math.sqrt(2):.4e}')
    print(f'Reference g={g}, static Hessian eigenvalues / Vmin')
    print(eigen / energy)
    print(f'H4/M4 = {hubble:.4e}, kx/H4 = {kx / math.sqrt(M4_SQUARED) / hubble:.4e}')
    print(f'Lightest spin-two mass = {2*kx:.4e}, SUSY scale = {susy:.4e} at ({t},{s}) in inverse l11')
    print('Seven length masses / H4', masses)
    print(f'Volume ratio = {math.exp(sum(saddle[:7]-minimum[:7])):.5f}, barrier / Vmin = {(top-energy)/energy:.5f}')
    bulk, cubic, seventh = (corrections(saddle) - corrections(minimum)) / ((top-energy)*1e-35)
    print('First-order fractional barrier shifts, diagnostics only')
    print(f'Bulk curvature = {bulk:.4e}, matched cubic = {-math.pi/8*cubic:.4e}, unit seventh order = {seventh:.4e}')


if __name__ == '__main__':
    report()
