"""2D quasi-static cross-section solver for printed strips.

Solves Laplace's equation  div(eps grad phi) = 0  on a non-uniform finite
difference grid for zero-thickness strips lying on a dielectric slab, and
returns the per-unit-length Maxwell capacitance matrix. Used for

* dielectric loading of printed antenna strips: the change of the inverse
  capacitance (potential coefficients) caused by the substrate, which the wire
  MoM adds to its scalar-potential term (see mom.py);
* microstrip feed lines: characteristic impedance and effective permittivity
  of a strip over a (possibly narrow) ground strip.

Lossy dielectrics use a complex permittivity; the solver is a Jacobi
preconditioned conjugate-orthogonal CG, valid for complex-symmetric systems.
"""
from __future__ import annotations

import json
import threading
from functools import lru_cache, wraps
from pathlib import Path

import numpy as np

from .mom import C0, EPS0


_CACHE_FILE = Path(__file__).resolve().parent.parent / "cache" / "quasistatic.json"
_cache_lock = threading.Lock()
_disk = None


def _disk_cached(fn):
    """Persist results across server restarts (the 2D solves take seconds)."""
    @wraps(fn)
    def wrapper(*args):
        global _disk
        key = fn.__name__ + repr(tuple(round(a, 12) if isinstance(a, float) else a for a in args))
        with _cache_lock:
            if _disk is None:
                try:
                    _disk = json.loads(_CACHE_FILE.read_text())
                except Exception:
                    _disk = {}
            hit = _disk.get(key)
        if hit is not None:
            return _decode(hit)
        val = fn(*args)
        with _cache_lock:
            _disk[key] = _encode(val)
            try:
                _CACHE_FILE.parent.mkdir(exist_ok=True)
                _CACHE_FILE.write_text(json.dumps(_disk))
            except OSError:
                pass
        return val
    return wrapper


def _encode(v):
    if isinstance(v, complex):
        return {"c": [v.real, v.imag]}
    if isinstance(v, np.ndarray):
        return {"m": [[[x.real, x.imag] for x in row] for row in v]}
    if isinstance(v, tuple):
        return {"t": list(v)}
    return v


def _decode(v):
    if "c" in v:
        return complex(*v["c"])
    if "m" in v:
        return np.array([[complex(*x) for x in row] for row in v["m"]])
    return tuple(v["t"])


def _axis(fine_lo, fine_hi, h_fine, extent, keypoints, growth=1.18):
    """Nodes: uniform spacing h_fine on [fine_lo, fine_hi] (with every keypoint
    on the grid), geometric growth outside up to +-extent."""
    pts = set(np.round(keypoints, 9))
    n = max(2, int(np.ceil((fine_hi - fine_lo) / h_fine)))
    pts.update(np.round(np.linspace(fine_lo, fine_hi, n + 1), 9))
    x, h = fine_hi, h_fine
    while x < extent:
        h *= growth
        x += h
        pts.add(round(min(x, extent), 9))
    x, h = fine_lo, h_fine
    while x > -extent:
        h *= growth
        x -= h
        pts.add(round(max(x, -extent), 9))
    return np.array(sorted(pts))


def capacitance_matrix(strips, slab, eps_r, extent=0.08, h_fine=2e-5, tol=1e-9, max_iter=20000):
    """strips: list of (x0, x1, y) zero-thickness conductors [m];
    slab: (y0, y1) dielectric layer spanning all x; eps_r: relative
    permittivity of the slab (complex allowed). Returns C (n x n) [F/m] with
    the outer boundary (radius ~extent) at zero potential."""
    xs = [v for s in strips for v in s[:2]]
    ys = [s[2] for s in strips] + list(slab)
    fx0, fx1 = min(xs) - 1e-3, max(xs) + 1e-3
    fy0, fy1 = min(ys) - 1e-3, max(ys) + 1e-3
    x = _axis(fx0, fx1, h_fine * 5, extent, xs)
    y = _axis(fy0, fy1, h_fine * 5, extent, ys)
    # extra refinement around strip edges (charge singularity)
    xr = set(x.tolist())
    for v in xs:
        for d in (1, 2, 4, 8, 16, 32, 64):
            xr.update((round(v - d * h_fine / 4, 9), round(v + d * h_fine / 4, 9)))
    x = np.array(sorted(xr))
    nx, ny = len(x), len(y)
    dx, dy = np.diff(x), np.diff(y)

    # cell permittivity (cells between nodes)
    yc = 0.5 * (y[:-1] + y[1:])
    eps_cell_y = np.where((yc > slab[0]) & (yc < slab[1]), complex(eps_r), 1.0 + 0j)
    # face coefficients: edge (i,j)-(i+1,j) has length dx[i]; its dual width is
    # half of the two neighbouring cells in y
    ey_lo = np.concatenate([[0], eps_cell_y * dy / 2])          # cell below node j
    ey_hi = np.concatenate([eps_cell_y * dy / 2, [0]])          # cell above node j
    cx = (ey_lo + ey_hi)[None, :] / dx[:, None]                 # (nx-1, ny)
    epsy_col = eps_cell_y                                       # permittivity is uniform in x
    cy = (epsy_col[None, :] / dy[None, :]) * np.concatenate([[0], dx / 2])[:, None] \
        + (epsy_col[None, :] / dy[None, :]) * np.concatenate([dx / 2, [0]])[:, None]   # (nx, ny-1)

    fixed = np.zeros((nx, ny), dtype=bool)
    fixed[0, :] = fixed[-1, :] = fixed[:, 0] = fixed[:, -1] = True
    cond_masks = []
    for x0, x1, yy in strips:
        j = int(np.argmin(np.abs(y - yy)))
        m = np.zeros((nx, ny), dtype=bool)
        m[(x >= x0 - 1e-12) & (x <= x1 + 1e-12), j] = True
        cond_masks.append(m)
        fixed |= m
    free = ~fixed

    def apply(phi):
        out = np.zeros_like(phi)
        f = cx * (phi[:-1, :] - phi[1:, :])
        out[:-1, :] += f
        out[1:, :] -= f
        g = cy * (phi[:, :-1] - phi[:, 1:])
        out[:, :-1] += g
        out[:, 1:] -= g
        return out

    diag = np.zeros((nx, ny), dtype=complex)
    diag[:-1, :] += cx
    diag[1:, :] += cx
    diag[:, :-1] += cy
    diag[:, 1:] += cy
    inv_diag = np.where(free, 1.0 / np.where(diag == 0, 1, diag), 0)

    sols = []
    for m in cond_masks:
        phi0 = np.where(m, 1.0 + 0j, 0j)
        b = -apply(phi0) * free
        u = np.zeros((nx, ny), dtype=complex)
        r = b.copy()
        z = r * inv_diag
        p = z.copy()
        rz = np.sum(r * z)
        bnorm = np.sqrt(np.sum(np.abs(b) ** 2))
        for _ in range(max_iter):
            ap = apply(p) * free
            alpha = rz / np.sum(p * ap)
            u += alpha * p
            r -= alpha * ap
            if np.sqrt(np.sum(np.abs(r) ** 2)) < tol * bnorm:
                break
            z = r * inv_diag
            rz_new = np.sum(r * z)
            p = z + (rz_new / rz) * p
            rz = rz_new
        sols.append(u + phi0)

    n = len(strips)
    c = np.zeros((n, n), dtype=complex)
    for i in range(n):
        for j in range(i, n):
            pi, pj = sols[i], sols[j]
            e = np.sum(cx * (pi[:-1, :] - pi[1:, :]) * (pj[:-1, :] - pj[1:, :])) \
                + np.sum(cy * (pi[:, :-1] - pi[:, 1:]) * (pj[:, :-1] - pj[:, 1:]))
            c[i, j] = c[j, i] = e * EPS0
    return c


@lru_cache(maxsize=256)
@_disk_cached
def strip_loading(width, h, eps_r, tan_d):
    """Dielectric loading of an isolated strip of `width` on a slab of
    thickness `h`: delta = 1/C_air - 1/C_diel  [m/F] (complex when lossy)."""
    strips = [(-width / 2, width / 2, 0.0)]
    slab = (-h, 0.0)
    ca = capacitance_matrix(strips, slab, 1.0)[0, 0]
    cd = capacitance_matrix(strips, slab, eps_r * (1 - 1j * tan_d))[0, 0]
    return complex(1 / ca - 1 / cd)


@lru_cache(maxsize=256)
@_disk_cached
def coupled_loading(w1, w2, gap, h, eps_r, tan_d):
    """Two coplanar strips (edge gap `gap`) on the same slab: change of the 2x2
    potential-coefficient matrix  P_air - P_diel  [m/F]."""
    x1 = (-w1, 0.0, 0.0)
    x2 = (gap, gap + w2, 0.0)
    slab = (-h, 0.0)
    pa = np.linalg.inv(capacitance_matrix([x1, x2], slab, 1.0))
    pd = np.linalg.inv(capacitance_matrix([x1, x2], slab, eps_r * (1 - 1j * tan_d)))
    return pa - pd


@lru_cache(maxsize=64)
@_disk_cached
def microstrip(w_top, w_gnd, h, eps_r, tan_d=0.0):
    """Strip of width w_top over a ground strip of width w_gnd, separated by a
    slab of thickness h. Returns (Z0 [ohm], eps_eff, alpha_d [Np/m] per Hz)."""
    strips = [(-w_top / 2, w_top / 2, 0.0), (-w_gnd / 2, w_gnd / 2, -h)]
    slab = (-h, 0.0)

    def line_c(eps):
        c = capacitance_matrix(strips, slab, eps)
        # capacitance of the two-conductor line (odd mode, equal and opposite charge)
        p = np.linalg.inv(c)
        return 1.0 / (p[0, 0] + p[1, 1] - 2 * p[0, 1])

    ca = line_c(1.0).real
    cd = line_c(eps_r * (1 - 1j * tan_d))
    eps_eff = cd.real / ca
    z0 = 1.0 / (C0 * np.sqrt(ca * cd.real))
    # dielectric attenuation: alpha = (omega/2) * Z0 * G'  with G' = -omega*Im(C)/omega
    alpha_per_hz = float(np.pi * z0 * (-cd.imag))
    return float(z0), float(eps_eff), alpha_per_hz


def tl_transform(z_load, z0, eps_eff, length, freq, alpha_per_hz=0.0):
    """Input impedance of a lossy line of `length` terminated in z_load."""
    gamma = alpha_per_hz * freq + 1j * 2 * np.pi * freq * np.sqrt(eps_eff) / C0
    t = np.tanh(gamma * length)
    return z0 * (z_load + z0 * t) / (z0 + z_load * t)
