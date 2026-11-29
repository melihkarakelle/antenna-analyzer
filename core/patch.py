"""Rectangular microstrip patch — transmission-line / cavity model (TM10).

Patch lies in the x-y plane at z = h, resonant length L along x, width W along
y, infinite ground plane at z = 0. Radiation comes from the two slots at
x = +-L/2. Arrays are handled with the array factor (mutual coupling ignored).
"""
from __future__ import annotations

import numpy as np

from .mom import C0, EPS0, MU0

SIGMA_CU = 5.8e7


def eps_eff(eps_r, w, h):
    return (eps_r + 1) / 2 + (eps_r - 1) / 2 / np.sqrt(1 + 12 * h / w)


def delta_l(eps_r, w, h):
    ee = eps_eff(eps_r, w, h)
    return 0.412 * h * (ee + 0.3) * (w / h + 0.264) / ((ee - 0.258) * (w / h + 0.8))


def design(freq, eps_r, h):
    """Classic design equations: returns (L, W) for resonance at `freq`."""
    w = C0 / (2 * freq) * np.sqrt(2 / (eps_r + 1))
    ee = eps_eff(eps_r, w, h)
    length = C0 / (2 * freq * np.sqrt(ee)) - 2 * delta_l(eps_r, w, h)
    return float(length), float(w)


def resonance(length, w, eps_r, h):
    ee = eps_eff(eps_r, w, h)
    return C0 / (2 * (length + 2 * delta_l(eps_r, w, h)) * np.sqrt(ee))


def _j0(x):
    tau = (np.arange(400) + 0.5) * np.pi / 400
    return np.mean(np.cos(np.outer(np.atleast_1d(x), np.sin(tau))), axis=1)


def slot_conductances(k0, w, length):
    th = (np.arange(4000) + 0.5) * np.pi / 4000
    c = np.cos(th)
    c = np.where(np.abs(c) < 1e-9, 1e-9, c)
    f = (np.sin(k0 * w * c / 2) / c) ** 2 * np.sin(th) ** 3
    dth = np.pi / 4000
    g1 = np.sum(f) * dth / (120 * np.pi ** 2)
    g12 = np.sum(f * _j0(k0 * length * np.sin(th))) * dth / (120 * np.pi ** 2)
    return float(g1), float(g12)


def model(freq, length, w, h, eps_r, tan_d, feed_offset):
    """Circuit model at `freq` for fixed geometry. feed_offset = distance of the
    feed point from the patch centre along x."""
    f0 = float(resonance(length, w, eps_r, h))
    k0r = 2 * np.pi * f0 / C0
    g1, g12 = slot_conductances(k0r, w, length)
    g_rad = g1 + g12
    om = 2 * np.pi * f0
    q_rad = om * EPS0 * eps_r * length * w / (4 * h * g_rad)
    q_d = 1 / tan_d if tan_d > 0 else np.inf
    q_c = h * np.sqrt(np.pi * f0 * MU0 * SIGMA_CU)
    q = 1 / (1 / q_rad + 1 / q_d + 1 / q_c)
    eff = q / q_rad
    r_edge = eff / (2 * g_rad)
    r_feed = r_edge * np.sin(np.pi * min(abs(feed_offset), length / 2) / length) ** 2
    z = r_feed / (1 + 1j * q * (freq / f0 - f0 / freq))
    return {"f0": f0, "q": float(q), "q_rad": float(q_rad), "eff": float(eff),
            "r_edge": float(r_edge), "z": complex(z), "bw_swr2": float(1 / (np.sqrt(2) * q))}


def feed_offset_for(r_target, length, w, h, eps_r, tan_d):
    m = model(resonance(length, w, eps_r, h), length, w, h, eps_r, tan_d, length / 2)
    ratio = min(1.0, r_target / m["r_edge"])
    return float(length / np.pi * np.arcsin(np.sqrt(ratio)))


def far_field(theta, phi, freq, length, w, h, eps_r, centres, weights=None):
    """Return (F_theta, F_phi) on the theta x phi grid (radians), arbitrary scale.

    Electric surface current model: TM10 current J_x = cos(pi x / L) on the
    patch, radiating in the presence of the grounded dielectric slab (far field
    of a horizontal electric dipole on a grounded substrate, Jackson &
    Alexopoulos). `centres` = (n, 2) x/y positions of the array elements."""
    k0 = 2 * np.pi * freq / C0
    le = length + 2 * delta_l(eps_r, w, h)
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    upper = th <= np.pi / 2 + 1e-9
    th = np.minimum(th, np.pi / 2)
    st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
    ct = np.maximum(ct, 1e-6)
    n = np.sqrt(eps_r - st ** 2 + 0j)
    n = np.where(np.abs(n) < 1e-6, 1e-6, n)
    tn = np.tan(k0 * h * n)
    f_slab = 2 * tn / (tn - 1j * n / ct)
    g_slab = 2 * tn * ct / (tn - 1j * (eps_r / n) * ct)
    ax = k0 * le * st * cp / 2
    den = (np.pi / 2) ** 2 - ax ** 2
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    shape = np.sinc(k0 * w * st * sp / (2 * np.pi)) * np.cos(ax) / den
    af = np.zeros_like(th, dtype=complex)
    if weights is None:
        weights = np.ones(len(centres))
    for (x, y), wgt in zip(centres, weights):
        af += wgt * np.exp(1j * k0 * st * (x * cp + y * sp))
    e_th = np.where(upper, cp * g_slab * shape * af, 0)
    e_ph = np.where(upper, -sp * f_slab * shape * af, 0)
    return e_th, e_ph
