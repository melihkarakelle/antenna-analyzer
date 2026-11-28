"""Thin-wire Method of Moments (mixed-potential EFIE, Galerkin, triangle basis).

Wires are polylines of straight segments. One triangle (rooftop) basis function
sits on every interior node of a wire, so the current is piecewise linear and
goes to zero at the free ends. The reduced thin-wire kernel
G = exp(-jkR)/R with R = sqrt(|r-r'|^2 + a^2) is used; its static 1/R part is
integrated analytically over each source segment, the smooth remainder with
Gauss-Legendre quadrature.

A perfectly conducting infinite ground plane at z = 0 is handled with image
theory: every wire is mirrored, and a wire that ends on the ground is joined
to its mirror into one continuous chain (feed at the ground node).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

C0 = 299_792_458.0
MU0 = 4e-7 * np.pi
EPS0 = 1.0 / (MU0 * C0 ** 2)
ETA0 = MU0 * C0

MAX_SEGMENTS = 1400


@dataclass
class Wire:
    points: np.ndarray          # (n, 3) metres
    radius: float               # metres
    role: str = ""


@dataclass
class Feed:
    wire: int
    node: int                   # index into the wire's points
    voltage: complex = 1.0


@dataclass
class Solution:
    freq: float
    k: float
    node_currents: list         # per original wire: complex array (n,)
    zin: complex
    p_in: float
    p_loss: float
    src_pts: np.ndarray         # (P, 3) far-field current samples (incl. images)
    src_w: np.ndarray           # (P, 3) complex weights  I * t * dl
    timings: dict = field(default_factory=dict)


def _gauss01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


class WireSolver:
    """Geometry-dependent terms are computed once; `solve(freq)` can then be
    called for many frequencies (sweeps)."""

    def __init__(self, wires: list[Wire], feeds: list[Feed], ground: bool = False, nq: int = 4):
        self.orig_wires = wires
        self.feeds = feeds
        self.ground = ground
        self.nq = nq
        self._build_chains()
        self._build_segments()
        self._precompute()

    # ------------------------------------------------------------------ geometry
    def _build_chains(self):
        """Create the list of solver chains (polylines) and, for every original
        wire, the mapping original node -> (chain, node)."""
        chains, radii, node_map, rhs_nodes = [], [], [], []
        tol = 1e-9
        for wi, w in enumerate(self.orig_wires):
            pts = np.asarray(w.points, dtype=float)
            n = len(pts)
            if not self.ground:
                node_map.append((len(chains), np.arange(n)))
                chains.append(pts)
                radii.append(w.radius)
                continue
            if np.any(pts[:, 2] < -tol):
                raise ValueError("Wires cannot go below z = 0 when a ground plane is present.")
            mirror = pts * np.array([1.0, 1.0, -1.0])
            start_g, end_g = abs(pts[0, 2]) < tol, abs(pts[-1, 2]) < tol
            if start_g and end_g:
                raise ValueError("A wire grounded at both ends is not supported.")
            if start_g:
                chain = np.vstack([mirror[::-1], pts[1:]])
                node_map.append((len(chains), np.arange(n) + (n - 1)))
            elif end_g:
                chain = np.vstack([pts, mirror[::-1][1:]])
                node_map.append((len(chains), np.arange(n)))
            else:
                node_map.append((len(chains), np.arange(n)))
                chains.append(pts)
                radii.append(w.radius)
                chains.append(mirror[::-1])       # image, same current coefficients
                radii.append(w.radius)
                continue
            chains.append(chain)
            radii.append(w.radius)
        self.chains, self.chain_radius, self.node_map = chains, radii, node_map

    def _build_segments(self):
        p0, p1, rad, seg_minus, seg_plus = [], [], [], [], []
        self.chain_basis0 = []          # first basis index of each chain
        self.chain_seg0 = []
        nseg = 0
        nbasis = 0
        for pts, a in zip(self.chains, self.chain_radius):
            m = len(pts) - 1
            if m < 2:
                raise ValueError("Every wire needs at least 2 segments.")
            self.chain_seg0.append(nseg)
            self.chain_basis0.append(nbasis)
            p0.append(pts[:-1])
            p1.append(pts[1:])
            rad.append(np.full(m, a))
            for node in range(1, m):
                seg_minus.append(nseg + node - 1)
                seg_plus.append(nseg + node)
            nseg += m
            nbasis += m - 1
        if nseg > MAX_SEGMENTS:
            raise ValueError(f"Too many segments ({nseg}); maximum is {MAX_SEGMENTS}.")
        self.p0 = np.vstack(p0)
        self.p1 = np.vstack(p1)
        self.rad = np.concatenate(rad)
        d = self.p1 - self.p0
        self.dl = np.linalg.norm(d, axis=1)
        if np.any(self.dl <= 0):
            raise ValueError("Zero-length segment.")
        self.tan = d / self.dl[:, None]
        self.seg_minus = np.array(seg_minus)
        self.seg_plus = np.array(seg_plus)
        self.nseg, self.nbasis = nseg, nbasis

    def basis_index(self, wire: int, node: int) -> int:
        chain, nodes = self.node_map[wire]
        cn = int(nodes[node])
        m = len(self.chains[chain]) - 1
        if cn <= 0 or cn >= m:
            raise ValueError("The feed point cannot be at a wire end.")
        return self.chain_basis0[chain] + cn - 1

    def _precompute(self):
        """Frequency-independent integrals for every (test point, source segment)."""
        u, w = _gauss01(self.nq)
        self.u, self.w = u, w
        S = self.nseg
        # test points (S, q, 3)
        tp = self.p0[:, None, :] + u[None, :, None] * (self.p1 - self.p0)[:, None, :]
        self.test_pts = tp
        centre = 0.5 * (self.p0 + self.p1)
        h = 0.5 * self.dl
        # v[p, i, q, :] = test point - centre of source q
        v = tp[:, :, None, :] - centre[None, None, :, :]
        z0 = np.einsum("piqc,qc->piq", v, self.tan)
        rho2 = np.maximum(np.einsum("piqc,piqc->piq", v, v) - z0 ** 2, 0.0)
        d2 = rho2 + self.rad[None, None, :] ** 2
        dd = np.sqrt(d2)
        zp = h[None, None, :] - z0
        zm = h[None, None, :] + z0
        i0 = np.arcsinh(zp / dd) + np.arcsinh(zm / dd)
        rp = np.sqrt(zp ** 2 + d2)
        rm = np.sqrt(zm ** 2 + d2)
        i1 = (rp - rm) + z0 * i0                      # integral of s'/R, s' from centre
        self.i0 = i0
        self.i1u = (i1 + h[None, None, :] * i0) / self.dl[None, None, :]   # integral of u'/R
        # distances for the smooth remainder: (S, q, S, q)
        sp = self.p0[:, None, :] + u[None, :, None] * (self.p1 - self.p0)[:, None, :]
        diff = tp[:, :, None, None, :] - sp[None, None, :, :, :]
        self.R = np.sqrt(np.einsum("piqjc,piqjc->piqj", diff, diff) + self.rad[None, None, :, None] ** 2)
        self.tdot = self.tan @ self.tan.T

    # ------------------------------------------------------------------ solve
    def impedance_matrix(self, k: float, omega: float) -> np.ndarray:
        u, w, dl = self.u, self.w, self.dl
        g = np.expm1(-1j * k * self.R) / self.R                       # smooth part
        s0 = np.einsum("piqj,j->piq", g, w) * dl[None, None, :]
        s1 = np.einsum("piqj,j->piq", g, w * u) * dl[None, None, :]
        j0 = self.i0 + s0                                           # int G ds'
        j1 = self.i1u + s1                                          # int u' G ds'
        wt = w[None, :, None] * dl[:, None, None]
        ut = u[None, :, None]
        phi = np.sum(wt * j0, axis=1)
        a11 = np.sum(wt * ut * j1, axis=1) * self.tdot
        a10 = np.sum(wt * ut * (j0 - j1), axis=1) * self.tdot
        a01 = np.sum(wt * (1 - ut) * j1, axis=1) * self.tdot
        a00 = np.sum(wt * (1 - ut) * (j0 - j1), axis=1) * self.tdot
        m, p = self.seg_minus, self.seg_plus
        ix = np.ix_
        za = a11[ix(m, m)] + a10[ix(m, p)] + a01[ix(p, m)] + a00[ix(p, p)]
        dm, dp = dl[m], dl[p]
        zq = (phi[ix(m, m)] / np.outer(dm, dm) - phi[ix(m, p)] / np.outer(dm, dp)
              - phi[ix(p, m)] / np.outer(dp, dm) + phi[ix(p, p)] / np.outer(dp, dp))
        return 1j * omega * MU0 / (4 * np.pi) * za + zq / (1j * omega * EPS0 * 4 * np.pi)

    def _loss_matrix(self, omega: float, sigma: float) -> np.ndarray:
        """Skin-effect series impedance of the wires as a (sparse) matrix."""
        rs = np.sqrt(omega * MU0 / (2 * sigma))
        zs = (1 + 1j) * rs / (2 * np.pi * self.rad)            # ohm / m per segment
        zl = np.zeros((self.nbasis, self.nbasis), dtype=complex)
        m, p = self.seg_minus, self.seg_plus
        idx = np.arange(self.nbasis)
        zl[idx, idx] = zs[m] * self.dl[m] / 3 + zs[p] * self.dl[p] / 3
        share = np.nonzero(p[:-1] == m[1:])[0]                # consecutive bases share a segment
        val = zs[p[share]] * self.dl[p[share]] / 6
        zl[share, share + 1] += val
        zl[share + 1, share] += val
        return zl

    def solve(self, freq: float, sigma: float | None = None) -> Solution:
        t0 = time.perf_counter()
        omega = 2 * np.pi * freq
        k = omega / C0
        z = self.impedance_matrix(k, omega)
        zl = None
        if sigma:
            zl = self._loss_matrix(omega, sigma)
            z = z + zl
        t1 = time.perf_counter()

        rhs = np.zeros(self.nbasis, dtype=complex)
        feed_basis = []
        for f in self.feeds:
            b = self.basis_index(f.wire, f.node)
            chain, nodes = self.node_map[f.wire]
            on_ground = self.ground and abs(self.orig_wires[f.wire].points[f.node][2]) < 1e-9
            rhs[b] += f.voltage * (2.0 if on_ground else 1.0)
            feed_basis.append(b)
            if self.ground and not on_ground:
                # image feed on the mirrored chain (reversed node order)
                m = len(self.chains[chain + 1]) - 1
                cn = int(nodes[f.node])
                rhs[self.chain_basis0[chain + 1] + (m - cn) - 1] += f.voltage
        cur = np.linalg.solve(z, rhs)
        t2 = time.perf_counter()

        # node currents per chain (zero at the ends)
        chain_nodes = []
        for ci, pts in enumerate(self.chains):
            m = len(pts) - 1
            b0 = self.chain_basis0[ci]
            chain_nodes.append(np.concatenate([[0], cur[b0:b0 + m - 1], [0]]))
        node_currents = [chain_nodes[c][nodes] for c, nodes in self.node_map]

        v = [f.voltage for f in self.feeds]
        i_feed = [cur[b] for b in feed_basis]
        p_in = float(sum(0.5 * np.real(vv * np.conj(ii)) for vv, ii in zip(v, i_feed)))
        zin = v[0] / i_feed[0]
        p_loss = 0.0
        if zl is not None:
            p_loss = float(0.5 * np.real(np.conj(cur) @ (zl.real @ cur)))
            if self.ground:
                p_loss *= 0.5

        # far-field samples: 3 Gauss points per segment, linear current
        ug, wg = _gauss01(3)
        ia = np.concatenate([c[:-1] for c in chain_nodes])
        ib = np.concatenate([c[1:] for c in chain_nodes])
        pts = self.p0[:, None, :] + ug[None, :, None] * (self.p1 - self.p0)[:, None, :]
        amp = (ia[:, None] * (1 - ug)[None, :] + ib[:, None] * ug[None, :]) * wg[None, :] * self.dl[:, None]
        wts = amp[:, :, None] * self.tan[:, None, :]
        return Solution(freq=freq, k=k, node_currents=node_currents, zin=complex(zin), p_in=p_in,
                        p_loss=p_loss, src_pts=pts.reshape(-1, 3), src_w=wts.reshape(-1, 3),
                        timings={"fill": (t1 - t0) * 1e3, "solve": (t2 - t1) * 1e3})


def radiation_intensity_scale(k: float) -> float:
    """U = scale * (|N_theta|^2 + |N_phi|^2)  [W/sr]"""
    return ETA0 * k ** 2 / (32 * np.pi ** 2)
