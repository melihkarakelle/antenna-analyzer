"""Thin-wire Method of Moments (mixed-potential EFIE, Galerkin, triangle basis).

Wires are polylines of straight segments. All wire points are merged into one
graph by position, so wires may join anywhere (T and cross junctions, loops).
A node shared by d segment ends carries d-1 half-triangle basis pairs, which
keeps Kirchhoff's current law exact; free ends carry no basis (current -> 0).
The reduced thin-wire kernel G = exp(-jkR)/R, R = sqrt(|r-r'|^2 + a^2) is used;
its static 1/R part is integrated analytically over each source segment, the
smooth remainder with Gauss-Legendre quadrature.

A perfectly conducting infinite ground plane at z = 0 is handled with image
theory: every wire gets a mirrored, reversed image; a wire ending on the
ground merges with its image at that node.

Thin dielectric around a wire (insulation, a PCB substrate under a printed
strip) is modelled the way insulated wires are in NEC-4: a local change of the
charge-to-potential relation, delta = 1/C_air - 1/C_diel per unit length
(complex for lossy dielectric), added to the scalar-potential term.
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
MERGE_TOL = 1e-6                # metres; points closer than this are one node


@dataclass
class Wire:
    points: np.ndarray          # (n, 3) metres
    radius: float               # metres
    role: str = ""
    delta: complex = 0.0        # dielectric loading 1/C_air - 1/C_diel  [m/F]


@dataclass
class Feed:
    """Delta-gap source on wire `wire` at point `node`. At an interior point the
    gap sits at that point; at a wire end (a junction) it sits on this wire's
    end segment, right next to the junction."""
    wire: int
    node: int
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

    def __init__(self, wires: list[Wire], feeds: list[Feed], ground: bool = False, nq: int = 4,
                 couplings: list | None = None, smooth_sigma: float | None = None):
        """couplings: dielectric coupling between closely spaced parallel wires,
        list of dicts {a, b, dP (2x2 m/F), spacing (m)}; see _build_couplings."""
        self.orig_wires = wires
        self.feeds = feeds
        self.ground = ground
        self.nq = nq
        self.smooth_sigma = smooth_sigma
        self._build_wires()
        self._build_segments()
        self._build_basis()
        self._build_couplings(couplings or [])
        self._precompute()

    # ------------------------------------------------------------------ geometry
    def _build_wires(self):
        wires = []
        for w in self.orig_wires:
            pts = np.asarray(w.points, dtype=float)
            if len(pts) < 3:
                raise ValueError("Every wire needs at least 2 segments.")
            if self.ground and np.any(pts[:, 2] < -MERGE_TOL):
                raise ValueError("Wires cannot go below z = 0 when a ground plane is present.")
            wires.append((pts, w))
        if self.ground:                       # images: mirrored and reversed
            for pts, w in list(wires):
                wires.append(((pts * np.array([1.0, 1.0, -1.0]))[::-1].copy(), w))
        self.sw = wires                       # solver wires: originals first, then images

    def _build_segments(self):
        p0, p1, rad, delta, self.seg0 = [], [], [], [], []
        n = 0
        for pts, w in self.sw:
            self.seg0.append(n)
            p0.append(pts[:-1])
            p1.append(pts[1:])
            m = len(pts) - 1
            rad.append(np.full(m, w.radius))
            delta.append(np.full(m, complex(w.delta)))
            n += m
        if n > MAX_SEGMENTS:
            raise ValueError(f"Too many segments ({n}); maximum is {MAX_SEGMENTS}.")
        self.p0, self.p1 = np.vstack(p0), np.vstack(p1)
        self.rad = np.concatenate(rad)
        self.delta = np.concatenate(delta)
        d = self.p1 - self.p0
        self.dl = np.linalg.norm(d, axis=1)
        if np.any(self.dl <= MERGE_TOL):
            raise ValueError("Zero-length segment.")
        self.tan = d / self.dl[:, None]
        self.nseg = n

    def _build_basis(self):
        """Merge points into nodes; every node of degree d gets d-1 bases.
        A basis = two halves (segment, shape, sign): shape 1 -> current u,
        shape 0 -> current (1-u) along the segment tangent, times sign."""
        key = lambda p: tuple(np.round(p / MERGE_TOL).astype(np.int64))
        node_of, inc = {}, []
        def node(p):
            k = key(p)
            if k not in node_of:
                node_of[k] = len(inc)
                inc.append([])
            return node_of[k]
        self.seg_nodes = np.zeros((self.nseg, 2), dtype=int)
        for s in range(self.nseg):
            for end, p in ((0, self.p0[s]), (1, self.p1[s])):
                nd = node(p)
                self.seg_nodes[s, end] = nd
                inc[nd].append((s, end))
        h_seg, h_shape, h_sign = [], [], []
        for lst in inc:
            if len(lst) < 2:
                continue
            ref = lst[0]
            ra = (ref[0], 1, 1.0) if ref[1] == 1 else (ref[0], 0, -1.0)          # into node
            for s, end in lst[1:]:
                hb = (s, 0, 1.0) if end == 0 else (s, 1, -1.0)                   # out of node
                for seg, shp, sg in (ra, hb):
                    h_seg.append(seg); h_shape.append(shp); h_sign.append(sg)
        if not h_seg:
            raise ValueError("No current paths (every wire end is free).")
        self.h_seg = np.array(h_seg)
        self.h_shape = np.array(h_shape)
        self.h_sign = np.array(h_sign)
        self.nbasis = len(h_seg) // 2
        self.h_q = self.h_sign * np.where(self.h_shape == 1, 1.0, -1.0) / self.dl[self.h_seg]
        # half pairs that share a segment (local loss / dielectric terms)
        by_seg = {}
        for h, s in enumerate(self.h_seg):
            by_seg.setdefault(int(s), []).append(h)
        pi, pj = [], []
        for hs in by_seg.values():
            for i in hs:
                for j in hs:
                    pi.append(i); pj.append(j)
        self.pair_i, self.pair_j = np.array(pi), np.array(pj)
        same = self.h_shape[self.pair_i] == self.h_shape[self.pair_j]
        self.pair_overlap = np.where(same, 1 / 3, 1 / 6) * self.h_sign[self.pair_i] * self.h_sign[self.pair_j]

    def _build_couplings(self, couplings):
        """Dielectric terms at segment level: D (nseg x nseg, m/F * m) so that
        Z_diel = -(1/jw) S^T D S, where S holds the (smoothed) line-charge
        density of every basis on every segment.

        * isolated loading: D_ss = delta_s * dl_s
        * coupling between parallel wires a, b (dict {a, b, dP, spacing}):
          mutual dP_ab over the side-by-side overlap of segment pairs, and
          dP_aa - delta_a replacing the isolated term on that overlap."""
        if couplings and self.ground:
            raise ValueError("Dielectric coupling is not supported together with a ground plane.")
        di, dj, dv = [], [], []
        for sg in range(self.nseg):
            if self.delta[sg] != 0:
                di.append(sg); dj.append(sg); dv.append(self.delta[sg] * self.dl[sg])
        for c in couplings:
            a, b, dp, sp = c["a"], c["b"], np.asarray(c["dP"]), c["spacing"]
            sa = range(self.seg0[a], self.seg0[a] + len(self.sw[a][0]) - 1)
            sb = range(self.seg0[b], self.seg0[b] + len(self.sw[b][0]) - 1)
            over_a, over_b = {}, {}
            for s1 in sa:
                t1 = self.tan[s1]
                for s2 in sb:
                    if abs(t1 @ self.tan[s2]) < 0.9:
                        continue
                    mid = 0.5 * (self.p0[s2] + self.p1[s2]) - self.p0[s1]
                    lat = np.linalg.norm(mid - (mid @ t1) * t1)
                    if abs(lat - sp) > 0.35 * sp:
                        continue
                    u0 = (self.p0[s2] - self.p0[s1]) @ t1
                    u1 = (self.p1[s2] - self.p0[s1]) @ t1
                    lo, hi = max(0.0, min(u0, u1)), min(self.dl[s1], max(u0, u1))
                    if hi <= lo:
                        continue
                    ov = hi - lo
                    over_a[s1] = over_a.get(s1, 0.0) + ov
                    over_b[s2] = over_b.get(s2, 0.0) + ov
                    di += [s1, s2]; dj += [s2, s1]; dv += [dp[0, 1] * ov, dp[1, 0] * ov]
            for over, k, d_iso in ((over_a, 0, self.orig_wires[a].delta), (over_b, 1, self.orig_wires[b].delta)):
                for sg, ov in over.items():
                    di.append(sg); dj.append(sg); dv.append((dp[k, k] - d_iso) * min(ov, self.dl[sg]))
        self.diel = None
        if dv:
            D = np.zeros((self.nseg, self.nseg), dtype=complex)
            np.add.at(D, (np.array(di), np.array(dj)), np.array(dv))
            self.diel = D
            self._build_charge_smoothing()

    def _build_charge_smoothing(self):
        """Charge density of each basis per segment, smoothed along every wire
        with a Gaussian of width sigma. The quasi-static loading is the limit
        for charge that varies slowly along the strip; applying it to charge
        that alternates from one segment to the next would overpower the
        free-space term and create spurious resonances. sigma is a few
        substrate thicknesses / segment lengths, far below the wavelength."""
        rho = np.zeros((self.nseg, self.nbasis))
        np.add.at(rho, (self.h_seg, np.arange(len(self.h_seg)) // 2), self.h_q)
        W = np.zeros((self.nseg, self.nseg))
        for wi, (pts, w) in enumerate(self.sw):
            s0 = self.seg0[wi]
            m = len(pts) - 1
            sl = slice(s0, s0 + m)
            dl = self.dl[sl]
            c = np.cumsum(dl) - dl / 2
            sigma = self.smooth_sigma if self.smooth_sigma else 1.5 * max(2 * w.radius, float(np.median(dl)) / 2)
            g = np.exp(-0.5 * ((c[:, None] - c[None, :]) / sigma) ** 2) * dl[None, :]
            W[sl, sl] = g / g.sum(axis=1, keepdims=True)
        self.charge = W @ rho

    def _gap_vector(self, wire_index: int, node: int) -> np.ndarray:
        """Coefficient of each basis in the current through a gap on solver wire
        `wire_index` at point `node` (current counted along the wire)."""
        pts = self.sw[wire_index][0]
        n = len(pts)
        if not 0 <= node < n:
            raise ValueError("Feed point index out of range.")
        if node < n - 1:
            seg, end = self.seg0[wire_index] + node, 0
        else:
            seg, end = self.seg0[wire_index] + n - 2, 1
        want = 1 if end == 1 else 0
        e = np.zeros(self.nbasis)
        hit = (self.h_seg == seg) & (self.h_shape == want)
        np.add.at(e, np.nonzero(hit)[0] // 2, self.h_sign[hit])
        if not np.any(e):
            raise ValueError("The feed point is at a free wire end.")
        return e

    def _precompute(self):
        """Frequency-independent integrals for every (test point, source segment)."""
        u, w = _gauss01(self.nq)
        self.u, self.w = u, w
        tp = self.p0[:, None, :] + u[None, :, None] * (self.p1 - self.p0)[:, None, :]
        self.test_pts = tp
        centre = 0.5 * (self.p0 + self.p1)
        h = 0.5 * self.dl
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
        diff = tp[:, :, None, None, :] - tp[None, None, :, :, :]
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
        a4 = np.stack([np.sum(wt * (1 - ut) * (j0 - j1), axis=1),    # test 1-u, source 1-u'
                       np.sum(wt * (1 - ut) * j1, axis=1),           # test 1-u, source u'
                       np.sum(wt * ut * (j0 - j1), axis=1),          # test u,   source 1-u'
                       np.sum(wt * ut * j1, axis=1)]) * self.tdot    # test u,   source u'
        hs, hp, sg, q = self.h_seg, self.h_shape, self.h_sign, self.h_q
        za = a4[2 * hp[:, None] + hp[None, :], hs[:, None], hs[None, :]] * np.outer(sg, sg)
        zq = phi[hs[:, None], hs[None, :]] * np.outer(q, q)
        zh = 1j * omega * MU0 / (4 * np.pi) * za + zq / (1j * omega * EPS0 * 4 * np.pi)
        n = self.nbasis
        return zh.reshape(n, 2, n, 2).sum(axis=(1, 3))

    def _local_matrix(self, omega: float, sigma: float | None) -> np.ndarray | None:
        """Same-segment terms: skin-effect loss and dielectric loading."""
        i, j = self.pair_i, self.pair_j
        s = self.h_seg[i]
        val = np.zeros(len(i), dtype=complex)
        if sigma:
            rs = np.sqrt(omega * MU0 / (2 * sigma))
            zs = (1 + 1j) * rs / (2 * np.pi * self.rad[s])             # ohm / m
            val += zs * self.dl[s] * self.pair_overlap
        if not np.any(val) and self.diel is None:
            return None
        n = self.nbasis
        zh = np.zeros((2 * n, 2 * n), dtype=complex)
        np.add.at(zh, (i, j), val)
        z = zh.reshape(n, 2, n, 2).sum(axis=(1, 3))
        if self.diel is not None:
            z += -(self.charge.T @ self.diel @ self.charge) / (1j * omega)
        return z

    def solve(self, freq: float, sigma: float | None = None) -> Solution:
        t0 = time.perf_counter()
        omega = 2 * np.pi * freq
        k = omega / C0
        z = self.impedance_matrix(k, omega)
        zl = self._local_matrix(omega, sigma)
        if zl is not None:
            z = z + zl
        t1 = time.perf_counter()

        nw = len(self.orig_wires)
        rhs = np.zeros(self.nbasis, dtype=complex)
        gaps = []
        for f in self.feeds:
            e = self._gap_vector(f.wire, f.node)
            on_ground = self.ground and abs(self.orig_wires[f.wire].points[f.node][2]) < MERGE_TOL
            rhs += f.voltage * (2.0 if on_ground else 1.0) * e
            gaps.append(e)
            if self.ground and not on_ground:              # image source, same sign
                n = len(self.orig_wires[f.wire].points)
                rhs += f.voltage * self._gap_vector(nw + f.wire, n - 1 - f.node)
        cur = np.linalg.solve(z, rhs)
        t2 = time.perf_counter()

        i_feed = [e @ cur for e in gaps]
        p_in = float(sum(0.5 * np.real(f.voltage * np.conj(i)) for f, i in zip(self.feeds, i_feed)))
        zin = self.feeds[0].voltage / i_feed[0]
        p_loss = 0.0
        if zl is not None:
            p_loss = float(0.5 * np.real(np.conj(cur) @ (zl.real @ cur)))
            if self.ground:
                p_loss *= 0.5

        # current at both ends of every segment
        hc = cur[np.arange(len(self.h_seg)) // 2] * self.h_sign
        ia = np.zeros(self.nseg, dtype=complex)
        ib = np.zeros(self.nseg, dtype=complex)
        np.add.at(ia, self.h_seg[self.h_shape == 0], hc[self.h_shape == 0])
        np.add.at(ib, self.h_seg[self.h_shape == 1], hc[self.h_shape == 1])
        node_currents = []
        for wi in range(nw):
            s0 = self.seg0[wi]
            m = len(self.sw[wi][0]) - 1
            node_currents.append(np.concatenate([ia[s0:s0 + m], ib[s0 + m - 1:s0 + m]]))

        ug, wg = _gauss01(3)
        pts = self.p0[:, None, :] + ug[None, :, None] * (self.p1 - self.p0)[:, None, :]
        amp = (ia[:, None] * (1 - ug)[None, :] + ib[:, None] * ug[None, :]) * wg[None, :] * self.dl[:, None]
        wts = amp[:, :, None] * self.tan[:, None, :]
        return Solution(freq=freq, k=k, node_currents=node_currents, zin=complex(zin), p_in=p_in,
                        p_loss=p_loss, src_pts=pts.reshape(-1, 3), src_w=wts.reshape(-1, 3),
                        timings={"fill": (t1 - t0) * 1e3, "solve": (t2 - t1) * 1e3})


def radiation_intensity_scale(k: float) -> float:
    """U = scale * (|N_theta|^2 + |N_phi|^2)  [W/sr]"""
    return ETA0 * k ** 2 / (32 * np.pi ** 2)
