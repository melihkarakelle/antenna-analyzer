"""Pattern post-processing: directivity, gain components, beamwidths, F/B,
sidelobes, polarisation — common to every solver."""
from __future__ import annotations

import numpy as np

FLOOR_DBI = -60.0


def make_grid(res_deg: float):
    n_t = int(round(180 / res_deg)) + 1
    n_p = int(round(360 / res_deg)) + 1
    theta = np.linspace(0, np.pi, n_t)
    phi = np.linspace(0, 2 * np.pi, n_p)
    return theta, phi


def directions(theta, phi):
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    st = np.sin(th)
    return np.stack([st * np.cos(ph), st * np.sin(ph), np.cos(th)], axis=-1)


def unit_vectors(theta, phi):
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
    e_th = np.stack([ct * cp, ct * sp, -st], axis=-1)
    e_ph = np.stack([-sp, cp, np.zeros_like(sp)], axis=-1)
    return e_th, e_ph


def solid_angle_weights(theta, phi):
    """Weights so that sum(w * f) ~ integral of f over the sphere (phi seam
    column 360 gets zero weight)."""
    dt = theta[1] - theta[0]
    lo = np.clip(theta - dt / 2, 0, np.pi)
    hi = np.clip(theta + dt / 2, 0, np.pi)
    w_t = np.cos(lo) - np.cos(hi)
    w_p = np.full(len(phi), phi[1] - phi[0])
    w_p[-1] = 0.0
    return np.outer(w_t, w_p)


def to_db(x):
    return np.maximum(10 * np.log10(np.maximum(x, 1e-30)), FLOOR_DBI)


class Pattern:
    def __init__(self, theta, phi, f_theta, f_phi, efficiency=1.0, ground=False):
        self.theta, self.phi = theta, phi
        self.ft, self.fp = f_theta, f_phi
        self.ground = ground
        self.eff = efficiency
        u = np.abs(f_theta) ** 2 + np.abs(f_phi) ** 2
        self.p_int = float(np.sum(solid_angle_weights(theta, phi) * u))   # integral of |F|^2
        norm = 4 * np.pi / self.p_int
        self.d_total = u * norm
        fr = (f_theta + 1j * f_phi) / np.sqrt(2)
        fl = (f_theta - 1j * f_phi) / np.sqrt(2)
        self.fr, self.fl = fr, fl
        self.lin = {
            "total": self.d_total * efficiency,
            "theta": np.abs(f_theta) ** 2 * norm * efficiency,
            "phi": np.abs(f_phi) ** 2 * norm * efficiency,
            "rhcp": np.abs(fr) ** 2 * norm * efficiency,
            "lhcp": np.abs(fl) ** 2 * norm * efficiency,
        }

    # -------------------------------------------------------------- sampling
    def sample(self, grid, vec):
        """Bilinear interpolation of `grid` at unit vectors `vec` (n, 3)."""
        th = np.arccos(np.clip(vec[:, 2], -1, 1))
        ph = np.mod(np.arctan2(vec[:, 1], vec[:, 0]), 2 * np.pi)
        ft = th / (self.theta[1] - self.theta[0])
        fp = ph / (self.phi[1] - self.phi[0])
        it = np.clip(np.floor(ft).astype(int), 0, len(self.theta) - 2)
        ip = np.clip(np.floor(fp).astype(int), 0, len(self.phi) - 2)
        a, b = ft - it, fp - ip
        return ((1 - a) * (1 - b) * grid[it, ip] + a * (1 - b) * grid[it + 1, ip]
                + (1 - a) * b * grid[it, ip + 1] + a * b * grid[it + 1, ip + 1])

    def great_circle(self, r0, e1, n=1441):
        alpha = np.linspace(-np.pi, np.pi, n)
        vec = np.outer(np.cos(alpha), r0) + np.outer(np.sin(alpha), e1)
        return np.degrees(alpha), self.sample(self.lin["total"], vec)

    # -------------------------------------------------------------- metrics
    def metrics(self):
        tot = self.lin["total"]
        it, ip = np.unravel_index(int(np.argmax(tot)), tot.shape)
        if it in (0, len(self.theta) - 1):
            ip = 0                                   # phi is arbitrary at the poles
        peak = float(tot[it, ip])
        th0, ph0 = self.theta[it], self.phi[ip]
        r0 = np.array([np.sin(th0) * np.cos(ph0), np.sin(th0) * np.sin(ph0), np.cos(th0)])
        e_th = np.array([np.cos(th0) * np.cos(ph0), np.cos(th0) * np.sin(ph0), -np.sin(th0)])
        e_ph = np.array([-np.sin(ph0), np.cos(ph0), 0.0])
        ft, fp = self.ft[it, ip], self.fp[it, ip]

        # polarisation at the peak
        mr, ml = abs(self.fr[it, ip]), abs(self.fl[it, ip])
        ar = (mr + ml) / max(abs(mr - ml), 1e-12)
        ar_db = float(min(20 * np.log10(ar), 40.0))
        evec = ft * e_th + fp * e_ph
        psi = 0.5 * np.angle(np.sum(evec * evec))
        major = np.real(evec * np.exp(-1j * psi))
        major /= max(np.linalg.norm(major), 1e-30)
        if ar_db < 3:
            pol = "Circular, right-hand (RHCP)" if mr > ml else "Circular, left-hand (LHCP)"
        elif ar_db < 15:
            pol = "Elliptical, right-hand" if mr > ml else "Elliptical, left-hand"
        elif abs(major[2]) > 0.7:
            pol = "Linear (vertical, Z)"
        else:
            axis = "X" if abs(major[0]) > abs(major[1]) else "Y"
            pol = f"Linear (horizontal, {axis})"

        # principal planes through the peak: E-plane contains the major axis
        e1 = major - np.dot(major, r0) * r0
        if ar_db < 3 or np.linalg.norm(e1) < 1e-6:
            e1 = e_th
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(r0, e1)
        cut_e = self.great_circle(r0, e1)
        cut_h = self.great_circle(r0, e2)
        hp_e, hp_h = _beamwidth(*cut_e, peak), _beamwidth(*cut_h, peak)
        sl = [s for s in (_sidelobe(cut_e[1]), _sidelobe(cut_h[1])) if s is not None]
        sidelobe = float(10 * np.log10(max(sl) / peak)) if sl else None
        if sidelobe is not None and (sidelobe < -50 or sidelobe > -0.5):
            sidelobe = None                          # no real side lobe (e.g. dipole figure-8)

        fb = None
        if not self.ground:
            back = float(self.sample(tot, -r0[None, :])[0])
            fb = float(min(10 * np.log10(peak / max(back, 1e-30)), 60.0))

        return {
            "gain_dbi": float(10 * np.log10(peak)),
            "directivity_dbi": float(10 * np.log10(peak / self.eff)),
            "efficiency": float(self.eff),
            "peak_theta": float(np.degrees(th0)),
            "peak_phi": float(np.degrees(ph0)) % 360,
            "hpbw_e_deg": hp_e, "hpbw_h_deg": hp_h,
            "front_back_db": fb, "sidelobe_db": sidelobe,
            "polarization": pol, "axial_ratio_db": ar_db,
        }


def _beamwidth(alpha, g, peak):
    half = 0.5 * peak
    c = len(g) // 2
    edges = []
    for step in (1, -1):
        i = c
        while 0 < i < len(g) - 1 and g[i] >= half:
            i += step
        if g[i] >= half:
            return 360.0
        j = i - step
        frac = (g[j] - half) / max(g[j] - g[i], 1e-30)
        edges.append(alpha[j] + frac * (alpha[i] - alpha[j]))
    return float(abs(edges[0] - edges[1]))


def _sidelobe(g):
    """Largest lobe outside the main lobe of a cut centred on the peak."""
    c = len(g) // 2
    best = None
    for step in (1, -1):
        i = c
        while 0 < i + step < len(g) - 1 and g[i + step] <= g[i]:
            i += step                           # walk down to the first minimum
        rest = g[i:] if step == 1 else g[:i + 1]
        if len(rest) > 3 and rest.max() > g[i] * 1.02:
            best = max(best or 0.0, float(rest.max()))
    return best


def match_metrics(z, z0=50.0):
    gamma = abs((z - z0) / (z + z0))
    gamma = min(gamma, 0.999999)
    return {"z_real": float(z.real), "z_imag": float(z.imag),
            "swr": float(min((1 + gamma) / (1 - gamma), 999.0)),
            "return_loss_db": float(min(-20 * np.log10(max(gamma, 1e-6)), 60.0))}
