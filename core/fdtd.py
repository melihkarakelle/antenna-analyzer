"""3D FDTD (Yee) solver on the Apple GPU (MLX custom Metal kernels).

* Non-uniform rectilinear grid (fine over the board, graded towards the edges).
* CPML absorbing boundaries (CFS form, kappa = 1).
* Per-edge materials from a small look-up table: air, FR4 (lossy), their
  interface averages, PEC (copper sheets, via barrels) and resistive voltage
  source edges for lumped ports.
* Copper is an infinitely thin perfect conductor on its layer plane; copper
  (conductor) loss is added afterwards from the surface currents with the skin
  resistance of the given copper conductivity (35 um copper >> skin depth).
* Running DFTs: port voltage/current every step (broadband impedance), and at
  selected frequencies the tangential fields on a closed box (near-to-far
  field transform) and on the copper planes (surface currents).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

C0 = 299_792_458.0
MU0 = 4e-7 * math.pi
EPS0 = 1.0 / (MU0 * C0 ** 2)
ETA0 = MU0 * C0


# ----------------------------------------------------------------- resources
# The Mac is shared with the user's desktop: keep the GPU memory bounded and
# leave the GPU idle part of the time so the UI stays responsive.
MEM_LIMIT = 3 * 1024 ** 3          # bytes of GPU memory the solver may use
GPU_SHARE = 0.6                    # fraction of wall time the GPU is kept busy


def memory_estimate(nx, ny, nz, n_dft_values=0):
    """Rough peak GPU memory (bytes): fields + kernel outputs + materials + DFT."""
    n = nx * ny * nz
    return int(n * (6 * 4 * 2 + 3) + n_dft_values * 8 * 2 + 64 * 1024 ** 2)


class ResourceError(RuntimeError):
    pass


# ----------------------------------------------------------------- grid
def graded_axis(fine_lo, fine_hi, h, lo, hi, hmax, growth=1.15, keypoints=()):
    """Uniform spacing h on [fine_lo, fine_hi], geometric growth outside up to
    hmax, until lo / hi are reached. Key points inside the fine region are
    snapped onto the grid by local adjustment."""
    n = max(1, int(round((fine_hi - fine_lo) / h)))
    core = list(np.linspace(fine_lo, fine_hi, n + 1))
    for kp in keypoints:                       # snap nearest node to a key point
        if fine_lo < kp < fine_hi:
            i = int(np.argmin(np.abs(np.array(core) - kp)))
            if 0 < i < len(core) - 1 and abs(core[i] - kp) < 0.45 * h:
                core[i] = kp
    right, x, d = [], fine_hi, h
    while x < hi:
        d = min(d * growth, hmax)
        x += d
        right.append(x)
    left, x, d = [], fine_lo, h
    while x > lo:
        d = min(d * growth, hmax)
        x -= d
        left.append(x)
    return np.array(sorted(left) + core + right)


@dataclass
class Grid:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray

    @property
    def shape(self):
        return len(self.x), len(self.y), len(self.z)

    def idx(self, axis, v):
        a = (self.x, self.y, self.z)[axis]
        return int(np.argmin(np.abs(a - v)))


# ----------------------------------------------------------------- scene
@dataclass
class Port:
    """Lumped port made of one or more parallel branches; each branch is a
    straight chain of E edges from `start` to `end` (the port voltage is the
    potential of `end` minus `start`... measured along the chain) with total
    resistance `r` (ohm)."""
    branches: list                      # [(axis, (i, j, k) start node, n edges, sign)]
    r_branch: list
    z0: float = 50.0


@dataclass
class Scene:
    grid: Grid
    eps_cell: np.ndarray                # (NX-1, NY-1, NZ-1) relative permittivity
    sig_cell: np.ndarray                # (NX-1, NY-1, NZ-1) conductivity S/m
    pec: tuple                          # (mask_ex, mask_ey, mask_ez) bool, full (NX,NY,NZ)
    port: Port
    copper_planes: list = field(default_factory=list)   # [(k index, name, mask_ex, mask_ey)]
    box: tuple = None                   # NTFF box node indices (i0, i1, j0, j1, k0, k1)


# ----------------------------------------------------------------- kernels
_H_SRC = """
#define ipx(a) co[OIPX + (a)]
#define ipy(a) co[OIPY + (a)]
#define ipz(a) co[OIPZ + (a)]
#define bhx(a) co[OBX + (a)]
#define chx(a) co[OCX + (a)]
#define bhy(a) co[OBY + (a)]
#define chy(a) co[OCY + (a)]
#define bhz(a) co[OBZ + (a)]
#define chz(a) co[OCZ + (a)]
uint idx = thread_position_in_grid.x;
if (idx >= N) return;
int k = idx % NZ; int j = (idx / NZ) % NY; int i = idx / (NY * NZ);
float vhx = 0.0f, vhy = 0.0f, vhz = 0.0f;
// half-node positions run 0 .. N-2; the last node row has no H sample
bool pxh = (i < NP) || (i >= NX - 1 - NP && i < NX - 1);
bool pyh = (j < NP) || (j >= NY - 1 - NP && j < NY - 1);
bool pzh = (k < NP) || (k >= NZ - 1 - NP && k < NZ - 1);
int ii = (i < NP) ? i : i - (NX - 1 - 2 * NP);
int jj = (j < NP) ? j : j - (NY - 1 - 2 * NP);
int kk = (k < NP) ? k : k - (NZ - 1 - 2 * NP);
uint px = (uint)((ii * NY + j) * NZ + k);
uint py = (uint)((i * 2 * NP + jj) * NZ + k);
uint pz = (uint)((i * NY + j) * 2 * NP + kk);
// Hx(i, j+1/2, k+1/2)
{
  float p1 = 0.0f, p2 = 0.0f;
  if (j < NY - 1 && k < NZ - 1) {
    float dEz = (ez[idx + NZ] - ez[idx]) * ipy(j);
    float dEy = (ey[idx + 1] - ey[idx]) * ipz(k);
    if (pyh) { p1 = bhy(j) * phxy[py] + chy(j) * dEz; dEz += p1; }
    if (pzh) { p2 = bhz(k) * phxz[pz] + chz(k) * dEy; dEy += p2; }
    vhx = hx[idx] - DTMU * (dEz - dEy);
  }
  if (pyh) phxy_o[py] = p1;
  if (pzh) phxz_o[pz] = p2;
}
// Hy(i+1/2, j, k+1/2)
{
  float p1 = 0.0f, p2 = 0.0f;
  if (i < NX - 1 && k < NZ - 1) {
    float dEx = (ex[idx + 1] - ex[idx]) * ipz(k);
    float dEz = (ez[idx + NY * NZ] - ez[idx]) * ipx(i);
    if (pzh) { p1 = bhz(k) * phyz[pz] + chz(k) * dEx; dEx += p1; }
    if (pxh) { p2 = bhx(i) * phyx[px] + chx(i) * dEz; dEz += p2; }
    vhy = hy[idx] - DTMU * (dEx - dEz);
  }
  if (pzh) phyz_o[pz] = p1;
  if (pxh) phyx_o[px] = p2;
}
// Hz(i+1/2, j+1/2, k)
{
  float p1 = 0.0f, p2 = 0.0f;
  if (i < NX - 1 && j < NY - 1) {
    float dEy = (ey[idx + NY * NZ] - ey[idx]) * ipx(i);
    float dEx = (ex[idx + NZ] - ex[idx]) * ipy(j);
    if (pxh) { p1 = bhx(i) * phzx[px] + chx(i) * dEy; dEy += p1; }
    if (pyh) { p2 = bhy(j) * phzy[py] + chy(j) * dEx; dEx += p2; }
    vhz = hz[idx] - DTMU * (dEy - dEx);
  }
  if (pxh) phzx_o[px] = p1;
  if (pyh) phzy_o[py] = p2;
}
hx_o[idx] = vhx; hy_o[idx] = vhy; hz_o[idx] = vhz;
"""

_E_SRC = """
#define idx_(a) co[OIPX + (a)]
#define idy(a) co[OIPY + (a)]
#define idz(a) co[OIPZ + (a)]
#define bex(a) co[OBX + (a)]
#define cex(a) co[OCX + (a)]
#define bey(a) co[OBY + (a)]
#define cey(a) co[OCY + (a)]
#define bez(a) co[OBZ + (a)]
#define cez(a) co[OCZ + (a)]
#define ca(a) lut[(a)]
#define cb(a) lut[256 + (a)]
#define sf(a) lut[512 + (a)]
uint idx = thread_position_in_grid.x;
if (idx >= N) return;
int k = idx % NZ; int j = (idx / NZ) % NY; int i = idx / (NY * NZ);
float vex = 0.0f, vey = 0.0f, vez = 0.0f;
bool pxe = (i < NP) || (i >= NX - NP);
bool pye = (j < NP) || (j >= NY - NP);
bool pze = (k < NP) || (k >= NZ - NP);
int ii = (i < NP) ? i : i - (NX - 2 * NP);
int jj = (j < NP) ? j : j - (NY - 2 * NP);
int kk = (k < NP) ? k : k - (NZ - 2 * NP);
uint px = (uint)((ii * NY + j) * NZ + k);
uint py = (uint)((i * 2 * NP + jj) * NZ + k);
uint pz = (uint)((i * NY + j) * 2 * NP + kk);
float src = lut[768];
// Ex(i+1/2, j, k)
{
  float p1 = 0.0f, p2 = 0.0f;
  if (i < NX - 1 && j > 0 && j < NY - 1 && k > 0 && k < NZ - 1) {
    float dHz = (hz[idx] - hz[idx - NZ]) * idy(j);
    float dHy = (hy[idx] - hy[idx - 1]) * idz(k);
    if (pye) { p1 = bey(j) * pexy[py] + cey(j) * dHz; dHz += p1; }
    if (pze) { p2 = bez(k) * pexz[pz] + cez(k) * dHy; dHy += p2; }
    int m = mx_[idx];
    vex = ca(m) * ex[idx] + cb(m) * (dHz - dHy) + sf(m) * src;
  }
  if (pye) pexy_o[py] = p1;
  if (pze) pexz_o[pz] = p2;
}
// Ey(i, j+1/2, k)
{
  float p1 = 0.0f, p2 = 0.0f;
  if (j < NY - 1 && i > 0 && i < NX - 1 && k > 0 && k < NZ - 1) {
    float dHx = (hx[idx] - hx[idx - 1]) * idz(k);
    float dHz = (hz[idx] - hz[idx - NY * NZ]) * idx_(i);
    if (pze) { p1 = bez(k) * peyz[pz] + cez(k) * dHx; dHx += p1; }
    if (pxe) { p2 = bex(i) * peyx[px] + cex(i) * dHz; dHz += p2; }
    int m = my_[idx];
    vey = ca(m) * ey[idx] + cb(m) * (dHx - dHz) + sf(m) * src;
  }
  if (pze) peyz_o[pz] = p1;
  if (pxe) peyx_o[px] = p2;
}
// Ez(i, j, k+1/2)
{
  float p1 = 0.0f, p2 = 0.0f;
  if (k < NZ - 1 && i > 0 && i < NX - 1 && j > 0 && j < NY - 1) {
    float dHy = (hy[idx] - hy[idx - NY * NZ]) * idx_(i);
    float dHx = (hx[idx] - hx[idx - NZ]) * idy(j);
    if (pxe) { p1 = bex(i) * pezx[px] + cex(i) * dHy; dHy += p1; }
    if (pye) { p2 = bey(j) * pezy[py] + cey(j) * dHx; dHx += p2; }
    int m = mz_[idx];
    vez = ca(m) * ez[idx] + cb(m) * (dHy - dHx) + sf(m) * src;
  }
  if (pxe) pezx_o[px] = p1;
  if (pye) pezy_o[py] = p2;
}
ex_o[idx] = vex; ey_o[idx] = vey; ez_o[idx] = vez;
"""


def _cpml_profile(nodes, half, npml, dt, eps_r_bg=1.0, m=3, alpha_max=0.05):
    """b, c coefficients at grid nodes (half=False) or half nodes (half=True)."""
    n = len(nodes)
    pos = nodes if not half else 0.5 * (nodes[:-1] + nodes[1:])
    b = np.ones(n, dtype=np.float32)
    c = np.zeros(n, dtype=np.float32)
    lo_edge, hi_edge = nodes[npml], nodes[n - 1 - npml]
    d_lo = nodes[npml] - nodes[0]
    d_hi = nodes[-1] - nodes[n - 1 - npml]
    for idx_, p in enumerate(pos):
        if p < lo_edge:
            rho, L, dloc = (lo_edge - p) / d_lo, d_lo, nodes[1] - nodes[0]
        elif p > hi_edge:
            rho, L, dloc = (p - hi_edge) / d_hi, d_hi, nodes[-1] - nodes[-2]
        else:
            continue
        sig_max = 0.8 * (m + 1) / (ETA0 * dloc * math.sqrt(eps_r_bg))
        sig = sig_max * rho ** m
        alpha = alpha_max * (1 - rho)
        bb = math.exp(-(sig + alpha) * dt / EPS0)
        b[idx_] = bb
        c[idx_] = sig / (sig + alpha) * (bb - 1) if sig + alpha > 0 else 0.0
    return b, c


class Solver:
    def __init__(self, scene: Scene, npml=10, courant=0.98, mem_limit=MEM_LIMIT, gpu_share=GPU_SHARE):
        import mlx.core as mx
        self.mx = mx
        self.mem_limit = mem_limit
        self.gpu_share = min(max(gpu_share, 0.1), 1.0)
        mx.set_memory_limit(mem_limit)
        mx.set_cache_limit(256 * 1024 ** 2)
        self.sc = scene
        g = scene.grid
        self.NX, self.NY, self.NZ = g.shape
        self.N = self.NX * self.NY * self.NZ
        self.NP = npml
        est = memory_estimate(self.NX, self.NY, self.NZ)
        if est > mem_limit:
            raise ResourceError(f"Grid too large: {self.N / 1e6:.1f} M cells need about "
                                f"{est / 1024 ** 3:.1f} GB (limit {mem_limit / 1024 ** 3:.1f} GB). "
                                "Use a coarser mesh.")
        dx, dy, dz = np.diff(g.x), np.diff(g.y), np.diff(g.z)
        self.dt = courant / (C0 * math.sqrt(1 / dx.min() ** 2 + 1 / dy.min() ** 2 + 1 / dz.min() ** 2))
        pad = lambda a, n: np.concatenate([a, np.zeros(n - len(a))]).astype(np.float32)
        dual = lambda d: np.concatenate([[d[0]], 0.5 * (d[:-1] + d[1:]), [d[-1]]])
        ip = [pad(1 / d, len(d) + 1) for d in (dx, dy, dz)]
        idd = [(1 / dual(d)).astype(np.float32) for d in (dx, dy, dz)]
        ce_, ch_ = [], []
        for a in (g.x, g.y, g.z):
            be, ce = _cpml_profile(a, False, npml, self.dt)
            bh, ch = _cpml_profile(a, True, npml, self.dt)
            ce_ += [be, ce]
            ch_ += [pad(bh, len(a)), pad(ch, len(a))]
        # packed layout: [inv x, inv y, inv z, bx, cx, by, cy, bz, cz]
        NX_, NY_, NZ_ = self.NX, self.NY, self.NZ
        offs, o = {}, 0
        for name, n_ in (("OIPX", NX_), ("OIPY", NY_), ("OIPZ", NZ_), ("OBX", NX_), ("OCX", NX_),
                         ("OBY", NY_), ("OCY", NY_), ("OBZ", NZ_), ("OCZ", NZ_)):
            offs[name] = o
            o += n_
        self.offs = offs
        self.co_h = mx.array(np.concatenate([*ip, *ch_]).astype(np.float32))
        self.co_e = mx.array(np.concatenate([*idd, *ce_]).astype(np.float32))
        self._materials()
        self._kernels()
        z = lambda: mx.zeros((self.N,), dtype=mx.float32)
        self.f = [z() for _ in range(6)]                      # ex ey ez hx hy hz
        sx, sy, sz = 2 * npml * self.NY * self.NZ, self.NX * 2 * npml * self.NZ, self.NX * self.NY * 2 * npml
        zs = lambda n: mx.zeros((n,), dtype=mx.float32)
        self.psi_h = [zs(sy), zs(sz), zs(sz), zs(sx), zs(sx), zs(sy)]   # hxy hxz hyz hyx hzx hzy
        self.psi_e = [zs(sy), zs(sz), zs(sz), zs(sx), zs(sx), zs(sy)]   # exy exz eyz eyx ezx ezy

    # ------------------------------------------------------------- materials
    def _materials(self):
        """Average cell permittivity / conductivity onto every E edge, build
        the (ca, cb) look-up table, mark PEC and port edges."""
        sc, g = self.sc, self.sc.grid
        NX, NY, NZ = self.NX, self.NY, self.NZ
        eps, sig = sc.eps_cell, sc.sig_cell
        dx, dy, dz = np.diff(g.x), np.diff(g.y), np.diff(g.z)

        def edge_avg(arr, axis, fill):
            # average of the 4 cells around each edge parallel to `axis`, weighted by cell area
            pe = np.pad(arr, 1, mode="edge")
            wx = np.pad(dx, 1, mode="edge"); wy = np.pad(dy, 1, mode="edge"); wz = np.pad(dz, 1, mode="edge")
            out = np.full((NX, NY, NZ), float(fill))
            if axis == 0:
                a = pe[1:-1]                                     # (NX-1, NY+1, NZ+1) cells along x
                w = wy[:, None] * wz[None, :]
                s = (a[:, :-1, :-1] * w[None, :-1, :-1] + a[:, 1:, :-1] * w[None, 1:, :-1]
                     + a[:, :-1, 1:] * w[None, :-1, 1:] + a[:, 1:, 1:] * w[None, 1:, 1:])
                ws = w[:-1, :-1] + w[1:, :-1] + w[:-1, 1:] + w[1:, 1:]
                out[:-1] = s / ws[None]
            elif axis == 1:
                a = pe[:, 1:-1]
                w = wx[:, None] * wz[None, :]
                s = (a[:-1, :, :-1] * w[:-1, None, :-1] + a[1:, :, :-1] * w[1:, None, :-1]
                     + a[:-1, :, 1:] * w[:-1, None, 1:] + a[1:, :, 1:] * w[1:, None, 1:])
                ws = w[:-1, :-1] + w[1:, :-1] + w[:-1, 1:] + w[1:, 1:]
                out[:, :-1] = s / ws[:, None]
            else:
                a = pe[:, :, 1:-1]
                w = wx[:, None] * wy[None, :]
                s = (a[:-1, :-1] * w[:-1, :-1, None] + a[1:, :-1] * w[1:, :-1, None]
                     + a[:-1, 1:] * w[:-1, 1:, None] + a[1:, 1:] * w[1:, 1:, None])
                ws = w[:-1, :-1] + w[1:, :-1] + w[:-1, 1:] + w[1:, 1:]
                out[:, :, :-1] = s / ws[:, :, None]
            return out

        lut = {}
        ca_l, cb_l, sf_l = [0.0], [0.0], [0.0]                   # 0 = PEC
        dt = self.dt

        def mat_id(e, s):
            key = (round(float(e), 4), round(float(s), 6))
            if key not in lut:
                ee = e * EPS0
                k_ = s * dt / (2 * ee)
                lut[key] = len(ca_l)
                ca_l.append((1 - k_) / (1 + k_))
                cb_l.append(dt / ee / (1 + k_))
                sf_l.append(0.0)
            return lut[key]

        # Curved outlines on a fitted (non-uniform) grid give a different air/substrate mix on almost
        # every boundary edge; the material index is one byte, so round the mix to 1/64 in that case.
        n_mix = len({k for ax_ in range(3) for k in np.unique(np.round(edge_avg(eps, ax_, 1.0), 4)).tolist()})
        mix_steps = 64 if n_mix > 200 else 0

        def quantise(v, base, top):
            span = max(float(top) - base, 1e-30)
            return base + np.round((v - base) / span * mix_steps) / mix_steps * span

        self.mat = []
        self.eps_edge = []
        for axis in range(3):
            e_e = edge_avg(eps, axis, 1.0)
            s_e = edge_avg(sig, axis, 0.0)
            if mix_steps:
                e_e, s_e = quantise(e_e, 1.0, eps.max()), quantise(s_e, 0.0, sig.max())
            keys = (np.round(e_e, 4) * 1e7 + np.round(s_e, 6)).ravel()
            uniq, first, inv = np.unique(keys, return_index=True, return_inverse=True)
            flat_e, flat_s = e_e.ravel(), s_e.ravel()
            m_of = np.array([mat_id(flat_e[n_], flat_s[n_]) for n_ in first], dtype=np.int64)
            ids = m_of[inv.ravel()].reshape(NX, NY, NZ).astype(np.uint8)
            ids[sc.pec[axis]] = 0
            self.mat.append(ids)
            self.eps_edge.append(e_e)
        # port edges: unique material per edge (resistor + source)
        self.port_edges = []                                    # (axis, flat idx, dl, branch, sign)
        for b, ((axis, (i, j, k), n, sign), rb) in enumerate(zip(sc.port.branches, sc.port.r_branch)):
            r_e = rb / n
            for t in range(n):
                ijk = [i, j, k]
                ijk[axis] += t if sign > 0 else -(t + 1)
                ii, jj, kk = ijk
                ax = (g.x, g.y, g.z)
                dl = ax[axis][ijk[axis] + 1] - ax[axis][ijk[axis]]
                # dual area perpendicular to the edge
                o = [d for d in range(3) if d != axis]
                def dual_len(d, n_):
                    a = ax[d]
                    lo = (a[n_] - a[n_ - 1]) / 2 if n_ > 0 else 0
                    hi = (a[n_ + 1] - a[n_]) / 2 if n_ < len(a) - 1 else 0
                    return lo + hi
                area = dual_len(o[0], ijk[o[0]]) * dual_len(o[1], ijk[o[1]])
                ee = self.eps_edge[axis][ii, jj, kk] * EPS0
                beta = dt * dl / (2 * r_e * ee * area)
                mid = len(ca_l)
                ca_l.append((1 - beta) / (1 + beta))
                cb_l.append(dt / ee / (1 + beta))
                # source voltage per edge = Vs/n, oriented along +axis * sign
                # drives E along sign*axis positive: V(start) - V(end) = +Vs (start = signal)
                sf_l.append(dt / (ee * r_e * area * (1 + beta)) * sign / n)
                self.mat[axis][ii, jj, kk] = mid
                self.port_edges.append((axis, (ii * self.NY + jj) * self.NZ + kk, dl, b, sign))
        if len(ca_l) > 255:
            raise ValueError("Too many distinct materials.")
        mx = self.mx
        lut = np.zeros(768, dtype=np.float32)
        lut[:len(ca_l)] = ca_l
        lut[256:256 + len(cb_l)] = cb_l
        lut[512:512 + len(sf_l)] = sf_l
        self.lut_base = mx.array(lut)
        self.mat_mx = [mx.array(m.ravel()) for m in self.mat]

    def _kernels(self):
        mx = self.mx
        consts = (f"#define NX {self.NX}\n#define NY {self.NY}\n#define NZ {self.NZ}\n"
                  f"#define N {self.N}\n#define NP {self.NP}\n#define DTMU {self.dt / MU0:.9e}f\n"
                  + "".join(f"#define {k} {v}\n" for k, v in self.offs.items()))
        self.kh = mx.fast.metal_kernel(
            name=f"fdtd_h_{self.NX}_{self.NY}_{self.NZ}",
            input_names=["ex", "ey", "ez", "hx", "hy", "hz", "phxy", "phxz", "phyz", "phyx", "phzx", "phzy", "co"],
            output_names=["hx_o", "hy_o", "hz_o", "phxy_o", "phxz_o", "phyz_o", "phyx_o", "phzx_o", "phzy_o"],
            header=consts, source=_H_SRC)
        self.ke = mx.fast.metal_kernel(
            name=f"fdtd_e_{self.NX}_{self.NY}_{self.NZ}",
            input_names=["ex", "ey", "ez", "hx", "hy", "hz", "pexy", "pexz", "peyz", "peyx", "pezx", "pezy", "co",
                         "mx_", "my_", "mz_", "lut"],
            output_names=["ex_o", "ey_o", "ez_o", "pexy_o", "pexz_o", "peyz_o", "peyx_o", "pezx_o", "pezy_o"],
            header=consts, source=_E_SRC)

    def step(self, vs):
        mx = self.mx
        f = self.f
        shapes_h = [(self.N,)] * 3 + [p.shape for p in self.psi_h]
        out = self.kh(inputs=[*f, *self.psi_h, self.co_h],
                      grid=(self.N, 1, 1), threadgroup=(256, 1, 1),
                      output_shapes=shapes_h, output_dtypes=[mx.float32] * 9)
        f[3], f[4], f[5] = out[0], out[1], out[2]
        self.psi_h = list(out[3:])
        shapes_e = [(self.N,)] * 3 + [p.shape for p in self.psi_e]
        lut = mx.concatenate([self.lut_base, mx.array([vs], dtype=mx.float32)])
        out = self.ke(inputs=[*f, *self.psi_e, self.co_e, *self.mat_mx, lut],
                      grid=(self.N, 1, 1), threadgroup=(256, 1, 1),
                      output_shapes=shapes_e, output_dtypes=[mx.float32] * 9)
        f[0], f[1], f[2] = out[0], out[1], out[2]
        self.psi_e = list(out[3:])

    # ------------------------------------------------------------- run
    def run(self, f_lo, f_hi, freqs_dft, max_time=None, decay_db=-50.0, progress=None, cancel=None,
            max_wall=None):
        """Broadband run with a Gaussian-modulated sine covering [f_lo, f_hi].
        Records port voltage/current every step and DFTs of the NTFF box and
        copper planes at `freqs_dft`. Returns raw results (numpy)."""
        mx = self.mx
        sc, g = self.sc, self.sc.grid
        dt = self.dt
        fc = 0.5 * (f_lo + f_hi)
        bw = 0.5 * (f_hi - f_lo)
        tau = math.sqrt(math.log(10) * 2) / (math.pi * bw)      # -40 dB at band edges
        t0 = 4.5 * tau
        if max_time is None:
            max_time = t0 * 2 + 400 / fc
        nmax = int(max_time / dt)
        freqs_dft = np.asarray(freqs_dft, dtype=float)
        sample = max(1, int(1 / (16 * f_hi * dt)))              # DFT sampling interval (steps)

        # port gather indices
        pe = self.port_edges
        gather = [np.array([e[1] for e in pe if e[0] == a], dtype=np.int32) for a in range(3)]
        gidx = [mx.array(gg) for gg in gather]
        order = [[n for n, e in enumerate(pe) if e[0] == a] for a in range(3)]

        # DFT slices: NTFF box faces and copper planes
        planes = self._dft_planes()
        acc = {key: [mx.zeros(sl_shape, dtype=mx.complex64) for _ in freqs_dft] for key, (_, sl_shape, _) in planes.items()}
        n_dft = sum(int(np.prod(shp)) for (_, shp, _) in planes.values()) * len(freqs_dft)
        est = memory_estimate(self.NX, self.NY, self.NZ, n_dft)
        if est > self.mem_limit:
            raise ResourceError(f"Run needs about {est / 1024 ** 3:.1f} GB of GPU memory "
                                f"(limit {self.mem_limit / 1024 ** 3:.1f} GB); use fewer frequencies or a coarser mesh.")
        e_rows, vs_hist, pending = [], [], []
        t_start = time.perf_counter()
        peak_energy = 0.0
        check_every = 500
        w = 2 * np.pi * freqs_dft
        idle = 0.0
        n = 0
        for n in range(nmax):
            t_step = time.perf_counter()
            t = (n + 0.5) * dt
            vs = math.exp(-((t - t0) / tau) ** 2) * math.sin(2 * math.pi * fc * (t - t0))
            vs_hist.append(vs)
            self.step(vs)
            taken = [mx.take(self.f[a], gidx[a]) for a in range(3) if len(gather[a])]
            work = [*self.f, *self.psi_h, *self.psi_e, *taken]
            if n % sample == 0:
                tt = (n + 1) * dt
                ph = np.exp(-1j * w * tt) * sample * dt
                for key, (getter, _, _) in planes.items():
                    v = getter()
                    lst = acc[key]
                    for fi in range(len(freqs_dft)):
                        lst[fi] = lst[fi] + v * complex(ph[fi])
                work += [a for l in acc.values() for a in l]
            # evaluate every few steps; the port samples are part of the eval, so
            # the lazy graph never keeps old field arrays alive
            pending.append(taken)
            if len(pending) >= 8 or n % sample == 0:
                mx.eval(*work, *[a for tk in pending for a in tk])
                for tk in pending:
                    row = np.zeros(len(pe))
                    ti = 0
                    for a in range(3):
                        if len(gather[a]):
                            row[order[a]] = np.array(tk[ti])
                            ti += 1
                    e_rows.append(row)
                pending = []
            else:
                pass
            # duty cycle: leave the GPU idle part of the time
            busy = time.perf_counter() - t_step
            if self.gpu_share < 1.0:
                pause = busy * (1.0 / self.gpu_share - 1.0)
                idle += pause
                if idle > 0.02:
                    time.sleep(idle)
                    idle = 0.0
            if n % check_every == check_every - 1:
                if mx.get_active_memory() > self.mem_limit:
                    raise ResourceError("GPU memory limit exceeded; run stopped.")
                if max_wall and time.perf_counter() - t_start > max_wall:
                    raise ResourceError(f"Run exceeded the time limit of {max_wall:.0f} s.")
                energy = float(mx.sum(self.f[0] ** 2 + self.f[1] ** 2 + self.f[2] ** 2).item())
                peak_energy = max(peak_energy, energy)
                if progress:
                    progress(n + 1, nmax, 10 * math.log10(max(energy, 1e-300) / max(peak_energy, 1e-300)),
                             time.perf_counter() - t_start)
                if cancel and cancel():
                    raise RuntimeError("cancelled")
                if t > 2 * t0 and energy < peak_energy * 10 ** (decay_db / 10):
                    break
        if pending:
            mx.eval(*[a for tk in pending for a in tk])
            for tk in pending:
                row = np.zeros(len(pe))
                ti = 0
                for a in range(3):
                    if len(gather[a]):
                        row[order[a]] = np.array(tk[ti])
                        ti += 1
                e_rows.append(row)
        steps = n + 1
        e_t = np.array(e_rows)
        vs_t = np.array(vs_hist[:steps])
        out = {"dt": dt, "steps": steps, "e_port": e_t, "vs": vs_t, "freqs_dft": freqs_dft,
               "planes": {k: [np.array(a) for a in v] for k, v in acc.items()},
               "plane_info": {k: info for k, (_, _, info) in planes.items()},
               "time_s": time.perf_counter() - t_start, "cells": self.N}
        return out

    def _dft_planes(self):
        """Getters for field slices recorded in the frequency domain."""
        mx = self.mx
        NX, NY, NZ = self.NX, self.NY, self.NZ
        F = lambda c: self.f[c].reshape(NX, NY, NZ)
        planes = {}
        i0, i1, j0, j1, k0, k1 = self.sc.box
        # NTFF faces: tangential E on the face plane, tangential H averaged across it
        def face(axis, idx_):
            if axis == 0:
                e1, e2, h1, h2 = 1, 2, 4, 5           # Ey, Ez, Hy, Hz
                sl = lambda a: a[idx_, j0:j1 + 1, k0:k1 + 1]
                slm = lambda a: a[idx_ - 1, j0:j1 + 1, k0:k1 + 1]
            elif axis == 1:
                e1, e2, h1, h2 = 2, 0, 5, 3           # Ez, Ex, Hz, Hx
                sl = lambda a: a[i0:i1 + 1, idx_, k0:k1 + 1]
                slm = lambda a: a[i0:i1 + 1, idx_ - 1, k0:k1 + 1]
            else:
                e1, e2, h1, h2 = 0, 1, 3, 4           # Ex, Ey, Hx, Hy
                sl = lambda a: a[i0:i1 + 1, j0:j1 + 1, idx_]
                slm = lambda a: a[i0:i1 + 1, j0:j1 + 1, idx_ - 1]
            def get():
                return mx.stack([sl(F(e1)), sl(F(e2)), 0.5 * (sl(F(h1)) + slm(F(h1))), 0.5 * (sl(F(h2)) + slm(F(h2)))])
            shape = (4,) + tuple(get().shape[1:])
            return get, shape, {"axis": axis, "index": idx_}
        for axis, (a, b) in enumerate(((i0, i1), (j0, j1), (k0, k1))):
            planes[f"face{axis}lo"] = face(axis, a)
            planes[f"face{axis}hi"] = face(axis, b)
        for kp, name, _, _ in self.sc.copper_planes:
            def get(kp=kp):
                return mx.stack([F(3)[:, :, kp], F(3)[:, :, kp - 1], F(4)[:, :, kp], F(4)[:, :, kp - 1]])
            planes[f"cu_{name}"] = (get, (4, NX, NY), {"k": kp, "name": name})
        return planes
