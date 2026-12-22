"""Board-level FDTD set-up and post-processing.

A board is described by layers of 2D copper shapes (tracks with width and
round caps, polygons, rectangles), a substrate outline, vias and a lumped
port. `build_scene` rasterises it onto a graded Yee grid; `postprocess`
turns the raw FDTD records into impedance vs frequency, the far-field
pattern (near-to-far transform on a closed box), efficiency with dielectric
and copper loss, and the surface-current maps on every copper layer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import backend as be
from . import post
from .fdtd import C0, EPS0, ETA0, MU0, Grid, Port, Scene, graded_axis

SIGMA_CU = 5.8e7


# ----------------------------------------------------------------- shapes
@dataclass
class Shape:
    kind: str                     # "line" (polyline + width, round caps) | "poly"
    pts: np.ndarray               # (n, 2) metres
    width: float = 0.0
    hole: bool = False            # polygon subtracted from the layer (e.g. inset slots)


@dataclass
class Board:
    name: str
    eps_r: float
    tan_d: float
    h: float                                      # substrate thickness
    outline: list                                 # list of (n,2) polygons, even-odd fill
    layers: dict                                  # "top"/"bottom" -> [Shape]
    vias: list = field(default_factory=list)      # (x, y)
    port: dict = None                             # see build_scene
    copper_t: float = 35e-6
    sigma_cu: float = SIGMA_CU
    ground_facing: dict = field(default_factory=dict)   # layer -> fraction of current on one face


def _in_poly(px, py, poly):
    """Even-odd point-in-polygon for arrays of points."""
    inside = np.zeros(px.shape, dtype=bool)
    x, y = poly[:, 0], poly[:, 1]
    n = len(poly)
    for a in range(n):
        b = (a + 1) % n
        xa, ya, xb, yb = x[a], y[a], x[b], y[b]
        cond = (ya > py) != (yb > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = (xb - xa) * (py - ya) / (yb - ya) + xa
        inside ^= cond & (px < xi)
    return inside


def _near_line(px, py, pts, half_w):
    out = np.zeros(px.shape, dtype=bool)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        L2 = float(ab @ ab)
        if L2 == 0:
            d2 = (px - a[0]) ** 2 + (py - a[1]) ** 2
        else:
            t = np.clip(((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / L2, 0, 1)
            d2 = (px - a[0] - t * ab[0]) ** 2 + (py - a[1] - t * ab[1]) ** 2
        out |= d2 <= half_w ** 2
    return out


def layer_mask(shapes, px, py):
    m = np.zeros(px.shape, dtype=bool)
    for s in shapes:
        if s.hole:
            continue
        if s.kind == "line":
            m |= _near_line(px, py, s.pts, s.width / 2)
        else:
            m |= _in_poly(px, py, s.pts)
    for s in shapes:
        if s.hole:
            m &= ~_in_poly(px, py, s.pts)
    return m


def shapes_bbox(board):
    pts = []
    for shapes in board.layers.values():
        for s in shapes:
            pad = s.width / 2 if s.kind == "line" else 0
            pts.append(s.pts.min(axis=0) - pad)
            pts.append(s.pts.max(axis=0) + pad)
    for poly in board.outline:
        pts += [poly.min(axis=0), poly.max(axis=0)]
    pts = np.array(pts)
    return pts.min(axis=0), pts.max(axis=0)


# ----------------------------------------------------------------- scene
def _edge_lines(board, axis, cell):
    """Grid lines wanted along `axis` so that copper edges sit at a fixed place in their cell
    (thirds rule: last metal line cell/3 inside the edge, first free line 2 cell/3 outside).
    Without this every edge is rounded to the nearest cell and the resonance drifts with the mesh."""
    want = []
    for shapes in board.layers.values():
        for s in shapes:
            segs = [s.pts] if s.kind == "poly" else [np.array([a, b]) for a, b in zip(s.pts[:-1], s.pts[1:])]
            for q in segs:
                pad = s.width / 2 if s.kind == "line" else 0.0
                lo, hi = q[:, axis].min() - pad, q[:, axis].max() + pad
                inner = -1.0 if s.hole else 1.0            # metal lies outside a hole
                for e, side in ((lo, inner), (hi, -inner)):
                    want += [e + side * cell / 3, e - side * 2 * cell / 3]
    return want


def fitted_axis(want, soft, fine_lo, fine_hi, h, lo, hi, hmax):
    """Like graded_axis, but the fine region passes through the `want` lines (lines closer than
    h/2 are merged to their mean) and through the `soft` ones where there is room."""
    core = [fine_lo]
    group = []
    for v in sorted(v for v in want if fine_lo + h / 2 < v < fine_hi - h / 2) + [np.inf]:
        if group and v - group[0] > 0.5 * h:
            core.append(float(np.mean(group)))
            group = []
        group.append(v)
    core.append(fine_hi)
    merged = [core[0]]
    for v in core[1:]:
        if v - merged[-1] < 0.45 * h and len(merged) > 1:
            merged[-1] = 0.5 * (merged[-1] + v) if v != fine_hi else v
        else:
            merged.append(v)
    for v in soft:
        if fine_lo < v < fine_hi and np.min(np.abs(np.array(merged) - v)) > 0.5 * h:
            merged = sorted(merged + [v])
    out = [merged[0]]
    for a, b in zip(merged[:-1], merged[1:]):
        n = max(1, int(math.ceil((b - a) / (1.02 * h))))
        out += list(np.linspace(a, b, n + 1)[1:])
    outer = graded_axis(fine_lo, fine_hi, h, lo, hi, hmax)
    return np.concatenate([outer[outer < fine_lo - 1e-9], out, outer[outer > fine_hi + 1e-9]])


def build_scene(board: Board, f_lo, f_hi, cell=0.5e-3, npml=10, fit=False):
    """Rasterise the board. Bottom copper at z = 0, top copper at z = h.
    fit: place grid lines at the copper edges (rectilinear boards)."""
    (x0, y0), (x1, y1) = shapes_bbox(board)
    lam_max = C0 / f_lo
    lam_min = C0 / f_hi
    air = max(lam_max / 6, 0.03)
    hmax = lam_min / 12
    margin = 4 * cell
    x = graded_axis(x0 - margin, x1 + margin, cell, x0 - air - npml * hmax, x1 + air + npml * hmax, hmax)
    y = graded_axis(y0 - margin, y1 + margin, cell, y0 - air - npml * hmax, y1 + air + npml * hmax, hmax)
    if fit:
        soft = [sorted({round(float(v), 7) for poly in board.outline for v in poly[:, a]}) for a in (0, 1)]
        x = fitted_axis(_edge_lines(board, 0, cell), soft[0], x0 - margin, x1 + margin, cell,
                        x0 - air - npml * hmax, x1 + air + npml * hmax, hmax)
        y = fitted_axis(_edge_lines(board, 1, cell), soft[1], y0 - margin, y1 + margin, cell,
                        y0 - air - npml * hmax, y1 + air + npml * hmax, hmax)
    nsub = max(4, int(math.ceil(board.h / (0.45e-3))))
    dz = board.h / nsub
    zc = list(np.linspace(0, board.h, nsub + 1))
    zt, d = board.h, dz
    while zt < board.h + air + npml * hmax:
        d = min(d * 1.2, hmax)
        zt += d
        zc.append(zt)
    zb, d = 0.0, dz
    while zb > -air - npml * hmax:
        d = min(d * 1.2, hmax)
        zb -= d
        zc.insert(0, zb)
    z = np.array(zc)
    g = Grid(x, y, z)
    NX, NY, NZ = g.shape
    k_bot = int(np.argmin(np.abs(z)))
    k_top = int(np.argmin(np.abs(z - board.h)))

    # substrate cells
    xc = 0.5 * (x[:-1] + x[1:])
    yc = 0.5 * (y[:-1] + y[1:])
    XC, YC = np.meshgrid(xc, yc, indexing="ij")
    inside = np.zeros(XC.shape, dtype=bool)
    for poly in board.outline:
        inside ^= _in_poly(XC, YC, poly)
    eps = np.ones((NX - 1, NY - 1, NZ - 1))
    sig = np.zeros_like(eps)
    fc = 0.5 * (f_lo + f_hi)
    eps[:, :, k_bot:k_top][inside] = board.eps_r
    sig[:, :, k_bot:k_top][inside] = 2 * math.pi * fc * EPS0 * board.eps_r * board.tan_d

    # copper: tangential E edges on the layer planes
    pec = [np.zeros((NX, NY, NZ), dtype=bool) for _ in range(3)]
    ex_x, ex_y = np.meshgrid(xc, y, indexing="ij")          # Ex edge midpoints (i+1/2, j)
    ey_x, ey_y = np.meshgrid(x, yc, indexing="ij")          # Ey edge midpoints (i, j+1/2)
    planes = []
    masks = {}
    for name, kz in (("bottom", k_bot), ("top", k_top)):
        shapes = board.layers.get(name, [])
        if not shapes:
            continue
        mx_ = layer_mask(shapes, ex_x, ex_y)
        my_ = layer_mask(shapes, ey_x, ey_y)
        pec[0][:-1, :, kz] |= mx_
        pec[1][:, :-1, kz] |= my_
        planes.append((kz, name, mx_, my_))
        masks[name] = (mx_, my_)
    for vx, vy in board.vias:
        i, j = g.idx(0, vx), g.idx(1, vy)
        pec[2][i, j, k_bot:k_top] = True

    port = _port(board, g, k_bot, k_top, pec)
    # NTFF box: a few cells outside the board, inside the graded air region
    bi0 = g.idx(0, x0 - margin - 3 * cell); bi1 = g.idx(0, x1 + margin + 3 * cell)
    bj0 = g.idx(1, y0 - margin - 3 * cell); bj1 = g.idx(1, y1 + margin + 3 * cell)
    bk0 = g.idx(2, -6 * dz); bk1 = g.idx(2, board.h + 6 * dz)
    box = (bi0, bi1, bj0, bj1, bk0, bk1)
    sc = Scene(g, eps, sig, tuple(pec), port, planes, box)
    sc.k_bot, sc.k_top = k_bot, k_top
    return sc


def _port(board, g, k_bot, k_top, pec):
    """port dict: {"kind": "vertical", "at": (x, y), "r": 50}  probe through the
    substrate (bottom copper -> top copper), or
    {"kind": "planar", "layer": "top", "branches": [((xa, ya), (xb, yb)), ...], "r": 50}
    edges on a copper layer from a (signal) to b (ground); branches in parallel."""
    p = board.port
    if p["kind"] == "vertical":
        i, j = g.idx(0, p["at"][0]), g.idx(1, p["at"][1])
        n = k_top - k_bot
        for k in range(k_bot, k_top):
            pec[2][i, j, k] = False
        # chain from top (signal) down to ground: edges k_top-1 ... k_bot, sign -1
        return Port([(2, (i, j, k_top), n, -1)], [p["r"]], p["r"])
    kz = k_top if p["layer"] == "top" else k_bot
    branches, rb = [], []
    for (xa, ya), (xb, yb) in p["branches"]:
        if abs(xb - xa) >= abs(yb - ya):
            axis, ia, ib = 0, g.idx(0, xa), g.idx(0, xb)
            j = g.idx(1, 0.5 * (ya + yb))
            n = abs(ib - ia)
            sign = 1 if ib > ia else -1
            start = (ia, j, kz)
            for t in range(n):
                pec[0][min(ia, ib) + t, j, kz] = False
        else:
            axis, ja, jb = 1, g.idx(1, ya), g.idx(1, yb)
            i = g.idx(0, 0.5 * (xa + xb))
            n = abs(jb - ja)
            sign = 1 if jb > ja else -1
            start = (i, ja, kz)
            for t in range(n):
                pec[1][i, min(ja, jb) + t, kz] = False
        if n < 1:
            raise ValueError("Port gap is smaller than one grid cell.")
        branches.append((axis, start, n, sign))
        rb.append(p["r"] * len(p["branches"]))
    return Port(branches, rb, p["r"])


# ----------------------------------------------------------------- post-processing
def port_impedance(raw, solver, freqs):
    """Z(f) at the port from the recorded edge fields."""
    pe = solver.port_edges
    dt = raw["dt"]
    e_t = raw["e_port"]
    nb = max(e[3] for e in pe) + 1
    v_b = np.zeros((e_t.shape[0], nb))
    for n_, (axis, idx, dl, b, sign) in enumerate(pe):
        # chain runs from `start` (signal) towards `end` (ground) along sign*axis:
        # V(signal) - V(ground) = integral of E along the chain
        v_b[:, b] += e_t[:, n_] * dl * sign
    v = v_b.mean(axis=1)
    vs = raw["vs"]
    v_half = 0.5 * (v + np.concatenate([[0], v[:-1]]))
    r_b = np.array(solver.sc.port.r_branch)
    i_t = ((vs[:, None] - v_half[:, None] * np.ones((1, nb))) / r_b[None, :]).sum(axis=1)
    n = np.arange(len(v))
    out = []
    for f in freqs:
        w = 2 * np.pi * f
        V = np.sum(v * np.exp(-1j * w * (n + 1) * dt)) * dt
        I = np.sum(i_t * np.exp(-1j * w * (n + 0.5) * dt)) * dt
        out.append((V, I))
    vi = np.array(out)
    return vi[:, 0] / vi[:, 1], vi[:, 0], vi[:, 1]


def _face_sources(raw, solver, fi):
    """Equivalent surface currents (J, M) on the NTFF box at frequency index fi.
    Returns points (P,3) and weights (P,6) = [J dA, M dA]."""
    g = solver.sc.grid
    X, Y, Z = g.x, g.y, g.z
    i0, i1, j0, j1, k0, k1 = solver.sc.box
    # dual lengths on the face: end nodes sit on the box edges and get half a cell
    dual = lambda a: np.concatenate([[0.5 * (a[1] - a[0])], 0.5 * (a[2:] - a[:-2]), [0.5 * (a[-1] - a[-2])]])
    half = lambda a: 0.5 * (a[:-1] + a[1:])
    pts_all, w_all = [], []
    for axis in range(3):
        for side, sgn in (("lo", -1.0), ("hi", 1.0)):
            data = raw["planes"][f"face{axis}{side}"][fi]           # (4, n1, n2)
            # tangential axes (a1, a2) in cyclic order so that a1 x a2 = +axis
            a1, a2 = (axis + 1) % 3, (axis + 2) % 3
            rng = {0: (i0, i1), 1: (j0, j1), 2: (k0, k1)}
            idx_face = raw["plane_info"][f"face{axis}{side}"]["index"]
            coord = (X, Y, Z)
            c1 = coord[a1][rng[a1][0]:rng[a1][1] + 1]
            c2 = coord[a2][rng[a2][0]:rng[a2][1] + 1]
            d1 = np.diff(c1)
            d2 = np.diff(c2)
            du1 = dual(c1)
            du2 = dual(c2)
            pos_face = coord[axis][idx_face]
            # stored order: [E_a1, E_a2, H_a1, H_a2]
            if axis == 1:                       # stored as (x, z); cyclic order is (z, x)
                data = np.transpose(data, (0, 2, 1))
            ea1, ea2, ha1, ha2 = data
            # E_a1 and H_a2 live at (a1 half, a2 node); E_a2 and H_a1 at (a1 node, a2 half)
            A = ea1[:-1, :]; H2 = ha2[:-1, :]
            B = ea2[:, :-1]; H1 = ha1[:, :-1]
            p1h, p2n = np.meshgrid(half(c1), c2, indexing="ij")
            p1n, p2h = np.meshgrid(c1, half(c2), indexing="ij")
            area_a = (d1[:, None] * du2[None, :])
            area_b = (du1[:, None] * d2[None, :])
            for (P1, P2, area, comps) in ((p1h, p2n, area_a, "a"), (p1n, p2h, area_b, "b")):
                npts = P1.size
                pts = np.zeros((npts, 3))
                pts[:, axis] = pos_face
                pts[:, a1] = P1.ravel()
                pts[:, a2] = P2.ravel()
                w = np.zeros((npts, 6), dtype=complex)
                ar = area.ravel()
                # n = sgn * e_axis;  J = n x H,  M = -n x E
                # e_axis x e_a1 = e_a2 ; e_axis x e_a2 = -e_a1
                if comps == "a":
                    # H_a2 -> J_a1 = -sgn H_a2 ; E_a1 -> M_a2 = -sgn E_a1
                    w[:, a1] = -sgn * H2.ravel() * ar
                    w[:, 3 + a2] = -sgn * A.ravel() * ar
                else:
                    # H_a1 -> J_a2 = sgn H_a1 ; E_a2 -> M_a1 = sgn E_a2
                    w[:, a2] = sgn * H1.ravel() * ar
                    w[:, 3 + a1] = sgn * B.ravel() * ar
                pts_all.append(pts)
                w_all.append(w)
    return np.vstack(pts_all), np.vstack(w_all)


def _coarsen(pts, w, block):
    """Merge surface samples into blocks of size `block` (<< wavelength):
    weights add, position = mean of the merged samples."""
    key = np.floor((pts - pts.min(axis=0)) / block).astype(np.int64)
    key = key[:, 0] * 1_000_003 ** 2 + key[:, 1] * 1_000_003 + key[:, 2]
    uniq, inv = np.unique(key, return_inverse=True)
    inv = inv.ravel()
    wp = np.zeros((len(uniq), w.shape[1]), dtype=complex)
    np.add.at(wp, inv, w)
    pp = np.zeros((len(uniq), 3))
    np.add.at(pp, inv, pts)
    cnt = np.bincount(inv, minlength=len(uniq))[:, None]
    return pp / cnt, wp


def far_field(raw, solver, fi, theta, phi, backend="mlx"):
    f = raw["freqs_dft"][fi]
    k = 2 * np.pi * f / C0
    pts, w = _face_sources(raw, solver, fi)
    # faces are separate in the key because their normal coordinate differs
    pts, w = _coarsen(pts, w, C0 / f / 40)
    dirs = post.directions(theta, phi).reshape(-1, 3)
    centre = pts.mean(axis=0)
    nl = be.radiation_sum(dirs, pts - centre, w, k, be.resolve(backend))       # (D, 6)
    nl = nl.reshape(len(theta), len(phi), 6)
    e_th, e_ph = post.unit_vectors(theta, phi)
    N, L = nl[..., :3], nl[..., 3:]
    n_th, n_ph = np.sum(N * e_th, -1), np.sum(N * e_ph, -1)
    l_th, l_ph = np.sum(L * e_th, -1), np.sum(L * e_ph, -1)
    f_th = -(l_ph + ETA0 * n_th)
    f_ph = (l_th - ETA0 * n_ph)
    scale = k ** 2 / (32 * np.pi ** 2 * ETA0)                     # U = scale * (|f_th|^2 + |f_ph|^2)
    return f_th, f_ph, scale


def surface_currents(raw, solver, fi):
    """Surface current density on each copper plane (A/m, phasor), at the
    copper edge positions, plus per-layer conductor loss inputs."""
    g = solver.sc.grid
    out = {}
    for kz, name, mx_, my_ in solver.sc.copper_planes:
        hx_up, hx_dn, hy_up, hy_dn = raw["planes"][f"cu_{name}"][fi]
        jx = -(hy_up - hy_dn)            # at Ex edges (i+1/2, j)  shape (NX, NY); valid [:-1, :]
        jy = (hx_up - hx_dn)             # at Ey edges (i, j+1/2); valid [:, :-1]
        out[name] = {"jx": jx[:-1, :] * mx_, "jy": jy[:, :-1] * my_, "mask_x": mx_, "mask_y": my_, "k": kz}
    return out


def conductor_loss(currents, grid, f, board):
    rs = math.sqrt(math.pi * f * MU0 / board.sigma_cu)
    x, y = grid.x, grid.y
    dual = lambda a: np.concatenate([[a[1] - a[0]], 0.5 * (a[2:] - a[:-2]), [a[-1] - a[-2]]])
    ax = np.diff(x)[:, None] * dual(y)[None, :]
    ay = dual(x)[:, None] * np.diff(y)[None, :]
    total = 0.0
    for name, c in currents.items():
        frac = board.ground_facing.get(name, 0.5)
        # current split over two faces: share s on one, 1-s on the other
        factor = frac ** 2 + (1 - frac) ** 2
        total += 0.5 * rs * factor * (np.sum(np.abs(c["jx"]) ** 2 * ax) + np.sum(np.abs(c["jy"]) ** 2 * ay))
    return total


def current_map(currents, grid, max_cells=60000):
    """Per copper cell: centre, size and the complex current vector, for the UI."""
    x, y = grid.x, grid.y
    layers = []
    for name, c in currents.items():
        mx_, my_ = c["mask_x"], c["mask_y"]
        cell = (mx_[:, :-1] & mx_[:, 1:]) | (my_[:-1, :] & my_[1:, :])
        jx = 0.5 * (c["jx"][:, :-1] + c["jx"][:, 1:])
        jy = 0.5 * (c["jy"][:-1, :] + c["jy"][1:, :])
        ii, jj = np.nonzero(cell)
        step = 1
        while len(ii[::step]) > max_cells:
            step += 1
        sel = (ii % step == 0) & (jj % step == 0) if step > 1 else np.ones(len(ii), bool)
        ii, jj = ii[sel], jj[sel]
        layers.append({"name": name, "k": c["k"],
                       "cx": 0.5 * (x[ii] + x[ii + 1]), "cy": 0.5 * (y[jj] + y[jj + 1]),
                       "sx": (x[ii + 1] - x[ii]) * step, "sy": (y[jj + 1] - y[jj]) * step,
                       "jx": jx[ii, jj], "jy": jy[ii, jj]})
    return layers
