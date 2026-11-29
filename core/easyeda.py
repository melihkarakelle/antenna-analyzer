"""EasyEDA (Standard) PCB import for printed wire-type antennas.

Reads the JSON that EasyEDA Standard exports ("Save as… / Download JSON"),
turns copper tracks, arcs and strip-shaped copper areas on the top and bottom
layers into a flat network of strips, joins strips that touch on the same
layer and strips tied together by vias, and finds the RF connector feed:

* the connector is the footprint with one single-layer pad (signal) and
  multi-layer pads (ground);
* the signal trace is followed from the pad; while it runs over copper on the
  other layer it is a microstrip feed line (handled as a transmission line,
  not as radiating wires);
* where it leaves that copper is the antenna port: a gap between the rest of
  the trace and the strip underneath.

Coordinates: EasyEDA units are 10 mil. The board is mapped to the analyzer's
frame with PCB "up" -> +X, PCB "right" -> -Y, top side facing +Z, all copper
flattened into z = 0 (substrate thickness is small against the wavelength).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

import numpy as np

UNIT = 0.254e-3                 # 10 mil in metres
TOP, BOTTOM, MULTI, OUTLINE = "1", "2", "11", "10"
LAYER_NAME = {TOP: "top", BOTTOM: "bottom"}


class ImportErrorPCB(ValueError):
    pass


@dataclass(eq=False)
class Strip:
    layer: str
    pts: np.ndarray             # (n, 2) EasyEDA units
    width: float                # EasyEDA units
    kind: str                   # track | arc | area
    net: str = ""
    breaks: list = field(default_factory=list)   # arclength positions of junction nodes

    def length(self):
        return float(np.sum(np.linalg.norm(np.diff(self.pts, axis=0), axis=1)))


# ----------------------------------------------------------------- parsing
_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


def _arc_points(path, max_step_deg=12.0):
    """SVG 'M x y A rx ry rot large sweep x y' -> polyline (EasyEDA y is down)."""
    nums = [float(v) for v in _NUM.findall(path)]
    if len(nums) < 9:
        return None
    x1, y1, rx, ry, _rot, large, sweep, x2, y2 = nums[:9]
    r = 0.5 * (rx + ry)
    dx, dy = (x2 - x1) / 2, (y2 - y1) / 2
    d2 = dx * dx + dy * dy
    if d2 == 0:
        return None
    r = max(r, math.sqrt(d2))
    h = math.sqrt(max(r * r - d2, 0.0))
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    nx, ny = -dy / math.sqrt(d2), dx / math.sqrt(d2)
    sign = 1 if int(large) != int(sweep) else -1
    cx, cy = mx + sign * h * nx, my + sign * h * ny
    a1 = math.atan2(y1 - cy, x1 - cx)
    a2 = math.atan2(y2 - cy, x2 - cx)
    da = a2 - a1
    if int(sweep):              # positive angle direction (clockwise on screen)
        while da <= 0:
            da += 2 * math.pi
    else:
        while da >= 0:
            da -= 2 * math.pi
    n = max(2, int(math.ceil(abs(math.degrees(da)) / max_step_deg)))
    a = a1 + da * np.linspace(0, 1, n + 1)
    pts = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)
    pts[0], pts[-1] = (x1, y1), (x2, y2)
    return pts


def _polygon(path):
    nums = [float(v) for v in _NUM.findall(path)]
    return np.array(nums[: len(nums) // 2 * 2]).reshape(-1, 2)


def _area_to_strip(poly):
    """Elongated, roughly rectangular copper area -> centre line + width."""
    p = poly
    if len(p) > 1 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    c = p.mean(axis=0)
    u, s, vt = np.linalg.svd(p - c)
    axis = vt[0]
    perp = np.array([-axis[1], axis[0]])
    along = (p - c) @ axis
    across = (p - c) @ perp
    length, width = along.max() - along.min(), across.max() - across.min()
    area = 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))
    if width <= 0 or length / width < 3 or area < 0.8 * length * width:
        return None
    mid = c + perp * 0.5 * (across.max() + across.min())
    return np.array([mid + axis * along.min(), mid + axis * along.max()]), width


def parse(text):
    try:
        d = json.loads(text)
    except Exception as exc:
        raise ImportErrorPCB(f"Not a JSON file: {exc}")
    if not isinstance(d, dict) or "shape" not in d:
        raise ImportErrorPCB("Not an EasyEDA Standard PCB file (no 'shape' list). "
                             "In EasyEDA Standard use Document → Export → EasyEDA Source (JSON).")
    strips, vias, pads, outline, skipped = [], [], [], [], []
    for sh in d["shape"]:
        f = sh.split("~")
        kind = f[0]
        if kind == "TRACK":
            w, layer, net = float(f[1]), f[2], f[3]
            pts = np.array([float(v) for v in f[4].split()]).reshape(-1, 2)
            if layer in (TOP, BOTTOM):
                strips.append(Strip(layer, pts, w, "track", net))
            elif layer == OUTLINE:
                outline.append(pts)
        elif kind == "ARC":
            w, layer, net = float(f[1]), f[2], f[3]
            pts = _arc_points(f[4])
            if pts is None:
                continue
            if layer in (TOP, BOTTOM):
                strips.append(Strip(layer, pts, w, "arc", net))
            elif layer == OUTLINE:
                outline.append(pts)
        elif kind == "COPPERAREA":
            layer = f[2]
            if layer not in (TOP, BOTTOM):
                continue
            res = _area_to_strip(_polygon(f[4]))
            if res is None:
                skipped.append("copper area that is not a strip")
                continue
            strips.append(Strip(layer, res[0], res[1], "area", f[3]))
        elif kind == "VIA":
            vias.append(np.array([float(f[1]), float(f[2])]))
        elif kind == "LIB":
            parts = sh.split("#@$")
            name = ""
            m = re.search(r"package`([^`]*)`", parts[0])
            if m:
                name = m.group(1)
            for p in parts[1:]:
                g = p.split("~")
                if g[0] == "PAD":
                    corners = _polygon(g[10]) if len(g) > 10 and g[10] else None
                    pads.append({"lib": name, "x": float(g[2]), "y": float(g[3]), "w": float(g[4]),
                                 "h": float(g[5]), "layer": g[6], "number": g[8], "corners": corners})
                elif g[0] == "TRACK" and g[2] in (TOP, BOTTOM):
                    pts = np.array([float(v) for v in g[4].split()]).reshape(-1, 2)
                    strips.append(Strip(g[2], pts, float(g[1]), "track", g[3]))
        elif kind == "SOLIDREGION":
            skipped.append("solid region")
    if not strips:
        raise ImportErrorPCB("No copper tracks found on the top or bottom layer.")
    return {"strips": strips, "vias": vias, "pads": pads, "outline": outline, "skipped": skipped}


# ----------------------------------------------------------------- geometry helpers
def _project(pts, q):
    """Closest point on polyline `pts` to q -> (distance, arclength, point)."""
    best = (math.inf, 0.0, None)
    s0 = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        L = float(np.hypot(*ab))
        t = 0.0 if L == 0 else float(np.clip((q - a) @ ab / (L * L), 0, 1))
        p = a + t * ab
        dist = float(np.hypot(*(q - p)))
        if dist < best[0]:
            best = (dist, s0 + t * L, p)
        s0 += L
    return best


def _point_at(pts, s):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    s = float(np.clip(s, 0, cum[-1]))
    i = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg) - 1)
    t = 0 if seg[i] == 0 else (s - cum[i]) / seg[i]
    return pts[i] + t * (pts[i + 1] - pts[i])


def _sub_polyline(pts, s0, s1):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    inner = [pts[i] for i in range(len(pts)) if s0 < cum[i] < s1]
    return np.array([_point_at(pts, s0)] + inner + [_point_at(pts, s1)])


def _dedupe(strips, tol):
    """Drop strips lying inside a longer strip on the same layer (e.g. a track
    drawn on top of a copper area); the survivor takes the larger width."""
    keep = list(strips)
    changed = True
    while changed:
        changed = False
        for a in keep:
            for b in keep:
                if a is b or a.layer != b.layer or a.length() > b.length() + a.width:
                    continue
                if all(_project(b.pts, p)[0] <= b.width / 2 + tol for p in a.pts):
                    b.width = max(a.width, b.width)
                    keep.remove(a)
                    changed = True
                    break
            if changed:
                break
    return keep


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


# ----------------------------------------------------------------- network
def build(text, seg_len_m=3e-3):
    """Parse and build the antenna network. Returns a dict with strips in
    metres (analyzer frame), feed information and display geometry."""
    data = parse(text)
    tol = 0.2e-3 / UNIT                                    # 0.2 mm in EasyEDA units
    strips = _dedupe(data["strips"], tol)
    warnings = sorted(set(f"Skipped {s}." for s in data["skipped"]))

    # --- connector and feed path
    sig = [p for p in data["pads"] if p["layer"] in (TOP, BOTTOM)]
    gnd = [p for p in data["pads"] if p["layer"] == MULTI]
    libs = {p["lib"] for p in sig if any(g["lib"] == p["lib"] for g in gnd)}
    sig = [p for p in sig if p["lib"] in libs]
    if not sig:
        raise ImportErrorPCB("No RF connector found (a footprint with one single-layer signal pad "
                             "and multi-layer ground pads).")
    if len(sig) > 1:
        warnings.append(f"{len(sig)} possible connector pads; the first one is used as the feed.")
    pad = sig[0]
    feed_layer = pad["layer"]
    other = BOTTOM if feed_layer == TOP else TOP
    pc = np.array([pad["x"], pad["y"]])

    def in_pad(q, margin):
        return abs(q[0] - pad["x"]) <= pad["w"] / 2 + margin and abs(q[1] - pad["y"]) <= pad["h"] / 2 + margin

    starts = [s for s in strips if s.layer == feed_layer and any(in_pad(p, s.width / 2) for p in s.pts)]
    if not starts:
        raise ImportErrorPCB("No trace connects to the connector's signal pad.")
    first = starts[0]
    if not in_pad(first.pts[0], first.width / 2):
        first.pts = first.pts[::-1].copy()
    # pad outer end = reference plane (pad end farthest from the trace)
    axis = np.array([0.0, 1.0]) if pad["h"] >= pad["w"] else np.array([1.0, 0.0])
    half = max(pad["h"], pad["w"]) / 2
    ends = [pc + axis * half, pc - axis * half]
    ref = max(ends, key=lambda e: np.hypot(*(e - first.pts[-1])))

    # follow the chain of strips connected end to end
    path, chain = [ref, *first.pts], [first]
    cur = first
    while True:
        tail = cur.pts[-1]
        nxt = None
        for s in strips:
            if s in chain or s.layer != feed_layer:
                continue
            if np.hypot(*(s.pts[0] - tail)) <= tol + s.width / 2:
                nxt = s
                break
            if np.hypot(*(s.pts[-1] - tail)) <= tol + s.width / 2:
                s.pts = s.pts[::-1].copy()
                nxt = s
                break
        if nxt is None:
            break
        chain.append(nxt)
        path.extend(nxt.pts[1:])
        cur = nxt
    path = np.array(path)
    ground_strips = [s for s in strips if s.layer == other]
    step = 0.05e-3 / UNIT
    total = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    samples = np.arange(0, total, step)

    def over_ground(q, wt):
        best = None
        for g in ground_strips:
            dist, s_g, p_g = _project(g.pts, q)
            if dist <= max(g.width / 2 - wt / 2, 0) + 1e-3 / UNIT * 0.05:
                if best is None or dist < best[0]:
                    best = (dist, g, s_g, p_g)
        return best

    wt = first.width
    seen, port_s, port_g = False, None, None
    for s_ in samples:
        q = _point_at(path, s_)
        og = over_ground(q, wt)
        if og:
            seen, port_s, port_g = True, s_, og
        elif seen:
            break
    if not seen:
        raise ImportErrorPCB("The feed trace never runs over copper on the other layer, so the "
                             "antenna port could not be located (only microstrip-fed designs are "
                             "supported).")
    _, g_strip, _, _ = port_g
    q_port = _point_at(path, port_s)
    tl_len = port_s * UNIT
    tl_pts = _sub_polyline(path, 0, port_s)
    # gather ground-strip widths along the line for the microstrip model
    w_gnd = []
    for s_ in np.linspace(0, port_s, 25):
        og = over_ground(_point_at(path, s_), wt)
        if og:
            w_gnd.append(og[1].width)
    w_gnd = float(np.median(w_gnd)) if w_gnd else g_strip.width

    # cut the chain at the port: drop the transmission-line part
    acc = float(np.hypot(*(first.pts[0] - ref)))
    for s in chain:
        L = s.length()
        if acc + L <= port_s + 1e-9:
            strips.remove(s)
        else:
            cut = max(port_s - acc, 0.0)
            s.pts = _sub_polyline(s.pts, cut, L)
            dist, s_g, p_g = _project(g_strip.pts, s.pts[0])
            s.pts[0] = p_g                                   # start on the ground strip
            port_strip = s
            break
        acc += L
    else:
        raise ImportErrorPCB("The feed trace ends before leaving the ground strip; nothing to feed.")

    # --- connectivity: same-layer touches and vias
    # every attachment point is keyed by (strip, arclength) so that several
    # hits on the same spot of the same strip are one node
    uf = _UF()
    attach = {}                                           # key -> (strip idx, s, point, interior)
    lengths = [st.length() for st in strips]

    def key(si, s_):
        L = lengths[si]
        s_ = 0.0 if s_ < tol else (L if s_ > L - tol else s_)
        k = ("pt", si, round(s_, 2))
        if k not in attach:
            attach[k] = (si, s_, _point_at(strips[si].pts, s_), 0.0 < s_ < L)
        return k

    idx = {id(st): i for i, st in enumerate(strips)}
    for i, a in enumerate(strips):
        for end in (0, -1):
            e = a.pts[end]
            ka = key(i, 0.0 if end == 0 else lengths[i])
            for j, b in enumerate(strips):
                if i == j or a.layer != b.layer:
                    continue
                dist, s_b, p_b = _project(b.pts, e)
                if dist <= b.width / 2 + tol:
                    uf.union(ka, key(j, s_b))
    gi = idx[id(g_strip)]
    dist, s_g, p_g = _project(g_strip.pts, port_strip.pts[0])
    port_key = key(gi, s_g)
    uf.union(port_key, key(idx[id(port_strip)], 0.0))
    for v in data["vias"]:
        members = []
        for j, b in enumerate(strips):
            dist, s_b, p_b = _project(b.pts, v)
            if dist <= b.width / 2 + tol:
                members.append(key(j, s_b))
        if len({strips[attach[m][0]].layer for m in members}) == 2:   # a via joins both layers
            for m in members[1:]:
                uf.union(members[0], m)

    groups = {}
    for k_ in attach:
        groups.setdefault(uf.find(k_), []).append(k_)
    # group position: an interior (through) point wins, else the mean
    node_pos = {}
    for root, keys in groups.items():
        inter = [attach[kk][2] for kk in keys if attach[kk][3]]
        node_pos[root] = inter[0] if inter else np.mean([attach[kk][2] for kk in keys], axis=0)

    # breakpoints per strip: one per group (the hit closest to the node)
    per = {i: [] for i in range(len(strips))}
    for root, keys in groups.items():
        if len(keys) < 2:
            continue
        best = {}
        for kk in keys:
            si, s_, p, _ = attach[kk]
            d = float(np.hypot(*(p - node_pos[root])))
            if si not in best or d < best[si][0]:
                best[si] = (d, s_)
        if len(best) < 2:
            continue
        for si, (_, s_) in best.items():
            per[si].append((s_, root))

    connected_ends = set()
    for i in per:
        for s_, _ in per[i]:
            if s_ <= tol:
                connected_ends.add((i, 0))
            if s_ >= lengths[i] - tol:
                connected_ends.add((i, -1))

    # --- coordinate frame
    allp = np.vstack([s.pts for s in strips])
    centre = 0.5 * (allp.min(axis=0) + allp.max(axis=0))

    def to_m(p):
        p = np.atleast_2d(p)
        return np.stack([-(p[:, 1] - centre[1]) * UNIT, -(p[:, 0] - centre[0]) * UNIT,
                         np.zeros(len(p))], axis=1)

    out = []
    for i, s in enumerate(strips):
        L = lengths[i]
        bps = {}
        for s_, root in per[i]:
            bps[round(s_, 6)] = root
        pts = s.pts.copy()
        # free track ends: copper extends half a width beyond the centre line
        ext = [0.0, 0.0]
        if s.kind == "track":
            for end, sgn in ((0, -1), (-1, 1)):
                if (i, end) not in connected_ends and not (s is port_strip and end == 0):
                    ext[0 if end == 0 else 1] = s.width / 2
        nodes = sorted(set([0.0, L] + list(bps.keys())))
        forced = []
        for s_ in nodes:
            p = _point_at(pts, s_)
            root = bps.get(round(s_, 6))
            if root is not None:
                p = node_pos[root]
            forced.append((s_, p))
        # mesh between forced nodes
        seg_units = seg_len_m / UNIT
        mesh = [forced[0][1]]
        for (sa, pa), (sb, pb) in zip(forced[:-1], forced[1:]):
            n = max(1, int(round((sb - sa) / seg_units)))
            for t in range(1, n):
                mesh.append(_point_at(pts, sa + (sb - sa) * t / n))
            mesh.append(pb)
        mesh = np.array(mesh)
        if ext[0]:
            d = mesh[0] - mesh[1]
            mesh[0] = mesh[0] + d / np.hypot(*d) * ext[0]
        if ext[1]:
            d = mesh[-1] - mesh[-2]
            mesh[-1] = mesh[-1] + d / np.hypot(*d) * ext[1]
        keepm = [mesh[0]]
        for p in mesh[1:]:
            if np.hypot(*(p - keepm[-1])) > 1e-3:
                keepm.append(p)
        if len(keepm) < 2:
            continue
        if len(keepm) == 2:                                # MoM needs >= 2 segments
            keepm = [keepm[0], 0.5 * (keepm[0] + keepm[1]), keepm[1]]
        role = {"track": "Track", "arc": "Arc", "area": "Copper area"}[s.kind]
        out.append({"pts": to_m(np.array(keepm)), "width": s.width * UNIT, "layer": LAYER_NAME[s.layer],
                    "role": f"{role} ({LAYER_NAME[s.layer]})", "is_port": s is port_strip,
                    "strip": s})

    port_index = next(i for i, o in enumerate(out) if o["is_port"])
    outline = [to_m(o) for o in data["outline"]]
    return {
        "wires": out, "port_wire": port_index,
        "feed_line": {"length": tl_len, "w_top": wt * UNIT, "w_gnd": w_gnd * UNIT, "pts": to_m(tl_pts)},
        "connector": {"name": pad["lib"], "pos": to_m(pc)[0]},
        "outline": outline, "warnings": warnings,
        "port_point": to_m(q_port)[0],
    }


def guess_freq_mhz(text):
    """Frequency written on the board (silkscreen text like '868-915MHz')."""
    try:
        shapes = json.loads(text).get("shape", [])
    except Exception:
        return None
    pat = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:-\s*\d+(?:[.,]\d+)?\s*)?(MHZ|GHZ)", re.I)
    for sh in shapes:
        f = sh.split("~")
        if f[0] == "TEXT" and len(f) > 10:
            m = pat.search(f[10])
            if m:
                v = float(m.group(1).replace(",", "."))
                return v * 1000 if m.group(2).upper() == "GHZ" else v
    return None


def coupled_pairs(wires, max_gap_factor=3.0, min_overlap=3e-3):
    """Pairs of parallel strips on the same layer close enough for their
    dielectric coupling to matter: (i, j, centre spacing, edge gap)."""
    pairs = []
    for i, a in enumerate(wires):
        for j in range(i + 1, len(wires)):
            b = wires[j]
            if a["layer"] != b["layer"]:
                continue
            pa, pb = a["pts"][:, :2], b["pts"][:, :2]
            best = None
            for p1, p2 in zip(pa[:-1], pa[1:]):
                t = p2 - p1
                L = np.hypot(*t)
                if L == 0:
                    continue
                t = t / L
                for q1, q2 in zip(pb[:-1], pb[1:]):
                    tq = q2 - q1
                    Lq = np.hypot(*tq)
                    if Lq == 0 or abs(t @ tq / Lq) < 0.97:
                        continue
                    m = 0.5 * (q1 + q2) - p1
                    lat = abs(t[0] * m[1] - t[1] * m[0])
                    u0, u1 = (q1 - p1) @ t, (q2 - p1) @ t
                    ov = min(L, max(u0, u1)) - max(0, min(u0, u1))
                    if ov <= 0:
                        continue
                    gap = lat - (a["width"] + b["width"]) / 2
                    if gap <= 0 or gap > max_gap_factor * max(a["width"], b["width"]):
                        continue
                    if best is None:
                        best = [lat, gap, 0.0]
                    best[2] += ov
            if best and best[2] >= min_overlap:
                pairs.append((i, j, best[0], best[1]))
    return pairs
