"""Board descriptions for the full-wave (FDTD) analysis.

* `board_from_easyeda`: every copper primitive of an EasyEDA Standard PCB
  (tracks, arcs, copper areas, pads, vias) on its real layer, the board
  outline with cut-outs as the substrate, and the RF connector as the port.
* `board_patch2x2`: the 2x2 inset-fed patch array with the 180 degree phase
  shifter, traced from the drawing (dimensions in mm, see notes).
"""
from __future__ import annotations

import json
import math

import numpy as np

from . import easyeda as ez
from .fdtd_scene import Board, Shape

U = ez.UNIT


# ----------------------------------------------------------------- EasyEDA
def _loops(segments, tol):
    """Chain open polylines into closed loops (board outline)."""
    segs = [np.asarray(s, dtype=float) for s in segments if len(s) >= 2]
    loops = []
    while segs:
        cur = segs.pop(0)
        changed = True
        while changed and np.hypot(*(cur[0] - cur[-1])) > tol:
            changed = False
            for n, s in enumerate(segs):
                if np.hypot(*(s[0] - cur[-1])) <= tol:
                    cur = np.vstack([cur, s[1:]]); segs.pop(n); changed = True; break
                if np.hypot(*(s[-1] - cur[-1])) <= tol:
                    cur = np.vstack([cur, s[::-1][1:]]); segs.pop(n); changed = True; break
        if np.hypot(*(cur[0] - cur[-1])) <= tol and len(cur) >= 4:
            loops.append(cur)
    return loops


def board_from_easyeda(text, eps_r=4.4, tan_d=0.02, h=1.6e-3, copper_t=35e-6):
    d = json.loads(text)
    data = ez.parse(text)
    allp = np.vstack([s.pts for s in data["strips"]])
    centre = 0.5 * (allp.min(axis=0) + allp.max(axis=0))

    def to_m(p):
        p = np.atleast_2d(np.asarray(p, dtype=float))
        return np.stack([-(p[:, 1] - centre[1]) * U, -(p[:, 0] - centre[0]) * U], axis=1)

    layers = {"top": [], "bottom": []}
    name_of = {ez.TOP: "top", ez.BOTTOM: "bottom"}
    for sh in d["shape"]:
        f = sh.split("~")
        kind = f[0]
        if kind == "TRACK" and f[2] in name_of:
            pts = np.array([float(v) for v in f[4].split()]).reshape(-1, 2)
            layers[name_of[f[2]]].append(Shape("line", to_m(pts), float(f[1]) * U))
        elif kind == "ARC" and f[2] in name_of:
            pts = ez._arc_points(f[4], 6.0)
            if pts is not None:
                layers[name_of[f[2]]].append(Shape("line", to_m(pts), float(f[1]) * U))
        elif kind == "COPPERAREA" and f[2] in name_of:
            poly = ez._polygon(f[4])
            if len(poly) >= 3:
                layers[name_of[f[2]]].append(Shape("poly", to_m(poly)))
    pads = data["pads"]
    for p in pads:
        if p["corners"] is None or len(p["corners"]) < 3:
            continue
        poly = to_m(p["corners"])
        if p["layer"] in name_of:
            layers[name_of[p["layer"]]].append(Shape("poly", poly))
        elif p["layer"] == ez.MULTI:
            layers["top"].append(Shape("poly", poly))
            layers["bottom"].append(Shape("poly", poly))
    vias = []
    for sh in d["shape"]:
        f = sh.split("~")
        if f[0] == "VIA":
            c = to_m([float(f[1]), float(f[2])])[0]
            r = float(f[3]) * U / 2
            ang = np.linspace(0, 2 * np.pi, 13)[:-1]
            ring = np.stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)], axis=1)
            layers["top"].append(Shape("poly", ring))
            layers["bottom"].append(Shape("poly", ring))
            vias.append(tuple(c))

    # board outline (even-odd: cut-outs are holes in the substrate)
    loops = _loops(data["outline"], 2.0)
    outline = [to_m(l) for l in loops]
    notes = []
    if not outline:
        (x0, y0), (x1, y1) = allp.min(axis=0), allp.max(axis=0)
        outline = [to_m(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))]
        notes.append("Board outline not closed; the substrate is the copper bounding box.")

    # connector port: signal pad -> each ground pad of the same footprint
    sig = [p for p in pads if p["layer"] in name_of]
    gnd = [p for p in pads if p["layer"] == ez.MULTI and sig and p["lib"] == sig[0]["lib"]]
    if not sig or not gnd:
        raise ez.ImportErrorPCB("No RF connector (signal pad + ground pads) found for the port.")
    sp = sig[0]
    branches = []
    vertical = sp["h"] >= sp["w"]
    for gp in gnd:
        if vertical:                       # pads side by side in x, port edges along x
            y_port = sp["y"] + (sp["h"] / 2 - sp["h"] / 4) * (1 if sp["y"] < np.mean(allp[:, 1]) * 0 + sp["y"] + 1 else 1)
            # place the port row near the pad end at the board edge
            y_edge = max(sp["y"] - sp["h"] / 2, sp["y"] + sp["h"] / 2, key=lambda v: abs(v - centre[1]))
            y_port = y_edge - np.sign(y_edge - sp["y"]) * min(sp["h"] / 4, 1.0e-3 / U)
            xa = sp["x"] + np.sign(gp["x"] - sp["x"]) * sp["w"] / 2
            xb = gp["x"] - np.sign(gp["x"] - sp["x"]) * gp["w"] / 2
            a, b = to_m([xa, y_port])[0], to_m([xb, y_port])[0]
        else:
            x_edge = max(sp["x"] - sp["w"] / 2, sp["x"] + sp["w"] / 2, key=lambda v: abs(v - centre[0]))
            x_port = x_edge - np.sign(x_edge - sp["x"]) * min(sp["w"] / 4, 1.0e-3 / U)
            ya = sp["y"] + np.sign(gp["y"] - sp["y"]) * sp["h"] / 2
            yb = gp["y"] - np.sign(gp["y"] - sp["y"]) * gp["h"] / 2
            a, b = to_m([x_port, ya])[0], to_m([x_port, yb])[0]
        branches.append((tuple(a), tuple(b)))
    port = {"kind": "planar", "layer": name_of[sp["layer"]], "branches": branches, "r": 50.0,
            "pos": tuple(to_m([sp["x"], sp["y"]])[0])}
    board = Board("PCB", eps_r, tan_d, h, outline, layers, vias, port, copper_t,
                  ground_facing={"top": 0.5, "bottom": 0.5})
    board.notes = notes + [
        f"Connector '{sp['lib']}': 50 Ω port from the signal pad to its {len(gnd)} ground pads "
        "(in parallel) at the board edge; connector body and cable not modelled."]
    return board


# ----------------------------------------------------------------- 2x2 patch array
def board_patch2x2(eps_r=4.4, tan_d=0.02, h=1.6e-3, copper_t=35e-6, w50=1.6e-3, w70=0.9e-3,
                   inset=5.0e-3, slot=0.8e-3):
    """2x2 inset-fed patches with corporate feed and 180 degree phase shifter,
    traced from the drawing (1 px ~ 0.23 mm). Origin at the array centre,
    x to the right, y up (as drawn), copper on top, full ground on the bottom."""
    mm = 1e-3
    L, W = 16.7 * mm, 19.0 * mm              # L along x (feed direction), W along y
    pitch = 25.0 * mm
    top = []
    for sx in (-1, 1):
        for sy in (1, -1):
            cx, cy = sx * pitch / 2, sy * pitch / 2
            x0, x1, y0, y1 = cx - L / 2, cx + L / 2, cy - W / 2, cy + W / 2
            top.append(Shape("poly", np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])))
            edge = x0 if sx < 0 else x1                  # left patches fed from the left
            xin = edge - sx * inset
            for side in (1, -1):
                ya, yb = cy + side * w50 / 2, cy + side * (w50 / 2 + slot)
                top.append(Shape("poly", np.array([[min(edge, xin), min(ya, yb)], [max(edge, xin), min(ya, yb)],
                                                   [max(edge, xin), max(ya, yb)], [min(edge, xin), max(ya, yb)]]),
                                 hole=True))
    xl, xr = -25.8 * mm, 26.3 * mm                       # vertical 70.7 ohm lines
    yb_, yr_ = -27.7 * mm, -40.1 * mm                    # bottom runs (left / right branch)
    line = lambda pts, w: Shape("line", np.array(pts) * mm, w)
    xin_l = -pitch / 2 - L / 2 + inset
    xin_r = pitch / 2 + L / 2 - inset
    top += [
        # left column: stubs into the insets, 70.7 ohm vertical line
        Shape("line", np.array([[xl, pitch / 2], [xin_l, pitch / 2]]), w50),
        Shape("line", np.array([[xl, -pitch / 2], [xin_l, -pitch / 2]]), w50),
        Shape("line", np.array([[xl, pitch / 2], [xl, -pitch / 2]]), w70),
        # right column
        Shape("line", np.array([[xr, pitch / 2], [xin_r, pitch / 2]]), w50),
        Shape("line", np.array([[xr, -pitch / 2], [xin_r, -pitch / 2]]), w50),
        Shape("line", np.array([[xr, pitch / 2], [xr, -pitch / 2]]), w70),
        # left 50 ohm branch (54.2 mm) and quarter-wave 70.7 ohm section to the port tee
        line([[-25.8, 0], [-30.7, 0], [-30.7, -27.7], [-9.1, -27.7]], w50),
        line([[-9.1, -27.7], [0, -27.7]], w70),
        # right branch: 70.7 ohm section, then the longer 50 ohm path (75.3 mm, +180 deg)
        line([[0, -27.7], [11.9, -27.7]], w70),
        line([[11.9, -27.7], [11.9, -40.1], [30.5, -40.1], [30.5, 0], [26.3, 0]], w50),
        # port stub
        line([[0, -27.7], [0, -32.3]], w50),
    ]
    bx0, bx1, by0, by1 = -50.5 * mm, 50.9 * mm, -44.7 * mm, 28.1 * mm
    rect = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]])
    port = {"kind": "vertical", "at": (0.0, -32.0 * mm), "r": 50.0, "pos": (0.0, -32.0 * mm)}
    board = Board("Patch 2x2", eps_r, tan_d, h, [rect], {"top": top, "bottom": [Shape("poly", rect)]},
                  [], port, copper_t, ground_facing={"top": 0.9, "bottom": 1.0})
    board.notes = [
        "Geometry traced from the drawing: patches 16.7 × 19 mm on a 25 mm pitch, 50 Ω lines "
        f"{w50 * 1e3:.1f} mm, 70.7 Ω lines {w70 * 1e3:.1f} mm wide, left feed path 54.2 mm and right "
        "75.3 mm (180° phase shifter). Inset depth "
        f"{inset * 1e3:.1f} mm and slot width {slot * 1e3:.1f} mm are estimated from the picture.",
        "Port: 50 Ω coaxial probe through the substrate at the end of the port stub; board "
        "101 × 73 mm with a full ground plane on the bottom.",
    ]
    return board


# ----------------------------------------------------------------- printed dipole (edge SMA)
SMA_EDGE = {"sig_w": 1.27, "pad_y0": 0.5, "sig_y1": 3.7, "gnd_w": 1.35, "gnd_y1": 4.2,
            "gnd_dx": 2.825}   # mm: KiCad SMA_Samtec_SMA-J-P-H-ST-EM1_EdgeMount, board edge at y = 0


TAB_Y1 = 7.0          # top end of the SMA ground tabs (mm); keep >= 2 mm below the matching section


def adsb_dipole_geometry(L_gnd=52.0, L_arm=50.0, W_gnd=22.0, W_arm=10.0, gap=2.0, w50=3.0,
                         sec_w=0.0, sec_y=9.0, sec_l=0.0, margin=1.0, taper=0.0, edge=0.3,
                         corner_r=8.0, pad_y=0.0, pad_w=0.0, pad_l=0.0):
    """Printed vertical dipole fed from an edge SMA at the bottom edge (y = 0).

    Bottom layer: ground arm, W_gnd x L_gnd (also the microstrip ground).
    Top layer: the SMA pads; a 1.27 mm trace between the SMA ground pads, then a
    50 ohm microstrip (w50) up the centre of the ground arm; at the ground edge
    it crosses `gap` and becomes the upper arm (W_arm x L_arm, optional
    triangular `taper` from the line into the arm). The SMA ground pads are
    extended past the connector and stitched to the bottom ground with vias.
    All dimensions in mm, copper kept `edge` mm from the board edge. The two
    top corners (far from the SMA) are rounded with radius `corner_r`, clamped
    so the arc stays >= 0.5 mm from the upper-arm copper corner.
    """
    s = SMA_EDGE
    bw = max(W_gnd, W_arm) + 2 * margin
    y_arm = L_gnd + gap
    by1 = y_arm + L_arm + margin
    rect = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    bottom = [rect(-W_gnd / 2, edge, W_gnd / 2, L_gnd)]
    y_w = s["gnd_y1"] + 0.6                              # widen to w50 past the SMA ground pads
    top_lines = [(np.array([[0.0, s["pad_y0"] + s["sig_w"] / 2], [0.0, y_w]]), s["sig_w"]),
                 (np.array([[0.0, y_w], [0.0, y_arm + 0.5]]), w50)]
    rf_polys = []
    if sec_w > 0 and sec_l > 0:
        rf_polys.append(rect(-sec_w / 2, sec_y, sec_w / 2, sec_y + sec_l))
    if pad_w > 0 and pad_l > 0:        # shunt capacitive pads on both sides of the line (centre at pad_y)
        rf_polys.append(rect(-w50 / 2 - pad_l, pad_y - pad_w / 2, w50 / 2 + pad_l, pad_y + pad_w / 2))
    if taper > 0:
        arm = np.array([[-w50 / 2, y_arm], [w50 / 2, y_arm], [W_arm / 2, y_arm + taper],
                        [W_arm / 2, y_arm + L_arm], [-W_arm / 2, y_arm + L_arm], [-W_arm / 2, y_arm + taper]])
    else:
        arm = rect(-W_arm / 2, y_arm, W_arm / 2, y_arm + L_arm)
    gnd_tabs, gnd_pads, vias = [], [], []
    for sx in (-1, 1):
        cx = sx * s["gnd_dx"]
        gnd_pads.append(rect(cx - s["gnd_w"] / 2, s["pad_y0"], cx + s["gnd_w"] / 2, s["gnd_y1"]))
        # top ground tab: from the pad outwards, clear of the widened line
        x_in = sx * (w50 / 2 + 1.2)
        x_out = sx * min(W_gnd / 2, s["gnd_dx"] + 3.0)
        x_pad = cx - sx * s["gnd_w"] / 2                  # inner edge of the SMA ground pad
        gnd_tabs.append(np.array([[x_pad, s["pad_y0"]], [x_out, s["pad_y0"]], [x_out, TAB_Y1],
                                  [x_in, TAB_Y1], [x_in, s["gnd_y1"]], [x_pad, s["gnd_y1"]]])[::sx])
        for vx in (sx * (s["gnd_dx"] + 1.8), sx * (w50 / 2 + 2.0)):
            for vy in (5.0, 6.2):
                vias.append((vx, vy))
        vias.append((sx * (s["gnd_dx"] + 1.8), 2.4))
    top_polys = [arm] + rf_polys + gnd_tabs + gnd_pads
    # outline: square bottom corners, rounded top corners (bare FR4 only)
    r = min(max(float(corner_r), 0.0), bw / 2)
    ax, ay = W_arm / 2, y_arm + L_arm                    # upper-arm copper corner (x > 0 side)

    def _too_close(rr):
        cx, cy = bw / 2 - rr, by1 - rr
        return ax > cx and ay > cy and rr - np.hypot(ax - cx, ay - cy) < 0.5

    while r > 0 and _too_close(r):
        r = max(r - 0.05, 0.0)
    corners = []
    if r > 1e-6:
        n_seg = 12
        th = np.linspace(0.0, np.pi / 2, n_seg + 1)
        cr = (bw / 2 - r, by1 - r)
        cl = (-bw / 2 + r, by1 - r)
        right = np.column_stack([cr[0] + r * np.cos(th), cr[1] + r * np.sin(th)])
        left = np.column_stack([cl[0] + r * np.cos(np.pi / 2 + th), cl[1] + r * np.sin(np.pi / 2 + th)])
        outline = np.vstack([[[-bw / 2, 0.0], [bw / 2, 0.0]], right, left])
        corners = [{"c": list(cr), "r": r, "a0": 0.0, "a1": 90.0},
                   {"c": list(cl), "r": r, "a0": 90.0, "a1": 180.0}]
    else:
        outline = rect(-bw / 2, 0.0, bw / 2, by1)
    return {"outline": outline, "corners": corners, "corner_r": r,
            "bottom": bottom, "top_lines": top_lines, "top_polys": top_polys,
            "arm": arm, "rf_polys": rf_polys, "top_gnd": gnd_tabs,
            "vias": vias, "board_mm": (bw, by1), "sig_pad": rect(-s["sig_w"] / 2, s["pad_y0"],
                                                                  s["sig_w"] / 2, s["sig_y1"])}


def board_adsb_dipole(eps_r=4.5, tan_d=0.02, h=1.6e-3, copper_t=35e-6, **geo):
    mm = 1e-3
    g = adsb_dipole_geometry(**geo)
    top = [Shape("line", p * mm, w * mm) for p, w in g["top_lines"]]
    top += [Shape("poly", p * mm) for p in g["top_polys"] + [g["sig_pad"]]]
    bottom = [Shape("poly", p * mm) for p in g["bottom"]]
    vias = [(x * mm, y * mm) for x, y in g["vias"]]
    # SMA: centre pin on the top trace at the edge, legs to the ground (probe through the board)
    port = {"kind": "vertical", "at": (0.0, 1.0 * mm), "r": 50.0, "pos": (0.0, 1.0 * mm)}
    board = Board("ADS-B dipole", eps_r, tan_d, h, [g["outline"] * mm], {"top": top, "bottom": bottom},
                  vias, port, copper_t, ground_facing={"top": 0.5, "bottom": 0.5})
    bw, bl = g["board_mm"]
    board.notes = [
        f"Printed vertical dipole for 1090 MHz, board {bw:.1f} × {bl:.1f} mm. Lower arm = bottom-layer "
        "ground (also the microstrip ground), upper arm on the top layer, fed by a 50 Ω microstrip from "
        "an edge SMA at the bottom edge.",
        "Port: 50 Ω between the SMA centre pin and the ground at the board edge; connector body and "
        "cable not modelled (cable assumed choked).",
    ]
    return board


# ----------------------------------------------------------------- printed Franklin collinear (edge SMA)
def adsb_collinear_geometry(n_up=2, L_e=105.0, W_e=8.0, m_w=18.0, m_n=4, m_pitch=2.4, m_tw=0.8,
                            m_lead=1.5, tip_r=0.0, **dip):
    """The printed dipole of `adsb_dipole_geometry` with `n_up` half-wave elements
    stacked above it (Franklin collinear). Between the upper arm and each
    element sits a meander on the top layer: it starts and ends on the axis,
    runs `m_n` full passes of width `m_w` sideways (pitch `m_pitch`, track
    `m_tw`); its sideways currents cancel in pairs, so it acts as a phase
    reversal at the current minimum between elements. The two board corners at the
    tip are rounded with radius `tip_r`. Dimensions in mm."""
    g = adsb_dipole_geometry(**dip)
    p = dict(dip)
    y = float(np.max(g["arm"][:, 1]))                    # top of the dipole's upper arm
    rect = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    elems, meanders = [], []
    m_n = int(round(m_n))
    for _ in range(int(n_up)):
        pts = [[0.0, y - 0.5], [0.0, y + m_lead]]
        yy = y + m_lead
        side = -1.0
        pts.append([side * m_w / 2, yy])
        for _k in range(m_n):
            yy += m_pitch
            pts.append([side * m_w / 2, yy])
            side = -side
            pts.append([side * m_w / 2, yy])
        yy += m_pitch
        pts.append([side * m_w / 2, yy])
        pts.append([0.0, yy])
        pts.append([0.0, yy + m_lead + 0.5])
        meanders.append(np.array(pts))
        y0 = yy + m_lead
        elems.append(rect(-W_e / 2, y0, W_e / 2, y0 + L_e))
        y = y0 + L_e
    margin = p.get("margin", 1.0)
    bw = max(g["board_mm"][0], m_w + m_tw + 2 * margin)
    tip = _safe_corner_r(tip_r, bw, y + margin, [{"kind": "poly", "pts": elems[-1]}]) if elems else 0.0
    g["outline"], g["corners"] = _outline_rounded_top(bw, y + margin, tip)
    g["board_mm"] = (bw, y + margin)
    g["elements"] = elems
    g["meanders"] = [(m, m_tw) for m in meanders]
    g["top_polys"] = g["top_polys"] + elems
    g["top_lines"] = g["top_lines"] + g["meanders"]
    return g


def board_adsb_collinear(eps_r=4.5, tan_d=0.02, h=1.6e-3, copper_t=35e-6, **geo):
    mm = 1e-3
    g = adsb_collinear_geometry(**geo)
    top = [Shape("line", p * mm, w * mm) for p, w in g["top_lines"]]
    top += [Shape("poly", p * mm) for p in g["top_polys"] + [g["sig_pad"]]]
    bottom = [Shape("poly", p * mm) for p in g["bottom"]]
    vias = [(x * mm, y * mm) for x, y in g["vias"]]
    port = {"kind": "vertical", "at": (0.0, 1.0 * mm), "r": 50.0, "pos": (0.0, 1.0 * mm)}
    board = Board("Printed collinear", eps_r, tan_d, h, [g["outline"] * mm], {"top": top, "bottom": bottom},
                  vias, port, copper_t, ground_facing={"top": 0.5, "bottom": 0.5})
    bw, bl = g["board_mm"]
    board.notes = [
        f"Printed Franklin collinear, board {bw:.1f} × {bl:.1f} mm: the edge-SMA-fed "
        f"printed dipole plus {len(g['elements'])} half-wave element(s) above it, each behind a "
        "meander that reverses the current phase.",
        "Port: 50 Ω between the SMA centre pin and the ground at the board edge; connector body and "
        "cable not modelled (cable assumed choked).",
    ]
    return board


# ----------------------------------------------------------------- generic edge-SMA boards
# A geometry is a dict: "items" = [{"layer": "top"|"bottom", "net": "RF"|"GND", "kind": "poly"|"line",
# "pts": (n,2) mm, "w": mm}], "vias" = [(x, y, net)], "outline" (n,2) mm, "corners" (rounded outline
# arcs for KiCad), "board_mm", "sig_pad_centre", "gnd_pad_centre_y", "texts". The SMA sits on the
# bottom edge (y = 0), centre pin on the top layer at x = 0.
def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _item(layer, net, pts, w=0.0):
    return {"layer": layer, "net": net, "kind": "line" if w > 0 else "poly", "pts": np.asarray(pts, float), "w": float(w)}


def _sma_parts(w50, compact=False):
    """Edge SMA launch: signal pad + 1.27 mm trace to y_w, top ground pads/tabs and vias.
    compact: tabs only over the ground pads (for boards with a narrow ground at the SMA)."""
    s = SMA_EDGE
    y_w = s["gnd_y1"] + 0.6
    items = [_item("top", "RF", _rect(-s["sig_w"] / 2, s["pad_y0"], s["sig_w"] / 2, s["sig_y1"])),
             _item("top", "RF", [[0.0, s["pad_y0"] + s["sig_w"] / 2], [0.0, y_w]], s["sig_w"])]
    vias = []
    for sx in (-1, 1):
        cx = sx * s["gnd_dx"]
        items.append(_item("top", "GND", _rect(cx - s["gnd_w"] / 2, s["pad_y0"], cx + s["gnd_w"] / 2, s["gnd_y1"])))
        if compact:      # pad + short tab above it, one via over the tab, one beside the pad
            x_a, x_b = sorted((cx - s["gnd_w"] / 2, cx + s["gnd_w"] / 2))
            items.append(_item("top", "GND", _rect(x_a, s["pad_y0"], x_b, 5.3)))
            vias += [(cx, 4.85, "GND")]
        else:
            x_in = sx * (w50 / 2 + 1.2)
            x_out = sx * (s["gnd_dx"] + 3.0)
            x_pad = cx - sx * s["gnd_w"] / 2
            items.append(_item("top", "GND", np.array([[x_pad, s["pad_y0"]], [x_out, s["pad_y0"]], [x_out, TAB_Y1],
                                                       [x_in, TAB_Y1], [x_in, s["gnd_y1"]], [x_pad, s["gnd_y1"]]])[::sx]))
            for vx in (sx * (s["gnd_dx"] + 1.8), sx * (w50 / 2 + 2.0)):
                for vy in (5.0, 6.2):
                    vias.append((vx, vy, "GND"))
            vias.append((sx * (s["gnd_dx"] + 1.8), 2.4, "GND"))
    return items, vias, y_w


def _safe_corner_r(r, bw, by1, items, clear=0.6):
    """Largest radius <= r whose corner arcs stay `clear` mm from all copper."""
    pts = []
    for it in items:
        p = np.asarray(it["pts"], float)
        if it["kind"] == "line":         # sample the track edges
            for a, b in zip(p[:-1], p[1:]):
                for t in np.linspace(0, 1, 25):
                    q = a + t * (b - a)
                    pts += [q + it["w"] / 2 * np.array([c, d]) for c, d in ((1, 1), (1, -1), (-1, 1), (-1, -1), (0, 1), (1, 0))]
        else:
            pts += list(p)
    pts = np.abs(np.array(pts)) * np.array([1, 0]) + np.array(pts) * np.array([0, 1])   # mirror to x > 0
    while r > 0:
        cx, cy = bw / 2 - r, by1 - r
        m = (pts[:, 0] > cx) & (pts[:, 1] > cy)
        if not m.any() or np.max(np.hypot(pts[m, 0] - cx, pts[m, 1] - cy)) <= r - clear:
            return r
        r = max(r - 0.25, 0.0)
    return 0.0


def _outline_rounded_top(bw, by1, r, n_seg=12):
    """Board rect from y = 0 to by1, the two corners at y = by1 rounded with radius r."""
    if r <= 1e-6:
        return _rect(-bw / 2, 0.0, bw / 2, by1), []
    th = np.linspace(0.0, np.pi / 2, n_seg + 1)
    cr, cl = (bw / 2 - r, by1 - r), (-bw / 2 + r, by1 - r)
    right = np.column_stack([cr[0] + r * np.cos(th), cr[1] + r * np.sin(th)])
    left = np.column_stack([cl[0] + r * np.cos(np.pi / 2 + th), cl[1] + r * np.sin(np.pi / 2 + th)])
    return (np.vstack([[[-bw / 2, 0.0], [bw / 2, 0.0]], right, left]),
            [{"c": list(cr), "r": r, "a0": 0.0, "a1": 90.0}, {"c": list(cl), "r": r, "a0": 90.0, "a1": 180.0}])


def _path_len_cut(pts, s0, s1):
    """Sub-polyline of `pts` between arc lengths s0 and s1."""
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    s0, s1 = max(0.0, s0), min(cum[-1], s1)
    at = lambda s: pts[min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)] + \
        (s - cum[min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)]) / \
        max(seg[min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)], 1e-12) * \
        np.diff(pts, axis=0)[min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)]
    inner = [p for p, c in zip(pts, cum) if s0 < c < s1]
    return np.array([at(s0)] + inner + [at(s1)])


def moxon_geometry(A=121.0, B=15.0, C=6.0, D=22.7, tw=2.0, y_ref=16.0, gw=14.0, w50=3.0, w_ps=3.8,
                   w_top=3.8, t_frac=0.6, feed_g=1.2, margin=2.0, corner_r=5.0, window=0, win_m=1.5, compact=0,
                   win_sym=1):
    """Printed Moxon rectangle with an edge SMA on the reflector side (beam away from the SMA, +y).

    Bottom layer: ground strip from the SMA to the reflector (bonded at the reflector centre, a
    zero-voltage point), the reflector (centreline y_ref, tails D towards the front), a tapered
    balun (ground strip gw -> w_ps over t_frac of the reflector-driven distance) and the driven
    element (centreline y_drv, tails B back towards the reflector, tip gap C). The left driven
    half grows out of the ground strip; the right half starts feed_g beside it and is fed from the
    top-layer microstrip through two vias. All dimensions in mm (A = outer copper width)."""
    y_drv = y_ref + D + C + B
    xa = A / 2 - tw / 2
    items, vias, y_w = _sma_parts(w50, compact=bool(compact))
    g = []
    # ground strip + taper (bottom, GND)
    y_t = y_ref + t_frac * (y_drv - y_ref)
    g.append(_item("bottom", "GND", _rect(-gw / 2, 0.3, gw / 2, y_ref)))
    g.append(_item("bottom", "GND", np.array([[-gw / 2, y_ref], [gw / 2, y_ref], [w_ps / 2, y_t], [w_ps / 2, y_drv],
                                              [-w_ps / 2, y_drv], [-w_ps / 2, y_t]])))
    # reflector (bottom, GND) and driven element halves (bottom)
    g.append(_item("bottom", "GND", [[-xa, y_ref + D - tw / 2], [-xa, y_ref], [xa, y_ref], [xa, y_ref + D - tw / 2]], tw))
    g.append(_item("bottom", "GND", [[0.0, y_drv], [-xa, y_drv], [-xa, y_drv - B + tw / 2]], tw))
    x_r0 = w_ps / 2 + feed_g + tw / 2
    g.append(_item("bottom", "RF", [[x_r0, y_drv], [xa, y_drv], [xa, y_drv - B + tw / 2]], tw))
    # microstrip (top): 50 ohm to the reflector, taper to w_top, jog over the feed gap to the vias
    x_v = x_r0 + 0.3
    if compact:      # keep the 1.27 mm launch until clear of the compact ground tabs
        g.append(_item("top", "RF", [[0.0, y_w], [0.0, 7.0]], SMA_EDGE["sig_w"]))
        y_w = 7.0
    g.append(_item("top", "RF", [[0.0, y_w], [0.0, y_ref]], w50))
    g.append(_item("top", "RF", np.array([[-w50 / 2, y_ref], [w50 / 2, y_ref], [w_top / 2, y_t],
                                          [-w_top / 2, y_t]])))
    g.append(_item("top", "RF", [[0.0, y_t], [0.0, y_drv]], w_top))
    g.append(_item("top", "RF", [[0.0, y_drv], [x_v + 0.6, y_drv]], max(tw, 1.6)))
    vias += [(x_v, y_drv, "RF"), (x_v + 0.9, y_drv, "RF")]
    bw = A + 2 * margin
    by1 = y_drv + tw / 2 + margin
    outline, corners = _outline_rounded_top(bw, by1, _safe_corner_r(corner_r, bw, by1, items + g))
    holes = []
    if window:       # cut the FR4 out between reflector and driven element (less loading and loss)
        y_lo, y_hi = y_ref + tw / 2 + win_m, y_drv - tw / 2 - win_m
        x_out = xa - tw / 2 - win_m
        half = lambda yy: (gw / 2 + (w_ps - gw) / 2 * min(max((yy - y_ref) / max(y_t - y_ref, 1e-9), 0), 1))
        for sx in (-1, 1):
            x_lo_in = max(half(y_lo), w50 / 2) + win_m
            x_t_in = max(w_ps, w_top) / 2 + win_m
            if sx > 0 and not win_sym:
                x_t_in = max(x_t_in, x_v + 0.9 + 0.5 + win_m) if y_hi > y_drv - 3 else x_t_in
            pts = [[x_out, y_lo], [x_lo_in, y_lo], [x_t_in, y_t], [x_t_in, y_hi], [x_out, y_hi]]
            holes.append(np.array([[sx * x, y] for x, y in pts]))
    return {"items": items + g, "vias": vias, "outline": outline, "corners": corners, "board_mm": (bw, by1),
            "holes": holes, "y_ref": y_ref, "y_drv": y_drv}


def lpda_geometry(l_max=33.0, tau=0.88, sigma=0.10, n_el=13, wb=3.0, tw=1.5, tw_min=1.0, y0=7.0,
                  tail=2.0, margin=1.5, blk_w=9.2, blk_y=5.6, corner_r=4.0):
    """Printed log-periodic dipole array, edge SMA at the apex (small end, y = 0); beam towards
    the SMA (-y). Two booms (top = RF, bottom = GND, width wb) form the feed line; element k
    (k = 0 shortest) has half-length l_max * tau**(n_el-1-k), its top half on one side and its
    bottom half on the other, alternating along the boom. Spacing to the next (longer) element
    d = 4 sigma l_next. Dimensions in mm."""
    n = int(round(n_el))
    l = [l_max * tau ** (n - 1 - k) for k in range(n)]
    ys = [y0]
    for k in range(n - 1):
        ys.append(ys[-1] + 4 * sigma * l[k + 1])
    items, vias, y_w = _sma_parts(1.27, compact=True)
    y_end = ys[-1] + tail
    wl = min(wb, 2.6)                    # launch: boom narrowed between the SMA ground tabs
    items.append(_item("top", "RF", _rect(-wl / 2, SMA_EDGE["sig_y1"] - 0.2, wl / 2, 6.0)))
    items.append(_item("top", "RF", _rect(-wb / 2, 6.0, wb / 2, y_end)))
    items.append(_item("bottom", "GND", _rect(-blk_w / 2, 0.3, blk_w / 2, blk_y)))
    items.append(_item("bottom", "GND", _rect(-wb / 2, 0.3, wb / 2, y_end)))
    for k in range(n):
        side = 1 if k % 2 == 0 else -1
        w = max(tw_min, min(tw, tw * l[k] / l[-1] * 2))
        items.append(_item("top", "RF", [[0.0, ys[k]], [side * l[k], ys[k]]], w))
        items.append(_item("bottom", "GND", [[0.0, ys[k]], [-side * l[k], ys[k]]], w))
    bw = 2 * (l[-1] + tw / 2 + margin)
    by1 = y_end + margin
    outline, corners = _outline_rounded_top(bw, by1, _safe_corner_r(corner_r, bw, by1, items))
    return {"items": items, "vias": vias, "outline": outline, "corners": corners, "board_mm": (bw, by1),
            "elements": list(zip(ys, l))}


def meander_dipole_geometry(W=44.0, gw=8.0, pl=11.0, n_l=4, tw_u=1.5, pu=4.5, n_u=6, u_last=0.0, W_u=0.0,
                            gap=2.0, w50=3.0, blk_w=14.0, blk_y=9.0, margin=1.5, corner_r=6.0,
                            sec_w=0.0, sec_s=0.0, sec_l=0.0, stub_l=0.0, stub_s=0.0, stub_w=1.5):
    """Shortened printed dipole (433 MHz class) fed from an edge SMA.

    Lower arm (bottom, GND): the SMA ground block, then a meandering ground strip (width gw,
    centreline pitch pl, n_l full passes of width W) that ends on the axis at the feed. The 50 ohm
    microstrip on the top layer follows the same centreline (the strip is its ground), crosses the
    feed gap and continues as the upper arm: a meander trace (tw_u, pitch pu, n_u full passes of
    width W_u or W, plus a last partial pass u_last). Like a sleeve, the lower arm keeps the cable
    shield at its quiet end. Optional low-Z matching section (sec_w x sec_l at path length sec_s)
    and an open shunt stub along the path (stub_l at path length stub_s, on the strip). mm."""
    items, vias, y_w = _sma_parts(w50)
    X = W / 2 - gw / 2
    y_a = blk_y + gw / 2 - 0.5
    path = [[0.0, y_w], [0.0, y_a], [X, y_a]]
    y, side = y_a, 1
    for _ in range(int(round(n_l))):
        y += pl
        path.append([side * X, y])
        side = -side
        path.append([side * X, y])
    y += pl
    path.append([side * X, y])
    path.append([0.0, y])
    y_f = y + gw / 2
    path_g = path[1:]
    items.append(_item("bottom", "GND", _rect(-blk_w / 2, 0.3, blk_w / 2, blk_y)))
    items.append(_item("bottom", "GND", path_g, gw))
    items.append(_item("top", "RF", path + [[0.0, y_f + gap + 0.5]], w50))
    if sec_w > 0 and sec_l > 0:
        items.append(_item("top", "RF", _path_len_cut(path, sec_s, sec_s + sec_l), sec_w))
    # upper arm
    Wu = W_u if W_u > 0 else W
    Xu = Wu / 2 - tw_u / 2
    yb = y_f + gap + tw_u / 2 + 1.0
    up = [[0.0, y_f + gap + 0.2], [0.0, yb], [Xu, yb]]
    yy, side = yb, 1
    for _ in range(int(round(n_u))):
        yy += pu
        up.append([side * Xu, yy])
        side = -side
        up.append([side * Xu, yy])
    if u_last > 0:
        yy += pu
        up.append([side * Xu, yy])
        up.append([side * Xu - side * min(u_last, 2 * Xu), yy])
    items.append(_item("top", "RF", up, tw_u))
    bw = max(W, Wu) + 2 * margin
    by1 = yy + tw_u / 2 + margin
    outline, corners = _outline_rounded_top(bw, by1, _safe_corner_r(corner_r, bw, by1, items))
    return {"items": items, "vias": vias, "outline": outline, "corners": corners, "board_mm": (bw, by1),
            "y_feed": y_f, "path_len": float(np.sum(np.hypot(*np.diff(np.array(path), axis=0).T)))}


def loaded_dipole_geometry(W=46.0, L_g=60.0, gap=2.0, tw_u=1.5, pu=8.0, n_u=6, u_last=0.0, hat_h=10.0,
                           lead=2.0, w50=3.0, sec_w=0.0, sec_y=9.0, sec_l=0.0, margin=1.5, corner_r=6.0,
                           g_slots=0, g_slot_w=1.0, g_slot_d=0.0):
    """Shortened printed dipole (433 MHz class) fed from an edge SMA: lower arm = solid bottom ground
    plate W x L_g (microstrip ground, optional g_slots pairs of side slots g_slot_d deep to add
    inductance), upper arm on the top layer = a wide-pitch meander (tw_u, pitch pu, n_u full passes,
    last partial pass u_last) ending in a capacitive top-hat plate (hat_h tall, full width).
    Optional low-Z matching section on the microstrip (sec_w x sec_l at sec_y). mm."""
    items, vias, y_w = _sma_parts(w50)
    items.append(_item("bottom", "GND", _rect(-W / 2, 0.3, W / 2, L_g)))
    if g_slots and g_slot_d > 0:               # comb slots from both edges (holes in the plate)
        n = int(round(g_slots))
        for k in range(n):
            yc = TAB_Y1 + 4 + (L_g - TAB_Y1 - 6) * (k + 0.5) / n
            for sx in (-1, 1):
                x_e = sx * W / 2
                items.append({"layer": "bottom", "net": "GND", "kind": "hole",
                              "pts": _rect(min(x_e, x_e - sx * g_slot_d), yc - g_slot_w / 2, max(x_e, x_e - sx * g_slot_d),
                                           yc + g_slot_w / 2), "w": 0.0})
    items.append(_item("top", "RF", [[0.0, y_w], [0.0, L_g + gap + 0.5]], w50))
    if sec_w > 0 and sec_l > 0:
        items.append(_item("top", "RF", _rect(-sec_w / 2, sec_y, sec_w / 2, sec_y + sec_l)))
    Xu = W / 2 - tw_u / 2
    yb = L_g + gap + lead
    up = [[0.0, L_g + gap + 0.2], [0.0, yb], [Xu, yb]]
    yy, side = yb, 1
    for _ in range(int(round(n_u))):
        yy += pu
        up.append([side * Xu, yy])
        side = -side
        up.append([side * Xu, yy])
    if u_last > 0:
        yy += pu
        up.append([side * Xu, yy])
        up.append([side * Xu - side * min(u_last, 2 * Xu), yy])
    items.append(_item("top", "RF", up, tw_u))
    y_top = yy + tw_u / 2
    if hat_h > 0:
        items.append(_item("top", "RF", _rect(-W / 2, yy - tw_u / 2, W / 2, yy + hat_h)))
        y_top = yy + hat_h
    bw = W + 2 * margin
    by1 = y_top + margin
    outline, corners = _outline_rounded_top(bw, by1, _safe_corner_r(corner_r, bw, by1, [i for i in items if i["kind"] != "hole"]))
    return {"items": items, "vias": vias, "outline": outline, "corners": corners, "board_mm": (bw, by1)}


def _round_poly(pts, radii, n=8):
    """Polygon (counter-clockwise, convex) with corner i rounded to radii[i], as points."""
    pts, out, N = np.asarray(pts, float), [], len(pts)
    for i in range(N):
        p, a, b = pts[i], pts[i - 1] - pts[i], pts[(i + 1) % N] - pts[i]
        a, b, r = a / np.hypot(*a), b / np.hypot(*b), radii[i]
        half = 0.5 * np.arccos(np.clip(a @ b, -1, 1))
        m = (a + b) / np.hypot(*(a + b))
        c = p + m * r / np.sin(half)
        t0, t1 = p + a * r / np.tan(half) - c, p + b * r / np.tan(half) - c
        a0, a1 = np.arctan2(t0[1], t0[0]), np.arctan2(t1[1], t1[0])
        for t in np.linspace(a0, a0 + (a1 - a0) % (2 * np.pi), n + 1):
            out.append(c + r * np.array([np.cos(t), np.sin(t)]))
    return np.array(out)


def yagi_geometry(L_ref=145.7, L_drv=131.2, L_dir=124.0, y_ref=3.65, y_drv=30.95, y_dir=84.04, s_fold=3.68,
                  tw=2.4, tw_ref=2.8, w_boom=4.0, wf=2.4, margin=2.0, corner_r=6.0, window=1):
    """Printed 3-element Yagi with an edge SMA on the reflector side (beam away from the SMA, +y).

    Bottom layer: reflector (at the board edge) and a ground strip ("boom") from the SMA to the centre
    of the driven element. Top layer: director, driven element (its centre bonded to the boom by vias)
    and the J-shaped feed: a microstrip up the boom that turns right, runs s_fold below the driven
    element and folds into its right tip. The width wf of the line up the boom sets the match.
    Dimensions in mm, L_* = tip-to-tip copper lengths."""
    items, vias, y_w = _sma_parts(wf, compact=True)
    items.append(_item("bottom", "GND", _rect(-4.5, 0.3, 4.5, 5.3)))
    xr = (L_ref - tw_ref) / 2
    items.append(_item("bottom", "GND", [[-xr, y_ref], [xr, y_ref]], tw_ref))
    items.append(_item("bottom", "GND", [[0.0, y_ref], [0.0, y_drv]], w_boom))
    xd, y_f = (L_drv - tw) / 2, y_drv - s_fold
    c, q = 3.0, 0.3 * s_fold                                       # chamfers of the feed bend / the fold
    items.append(_item("top", "RF", [[0.0, y_w], [0.0, y_f - c], [c, y_f]], wf))
    items.append(_item("top", "RF", [[c, y_f], [xd - q, y_f], [xd, y_f + q], [xd, y_drv - q], [xd - q, y_drv],
                                     [-xd, y_drv]], tw))
    xi = (L_dir - tw) / 2
    items.append(_item("top", "DIR", [[-xi, y_dir], [xi, y_dir]], tw))
    vias += [(0.0, y_drv, "RF"), (-0.8, y_drv + 0.75, "RF"), (0.8, y_drv + 0.75, "RF"),
             (-0.8, y_drv - 0.75, "RF"), (0.8, y_drv - 0.75, "RF")]
    # outline narrows towards the director; rounded corners
    bw, by1 = L_ref + 2 * margin, y_dir + 5.9
    xb, xt, y_s = bw / 2, L_dir / 2 + margin + 0.6, 13.8
    side = lambda y: xb + (xt - xb) * max(y - y_s, 0.0) / (by1 - y_s)
    r = float(corner_r)
    outline = _round_poly([[-xb, 0], [xb, 0], [xb, y_s], [xt, by1], [-xt, by1], [-xb, y_s]],
                          [3.6, 3.6, 5.0, r, r, 5.0])
    holes = []
    if window:       # cut the FR4 out between driven element and director (less loading and loss)
        ya, yb = y_drv + 2.9, y_dir - 5.2
        half = _round_poly([[3.9, ya], [side(ya) - 9.0, ya], [side(yb) - 7.5, yb], [3.9, yb]], [2.8, 4.0, 7.0, 2.8])
        holes = [half, half[::-1] * np.array([-1.0, 1.0])]
    return {"items": items, "vias": vias, "outline": outline, "corners": [], "holes": holes,
            "board_mm": (bw, by1), "dc_short": True}


GEOMETRIES = {"moxon": moxon_geometry, "lpda": lpda_geometry, "meander": meander_dipole_geometry,
              "loaded": loaded_dipole_geometry, "yagi": yagi_geometry}


def board_from_geometry(g, name, eps_r=4.5, tan_d=0.02, h=1.6e-3, copper_t=35e-6, notes=()):
    mm = 1e-3
    layers = {"top": [], "bottom": []}
    for it in g["items"]:
        if it["kind"] == "line":
            layers[it["layer"]].append(Shape("line", it["pts"] * mm, it["w"] * mm))
        elif it["kind"] == "hole":
            layers[it["layer"]].append(Shape("poly", it["pts"] * mm, hole=True))
        else:
            layers[it["layer"]].append(Shape("poly", it["pts"] * mm))
    vias = [(x * mm, y * mm) for x, y, _n in g["vias"]]
    # the SMA body clamps the board edge and joins its top and bottom ground legs: model it as
    # vertical conductors through the ground pads (not drilled; FDTD model only)
    s = SMA_EDGE
    vias += [(sx * s["gnd_dx"] * mm, yy * mm) for sx in (-1, 1) for yy in (0.9, 1.9, 2.9, 3.9)]
    port = {"kind": "vertical", "at": (0.0, 1.0 * mm), "r": 50.0, "pos": (0.0, 1.0 * mm)}
    board = Board(name, eps_r, tan_d, h, [g["outline"] * mm] + [hh * mm for hh in g.get("holes", [])], layers, vias,
                  port, copper_t, ground_facing={"top": 0.5, "bottom": 0.5})
    bw, bl = g["board_mm"]
    board.notes = [f"{name}, board {bw:.1f} × {bl:.1f} mm, fed from an edge SMA at the bottom edge."] + list(notes) + [
        "Port: 50 Ω between the SMA centre pin and the ground at the board edge; connector body and "
        "cable not modelled (cable assumed choked)."]
    return board


def board_generic(kind, eps_r=4.5, tan_d=0.02, h=1.6e-3, copper_t=35e-6, **geo):
    g = GEOMETRIES[kind](**geo)
    names = {"moxon": "Printed Moxon", "lpda": "Printed log-periodic (LPDA)", "meander": "Meander dipole",
             "loaded": "Loaded dipole", "yagi": "Printed 3-element Yagi"}
    return board_from_geometry(g, names[kind], eps_r, tan_d, h, copper_t)
