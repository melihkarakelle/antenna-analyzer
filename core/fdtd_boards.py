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
                         sec_w=0.0, sec_y=9.0, sec_l=0.0, margin=1.0, taper=0.0, edge=0.3):
    """Printed vertical dipole fed from an edge SMA at the bottom edge (y = 0).

    Bottom layer: ground arm, W_gnd x L_gnd (also the microstrip ground).
    Top layer: the SMA pads; a 1.27 mm trace between the SMA ground pads, then a
    50 ohm microstrip (w50) up the centre of the ground arm; at the ground edge
    it crosses `gap` and becomes the upper arm (W_arm x L_arm, optional
    triangular `taper` from the line into the arm). The SMA ground pads are
    extended past the connector and stitched to the bottom ground with vias.
    All dimensions in mm, copper kept `edge` mm from the board edge.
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
    outline = rect(-bw / 2, 0.0, bw / 2, by1)
    return {"outline": outline, "bottom": bottom, "top_lines": top_lines, "top_polys": top_polys,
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
