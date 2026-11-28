"""Antenna definitions (geometry builders + presets) and the analysis entry
points used by the server: analyze(), sweep(), benchmark()."""
from __future__ import annotations

import base64
import copy
import time

import numpy as np

from . import backend as be
from . import patch as pm
from . import post
from .mom import C0, Feed, Wire, WireSolver, radiation_intensity_scale

MATERIALS = {"ideal": None, "copper": 5.8e7, "aluminium": 3.5e7, "steel": 1.4e6}
MATERIAL_OPTIONS = [
    {"value": "ideal", "label": "Perfect conductor"},
    {"value": "copper", "label": "Copper"},
    {"value": "aluminium", "label": "Aluminium"},
    {"value": "steel", "label": "Stainless steel"},
]


class UserError(ValueError):
    pass


def _num(params, key, lo=None, hi=None):
    try:
        v = float(params[key])
    except (KeyError, TypeError, ValueError):
        raise UserError(f"Missing or invalid parameter: {key}")
    if not np.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise UserError(f"Parameter out of range: {key} = {v:g}")
    return v


def _even(n, lo=4, hi=200):
    n = int(round(n))
    n = max(lo, min(hi, n))
    return n + (n % 2)


# ----------------------------------------------------------------- builders
def build_dipole(p):
    length = _num(p, "length_mm", 0.1) * 1e-3
    a = _num(p, "radius_mm", 0.001) * 1e-3
    n = _even(_num(p, "segments", 4, 200))
    z = np.linspace(-length / 2, length / 2, n + 1)
    pts = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
    return {"kind": "wire", "name": "Half-wave dipole",
            "wires": [Wire(pts, a, "Dipole")], "feeds": [Feed(0, n // 2)], "ground": False,
            "notes": ["Centre-fed thin-wire dipole in free space, along the Z axis."]}


def build_yagi(p):
    a = _num(p, "radius_mm", 0.001) * 1e-3
    n = _even(_num(p, "segments", 4, 80))
    elems = [("Reflector", _num(p, "refl_len_mm", 0.1) * 1e-3, -_num(p, "refl_space_mm", 0.1) * 1e-3),
             ("Driven", _num(p, "driven_len_mm", 0.1) * 1e-3, 0.0)]
    x = 0.0
    i = 1
    while f"dir{i}_len_mm" in p:
        x += _num(p, f"dir{i}_space_mm", 0.1) * 1e-3
        elems.append((f"Director {i}", _num(p, f"dir{i}_len_mm", 0.1) * 1e-3, x))
        i += 1
    wires = []
    for role, length, xpos in elems:
        y = np.linspace(-length / 2, length / 2, n + 1)
        wires.append(Wire(np.stack([np.full_like(y, xpos), y, np.zeros_like(y)], axis=1), a, role))
    return {"kind": "wire", "name": f"Yagi-Uda, {len(elems)} elements", "wires": wires,
            "feeds": [Feed(1, n // 2)], "ground": False,
            "notes": ["Elements along Y, boom along X, main lobe toward +X.",
                      "Boom and element mounts are not modelled (insulated elements)."]}


def build_helix(p):
    a = _num(p, "radius_mm", 0.001) * 1e-3
    turns = _num(p, "turns", 0.5, 30)
    dia = _num(p, "diameter_mm", 0.1) * 1e-3
    pitch = _num(p, "pitch_mm", 0.1) * 1e-3
    stub = _num(p, "feed_height_mm", 0.1) * 1e-3
    spt = int(round(_num(p, "seg_per_turn", 8, 64)))
    sign = -1.0 if p.get("handed", "right") == "left" else 1.0
    n = max(4, int(round(turns * spt)))
    t = np.linspace(0, 2 * np.pi * turns, n + 1)
    r = dia / 2
    helix = np.stack([r * np.cos(t), sign * r * np.sin(t), stub + pitch * t / (2 * np.pi)], axis=1)
    pts = np.vstack([[r, 0.0, 0.0], helix])
    lam = C0 / (_num(p, "freq_mhz", 0.001) * 1e6)
    return {"kind": "wire", "name": "Axial-mode helix", "wires": [Wire(pts, a, "Helix")],
            "feeds": [Feed(0, 0)], "ground": True,
            "ground_size": max(1.0 * lam, 1.6 * dia),
            "notes": ["Infinite perfectly conducting ground plane (image theory); a real finite "
                      "reflector adds a back lobe and lowers the gain slightly.",
                      "Feed between the ground plane and the start of the helix. Helix impedance is typically "
                      "140–200 Ω; a matching section is needed for 50 Ω."]}


def build_patch(p):
    length = _num(p, "length_mm", 0.1) * 1e-3
    w = _num(p, "width_mm", 0.1) * 1e-3
    h = _num(p, "h_mm", 0.01) * 1e-3
    eps_r = _num(p, "eps_r", 1.0, 30)
    tan_d = _num(p, "tan_d", 0, 0.2)
    off = _num(p, "feed_offset_mm", 0) * 1e-3
    nx, ny = int(round(_num(p, "nx", 1, 8))), int(round(_num(p, "ny", 1, 8)))
    dx, dy = _num(p, "dx_mm", 0.1) * 1e-3, _num(p, "dy_mm", 0.1) * 1e-3
    xs = (np.arange(nx) - (nx - 1) / 2) * dx
    ys = (np.arange(ny) - (ny - 1) / 2) * dy
    centres = np.array([[x, y] for x in xs for y in ys])
    name = "Microstrip patch" if nx * ny == 1 else f"Patch array {nx}×{ny}"
    notes = ["Analytic cavity / transmission-line model (TM10) on an infinite ground plane; on a real "
             "finite ground the E-plane lobe narrows and a back lobe appears.",
             "Resonant length along X; linear polarization along X."]
    if nx * ny > 1:
        notes.append("Array: equal amplitude, in-phase feed; mutual coupling ignored; impedance is for a "
                     "single element.")
    return {"kind": "patch", "name": name, "length": length, "width": w, "h": h, "eps_r": eps_r,
            "tan_d": tan_d, "feed_offset": off, "centres": centres, "notes": notes}


BUILDERS = {"dipole": build_dipole, "yagi": build_yagi, "helix": build_helix, "patch": build_patch}


# ----------------------------------------------------------------- presets
def _f(key, label, unit, lo, hi, step):
    return {"key": key, "label": label, "unit": unit, "min": lo, "max": hi, "step": step}


_FREQ = _f("freq_mhz", "Frequency", "MHz", 1, 30000, 1)
_RAD = _f("radius_mm", "Wire radius", "mm", 0.01, 30, 0.05)
_SEG = _f("segments", "Segments per element", "", 4, 80, 2)
_MAT = {"key": "material", "label": "Material", "options": MATERIAL_OPTIONS}


def _yagi_schema(n_dir):
    s = [_FREQ, _f("refl_len_mm", "Reflector length", "mm", 1, 5000, 0.5),
         _f("driven_len_mm", "Driven element length", "mm", 1, 5000, 0.5)]
    s += [_f(f"dir{i}_len_mm", f"Director {i} length", "mm", 1, 5000, 0.5) for i in range(1, n_dir + 1)]
    s += [_f("refl_space_mm", "Reflector–driven spacing", "mm", 1, 5000, 0.5)]
    s += [_f(f"dir{i}_space_mm", "Driven–director 1 spacing" if i == 1 else f"Director {i-1}–{i} spacing",
             "mm", 1, 5000, 0.5) for i in range(1, n_dir + 1)]
    return s + [_RAD, _SEG, _MAT]


_DIPOLE_SCHEMA = [_FREQ, _f("length_mm", "Total length", "mm", 0.1, 20000, 0.1), _RAD,
                  _f("segments", "Segments", "", 4, 200, 2), _MAT]

_HELIX_SCHEMA = [_FREQ, _f("turns", "Turns", "", 1, 20, 0.5),
                 _f("diameter_mm", "Helix diameter", "mm", 1, 5000, 1),
                 _f("pitch_mm", "Turn spacing (pitch)", "mm", 1, 5000, 1),
                 _f("feed_height_mm", "Feed height", "mm", 1, 500, 1), _RAD,
                 _f("seg_per_turn", "Segments per turn", "", 8, 48, 2),
                 {"key": "handed", "label": "Winding sense",
                  "options": [{"value": "right", "label": "Right-hand (RHCP)"},
                              {"value": "left", "label": "Left-hand (LHCP)"}]}, _MAT]

_PATCH_SCHEMA = [_FREQ, _f("length_mm", "Patch length L (X)", "mm", 0.5, 2000, 0.05),
                 _f("width_mm", "Patch width W (Y)", "mm", 0.5, 2000, 0.05),
                 _f("h_mm", "Substrate thickness", "mm", 0.05, 50, 0.05),
                 _f("eps_r", "Relative permittivity εr", "", 1, 20, 0.05),
                 _f("tan_d", "Loss tangent", "", 0, 0.1, 0.001),
                 _f("feed_offset_mm", "Feed offset from centre (X)", "mm", 0, 500, 0.05)]
_ARRAY_SCHEMA = [_f("nx", "Elements along X", "", 1, 8, 1), _f("ny", "Elements along Y", "", 1, 8, 1),
                 _f("dx_mm", "X spacing", "mm", 1, 2000, 0.5), _f("dy_mm", "Y spacing", "mm", 1, 2000, 0.5)]


def _patch_params(freq_mhz, eps_r, h_mm, tan_d, nx, ny, spacing_mm):
    length, w = pm.design(freq_mhz * 1e6, eps_r, h_mm * 1e-3)
    off = pm.feed_offset_for(50.0, length, w, h_mm * 1e-3, eps_r, tan_d)
    return {"freq_mhz": freq_mhz, "length_mm": round(length * 1e3, 2), "width_mm": round(w * 1e3, 2),
            "h_mm": h_mm, "eps_r": eps_r, "tan_d": tan_d, "feed_offset_mm": round(off * 1e3, 2),
            "nx": nx, "ny": ny, "dx_mm": spacing_mm, "dy_mm": spacing_mm}


def _presets():
    return [
        {"id": "yagi3_868", "name": "Yagi 3-element · 868 MHz", "group": "Yagi", "type": "yagi",
         "description": "Reflector + driven + 1 director. Compact directional antenna for LoRa / ISM 868.",
         "sweep": {"start_mhz": 800, "stop_mhz": 940, "points": 41},
         "params": {"freq_mhz": 868, "refl_len_mm": 165.0, "driven_len_mm": 157.5, "dir1_len_mm": 140.0,
                    "refl_space_mm": 95.0, "dir1_space_mm": 66.5,
                    "radius_mm": 2.0, "segments": 20, "material": "aluminium"},
         "schema": _yagi_schema(1)},
        {"id": "yagi5_868", "name": "Yagi 5-element · 868 MHz", "group": "Yagi", "type": "yagi",
         "description": "Reflector + driven + 3 directors, about 0.8 λ boom.",
         "sweep": {"start_mhz": 800, "stop_mhz": 940, "points": 41},
         "params": {"freq_mhz": 868, "refl_len_mm": 170.0, "driven_len_mm": 160.0, "dir1_len_mm": 150.0,
                    "dir2_len_mm": 148.5, "dir3_len_mm": 135.5, "refl_space_mm": 66.5,
                    "dir1_space_mm": 52.0, "dir2_space_mm": 76.5, "dir3_space_mm": 93.5,
                    "radius_mm": 2.0, "segments": 20, "material": "aluminium"},
         "schema": _yagi_schema(3)},
        {"id": "patch1_2400", "name": "Patch single element · 2.4 GHz", "group": "Patch", "type": "patch",
         "description": "Rectangular microstrip patch on FR4, centred at 2.44 GHz.",
         "sweep": {"start_mhz": 2300, "stop_mhz": 2580, "points": 57},
         "params": _patch_params(2440, 4.4, 1.6, 0.02, 1, 1, 80.0),
         "schema": _PATCH_SCHEMA + _ARRAY_SCHEMA},
        {"id": "patch4_2400", "name": "Patch 4-element (2×2) · 2.4 GHz", "group": "Patch", "type": "patch",
         "description": "2×2 patch array, 0.65 λ spacing, in-phase feed.",
         "sweep": {"start_mhz": 2300, "stop_mhz": 2580, "points": 57},
         "params": _patch_params(2440, 4.4, 1.6, 0.02, 2, 2, 80.0),
         "schema": _PATCH_SCHEMA + _ARRAY_SCHEMA},
        {"id": "helix_135", "name": "Right-hand helix · 135 MHz", "group": "Helix", "type": "helix",
         "description": "Axial-mode helix, circumference ≈ 1.1 λ, 13° pitch angle, 6 turns, over a ground plane. RHCP.",
         "sweep": {"start_mhz": 100, "stop_mhz": 180, "points": 33},
         "params": {"freq_mhz": 135, "turns": 6, "diameter_mm": 778.0, "pitch_mm": 564.0,
                    "feed_height_mm": 60.0, "radius_mm": 4.0, "seg_per_turn": 20,
                    "handed": "right", "material": "copper"},
         "schema": _HELIX_SCHEMA},
        {"id": "dipole_5800", "name": "Dipole · 5.8 GHz", "group": "Dipole", "type": "dipole",
         "description": "Half-wave dipole, FPV / Wi-Fi 5.8 GHz.",
         "sweep": {"start_mhz": 5000, "stop_mhz": 6600, "points": 41},
         "params": {"freq_mhz": 5800, "length_mm": 24.1, "radius_mm": 0.25, "segments": 20,
                    "material": "copper"},
         "schema": _DIPOLE_SCHEMA},
        {"id": "dipole_433", "name": "Dipole · 433 MHz", "group": "Dipole", "type": "dipole",
         "description": "Half-wave dipole, 433 MHz ISM / LoRa.",
         "sweep": {"start_mhz": 380, "stop_mhz": 490, "points": 41},
         "params": {"freq_mhz": 433, "length_mm": 328.0, "radius_mm": 1.0, "segments": 20,
                    "material": "copper"},
         "schema": _DIPOLE_SCHEMA},
    ]


PRESETS = _presets()


def presets_payload():
    return {"backends": be.available(), "default_backend": be.default(),
            "presets": copy.deepcopy(PRESETS)}


# ----------------------------------------------------------------- analysis
def _build(kind, params):
    if kind not in BUILDERS:
        raise UserError(f"Unknown antenna type: {kind}")
    return BUILDERS[kind](params)


def _wire_fields(model, sol, theta, phi, backend):
    dirs = post.directions(theta, phi).reshape(-1, 3)
    n = be.radiation_sum(dirs, sol.src_pts, sol.src_w, sol.k, backend)
    n = n.reshape(len(theta), len(phi), 3)
    e_th, e_ph = post.unit_vectors(theta, phi)
    f_t = np.sum(n * e_th, axis=-1)
    f_p = np.sum(n * e_ph, axis=-1)
    if model["ground"]:
        low = theta > np.pi / 2 + 1e-9
        f_t[low, :] = 0
        f_p[low, :] = 0
    return f_t, f_p


def _wire_pattern(model, sol, theta, phi, backend):
    f_t, f_p = _wire_fields(model, sol, theta, phi, backend)
    eff = 1.0 - sol.p_loss / sol.p_in if sol.p_in > 0 else 1.0
    pat = post.Pattern(theta, phi, f_t, f_p, efficiency=max(min(eff, 1.0), 1e-6), ground=model["ground"])
    p_rad = radiation_intensity_scale(sol.k) * pat.p_int
    balance = (p_rad + sol.p_loss) / sol.p_in if sol.p_in > 0 else None
    return pat, balance


def _patch_solution(model, freq):
    return pm.model(freq, model["length"], model["width"], model["h"], model["eps_r"],
                    model["tan_d"], model["feed_offset"])


def _patch_pattern(model, freq, circuit, theta, phi):
    f_t, f_p = pm.far_field(theta, phi, freq, model["length"], model["width"], model["h"],
                            model["eps_r"], model["centres"])
    return post.Pattern(theta, phi, f_t, f_p, efficiency=circuit["eff"], ground=True)


def _b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<f4").tobytes()).decode("ascii")


def _sigma(params):
    return MATERIALS.get(params.get("material", "ideal"))


def analyze(kind, params, resolution_deg=2.0, backend=None):
    t_start = time.perf_counter()
    res = float(resolution_deg)
    if res not in (5, 3, 2, 1, 0.5):
        raise UserError("Resolution must be 5, 3, 2, 1 or 0.5 degrees.")
    backend = be.resolve(backend)
    freq = _num(params, "freq_mhz", 0.001, 1e6) * 1e6
    lam = C0 / freq
    model = _build(kind, params)
    theta, phi = post.make_grid(res)
    notes = list(model["notes"])
    timings = {}
    geometry = {"wires": [], "patches": [], "ground": None, "feeds": []}

    if model["kind"] == "wire":
        solver = WireSolver(model["wires"], model["feeds"], model["ground"])
        sol = solver.solve(freq, _sigma(params))
        timings.update(sol.timings)
        t0 = time.perf_counter()
        pat, balance = _wire_pattern(model, sol, theta, phi, backend)
        timings["farfield"] = (time.perf_counter() - t0) * 1e3
        zin = sol.zin
        i_max = max(float(np.max(np.abs(c))) for c in sol.node_currents) or 1.0
        pts_all = []
        for w, cur in zip(model["wires"], sol.node_currents):
            geometry["wires"].append({"role": w.role, "radius": w.radius,
                                      "points": np.round(w.points, 6).tolist(),
                                      "current": np.round(np.abs(cur) / i_max, 4).tolist()})
            pts_all.append(w.points)
        for f in model["feeds"]:
            geometry["feeds"].append(np.round(model["wires"][f.wire].points[f.node], 6).tolist())
        extent = float(np.max(np.linalg.norm(np.vstack(pts_all), axis=1)))
        if model["ground"]:
            s = float(model.get("ground_size", 2 * extent))
            geometry["ground"] = {"z": 0.0, "size": [s, s], "infinite": True}
        seg_max = float(np.max(solver.dl))
        if seg_max > lam / 8:
            notes.append(f"Warning: longest segment is λ/{lam / seg_max:.1f}; increase the segment count for accuracy.")
        if float(np.min(solver.dl / solver.rad)) < 2.0:
            notes.append("Warning: segments are shorter than twice the wire radius; the thin-wire approximation degrades.")
        info_solver = "Wire MoM (EFIE, triangle basis, Galerkin)"
        segs, unknowns = solver.nseg, solver.nbasis
    else:
        t0 = time.perf_counter()
        circuit = _patch_solution(model, freq)
        pat = _patch_pattern(model, freq, circuit, theta, phi)
        timings["farfield"] = (time.perf_counter() - t0) * 1e3
        zin, balance = circuit["z"], None
        backend = "numpy"
        ln, wd, h = model["length"], model["width"], model["h"]
        for cx, cy in model["centres"]:
            geometry["patches"].append({"center": [float(cx), float(cy), h], "size": [ln, wd],
                                        "feed": [float(cx + model["feed_offset"]), float(cy), h]})
            geometry["feeds"].append([float(cx + model["feed_offset"]), float(cy), h])
        span = np.max(np.abs(model["centres"]), axis=0) if len(model["centres"]) else np.zeros(2)
        gx, gy = 2 * span[0] + ln + 0.3 * lam, 2 * span[1] + wd + 0.3 * lam
        geometry["ground"] = {"z": 0.0, "size": [float(gx), float(gy)], "infinite": True}
        extent = float(np.hypot(span[0] + ln / 2, span[1] + wd / 2))
        notes.append(f"Resonance {circuit['f0'] / 1e6:.1f} MHz, Q ≈ {circuit['q']:.0f}, "
                     f"SWR<2 bandwidth ≈ {circuit['bw_swr2'] * 100:.1f} %, "
                     f"edge resistance ≈ {circuit['r_edge']:.0f} Ω.")
        info_solver = "Cavity / transmission-line model (analytic)"
        segs = unknowns = 0

    metrics = pat.metrics()
    metrics.update(post.match_metrics(zin))
    metrics["power_balance"] = None if balance is None else float(balance)
    geometry["extent"] = extent
    timings["total"] = (time.perf_counter() - t_start) * 1e3
    return {
        "ok": True,
        "info": {"name": model["name"], "freq_mhz": freq / 1e6, "wavelength_mm": lam * 1e3,
                 "solver": info_solver, "segments": segs, "unknowns": unknowns, "backend": backend,
                 "directions": int(len(theta) * len(phi)),
                 "timings_ms": {k: round(v, 2) for k, v in timings.items()}, "notes": notes},
        "geometry": geometry,
        "pattern": {"theta_deg": np.round(np.degrees(theta), 4).tolist(),
                    "phi_deg": np.round(np.degrees(phi), 4).tolist(),
                    "n_theta": len(theta), "n_phi": len(phi), "floor_dbi": post.FLOOR_DBI,
                    "components": {k: _b64(post.to_db(v)) for k, v in pat.lin.items()}},
        "metrics": metrics,
    }


def sweep(kind, params, start_mhz, stop_mhz, points, backend=None):
    t_start = time.perf_counter()
    points = int(points)
    if not (2 <= points <= 201):
        raise UserError("Number of points must be between 2 and 201.")
    start, stop = float(start_mhz), float(stop_mhz)
    if not (0 < start < stop):
        raise UserError("Start frequency must be positive and below the stop frequency.")
    model = _build(kind, params)
    freqs = np.linspace(start, stop, points) * 1e6
    theta, phi = post.make_grid(5.0)
    out = {k: [] for k in ("r", "x", "swr", "return_loss_db", "gain_dbi", "front_back_db")}
    solver = None
    if model["kind"] == "wire":
        solver = WireSolver(model["wires"], model["feeds"], model["ground"])
    for f in freqs:
        if solver is not None:
            sol = solver.solve(float(f), _sigma(params))
            pat, _ = _wire_pattern(model, sol, theta, phi, "numpy")
            z = sol.zin
        else:
            circuit = _patch_solution(model, float(f))
            pat = _patch_pattern(model, float(f), circuit, theta, phi)
            z = circuit["z"]
        m = pat.metrics()
        mm = post.match_metrics(z)
        out["r"].append(round(mm["z_real"], 3))
        out["x"].append(round(mm["z_imag"], 3))
        out["swr"].append(round(mm["swr"], 4))
        out["return_loss_db"].append(round(mm["return_loss_db"], 3))
        out["gain_dbi"].append(round(m["gain_dbi"], 3))
        fb = m["front_back_db"]
        out["front_back_db"].append(None if fb is None else round(fb, 3))
    return {"ok": True, "freq_mhz": np.round(freqs / 1e6, 4).tolist(), **out,
            "time_ms": round((time.perf_counter() - t_start) * 1e3, 1)}


def benchmark(kind, params, resolution_deg=1.0):
    model = _build(kind, params)
    freq = _num(params, "freq_mhz", 0.001, 1e6) * 1e6
    theta, phi = post.make_grid(float(resolution_deg))
    if model["kind"] != "wire":
        t0 = time.perf_counter()
        _patch_pattern(model, freq, _patch_solution(model, freq), theta, phi)
        ms = (time.perf_counter() - t0) * 1e3
        return {"ok": True, "directions": len(theta) * len(phi), "sources": len(model["centres"]),
                "note": "The patch model is analytic; the GPU is not used.",
                "results": [{"backend": "numpy", "farfield_ms": round(ms, 2)}]}
    sol = WireSolver(model["wires"], model["feeds"], model["ground"]).solve(freq, _sigma(params))
    dirs = post.directions(theta, phi).reshape(-1, 3)
    results = []
    for name in be.available():
        if name == "mlx":
            be.radiation_sum(dirs[:2048], sol.src_pts, sol.src_w, sol.k, name)     # warm-up
        best = np.inf
        for _ in range(2):
            t0 = time.perf_counter()
            be.radiation_sum(dirs, sol.src_pts, sol.src_w, sol.k, name)
            best = min(best, (time.perf_counter() - t0) * 1e3)
        results.append({"backend": name, "farfield_ms": round(best, 2)})
    return {"ok": True, "directions": int(dirs.shape[0]), "sources": int(sol.src_pts.shape[0]),
            "results": results}
