"""Full-wave board simulation: run, cache and turn into the analyzer's API payload.

The FDTD run itself happens in a separate low-priority process (core/fdtd_job.py)
so the web server stays responsive and a run can be cancelled. Results are
cached in cache/fdtd/<key>.npz; the payload for any of the recorded
frequencies is then built instantly.
"""
from __future__ import annotations

import base64
import hashlib
import inspect
import json
import math
import time
from pathlib import Path

import numpy as np

from . import fdtd as F
from . import fdtd_boards as FB
from . import fdtd_scene as S
from . import patch_design as PD
from . import post

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "fdtd"
DESIGNS = ROOT / "designs"
VERSION = 3

MESH = {"coarse": 1.5, "normal": 1.0, "fine": 0.75}
ADSB_DEFAULTS = {"L_gnd": 52.0, "L_arm": 50.0, "W_gnd": 22.0, "W_arm": 10.0, "gap": 2.0, "w50": 3.0,
                 "taper": 0.0, "sec_w": 0.0, "sec_y": 9.0, "sec_l": 0.0, "corner_r": 8.0, "pad_y": 0.0, "pad_w": 0.0, "pad_l": 0.0}
GENERIC = {"fdtd_moxon": "moxon", "fdtd_lpda": "lpda", "fdtd_meander": "meander", "fdtd_loaded": "loaded",
           "fdtd_yagi": "yagi"}


def generic_defaults(kind):
    """Geometry parameters (name -> default) of a generic edge-SMA board type."""
    sig = inspect.signature(FB.GEOMETRIES[GENERIC[kind]])
    return {k: float(v.default) for k, v in sig.parameters.items()}


COLLINEAR_DEFAULTS = {"n_up": 2, "L_e": 105.0, "W_e": 8.0, "m_w": 18.0, "m_n": 4, "m_pitch": 2.4,
                      "m_tw": 0.8, "m_lead": 1.5}


# ----------------------------------------------------------------- job spec
def job_spec(kind, params):
    """Normalised description of a board run (everything that changes the result)."""
    p = params
    spec = {"version": VERSION, "kind": kind, "eps_r": float(p.get("eps_r", 4.4)),
            "h_mm": float(p.get("h_mm", 1.6)), "tan_d": float(p.get("tan_d", 0.02)),
            "copper_um": float(p.get("copper_um", 35)), "mesh": p.get("mesh", "normal")}
    if spec["mesh"] not in MESH:
        raise ValueError("Mesh must be coarse, normal or fine.")
    if not (1.0 <= spec["eps_r"] <= 20 and 0.1 <= spec["h_mm"] <= 10 and 0 <= spec["tan_d"] <= 0.1):
        raise ValueError("Substrate parameter out of range.")
    if kind == "fdtd_pcb":
        name = Path(str(p.get("file", ""))).name
        path = DESIGNS / name
        if not name or not path.is_file():
            raise ValueError(f"Design file not found: {name}")
        spec["file"] = name
        spec["file_sha"] = hashlib.sha1(path.read_bytes()).hexdigest()[:16]
        spec["band"] = [float(p.get("band_lo_mhz", 700)), float(p.get("band_hi_mhz", 1100))]
        spec["cell_mm"] = 0.4
    elif kind == "fdtd_patch2x2":
        spec["band"] = [float(p.get("band_lo_mhz", 3000)), float(p.get("band_hi_mhz", 6500))]
        spec["cell_mm"] = 0.3
        spec["w50_mm"] = float(p.get("w50_mm", 1.6))
        spec["w70_mm"] = float(p.get("w70_mm", 0.9))
        spec["inset_mm"] = float(p.get("inset_mm", 5.0))
        spec["slot_mm"] = float(p.get("slot_mm", 0.8))
    elif kind == "fdtd_patch_fr4":
        spec["band"] = [float(p.get("band_lo_mhz", 4600)), float(p.get("band_hi_mhz", 7000))]
        spec["cell_mm"] = 0.3
        spec["f0_mhz"] = float(p.get("f0_mhz", 5800))
        spec["L_mm"] = float(p.get("L_mm", 11.8))
        spec["inset_mm"] = float(p.get("inset_mm", 2.8))
        spec["slot_mm"] = float(p.get("slot_mm", 1.0))
        spec["pitch_lambda"] = float(p.get("pitch_lambda", 0.55))
    elif kind == "fdtd_adsb_collinear":
        spec["band"] = [float(p.get("band_lo_mhz", 850)), float(p.get("band_hi_mhz", 1350))]
        spec["cell_mm"] = 0.4
        spec["f0_mhz"] = float(p.get("f0_mhz", 1090))
        for k, v in {**ADSB_DEFAULTS, **COLLINEAR_DEFAULTS}.items():
            spec[k] = float(p.get(k, v))
        if float(p.get("tip_r", 0)) > 0:      # only when used, so older cached results stay valid
            spec["tip_r"] = float(p["tip_r"])
    elif kind in GENERIC:
        spec["f0_mhz"] = float(p.get("f0_mhz", 868))
        spec["band"] = [float(p.get("band_lo_mhz", 0.78 * spec["f0_mhz"])), float(p.get("band_hi_mhz", 1.24 * spec["f0_mhz"]))]
        spec["cell_mm"] = 0.4
        for k, v in generic_defaults(kind).items():
            spec[k] = float(p.get(k, v))
    elif kind == "fdtd_adsb":
        spec["band"] = [float(p.get("band_lo_mhz", 850)), float(p.get("band_hi_mhz", 1350))]
        spec["cell_mm"] = 0.4
        spec["f0_mhz"] = float(p.get("f0_mhz", 1090))
        for k, v in ADSB_DEFAULTS.items():
            spec[k] = float(p.get(k, v))
    else:
        raise ValueError(f"Unknown full-wave type: {kind}")
    if kind in GENERIC or kind in ("fdtd_adsb", "fdtd_adsb_collinear"):
        spec["mesh_fit"] = 1                  # grid lines on the copper edges (see fdtd_scene.fitted_axis)
    lo, hi = spec["band"]
    if not (0 < lo < hi and hi / lo <= 3):
        raise ValueError("Band: start must be below stop (ratio at most 3).")
    spec["cell_mm"] *= MESH[spec["mesh"]]
    return spec


def spec_key(spec):
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]


def cache_path(spec):
    return CACHE / f"{spec_key(spec)}.npz"


def make_board(spec):
    eps, tan_d, h, t = spec["eps_r"], spec["tan_d"], spec["h_mm"] * 1e-3, spec["copper_um"] * 1e-6
    if spec["kind"] == "fdtd_pcb":
        text = (DESIGNS / spec["file"]).read_text(encoding="utf-8")
        return FB.board_from_easyeda(text, eps, tan_d, h, t)
    if spec["kind"] == "fdtd_adsb_collinear":
        keys = {**ADSB_DEFAULTS, **COLLINEAR_DEFAULTS}
        return FB.board_adsb_collinear(eps, tan_d, h, t, tip_r=spec.get("tip_r", 0.0),
                                       **{k: spec[k] for k in keys})
    if spec["kind"] in GENERIC:
        return FB.board_generic(GENERIC[spec["kind"]], eps, tan_d, h, t,
                                **{k: spec[k] for k in generic_defaults(spec["kind"])})
    if spec["kind"] == "fdtd_adsb":
        return FB.board_adsb_dipole(eps, tan_d, h, t, **{k: spec[k] for k in ADSB_DEFAULTS})
    if spec["kind"] == "fdtd_patch_fr4":
        d = PD.design(spec["f0_mhz"] * 1e6, eps, h, tan_d, spec["pitch_lambda"], spec["slot_mm"] * 1e-3,
                      spec["L_mm"] * 1e-3, spec["inset_mm"] * 1e-3)
        return PD.board_array(d, t)
    return FB.board_patch2x2(eps, tan_d, h, t, spec["w50_mm"] * 1e-3, spec["w70_mm"] * 1e-3,
                             spec["inset_mm"] * 1e-3, spec["slot_mm"] * 1e-3)


def dft_freqs(spec, n=13):
    lo, hi = spec["band"]
    span = hi - lo
    f = list(np.linspace(lo + 0.1 * span, hi - 0.1 * span, n))
    if spec.get("f0_mhz"):                    # always record the design frequency exactly
        f = sorted(set(f + [spec["f0_mhz"]]))
    return np.array(f) * 1e6


# ----------------------------------------------------------------- simulate (job process)
def simulate(spec, progress=None, cancel=None):
    board = make_board(spec)
    lo, hi = (v * 1e6 for v in spec["band"])
    sc = S.build_scene(board, lo, hi, cell=spec["cell_mm"] * 1e-3, fit=bool(spec.get("mesh_fit")))
    sol = F.Solver(sc)
    fq = dft_freqs(spec)
    t0 = time.perf_counter()
    raw = sol.run(lo, hi, fq, progress=progress, cancel=cancel, max_wall=3600, decay_db=-45)
    # broadband port impedance
    fs = np.linspace(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo), 161)
    z_sweep, _, _ = S.port_impedance(raw, sol, fs)
    z_dft, v_dft, i_dft = S.port_impedance(raw, sol, fq)
    th, ph = post.make_grid(2.0)
    out = {"spec": json.dumps(spec), "sweep_f": fs, "sweep_z": z_sweep, "dft_f": fq, "dft_z": z_dft,
           "steps": raw["steps"], "cells": raw["cells"], "run_s": raw["time_s"],
           "grid_shape": np.array(sc.grid.shape), "dt": raw["dt"]}
    p_in, p_rad, p_cu = [], [], []
    for fi, f in enumerate(fq):
        ft, fp, scale = S.far_field(raw, sol, fi, th, ph)
        pat = post.Pattern(th, ph, ft, fp)
        p_rad.append(scale * pat.p_int)
        p_in.append(0.5 * np.real(v_dft[fi] * np.conj(i_dft[fi])))
        cur = S.surface_currents(raw, sol, fi)
        p_cu.append(S.conductor_loss(cur, sc.grid, f, board))
        out[f"ft_{fi}"] = ft.astype(np.complex64)
        out[f"fp_{fi}"] = fp.astype(np.complex64)
        for layer in S.current_map(cur, sc.grid, max_cells=40000):
            nm = layer["name"]
            if fi == 0:
                out[f"cells_{nm}"] = np.stack([layer["cx"], layer["cy"], layer["sx"], layer["sy"]]).astype(np.float32)
                out[f"z_{nm}"] = np.array(sc.grid.z[layer["k"]])
            out[f"j_{nm}_{fi}"] = np.stack([layer["jx"], layer["jy"]]).astype(np.complex64)
    out["p_in"], out["p_rad"], out["p_cu"] = np.array(p_in), np.array(p_rad), np.array(p_cu)
    out["layers"] = np.array([l for l in ("bottom", "top") if f"cells_{l}" in out])
    out["outline"] = np.array(json.dumps([o.tolist() for o in board.outline]))
    out["port_pos"] = np.array(board.port["pos"])
    out["h"] = np.array(board.h)
    out["notes"] = np.array(json.dumps(getattr(board, "notes", [])))
    out["post_s"] = time.perf_counter() - t0 - raw["time_s"]
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cache_path(spec).with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(cache_path(spec))
    return cache_path(spec)


# ----------------------------------------------------------------- payload (server)
def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def payload(spec, freq_mhz, name):
    d = np.load(cache_path(spec), allow_pickle=False)
    fq = d["dft_f"]
    fi = int(np.argmin(np.abs(fq - freq_mhz * 1e6)))
    f = float(fq[fi])
    th, ph = post.make_grid(2.0)
    p_in, p_rad, p_cu = d["p_in"], d["p_rad"], d["p_cu"]
    eff = np.clip((p_rad - p_cu) / p_in, 1e-4, 1.0)
    pat = post.Pattern(th, ph, d[f"ft_{fi}"].astype(complex), d[f"fp_{fi}"].astype(complex), efficiency=float(eff[fi]))
    m = pat.metrics()
    z = complex(d["dft_z"][fi])
    m.update(post.match_metrics(z))
    m["power_balance"] = None

    # gain and F/B at every recorded frequency (for the sweep charts)
    g_f, fb_f = [], []
    for k in range(len(fq)):
        pk = post.Pattern(th, ph, d[f"ft_{k}"].astype(complex), d[f"fp_{k}"].astype(complex), efficiency=float(eff[k]))
        mk = pk.metrics()
        g_f.append(mk["gain_dbi"])
        fb_f.append(mk["front_back_db"])
    sf, sz = d["sweep_f"], d["sweep_z"]
    mm = [post.match_metrics(complex(v)) for v in sz]
    inside = (sf >= fq[0]) & (sf <= fq[-1])
    gain_i = np.where(inside, np.interp(sf, fq, g_f), np.nan)
    fb_i = np.where(inside, np.interp(sf, fq, [v if v is not None else np.nan for v in fb_f]), np.nan)
    tidy = lambda arr: [None if not np.isfinite(v) else round(float(v), 3) for v in arr]
    sweep = {"ok": True, "freq_mhz": np.round(sf / 1e6, 3).tolist(),
             "r": [round(x["z_real"], 3) for x in mm], "x": [round(x["z_imag"], 3) for x in mm],
             "swr": [round(x["swr"], 4) for x in mm], "return_loss_db": [round(x["return_loss_db"], 3) for x in mm],
             "gain_dbi": tidy(gain_i), "front_back_db": tidy(fb_i), "time_ms": 0,
             "note": "Full-wave: impedance from one broadband run; gain/F-B interpolated between "
                     f"{len(fq)} far-field frequencies."}

    # geometry: board outline, copper cells, port
    h = float(d["h"])
    zc = h / 2
    outline = json.loads(str(d["outline"]))
    board_lines = [[[p[0], p[1], 0.0] for p in poly + [poly[0]]] for poly in outline]
    copper, currents = [], []
    for nm in [str(x) for x in d["layers"]]:
        cells = d[f"cells_{nm}"]
        zl = float(d[f"z_{nm}"]) - zc
        j = d[f"j_{nm}_{fi}"]
        copper.append({"name": nm, "z": zl, "n": int(cells.shape[1]), "cells": _b64(cells.T)})
        currents.append({"name": nm, "jx_re": _b64(j[0].real), "jx_im": _b64(j[0].imag),
                         "jy_re": _b64(j[1].real), "jy_im": _b64(j[1].imag),
                         "max": float(np.max(np.hypot(np.abs(j[0]), np.abs(j[1])))) if j.size else 0.0})
    pp = d["port_pos"]
    allc = np.hstack([d[f"cells_{str(nm)}"][:2] for nm in d["layers"]])
    extent = float(np.max(np.hypot(allc[0], allc[1])))
    notes = json.loads(str(d["notes"]))
    lam = 299792458.0 / f
    notes = [
        f"Full-wave FDTD of the whole board: FR4 εr {spec['eps_r']}, tan δ {spec['tan_d']}, "
        f"{spec['h_mm']} mm thick; copper {spec['copper_um']:.0f} µm (infinitely thin perfect conductor in "
        "the field solution, its skin resistance gives the copper loss).",
        f"Mesh {spec['cell_mm']:.2f} mm over the board, {int(d['cells']) / 1e6:.1f} M cells, "
        f"{int(d['steps'])} time steps, {float(d['run_s']):.0f} s on the GPU.",
        f"Power split at {f / 1e6:.0f} MHz (of the power accepted at the port): radiated "
        f"{100 * (p_rad[fi] - p_cu[fi]) / p_in[fi]:.1f} %, dielectric {100 * (p_in[fi] - p_rad[fi]) / p_in[fi]:.1f} %, "
        f"copper {100 * p_cu[fi] / p_in[fi]:.1f} %.",
        f"Pattern and currents are at the nearest recorded frequency ({f / 1e6:.0f} MHz); recorded: "
        + ", ".join(f"{v / 1e6:.0f}" for v in fq) + " MHz.",
    ] + notes
    return {
        "ok": True,
        "info": {"name": name, "freq_mhz": f / 1e6, "wavelength_mm": lam * 1e3,
                 "solver": "FDTD full-wave (GPU, Metal)", "segments": 0, "unknowns": 0, "backend": "mlx",
                 "directions": int(len(th) * len(ph)), "cells": int(d["cells"]), "steps": int(d["steps"]),
                 "timings_ms": {"farfield": 0.0, "total": float(d["run_s"]) * 1e3}, "notes": notes,
                 "recorded_mhz": [round(float(v) / 1e6, 1) for v in fq]},
        "geometry": {"wires": [], "patches": [], "ground": None, "extent": extent,
                     "feeds": [[float(pp[0]), float(pp[1]), h / 2]], "board": board_lines, "copper": copper},
        "currents": {"freq_mhz": f / 1e6, "layers": currents},
        "pattern": {"theta_deg": np.round(np.degrees(th), 4).tolist(), "phi_deg": np.round(np.degrees(ph), 4).tolist(),
                    "n_theta": len(th), "n_phi": len(ph), "floor_dbi": post.FLOOR_DBI,
                    "components": {k: _b64(post.to_db(v)) for k, v in pat.lin.items()}},
        "metrics": m,
        "sweep": sweep,
    }
