"""Write the ADS-B dipole geometry (same shapes as the FDTD model) as JSON for tools/kicad_adsb.py.

  .venv/bin/python tools/export_adsb.py out.json '{"L_gnd": 56, ...}'
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import fdtd_boards as FB  # noqa: E402
from core.fdtd_run import ADSB_DEFAULTS, COLLINEAR_DEFAULTS  # noqa: E402


def main(dst, params):
    collinear = int(params.get("n_up", 0)) > 0
    label = params.pop("label", "ADS-B 1090 MHz")
    texts = params.pop("texts", None)      # same format as tools/export_board.py; None = default labels
    p = {**ADSB_DEFAULTS, **(COLLINEAR_DEFAULTS if collinear else {}), **params}
    g = FB.adsb_collinear_geometry(**p) if collinear else FB.adsb_dipole_geometry(**p)
    s = FB.SMA_EDGE
    L = lambda a: [[round(float(x), 4), round(float(y), 4)] for x, y in a]
    bw, bl = g["board_mm"]
    y_arm = p["L_gnd"] + p["gap"]
    out = {
        "params": p, "board_mm": [bw, bl],
        "outline": L(g["outline"]),
        # rounded top corners (dipole only; the collinear outline is a plain rect)
        "corners": [] if collinear else [{"c": [round(float(c["c"][0]), 4), round(float(c["c"][1]), 4)],
                                          "r": round(float(c["r"]), 4), "a0": c["a0"], "a1": c["a1"]}
                                         for c in g.get("corners", [])],
        "bottom": [L(b) for b in g["bottom"]], "arm": L(g["arm"]), "rf_polys": [L(r) for r in g["rf_polys"] + g.get("elements", [])],
        "top_gnd": [L(t) for t in g["top_gnd"]],
        "top_lines": [[L(pts), float(w)] for pts, w in g["top_lines"]],
        "vias": L(g["vias"]),
        "sig_pad_centre": [0.0, 2.1], "gnd_pad_centre_y": (s["pad_y0"] + s["gnd_y1"]) / 2,
        "texts": texts if texts is not None else [
            [label + (f" collinear x{1 + int(p['n_up'])}" if collinear else ""), 0.0,
             y_arm + p["L_arm"] / 2, "F_SilkS", 1.5, 90.0],
            ["BMK  " + ("collinear" if collinear else "dipole") + "  FR4 1.6", 0.0, p["L_gnd"] / 2 + 6, "B_SilkS", 1.2, 90.0],
        ],
    }
    Path(dst).write_text(json.dumps(out, indent=1))
    print(dst, f"board {bw:.1f} x {bl:.1f} mm")


if __name__ == "__main__":
    main(sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})
