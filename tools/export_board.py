"""Write a generic edge-SMA antenna geometry (same shapes as the FDTD model) as JSON for
tools/kicad_board.py.

  .venv/bin/python tools/export_board.py out.json <moxon|lpda|meander|loaded|yagi> '{"A": 100, ..., "texts": [...]}'

"texts": [[text, x, y, "F_SilkS"|"B_SilkS", size, angle(, stroke/size = 0.15)], ...]
(mm, SMA edge at y = 0).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import fdtd_boards as FB  # noqa: E402


def main(dst, kind, params):
    texts = params.pop("texts", [])
    g = FB.GEOMETRIES[kind](**params)
    s = FB.SMA_EDGE
    L = lambda a: [[round(float(x), 4), round(float(y), 4)] for x, y in np.asarray(a)]
    bw, bl = g["board_mm"]
    out = {
        "kind": kind, "params": params, "board_mm": [bw, bl],
        "outline": L(g["outline"]), "holes": [L(h) for h in g.get("holes", [])],
        "corners": [{"c": [round(float(c["c"][0]), 4), round(float(c["c"][1]), 4)], "r": round(float(c["r"]), 4),
                     "a0": c["a0"], "a1": c["a1"]} for c in g.get("corners", [])],
        "items": [{"layer": it["layer"], "net": it["net"], "kind": it["kind"], "pts": L(it["pts"]),
                   "w": round(it["w"], 4)} for it in g["items"]],
        "vias": [[round(float(x), 4), round(float(y), 4), n] for x, y, n in g["vias"]],
        "sig_pad_centre": [0.0, 2.1], "gnd_pad_centre_y": (s["pad_y0"] + s["gnd_y1"]) / 2,
        "dc_short": bool(g.get("dc_short", False)), "texts": texts,
    }
    Path(dst).write_text(json.dumps(out, indent=1))
    print(dst, f"board {bw:.1f} x {bl:.1f} mm")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
