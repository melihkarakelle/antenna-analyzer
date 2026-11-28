# Antenna Analyzer — server API (contract between Python core and web UI)

Server: `python server.py` → http://127.0.0.1:8812/ . Static files come from `web/`
(`/` → `web/index.html`). All API bodies are JSON. Lengths are **metres** unless a key
ends in `_mm`. Angles are degrees. Coordinate system: **Z up**, theta measured from +Z
(0..180), phi from +X toward +Y (0..360).

## GET /api/presets

```json
{
  "backends": ["numpy", "mlx"],
  "default_backend": "mlx",
  "presets": [
    {
      "id": "yagi3_868",
      "name": "Yagi 3-element · 868 MHz",
      "group": "Yagi",
      "type": "yagi",
      "description": "short text",
      "sweep": {"start_mhz": 780, "stop_mhz": 960, "points": 41},
      "params": {"freq_mhz": 868, "...": 0},
      "schema": [
        {"key": "freq_mhz", "label": "Frequency", "unit": "MHz", "min": 1, "max": 20000, "step": 1},
        {"key": "radius_mm", "label": "Wire radius", "unit": "mm", "min": 0.05, "max": 20, "step": 0.05},
        {"key": "handed", "label": "Winding sense", "options": [{"value": "right", "label": "Right-hand (RHCP)"}, {"value": "left", "label": "Left-hand (LHCP)"}]}
      ]
    }
  ]
}
```

`schema` drives the parameter form: numeric entries have min/max/step (+ optional
`unit`); entries with `options` are selects. The current values live in `params`
(same keys). Presets (7): yagi3_868, yagi5_868, patch1_2400, patch4_2400, helix_135,
dipole_5800, dipole_433.

## POST /api/analyze

Request:

```json
{"type": "yagi", "params": {"freq_mhz": 868}, "resolution_deg": 2, "backend": "mlx"}
```

`resolution_deg` ∈ {5, 3, 2, 1, 0.5}. Response:

```json
{
  "ok": true,
  "info": {
    "name": "Yagi-Uda, 3 elements",
    "freq_mhz": 868.0,
    "wavelength_mm": 345.4,
    "solver": "Wire MoM (EFIE, triangle basis, Galerkin)",
    "segments": 63, "unknowns": 60,
    "backend": "mlx",
    "timings_ms": {"fill": 3.1, "solve": 0.4, "farfield": 6.0, "total": 11.2},
    "notes": ["model assumptions and warnings"]
  },
  "geometry": {
    "extent": 0.35,
    "wires": [
      {"role": "Reflector", "radius": 0.002,
       "points": [[0,-0.08,0],[0,-0.07,0]],
       "current": [0.0, 0.42]}
    ],
    "patches": [{"center": [0,0,0.0016], "size": [0.029, 0.038], "feed": [0.005, 0, 0.0016]}],
    "ground": {"z": 0, "size": [0.2, 0.2], "infinite": true},
    "feeds": [[0,0,0]]
  },
  "pattern": {
    "theta_deg": [0, 2, 4],
    "phi_deg": [0, 2, 4],
    "n_theta": 91, "n_phi": 181,
    "floor_dbi": -60,
    "components": {
      "total": "<base64 Float32 little-endian, n_theta*n_phi, row-major [theta][phi], dBi>",
      "theta": "...", "phi": "...", "rhcp": "...", "lhcp": "..."
    }
  },
  "metrics": {
    "gain_dbi": 7.9, "directivity_dbi": 7.9, "efficiency": 1.0,
    "peak_theta": 90, "peak_phi": 0,
    "hpbw_e_deg": 62.0, "hpbw_h_deg": 98.0,
    "front_back_db": 14.2, "sidelobe_db": -12.0,
    "polarization": "Linear (horizontal, Y)", "axial_ratio_db": 40.0,
    "z_real": 48.2, "z_imag": 3.1, "swr": 1.08, "return_loss_db": 28.1,
    "power_balance": 0.998
  }
}
```

- `geometry.wires[].current` = |I| per point, normalised 0..1 over the whole antenna
  (same length as `points`). `patches`, `ground` may be empty list / null. `extent` =
  radius of the bounding sphere of the antenna (metres) — use it to scale the model.
- `phi_deg` includes both 0 and 360 (closed seam). Values are clamped at `floor_dbi`.
- `total` is gain (dBi) for total power; the others are partial gains for the
  theta (vertical), phi (horizontal), right-circular and left-circular components.
- metric values can be `null` when not applicable (e.g. sidelobe on a dipole).
- `power_balance` = radiated power / input power (≈1 on a lossless wire model;
  null for the patch model).
- Error: HTTP 400 `{"ok": false, "error": "message"}`.

## POST /api/sweep

Request: `{"type": "yagi", "params": {...}, "start_mhz": 780, "stop_mhz": 960, "points": 41, "backend": "mlx"}`

Response:

```json
{"ok": true, "freq_mhz": [780, 784.5], "r": [..], "x": [..], "swr": [..],
 "return_loss_db": [..], "gain_dbi": [..], "front_back_db": [..], "time_ms": 420}
```

`front_back_db` entries may be null. SWR is for 50 Ω.

## POST /api/benchmark

Request: `{"type": "...", "params": {...}, "resolution_deg": 1}` → 
`{"ok": true, "directions": 65341, "sources": 380, "results": [{"backend": "numpy", "farfield_ms": 812.0}, {"backend": "mlx", "farfield_ms": 41.0}]}`
