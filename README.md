# Antenna Analyzer

Local tool that solves, visualises and analyses 3D antenna radiation patterns.
Python core (own thin-wire Method of Moments solver + analytic patch model),
web UI (three.js, no build step).

## Run

```sh
python3 -m venv --system-site-packages .venv   # once
.venv/bin/pip install numpy mlx                # mlx optional (Apple GPU)
./run.sh                                       # → http://127.0.0.1:8812/
```

Only numpy is required. With `mlx` installed the far-field sum runs on the
Apple GPU (about 16× faster than numpy at 1° resolution); otherwise numpy is used.

## What it does

- 3D pattern (total / θ / φ / RHCP / LHCP), antenna model with current colouring
- Gain, directivity, efficiency, HPBW, front-to-back, side lobe, polarization,
  axial ratio, input impedance, SWR, return loss
- Polar cuts, frequency sweep (SWR, R/X, gain, Smith chart), CSV / JSON export
- Examples: Yagi 3 and 5 element 868 MHz, patch single and 2×2 at 2.4 GHz,
  right-hand helix 135 MHz, dipoles 433 MHz and 5.8 GHz

## Layout

| Path | Content |
|---|---|
| `core/mom.py` | Thin-wire MoM (mixed-potential EFIE, triangle basis, Galerkin, image-theory ground) |
| `core/patch.py` | Microstrip patch: cavity / transmission-line model, grounded-slab far field |
| `core/post.py` | Directivity, beamwidths, F/B, side lobes, polarization |
| `core/backend.py` | Far-field summation: numpy or MLX (GPU) |
| `core/antennas.py` | Geometry builders, presets, `analyze` / `sweep` / `benchmark` |
| `server.py` | Standard-library HTTP server, JSON API (see `API.md`) |
| `web/` | UI; three.js r170 vendored in `web/vendor/` (MIT) |

To add an antenna type: write a builder in `core/antennas.py` (returns wires +
feeds, or a patch description), register it in `BUILDERS`, add a preset with a
parameter schema.

## Model limits

- Wires: thin-wire approximation, segments should be shorter than λ/10 and
  longer than about twice the wire radius; no multi-wire junctions; booms and
  mounts are not modelled.
- Ground plane is infinite and perfectly conducting (helix, patch).
- Patch: analytic model, no mutual coupling in arrays, no finite-ground effects.
- Checks done: half-wave dipole gives 2.13 dBi and about 72 Ω; radiated power
  equals input power within 0.5 % on the wire models. Not compared against NEC
  or measurements.
