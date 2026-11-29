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
  2×2 patch array with 180° phase shifter at 5.97 GHz, right-hand helix 135 MHz,
  dipoles 433 MHz and 5.8 GHz
- **EasyEDA PCB import** ("Import EasyEDA PCB…"): printed wire-type antennas
  from an EasyEDA Standard JSON export; stored in `designs/`. Your 868 MHz
  PCB Yagi is included as a preset.

## Layout

| Path | Content |
|---|---|
| `core/mom.py` | Thin-wire MoM (mixed-potential EFIE, triangle basis, Galerkin, image-theory ground) |
| `core/patch.py` | Microstrip patch: cavity / transmission-line model, grounded-slab far field |
| `core/post.py` | Directivity, beamwidths, F/B, side lobes, polarization |
| `core/easyeda.py` | EasyEDA Standard JSON → strip network, connector feed, microstrip feed line |
| `core/quasistatic.py` | 2D finite-difference cross-section solver: substrate loading of strips, microstrip Z0 / εeff |
| `core/backend.py` | Far-field summation: numpy or MLX (GPU) |
| `core/antennas.py` | Geometry builders, presets, `analyze` / `sweep` / `benchmark` |
| `server.py` | Standard-library HTTP server, JSON API (see `API.md`) |
| `web/` | UI; three.js r170 vendored in `web/vendor/` (MIT) |

To add an antenna type: write a builder in `core/antennas.py` (returns wires +
feeds, or a patch description), register it in `BUILDERS`, add a preset with a
parameter schema.

## Printed (PCB) antennas

- Copper tracks, arcs and strip-shaped copper areas on top/bottom become thin
  wires (radius = width/4), flattened into one plane; touching strips and vias
  form junctions.
- Substrate: each strip gets the change of its per-unit-length inverse
  capacitance caused by the slab (2D quasi-static solve), added to the MoM
  scalar-potential term like NEC-4's insulated wire; close parallel strips also
  get their mutual term. The correction is applied to charge smoothed over a few
  mm, so it acts on the antenna-scale charge only. Loss tangent gives dielectric
  loss.
- Feed: the connector's single-layer pad is the signal. Its trace, while it runs
  over copper on the other layer, is a microstrip line (Z0, εeff from the 2D
  solver) and is not part of the radiating model; the port is where it leaves
  that copper. Impedance/SWR are given at the connector.
- Not modelled: the coax cable (assumed choked), dielectric between different
  strips except close parallel pairs, finite-board edge effects on the slab.

## Full-wave board analysis (FDTD)

Presets marked "full-wave (FDTD)" simulate the whole board directly from its
layout: every track, arc, copper area, pad and via on its real layer, the FR4
substrate (εr, tan δ, thickness, board outline with cut-outs), copper of the
given thickness and the real port (edge SMA between signal and ground pads, or
a coaxial probe through the board).

- `core/fdtd.py`: Yee FDTD on a graded grid as two custom Metal kernels (MLX),
  CPML boundaries, resistive voltage-source port, running DFTs.
- `core/fdtd_scene.py`: rasterisation, port impedance from one broadband run,
  near-to-far transform on a closed box, surface currents
  J = n × (H⁺ − H⁻) on every copper layer, copper loss from the skin resistance.
- `core/fdtd_boards.py`: EasyEDA board → FDTD board; the 2×2 phased patch array
  traced from its drawing.
- Runs go to a separate low-priority process (`core/fdtd_job.py`), one at a
  time, with a GPU memory limit (3 GB) and ~60 % GPU duty cycle so the desktop
  stays responsive; results are cached in `cache/fdtd/`.
- Checked against the MoM solver on a strip dipole: same directivity
  (2.13 dBi), radiated/accepted power 1.00, resonance within ~5 %.
- `core/patch_design.py`: the 2×2 phased array redesigned for any substrate
  (Hammerstad-Jensen microstrip synthesis, Kirschning-Jansen dispersion);
  preset "FR4 redesign 5.8 GHz" uses patch length 11.80 mm and inset 2.80 mm
  tuned with single-patch FDTD runs (SWR 1.06 at 5.80 GHz).
- The UI shows the surface current on the copper (magnitude, and animated
  instantaneous flow with arrows).

## Model limits

- Wires: thin-wire approximation, segments should be shorter than λ/10 and
  longer than about twice the wire radius; no multi-wire junctions; booms and
  mounts are not modelled.
- Ground plane is infinite and perfectly conducting (helix, patch).
- Patch: analytic model, no mutual coupling in arrays, no finite-ground effects.
- Checks done: half-wave dipole gives 2.13 dBi and about 72 Ω; radiated power
  equals input power within 0.5 % on the wire models. Not compared against NEC
  or measurements.
