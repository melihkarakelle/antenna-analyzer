<div align="center">

# Antenna Analyzer

**Design, simulate and understand antennas on your Mac, from quick wire models to full-wave simulation of the whole PCB.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Apple GPU](https://img.shields.io/badge/GPU-Apple%20Metal%20(MLX)-000000?logo=apple&logoColor=white)
![three.js](https://img.shields.io/badge/UI-three.js-049EF4?logo=threedotjs&logoColor=white)
![No build step](https://img.shields.io/badge/web-no%20build%20step-2b9a55)
[![License: MIT](https://img.shields.io/badge/license-MIT-e08a1e)](LICENSE)

<img src="docs/images/hero.png" alt="Full-wave simulation of a 2×2 patch array: 3D radiation pattern over the board with surface currents" width="100%">

</div>

Antenna Analyzer runs as a local web app with a Python core. It offers three solvers of
increasing fidelity:

| | Solver | Typical run | Use it for |
|---|---|---|---|
| **Wire MoM** | Own thin-wire Method of Moments (EFIE, Galerkin, triangle basis) | milliseconds | Dipoles, Yagis, helices, any wire structure |
| **Patch model** | Analytic cavity / transmission-line model + array factor | milliseconds | Quick patch and patch-array sizing |
| **Full-wave FDTD** | 3D Yee FDTD written as custom Metal kernels on the Apple GPU | minutes, cached | The real board: every track, pad and via, FR4, the connector |

Every result comes with:
- a 3D pattern you can rotate;
- gain, directivity, efficiency, beamwidths, front-to-back, side lobes, polarization and axial ratio;
- input impedance, SWR and return loss;
- polar cuts, a frequency sweep with a Smith chart, and CSV/JSON export.

---

## Highlights

- **Simulate the PCB you actually drew.** Import an EasyEDA design and the full-wave
  solver models it as built:
  - every copper primitive on its real layer, the board outline with cut-outs, the vias;
  - 1.6 mm FR4 with its loss tangent and 35 µm copper;
  - the edge SMA as the port.
- **See where the current flows.** Surface-current density on every copper layer: a heat
  map, plus animated arrows showing the instantaneous flow.
- **Fast on a laptop.**
  - The far-field sums run on the GPU through MLX (~16× faster than numpy).
  - The FDTD time stepping is two hand-written Metal kernels (~1 Gcell/s).
- **Polite with your machine.** Full-wave runs execute in a separate low-priority process, one
  at a time. GPU memory is capped and the GPU duty cycle is limited, so the desktop stays
  responsive. Results are cached and reopen instantly.
- **Checked, not just pretty.** Each solver was validated against known results and against
  the other solvers (see [Validation](#validation)).

---

## Case study 1 · 3-element PCB Yagi for 868 MHz

An EasyEDA board: reflector, driven element with a gamma match, director, and a bottom-side
"boom" strip. It is fed by an edge SMA through a microstrip line.

<table>
<tr>
<td width="50%"><img src="docs/images/currents_yagi.png" alt="Surface current on the PCB Yagi"></td>
<td width="50%"><img src="docs/images/pattern_yagi_fdtd.png" alt="3D pattern of the PCB Yagi"></td>
</tr>
<tr>
<td align="center"><sub>Surface current at 873 MHz: strongest on the driven element and gamma arm</sub></td>
<td align="center"><sub>Full-wave pattern: end-fire beam, 6.5 dBi realized gain</sub></td>
</tr>
</table>

<img src="docs/images/yagi_results.png" alt="SWR, gain and front-to-back ratio of the PCB Yagi versus frequency" width="100%">

| Full-wave result (FR4 εr 4.4, tan δ 0.02, 1.6 mm) | |
|---|---|
| SWR < 2 at the SMA | **846 – 902 MHz** (best 1.08 at 887 MHz) |
| At 873 MHz | SWR 1.49 · 6.5 dBi realized gain · 7.0 dBi directivity · 90 % efficiency |
| Front-to-back | 10 dB at 873 MHz, 15.6 dB at 820 MHz |
| Simulation | 9.0 M cells, 54 000 steps, 16 min on an M4 (once, then cached) |

The faster wire model (MoM with quasi-static FR4 loading, dashed line) predicts the
same shape about 4 % lower in frequency. The full-wave run is the reference.

---

## Case study 2 · 2×2 patch array with a 180° phase shifter

The original drawing, simulated on 1.6 mm FR4, and a redesign of the same topology made for FR4
at 5.8 GHz:

<table>
<tr>
<td width="50%"><img src="docs/images/currents_patch_drawn.png" alt="Surface currents, original dimensions on FR4"></td>
<td width="50%"><img src="docs/images/currents_patch_fr4.png" alt="Surface currents, FR4 redesign"></td>
</tr>
<tr>
<td align="center"><sub><b>As drawn</b>: line widths made for a thin Rogers substrate; on FR4 the feed is mismatched and the beam tilts 34°</sub></td>
<td align="center"><sub><b>Redesigned for FR4</b>: new patch size, inset, 50 / 70.7 Ω widths and line lengths</sub></td>
</tr>
</table>

<img src="docs/images/patch_results.png" alt="SWR and realized gain: original versus FR4 redesign" width="100%">

| | As drawn, on FR4 | FR4 redesign |
|---|---|---|
| Realized gain | 3.1 dBi (4.28 GHz) | **8.0 dBi** (5.8 GHz) |
| Beam direction | θ = 34° | **θ = 6°** (broadside) |
| SWR < 2 | scattered, masked by loss | **5.44 – 6.02 GHz** |
| Front-to-back · side lobe | 19 dB · −14 dB | 20.5 dB · −16.7 dB |
| Efficiency | 30 % | 48 % (FR4 at 5.8 GHz) |

How the redesign was made (`core/patch_design.py`):
- Microstrip widths: Hammerstad–Jensen synthesis, cross-checked with the built-in 2D field solver.
- Line lengths: Kirschning–Jansen dispersion at 5.8 GHz.
- Patch length (11.80 mm) and inset depth (2.80 mm): tuned with a series of single-patch FDTD runs, reaching SWR 1.06 at 5.80 GHz.

---

## Case study 3 · ADS-B 1090 MHz printed dipole, edge SMA

A vertical dipole printed on 24 × 107.5 mm FR4: the bottom-layer ground is the lower arm,
the upper arm is on top, fed by a 50 Ω microstrip from an edge SMA. A 6.5 × 13 mm
low-impedance line section next to the connector does the matching, so the board needs
no parts besides the SMA. Tuned with FDTD runs of the impedance only (≈ 2 min each),
then checked with a full run (preset `fdtd_adsb_1090`).

| Full-wave result (FR4 εr 4.5, tan δ 0.02, 1.6 mm) | |
|---|---|
| At 1090 MHz | SWR 1.27 · 2.1 dBi · 95 % efficiency · omnidirectional around the board axis |
| SWR < 2 | 1021 – 1255 MHz |
| FR4 εr 4.2 … 4.7 (unfitted mesh) | SWR at 1090 MHz 1.14 … 1.06 |

The top corners (bare FR4, far from the SMA) are rounded R 8 mm; the full run with them gives
the same result.

**Collinear ×3 version** (preset `fdtd_adsb_collinear3`, 24 × 407.5 mm): the same dipole plus
two 105 mm half-wave elements, each behind a 13-pass sideways meander that reverses the current
phase. Two capacitive pads beside the feed line match it.

**Under review:** on the newer copper-fitted mesh (case study 4) the pattern holds (5.05 dBi at the
horizon), but SWR at 1090 MHz comes out at 2.4 (0.6 mm mesh), so the matching pads are being re-tuned.
The table is from the older, unfitted mesh.

| Full-wave result (mesh 0.4 mm, 9.5 M cells) | |
|---|---|
| At 1090 MHz | SWR 1.32 · 5.4 dBi peak, 5.15 dBi at the horizon · 88 % efficiency · vertical beam width 30° |
| SWR < 2 | 923 – 1159 MHz |
| FR4 εr 4.2 … 4.7 | SWR at 1090 MHz 1.64 … 1.29, horizon gain 5.1 … 5.2 dBi |

Lesson from tuning it: the meander phase depends on the mesh. On a 0.6 mm mesh 9 passes put
the beam on the horizon; the 0.4 mm check showed the beam 22° down with that design. Tune
phase-critical structures on the final mesh.

**868 MHz version** (preset `fdtd_dipole_868`, 28 × 136 mm, for LoRa / MeshCore nodes): the same
layout scaled and re-tuned: SWR 1.10 at 868 MHz and 1.37 at 915 MHz, SWR < 2 from 807 to
1056 MHz, 2.0 dBi, 95 % efficiency.

`tools/make_adsb_board.sh <dir> '<params>'` writes the KiCad board (same geometry as the
simulation, KiCad's edge-SMA footprint), runs DRC and packs the JLCPCB gerber zip
(`NAME=...` sets the file names; `n_up > 0` in the params builds the collinear).

---

## Case study 4 · Edge-SMA antennas under 150 mm, and a mesh lesson

Five more ready-to-order boards on 1.6 mm FR4 (εr 4.5), each needing only an edge SMA:

| Preset | Board (mm) | SWR | Gain | F/B | Efficiency |
|---|---|---|---|---|---|
| `fdtd_moxon_868` | 115.5 × 61.5 | 1.03 at 868 MHz | 5.5 dBi | 25 dB | 90 % |
| `fdtd_moxon_915` | 109.9 × 59.1 | 1.09 at 915 MHz, ≤ 1.37 over 902–928 | 5.5 dBi | 26 dB | 90 % |
| `fdtd_moxon_2400` | 40.2 × 26.9 | 1.13 at 2440 MHz, ≤ 1.62 over 2400–2483 | 5.1 dBi | 15 dB | 82 % |
| `fdtd_lpda_2400_6000` | 70.5 × 116.6 | ≤ 2.05 over 2.4–6 GHz, except 2.65 near 5635 MHz | 4.9–7.2 dBi | > 20 dB | 55–76 % |
| `fdtd_dipole_433` | 49.0 × 135.8 | ≤ 1.28 over 433.05–434.79 MHz, SWR < 2 only 429–442 | 1.2 dBi | – | 86 % |

- Moxon: windows cut out of the FR4 between the elements raise efficiency from about 70 % to 90 %.
- LPDA: extending the boom behind the longest element removed most of the SWR ripple.
- The 2.4 GHz Moxon and the 433 MHz dipole are narrow, so the real FR4 εr matters.

**Mesh lesson.** With a uniform grid every copper edge is rounded to the nearest cell, and the 868 MHz
Moxon moved from 868 to 886 MHz between a 0.4 and a 0.3 mm mesh. The edge-SMA boards now use a mesh
fitted to the copper edges (`fdtd_scene.fitted_axis`, thirds rule). The same antenna then gives 882, 886
and 886 MHz at 0.6, 0.4 and 0.3 mm.

`NAME=X tools/make_board.sh <dir> <moxon|lpda|meander|loaded> '<params>'` writes the KiCad board, runs DRC
and packs the gerber zip.

---

## More views

<table>
<tr>
<td width="50%"><img src="docs/images/ui_wire_mom.png" alt="Wire MoM: 5-element Yagi"></td>
<td width="50%"><img src="docs/images/ui_sweep.png" alt="Frequency sweep with Smith chart"></td>
</tr>
<tr>
<td align="center"><sub>Wire MoM: 5-element Yagi, solved in ~40 ms</sub></td>
<td align="center"><sub>Frequency sweep: SWR, R/X, gain, F/B and Smith chart</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/images/ui_light_helix.png" alt="Axial-mode helix, light theme"></td>
<td width="50%" valign="top">

**Built-in examples**

- PCB Yagi 868 MHz (wire model and full-wave)
- 2×2 phased patch array: as drawn, and FR4 redesign (full-wave)
- ADS-B 1090 MHz printed dipole with edge SMA (full-wave, ready-to-order board)
- ADS-B 1090 MHz printed collinear ×3, 5.4 dBi (full-wave, ready-to-order board)
- 868 MHz printed dipole with edge SMA for LoRa / MeshCore (full-wave, ready-to-order board)
- Moxon 868 / 915 / 2400 MHz, 2.4–6 GHz log-periodic and short 433 MHz dipole, all printed with edge SMA (full-wave, ready-to-order boards)
- Yagi 3 and 5 elements, 868 MHz
- Patch single and 2×2, 2.4 GHz
- 2×2 patch with 180° phase shifter, 5.97 GHz
- Right-hand axial-mode helix, 135 MHz (RHCP)
- Half-wave dipoles, 433 MHz and 5.8 GHz

Light and dark themes; every view can be opened by URL (see below).

</td>
</tr>
</table>

---

## Quick start

```sh
git clone https://github.com/melihkarakelle/antenna-analyzer.git
cd antenna-analyzer
python3 -m venv --system-site-packages .venv
.venv/bin/pip install numpy mlx matplotlib   # mlx: Apple GPU (required for full-wave)
./run.sh                                      # → http://127.0.0.1:8812/
```

Only `numpy` is needed for the wire and patch models; without `mlx` they fall back to the CPU.
Full-wave FDTD needs an Apple-silicon Mac with `mlx`.

### Importing your own board

1. In EasyEDA Standard: **Document → Export → EasyEDA Source** (`.json`).
2. In the app: **Import EasyEDA PCB…**. You get two presets: a fast wire model and a full-wave one.
3. The connector is found automatically: the footprint with one single-layer signal pad and multi-layer ground pads.

### Shareable views

Any view can be opened directly, e.g.
`http://127.0.0.1:8812/?preset=fdtd_patch_fr4&view=top&pattern=0&currents=1&model=1.8`

| Parameter | Values |
|---|---|
| `preset` | preset id (see `/api/presets`) |
| `view` | `iso`, `top`, `side`, `front` |
| `pattern` / `currents` / `anim` | `0` or `1` |
| `model`, `opacity` | model size (0.1–2.5), pattern opacity (0.15–1) |
| `tab`, `theme`, `scale` | `cuts`/`sweep`/`speed`/`data`, `dark`/`light`, `20`/`30`/`40`/`lin` |

---

## How it works

```mermaid
flowchart LR
    UI["Web UI<br/>three.js · canvas charts"] -- JSON API --> S["server.py<br/>stdlib HTTP"]
    S --> M["Wire MoM<br/>core/mom.py"]
    S --> P["Patch model<br/>core/patch.py"]
    S -- job queue --> J["FDTD job process<br/>low priority"]
    J --> F["Yee FDTD<br/>Metal kernels · CPML"]
    M --> FF["Far field<br/>MLX GPU sum"]
    F --> NF["Near-to-far transform<br/>surface currents · losses"]
    E["EasyEDA .json"] --> I["core/easyeda.py<br/>core/fdtd_boards.py"] --> M & J
```

**Wire MoM** (`core/mom.py`)
- Mixed-potential EFIE with triangle basis functions and Galerkin testing.
- Wires join anywhere: nodes merged into a graph.
- Infinite ground plane by image theory; skin-effect loss.
- **Printed strips**: thin wires of radius w/4. The substrate enters as the change of each strip's inverse capacitance (2D finite-difference solve, `core/quasistatic.py`), applied to smoothed charge, like insulated wires in NEC-4. Close parallel strips are coupled.

**Full-wave FDTD** (`core/fdtd.py`, `core/fdtd_scene.py`)
- **Grid and solver**: graded Yee grid, CFS-CPML boundaries, per-edge material table (air, FR4, interfaces, copper, port).
- **Ports**: resistive voltage source; edge SMA between pads, or a coaxial probe through the board.
- **One broadband run** gives the impedance over the whole band.
- **At 13 frequencies**:
  - near-to-far transform on a closed box → pattern and radiated power;
  - surface currents J = n × (H⁺ − H⁻) on every copper layer;
  - copper loss from the skin resistance;
  - dielectric loss from the power balance.

### Project layout

| Path | Content |
|---|---|
| `core/mom.py` | Thin-wire MoM with junctions, ground images, dielectric loading |
| `core/quasistatic.py` | 2D cross-section solver: strip loading, microstrip Z0 / εeff |
| `core/patch.py`, `core/patch_design.py` | Analytic patch model; phased-array design for any substrate |
| `core/easyeda.py` | EasyEDA → strip network, connector feed, microstrip feed line |
| `core/fdtd.py` | GPU FDTD (Metal kernels via `mx.fast.metal_kernel`), resource limits |
| `core/fdtd_scene.py`, `core/fdtd_boards.py` | Board rasterisation, post-processing; board builders |
| `core/fdtd_run.py`, `core/fdtd_job.py` | Job spec, cache, API payload; job process |
| `core/antennas.py` | Presets, builders, `analyze` / `sweep` / `benchmark` |
| `tools/` | Printed antennas → KiCad board + gerbers (`make_adsb_board.sh`, `make_board.sh`, need KiCad 10) |
| `server.py`, `API.md` | HTTP server, job queue; API contract |
| `web/` | UI (three.js r170 vendored, MIT) |
| `designs/` | Imported EasyEDA boards |

---

## Validation

| Check | Result |
|---|---|
| Half-wave dipole, wire MoM | 2.13 dBi, ≈ 72 Ω; radiated = input power within 0.5 % |
| Strip dipole: FDTD vs wire MoM | Directivity 2.13 vs 2.13 dBi; resonance within ≈ 5 % |
| FDTD power balance (lossless) | Near-to-far radiated / port power = 1.00 (Poynting cross-check 0.99) |
| 2D solver vs textbook | 50 Ω microstrip on 1.6 mm FR4: 3.0 mm → 50.1 Ω, εeff 3.34 |
| Printed dipole on FR4, 868 MHz | Resonant length 129 mm; matches the driven element of the PCB Yagi |

Not yet compared with measurements (VNA) or a commercial solver.

## Model limits

- FDTD copper is an infinitely thin perfect conductor; the 35 µm thickness enters only the loss, which is valid since the skin depth is ≈ 1–2 µm.
- Not modelled: the connector body and coax cable (cable assumed choked), surface roughness.
- FR4 loss is set for the band centre; εr of real FR4 varies (4.2–4.6), which shifts resonances by a few %.
- Wire MoM: thin-wire approximation (segments λ/10 … 2× radius); booms and mounts are not modelled.
- Patch model (analytic presets): no mutual coupling, infinite ground.

## License

MIT, see [LICENSE](LICENSE).

<sub>three.js © its authors (MIT), vendored in `web/vendor/`. Images in `docs/images/` are screenshots and plots produced by this tool.</sub>
