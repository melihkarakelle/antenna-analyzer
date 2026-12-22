#!/bin/bash
# Build a generic edge-SMA antenna KiCad board (moxon / lpda / meander / loaded) + JLCPCB gerber zip.
#   NAME=X tools/make_board.sh <out dir> <kind> '<params json>'
set -euo pipefail
OUT=${1:?out dir}; KIND=${2:?kind}; PARAMS=${3:-"{}"}
HERE=$(cd "$(dirname "$0")/.." && pwd)
KPY=/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3
KCLI=/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli
NAME=${NAME:-Antenna}
PROD="$OUT/production"
mkdir -p "$PROD/gerber"
"$HERE/.venv/bin/python" "$HERE/tools/export_board.py" "$OUT/$NAME.geometry.json" "$KIND" "$PARAMS"
"$KPY" "$HERE/tools/kicad_board.py" "$OUT/$NAME.geometry.json" "$OUT/$NAME.kicad_pcb" 2>/dev/null
"$KCLI" pcb drc --severity-all --schematic-parity=false -o "$OUT/drc.txt" "$OUT/$NAME.kicad_pcb" >/dev/null 2>&1 || \
  "$KCLI" pcb drc --severity-all -o "$OUT/drc.txt" "$OUT/$NAME.kicad_pcb" >/dev/null
grep -E "Found" "$OUT/drc.txt"
rm -f "$PROD"/gerber/*
"$KCLI" pcb export gerbers --layers F.Cu,B.Cu,F.Mask,B.Mask,F.SilkS,B.SilkS,F.Paste,Edge.Cuts \
  --subtract-soldermask --no-protel-ext -o "$PROD/gerber/" "$OUT/$NAME.kicad_pcb" >/dev/null 2>&1 || \
  "$KCLI" pcb export gerbers --layers F.Cu,B.Cu,F.Mask,B.Mask,F.SilkS,B.SilkS,F.Paste,Edge.Cuts \
  -o "$PROD/gerber/" "$OUT/$NAME.kicad_pcb" >/dev/null
"$KCLI" pcb export drill --format excellon --excellon-separate-th -o "$PROD/gerber/" "$OUT/$NAME.kicad_pcb" >/dev/null
"$KCLI" pcb export svg --layers F.Cu,Edge.Cuts,F.SilkS --mode-single --exclude-drawing-sheet --page-size-mode 2 \
  -o "$OUT/${NAME}_top.svg" "$OUT/$NAME.kicad_pcb" >/dev/null 2>&1 || true
"$KCLI" pcb export svg --layers B.Cu,Edge.Cuts,B.SilkS --mode-single --exclude-drawing-sheet --page-size-mode 2 \
  --mirror -o "$OUT/${NAME}_bottom.svg" "$OUT/$NAME.kicad_pcb" >/dev/null 2>&1 || true
(cd "$PROD/gerber" && rm -f "../${NAME}_JLCPCB.zip" && zip -q "../${NAME}_JLCPCB.zip" *)
ls "$PROD/gerber"
echo "zip: $PROD/${NAME}_JLCPCB.zip"
