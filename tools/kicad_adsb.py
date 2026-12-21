"""Build the KiCad board for the ADS-B printed dipole from a geometry JSON.

Runs with KiCad's own Python (pcbnew):
  /Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3 \
      tools/kicad_adsb.py geometry.json out.kicad_pcb
The geometry JSON comes from tools/export_adsb.py (same shapes as the FDTD model).
"""
import json
import os
import sys

import pcbnew

FP_LIB = "/Applications/KiCad/KiCad.app/Contents/SharedSupport/footprints/Connector_Coaxial.pretty"
FP_NAME = "SMA_Samtec_SMA-J-P-H-ST-EM1_EdgeMount"
X0, Y0 = 100.0, 150.0            # board origin on the KiCad sheet (mm); my y up -> KiCad y down


def P(x, y):
    return pcbnew.VECTOR2I(pcbnew.FromMM(X0 + x), pcbnew.FromMM(Y0 - y))


def main(src, dst):
    g = json.load(open(src))
    board = pcbnew.BOARD()
    ds = board.GetDesignSettings()
    ds.SetCopperLayerCount(2)
    ds.m_CopperEdgeClearance = pcbnew.FromMM(0.25)
    ds.m_MinClearance = pcbnew.FromMM(0.2)
    ds.SetBoardThickness(pcbnew.FromMM(1.6))

    nets = {}
    for name in ("GND", "RF"):
        n = pcbnew.NETINFO_ITEM(board, name)
        board.Add(n)
        nets[name] = n

    # board outline
    ox = [p[0] for p in g["outline"]]; oy = [p[1] for p in g["outline"]]
    edge = pcbnew.PCB_SHAPE(board)
    edge.SetShape(pcbnew.SHAPE_T_RECT)
    edge.SetStart(P(min(ox), max(oy))); edge.SetEnd(P(max(ox), min(oy)))
    edge.SetLayer(pcbnew.Edge_Cuts); edge.SetWidth(pcbnew.FromMM(0.1))
    board.Add(edge)

    def zone(poly, layer, net, name, prio=0):
        z = pcbnew.ZONE(board)
        z.SetLayer(layer)
        z.SetNet(net)
        z.SetZoneName(name)
        z.SetAssignedPriority(prio)
        z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL)
        z.SetLocalClearance(pcbnew.FromMM(0.3))
        z.SetMinThickness(pcbnew.FromMM(0.2))
        ol = z.Outline()
        ol.NewOutline()
        for x, y in poly:
            ol.Append(pcbnew.FromMM(X0 + x), pcbnew.FromMM(Y0 - y))
        board.Add(z)

    for poly in g["bottom"]:
        zone(poly, pcbnew.B_Cu, nets["GND"], "Lower arm / GND")
    zone(g["arm"], pcbnew.F_Cu, nets["RF"], "Upper arm", 1)
    for poly in g.get("rf_polys", []):
        zone(poly, pcbnew.F_Cu, nets["RF"], "Matching section", 1)
    for poly in g["top_gnd"]:
        zone(poly, pcbnew.F_Cu, nets["GND"], "SMA ground tab")

    for pts, w in g["top_lines"]:
        for a, b in zip(pts[:-1], pts[1:]):
            t = pcbnew.PCB_TRACK(board)
            t.SetStart(P(*a)); t.SetEnd(P(*b))
            t.SetWidth(pcbnew.FromMM(w)); t.SetLayer(pcbnew.F_Cu); t.SetNet(nets["RF"])
            board.Add(t)

    for x, y in g["vias"]:
        v = pcbnew.PCB_VIA(board)
        v.SetPosition(P(x, y))
        v.SetDrill(pcbnew.FromMM(0.4))
        try:
            v.SetWidth(pcbnew.FromMM(0.8))
        except TypeError:
            v.SetWidth(pcbnew.F_Cu, pcbnew.FromMM(0.8))
        v.SetNet(nets["GND"])
        board.Add(v)

    # edge SMA: anchor = centre pin pad centre, board edge 2.1 mm from it
    fp = pcbnew.FootprintLoad(FP_LIB, FP_NAME)
    fp.SetReference("J1")
    fp.SetValue("SMA edge 50R")
    board.Add(fp)
    want = g["sig_pad_centre"]
    for ang in (90.0, -90.0, 270.0):
        fp.SetOrientationDegrees(ang)
        fp.SetPosition(P(*want))
        pads = {p.GetNumber(): p for p in fp.Pads()}
        gy = [Y0 - pcbnew.ToMM(p.GetPosition().y) for p in fp.Pads() if p.GetNumber() == "2"]
        if all(abs(v - g["gnd_pad_centre_y"]) < 0.05 for v in gy):
            break
    else:
        raise SystemExit("SMA orientation not found")
    for p in fp.Pads():
        p.SetNet(nets["RF"] if p.GetNumber() == "1" else nets["GND"])

    # silkscreen
    def text(s, x, y, layer, size=1.2, angle=0.0):
        t = pcbnew.PCB_TEXT(board)
        t.SetText(s); t.SetPosition(P(x, y)); t.SetLayer(layer)
        t.SetTextSize(pcbnew.VECTOR2I(pcbnew.FromMM(size), pcbnew.FromMM(size)))
        t.SetTextThickness(pcbnew.FromMM(size * 0.15))
        t.SetTextAngleDegrees(angle)
        if layer == pcbnew.B_SilkS:
            t.SetMirrored(True)
        board.Add(t)
    for s, x, y, layer, size, ang in g["texts"]:
        text(s, x, y, getattr(pcbnew, layer), size, ang)

    filler = pcbnew.ZONE_FILLER(board)
    filler.Fill(board.Zones())
    board.Save(dst)
    print("saved", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
    sys.stdout.flush()
    os._exit(0)          # pcbnew teardown segfaults on macOS
