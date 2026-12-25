"""Build a KiCad board for a generic edge-SMA antenna geometry (moxon / lpda / meander).

Runs with KiCad's own Python (pcbnew):
  .../Python.framework/Versions/Current/bin/python3 tools/kicad_board.py geometry.json out.kicad_pcb
The geometry JSON comes from tools/export_board.py (same shapes as the FDTD model):
polygons become filled zones, lines become tracks, holes become Edge.Cuts cut-outs.
"""
import json
import math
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
    for name in ["GND", "RF"] + sorted({it["net"] for it in g["items"]} - {"GND", "RF"}):
        if name == "RF" and g.get("dc_short"):   # shunt-fed antenna: the feed ends on the ground, one net
            nets[name] = nets["GND"]
            continue
        n = pcbnew.NETINFO_ITEM(board, name)
        board.Add(n)
        nets[name] = n

    def edge(shape):
        e = pcbnew.PCB_SHAPE(board)
        e.SetShape(shape)
        e.SetLayer(pcbnew.Edge_Cuts)
        e.SetWidth(pcbnew.FromMM(0.1))
        return e

    def seg(a, b):
        e = edge(pcbnew.SHAPE_T_SEGMENT)
        e.SetStart(P(*a)); e.SetEnd(P(*b))
        board.Add(e)

    ox = [p[0] for p in g["outline"]]; oy = [p[1] for p in g["outline"]]
    x0, x1, y0, y1 = min(ox), max(ox), min(oy), max(oy)
    corners = g.get("corners") or []
    if corners:
        r = float(corners[0]["r"])
        for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1 - r)), ((x1 - r, y1), (x0 + r, y1)), ((x0, y1 - r), (x0, y0))):
            seg(a, b)
        for c in corners:
            cx, cy = c["c"]; rr = float(c["r"])
            pt = lambda deg: (cx + rr * math.cos(math.radians(deg)), cy + rr * math.sin(math.radians(deg)))
            e = edge(pcbnew.SHAPE_T_ARC)
            e.SetArcGeometry(P(*pt(c["a0"])), P(*pt((c["a0"] + c["a1"]) / 2)), P(*pt(c["a1"])))
            board.Add(e)
    else:
        pts = g["outline"]
        for a, b in zip(pts, pts[1:] + pts[:1]):
            seg(a, b)
    for hole in g.get("holes", []):
        for a, b in zip(hole, hole[1:] + hole[:1]):
            seg(a, b)

    layer_of = {"top": pcbnew.F_Cu, "bottom": pcbnew.B_Cu}
    # polygons: one union per (layer, net) -> one zone per merged outline (overlapping zones of the
    # same net with different priorities do not fill reliably)
    groups, holes = {}, {}
    for it in g["items"]:
        if it["kind"] == "poly":
            groups.setdefault((it["layer"], it["net"]), []).append(it["pts"])
        elif it["kind"] == "hole":
            holes.setdefault((it["layer"], it["net"]), []).append(it["pts"])
    for n_, ((layer, netname), polys) in enumerate(sorted(groups.items())):
        ps = pcbnew.SHAPE_POLY_SET()
        for poly in polys:
            ps.NewOutline()
            for x, y in poly:
                ps.Append(pcbnew.FromMM(X0 + x), pcbnew.FromMM(Y0 - y))
        ps.Simplify()
        if holes.get((layer, netname)):
            hs = pcbnew.SHAPE_POLY_SET()
            for poly in holes[(layer, netname)]:
                hs.NewOutline()
                for x, y in poly:
                    hs.Append(pcbnew.FromMM(X0 + x), pcbnew.FromMM(Y0 - y))
            try:
                ps.BooleanSubtract(hs)
            except TypeError:
                ps.BooleanSubtract(hs, pcbnew.SHAPE_POLY_SET.PM_FAST)
        for k in range(ps.OutlineCount()):
            z = pcbnew.ZONE(board)
            z.SetLayer(layer_of[layer])
            z.SetNet(nets[netname])
            z.SetZoneName(f"{netname}_{layer}_{k}")
            z.SetAssignedPriority(n_ * 10 + k)
            z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL)
            z.SetLocalClearance(pcbnew.FromMM(0.3))
            z.SetMinThickness(pcbnew.FromMM(0.2))
            z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_NEVER)
            ol = z.Outline()
            ol.NewOutline()
            chain = ps.Outline(k)
            for i in range(chain.PointCount()):
                pt = chain.CPoint(i)
                ol.Append(pt.x, pt.y)
            board.Add(z)
    for it in g["items"]:
        if it["kind"] == "line":
            for a, b in zip(it["pts"][:-1], it["pts"][1:]):
                t = pcbnew.PCB_TRACK(board)
                t.SetStart(P(*a)); t.SetEnd(P(*b))
                t.SetWidth(pcbnew.FromMM(it["w"])); t.SetLayer(layer_of[it["layer"]]); t.SetNet(nets[it["net"]])
                board.Add(t)

    for x, y, net in g["vias"]:
        v = pcbnew.PCB_VIA(board)
        v.SetPosition(P(x, y))
        v.SetDrill(pcbnew.FromMM(0.4))
        try:
            v.SetWidth(pcbnew.FromMM(0.8))
        except TypeError:
            v.SetWidth(pcbnew.F_Cu, pcbnew.FromMM(0.8))
        v.SetNet(nets[net])
        board.Add(v)

    fp = pcbnew.FootprintLoad(FP_LIB, FP_NAME)
    fp.SetReference("J1")
    fp.SetValue("SMA male (plug) edge 1.6mm 50R")
    board.Add(fp)
    want = g["sig_pad_centre"]
    for ang in (90.0, -90.0, 270.0):
        fp.SetOrientationDegrees(ang)
        fp.SetPosition(P(*want))
        gy = [Y0 - pcbnew.ToMM(p.GetPosition().y) for p in fp.Pads() if p.GetNumber() == "2"]
        if all(abs(v - g["gnd_pad_centre_y"]) < 0.05 for v in gy):
            break
    else:
        raise SystemExit("SMA orientation not found")
    for p in fp.Pads():
        p.SetNet(nets["RF"] if p.GetNumber() == "1" else nets["GND"])

    for s, x, y, layer, size, ang, *bold in g["texts"]:
        t = pcbnew.PCB_TEXT(board)
        t.SetText(s); t.SetPosition(P(x, y)); t.SetLayer(getattr(pcbnew, layer))
        t.SetTextSize(pcbnew.VECTOR2I(pcbnew.FromMM(size), pcbnew.FromMM(size)))
        t.SetTextThickness(pcbnew.FromMM(size * (bold[0] if bold else 0.15)))
        t.SetTextAngleDegrees(ang)
        if layer == "B_SilkS":
            t.SetMirrored(True)
        board.Add(t)

    filler = pcbnew.ZONE_FILLER(board)
    filler.Fill(board.Zones())
    board.Save(dst)
    pro = dst[:-len(".kicad_pcb")] + ".kicad_pro"      # antenna elements end open: no dangling-track warning
    if os.path.exists(pro):
        d = json.load(open(pro))
        d.setdefault("board", {}).setdefault("design_settings", {}).setdefault("rule_severities", {})["track_dangling"] = "ignore"
        json.dump(d, open(pro, "w"), indent=2)
    print("saved", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
    sys.stdout.flush()
    os._exit(0)          # pcbnew teardown segfaults on macOS
