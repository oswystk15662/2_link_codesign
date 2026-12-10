"""Plate outline (outer wire and holes) of named parts in a STEP assembly, in the plane normal to y, as (x, z) mm.

Provenance for configs/thigh_link.toml [domain] (all.STEP thigh: arcs r 29.5 mm about the hip and knee axes,
bores r 19.5 mm). Needs cadquery-ocp, which is not in uv.lock: run it in another environment, e.g.
  pip install cadquery-ocp && python scripts/step_outline.py all.STEP thigh,sigh > outline.json
"""
import json
import sys

from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_Label, TDF_ChildIterator
from OCP.TDataStd import TDataStd_Name
from OCP.TopLoc import TopLoc_Location
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_WIRE
from OCP.TopoDS import TopoDS
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GCPnts import GCPnts_QuasiUniformDeflection

doc = TDocStd_Document(TCollection_ExtendedString("doc"))
r = STEPCAFControl_Reader()
r.SetNameMode(True)
assert r.ReadFile(sys.argv[1]) == 1
r.Transfer(doc)
st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
wanted = set(sys.argv[2].split(","))


def name(lab):
    a = TDataStd_Name()
    return a.Get().ToExtString() if lab.FindAttribute(TDataStd_Name.GetID_s(), a) else "?"


found = []


def walk(lab, loc):
    if st.IsReference_s(lab):
        tgt = TDF_Label()
        st.GetReferredShape_s(lab, tgt)
        if name(tgt) in wanted:
            found.append((name(tgt), st.GetShape_s(tgt).Moved(loc.Multiplied(st.GetLocation_s(lab)))))
        walk(tgt, loc.Multiplied(st.GetLocation_s(lab)))
        return
    it = TDF_ChildIterator(lab, False)
    while it.More():
        walk(it.Value(), loc)
        it.Next()


it = TDF_ChildIterator(st.Label(), False)
while it.More():
    if st.IsFree_s(it.Value()):
        walk(it.Value(), TopLoc_Location())
    it.Next()


def wire_points(wire, face):
    pts = []
    ex = BRepTools_WireExplorer(wire, face)
    while ex.More():
        c = BRepAdaptor_Curve(ex.Current())
        d = GCPnts_QuasiUniformDeflection(c, 0.05)
        seg = [(d.Value(i).X(), d.Value(i).Z()) for i in range(1, d.NbPoints() + 1)]
        if ex.Orientation().name == "TopAbs_REVERSED":
            seg = seg[::-1]
        pts += seg[:-1]
        ex.Next()
    return pts


out = []
for nm, shape in found:
    best = None
    e = TopExp_Explorer(shape, TopAbs_FACE)
    while e.More():
        f = TopoDS.Face(e.Current())
        s = BRepAdaptor_Surface(f)
        if s.GetType() == GeomAbs_Plane and abs(s.Plane().Axis().Direction().Y()) > 0.999:
            g = GProp_GProps()
            BRepGProp.SurfaceProperties_s(f, g)
            y = s.Plane().Location().Y()
            if best is None or g.Mass() > best[0] + 1e-6:
                best = (g.Mass(), f, y)
        e.Next()
    area, f, y = best
    outer = BRepTools.OuterWire_s(f)
    wires, holes = TopExp_Explorer(f, TopAbs_WIRE), []
    while wires.More():
        w = TopoDS.Wire(wires.Current())
        if not w.IsSame(outer):
            holes.append(wire_points(w, f))
        wires.Next()
    out.append(dict(part=nm, y_mm=y, area_mm2=area, outer=wire_points(outer, f), holes=holes))
json.dump(out, sys.stdout)
