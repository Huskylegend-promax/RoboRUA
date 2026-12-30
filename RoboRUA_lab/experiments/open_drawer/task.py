from pxr import Gf, UsdGeom, UsdPhysics

from roborua.workcell import BLUE, STEEL, place


def build(cell, cfg):
    x = cfg["front_x"]
    cell.box("CabinetTop", (x + 0.14, 0, 0.205), (0.32, 0.36, 0.02), STEEL)
    for side, sign in [("Left", 1), ("Right", -1)]:
        cell.box("Panel" + side, (x + 0.14, sign * 0.17, 0.1), (0.32, 0.02, 0.20), STEEL)
    drawer = UsdGeom.Xform.Define(cell.stage, "/World/Drawer").GetPrim()
    place(drawer, (x, 0, 0.105))
    cell.dynamic("Drawer", drawer, 0.65)
    cell.box("Drawer/Front", (0, 0, 0), (0.018, 0.302, 0.155), BLUE)
    cell.box("Drawer/Bottom", (0.136, 0, -0.067), (0.25, 0.30, 0.016), STEEL)
    for side, sign in [("Left", 1), ("Right", -1)]:
        cell.box("Drawer/Post" + side, (-0.035, sign * 0.066, 0.015), (0.052, 0.012, 0.012))
    cell.box("Drawer/Handle", (-0.065, 0, 0.015), (0.016, 0.148, 0.016))
    slide = UsdPhysics.PrismaticJoint.Define(cell.stage, "/World/Slide")
    slide.CreateBody1Rel().SetTargets([drawer.GetPath()])
    slide.CreateLocalPos0Attr(Gf.Vec3f(x, 0, 0.105))
    slide.CreateAxisAttr("X")
    slide.CreateLowerLimitAttr(-cfg["travel_m"])
    slide.CreateUpperLimitAttr(0.0)
    drive = UsdPhysics.DriveAPI.Apply(slide.GetPrim(), "linear")
    drive.CreateStiffnessAttr(0.0)
    drive.CreateDampingAttr(4.0)


def measure(cell, cfg, arms):
    distance = float(cfg["front_x"] - cell.position("Drawer")[0])
    return {"opening_m": distance, "success": distance >= cfg["open_m"]}
