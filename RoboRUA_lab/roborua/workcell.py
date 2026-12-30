"""One Z-up, metre-scale PhysX workcell. The table surface is world z=0."""
from pathlib import Path

import numpy as np
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

MODELS = Path(__file__).resolve().parents[1] / "models"
ORANGE = (0.92, 0.22, 0.045)
BLUE = (0.04, 0.23, 0.67)
GREEN = (0.08, 0.65, 0.35)
STEEL = (0.32, 0.38, 0.46)


def place(prim, xyz):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(opSuffix="layout").Set(Gf.Vec3d(*xyz))


class Workcell:
    def __init__(self, stage, robot, seed):
        self.stage = stage
        self.robot = robot
        self.rng = np.random.default_rng(seed)
        self.bodies = {}
        self.offset = np.array([0.0, 0.0 if robot == "fr3" else 0.30, 0.0])
        UsdGeom.Xform.Define(stage, "/World")
        self.material = UsdShade.Material.Define(stage, "/World/GripMaterial")
        physics = UsdPhysics.MaterialAPI.Apply(self.material.GetPrim())
        physics.CreateStaticFrictionAttr(1.2)
        physics.CreateDynamicFrictionAttr(1.0)
        physics.CreateRestitutionAttr(0.0)
        self.box("Table", (0.35, 0, -0.035), (1.12, 1.30, 0.07), (0.28, 0.31, 0.35))
        light = UsdLux.DomeLight.Define(stage, "/World/Sky")
        light.CreateIntensityAttr(420.0)
        key = UsdLux.DistantLight.Define(stage, "/World/Key")
        key.CreateIntensityAttr(1150.0)
        key.CreateAngleAttr(8.0)
        key.AddRotateXYZOp().Set((32, -28, 25))
        head = UsdGeom.Camera.Define(stage, "/World/Cameras/Head")
        head.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(1.09, -0.48, 0.88), Gf.Vec3d(0.32, 0, 0.18), Gf.Vec3d(0, 0, 1)
        ).GetInverse())
        head.CreateFocalLengthAttr(14.0)
        head.CreateHorizontalApertureAttr(20.955)
        bases = {"FR3": 0.0} if robot == "fr3" else {"Left": 0.30, "Right": -0.30}
        for name, y in bases.items():
            base = (0.0, y, 0.0)
            arm = self.reference("Robots/" + name, robot + ".usdc", base)
            joint = UsdPhysics.FixedJoint(arm.GetChild("root_joint"))
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(*base))
            if robot == "piper_x":
                for i, angle in enumerate((0, 45, -35, 20, 0, 0), 1):
                    axis = arm.GetChild("joints").GetChild(f"joint{i}")
                    axis.GetAttribute("drive:angular:physics:targetPosition").Set(angle)
                    axis.GetAttribute("state:angular:physics:position").Set(angle)
            for prim in Usd.PrimRange(arm):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                    body.CreateSolverPositionIterationCountAttr(32)
                    body.CreateSolverVelocityIterationCountAttr(4)
                if prim.HasAPI(UsdPhysics.CollisionAPI) and "finger" in str(prim.GetPath()).lower():
                    self.grip_material(prim)

    def reference(self, name, asset, xyz):
        path = (MODELS / asset).resolve(strict=True)
        root = self.stage.DefinePrim("/World/" + name, "Xform")
        if not root.GetReferences().AddReference(str(path)) or not root.GetChildren():
            raise RuntimeError(f"Could not compose {path}")
        place(root, xyz)
        return root

    def grip_material(self, prim):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            self.material, UsdShade.Tokens.strongerThanDescendants, "physics"
        )

    def box(self, name, xyz, size, color=ORANGE, *, mass=None, collide=True):
        shape = UsdGeom.Cube.Define(self.stage, "/World/" + name)
        shape.CreateSizeAttr(1.0)
        shape.CreateDisplayColorAttr([color])
        prim = shape.GetPrim()
        place(prim, xyz)
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
        if collide:
            UsdPhysics.CollisionAPI.Apply(prim)
            self.grip_material(prim)
        if mass:
            self.dynamic(name, prim, mass)
        return prim

    def dynamic(self, name, prim, mass):
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(False)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        self.bodies[name] = str(prim.GetPath())

    def cube(self, xyz, name="Cube", color=ORANGE):
        self.box(name, xyz, (0.04, 0.04, 0.04), color, mass=0.055)

    def marker(self, xyz):
        sphere = UsdGeom.Sphere.Define(self.stage, "/World/Target")
        sphere.CreateRadiusAttr(0.014)
        sphere.CreateDisplayColorAttr([GREEN])
        place(sphere.GetPrim(), xyz)

    def assembly(self, peg_xyz, socket_xyz, *, nist=False):
        files = ("NIST/round_peg_16mm.usd", "NIST/round_hole_16mm.usd") if nist else (
            "factory_peg_8mm.usd", "factory_hole_8mm.usd"
        )
        for name, file, xyz in zip(("Peg", "Socket"), files, (peg_xyz, socket_xyz)):
            root = self.reference(name, "Factory/" + file, xyz)
            for prim in Usd.PrimRange(root):
                # Factory ships each part as an articulation. Here the socket is static
                # and the peg is a free body with the original precision SDF collider.
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                    prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                if prim.IsA(UsdPhysics.Joint):
                    UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    if name == "Peg":
                        self.dynamic(name, prim, 0.019)
                    else:
                        UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                    collision.CreateContactOffsetAttr(0.00025)
                    collision.CreateRestOffsetAttr(0.0)
                    self.grip_material(prim)
        self.socket = np.array(socket_xyz)
        self.rim_z = socket_xyz[2] + (0.008992 if nist else 0.025)

    def bind(self, view):
        self.views = {}
        for name, path in self.bodies.items():
            body = view.create_rigid_body_view(path)
            if body.count != 1:
                raise RuntimeError(f"Expected one rigid body at {path}, got {body.count}")
            self.views[name] = body

    def position(self, name):
        xyz = self.views[name].get_transforms()[0, :3].cpu().numpy().copy()
        if not np.isfinite(xyz).all():
            raise RuntimeError(f"Invalid PhysX position for {name}")
        return xyz

    def insertion(self, threshold):
        peg = self.position("Peg")
        error = float(np.linalg.norm(peg[:2] - self.socket[:2]))
        depth = float(np.clip(self.rim_z - peg[2], 0, self.rim_z - self.socket[2])) if error < 0.0004 else 0.0
        quat = self.views["Peg"].get_transforms()[0, 3:].cpu().numpy()
        upright = 1.0 - 2.0 * (quat[0] ** 2 + quat[1] ** 2)
        return {"xy_error_m": error, "depth_m": depth, "peg_xyz": peg.tolist(),
                "socket_xyz": self.socket.tolist(),
                "success": bool(error < 0.0004 and depth >= threshold and upright > 0.999)}
