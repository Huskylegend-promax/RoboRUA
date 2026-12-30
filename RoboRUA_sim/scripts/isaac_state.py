"""Read-only, single-environment adapter from Isaac Sim 6.3 to RoboDojo sensors."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import omni.physics.tensors as tensors
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

DOJO = Path(__file__).resolve().parents[2] / "RoboDojo"
if str(DOJO) not in sys.path:
    sys.path.insert(0, str(DOJO))

from env.scene_manager.contact_monitor import ContactMonitor
from env.scene_manager.placement_monitor import PlacementContactMonitor


def prepare_stage(stage, model):
    if model != "piper_x":
        return
    # The convex hull spans the camera bracket's cutout. Exclude only the
    # moving fingers inside their own mount, preserving all object contacts.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for side in ("Left", "Right"):
            arm = stage.GetPrimAtPath("/World/Robots/" + side)
            bracket = arm.GetChild("camera_stand_link")
            pairs = UsdPhysics.FilteredPairsAPI.Apply(bracket).CreateFilteredPairsRel()
            for finger in ("gripper_link1", "gripper_link2"):
                pairs.AddTarget(arm.GetChild(finger).GetPath())
            # Use the same measured starting configuration with or without cameras.
            home = [0, 45, -35, 20, 0, 0]
            for joint in Usd.PrimRange(arm):
                if not joint.IsA(UsdPhysics.RevoluteJoint):
                    continue
                name = joint.GetName()
                if name not in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"):
                    continue
                angle = home[int(name[-1]) - 1]
                PhysxSchema.JointStateAPI.Apply(joint, "angular").CreatePositionAttr().Set(angle)
                UsdPhysics.DriveAPI.Apply(joint, "angular").CreateTargetPositionAttr().Set(angle)


def tensor_pose(row):
    """PhysX stores xyzw. RoboDojo expects xyz followed by wxyz."""
    if not np.isfinite(row).all():
        raise ValueError("Non-finite PhysX pose")
    return row[[0, 1, 2, 6, 3, 4, 5]].astype(float)


def world_transform(prim):
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def usd_pose(prim):
    matrix = world_transform(prim)
    matrix.Orthonormalize()
    rotation = matrix.ExtractRotationQuat().GetNormalized()
    return np.array([*matrix.ExtractTranslation(), rotation.GetReal(), *rotation.GetImaginary()])


def articulation(sim, root):
    paths = [str(p.GetPath()) for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(paths) != 1:
        raise ValueError(f"Expected a single articulation at {root.GetPath()}, got {paths}")
    view = sim.create_articulation_view(paths[0])
    if view.count != 1:
        raise RuntimeError(f"Missing PhysX articulation at {paths[0]}")
    return view


class Body:
    """ContactMonitor reads a copy of each pre-impact velocity, never a mutable tensor buffer."""
    def __init__(self, sim, prim):
        self.prim_path = self.usd_prim_path = str(prim.GetPath())
        self.view = sim.create_rigid_body_view(self.prim_path)
        if self.view.count != 1:
            raise RuntimeError(f"Missing PhysX body at {self.prim_path}")
        self._rigid_prim_view = self

    def get_coms(self):
        com = tensor_pose(self.view.get_coms()[0])
        return com[:3], com[3:]

    def get_local_pose(self):
        pose = tensor_pose(self.view.get_transforms()[0])
        return pose[:3], pose[3:]

    def get_linear_velocity(self):
        return self.view.get_velocities()[0, :3].astype(float)

    def get_angular_velocity(self):
        return self.view.get_velocities()[0, 3:].astype(float)


class Contacts(ContactMonitor):
    """Keep RoboDojo's onset, impulse and history logic with 6.3 tensor views."""
    def _create_views(self):
        for first, second in self.contact_pairs:
            a, b = self._objects[first][0], self._objects[second][0]
            view = self.scene_manager.sim.create_rigid_contact_view(
                a.prim_path, [b.prim_path], max_contact_data_count=256
            )
            self._views[0][frozenset((first, second))] = SimpleNamespace(
                get_contact_force_data=view.get_normal_contact_data
            )

    def _is_valid_prim_path(self, path):
        return bool(path and self.scene_manager.stage.GetPrimAtPath(path))


class Placements(PlacementContactMonitor):
    def bind_scene(self):
        super().bind_scene()
        # Our robot bases live one level below /World, unlike the native scene.
        for base, fingers in self.scene_manager.fingers.items():
            for finger in fingers:
                self._actors[f"/World/Robots/{base}/{finger}"] = (0, (base, finger))


class IsaacState:
    def __init__(self, context, task, model, layout, *, monitor=True):
        self.stage = context.get_stage()
        self.sim = tensors.create_simulation_view("numpy", stage_id=context.get_stage_id())
        self.sim.set_subspace_roots("/")
        self.layout = layout
        self.prims = {}
        self.objects = {}
        self.articulations = {}
        self.meshes = {}
        self.arm_views = {}
        self.fingers = {}
        self.contact_monitor = self.placement_monitor = None
        self.post_physics_step_callback = None
        for kind in ("Rigid", "Geometry", "Dynamic", "Articulation", "Garment", "Fluid"):
            for category, items in layout.get(kind, {}).items():
                for i, item in enumerate(items):
                    label = item.get("label")
                    if item.get("type") == "cluttered":
                        label = f"clutter_{category}_{i}"
                    prim = self.stage.GetPrimAtPath(f"/World/{kind}/{label}")
                    if not prim and category == "camera_stand":
                        continue
                    if not prim:
                        raise ValueError(f"Layout object missing at /World/{kind}/{label}")
                    self.prims[label] = prim
                    path = str(prim.GetPath())
                    self.objects[label] = SimpleNamespace(prim_path=path, usd_prim_path=path)
                    if kind == "Articulation":
                        self.articulations[label] = articulation(self.sim, prim)
                    elif kind == "Garment":
                        self._bind_cloth(label, prim.GetChild("mesh"))
                    elif prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        self.objects[label] = Body(self.sim, prim)
        names = {"left_arm": "FR3"} if model == "fr3" else {"left_arm": "Left", "right_arm": "Right"}
        if self.stage.GetPrimAtPath("/World/Robots/Support"):
            names["support_arm0"] = "Support"
        self.arms = list(names)
        for name, base in names.items():
            view = articulation(self.sim, self.stage.GetPrimAtPath("/World/Robots/" + base))
            meta = view.shared_metatype
            if "panda_hand" in meta.link_names:
                hand, pattern, span = "panda_hand", "panda_finger_joint", .08
            elif "fr3_hand" in meta.link_names:
                hand, pattern, span = "fr3_hand", "fr3_finger_joint", .08
                self.fingers[base] = ("fr3_leftfinger", "fr3_rightfinger")
            else:
                hand, pattern, span = "gripper_base", "gripper_joint", .1
                self.fingers[base] = ("gripper_link1", "gripper_link2")
            indices = [meta.dof_names.index(pattern + i) for i in ("1", "2")]
            self.arm_views[name] = view, meta.link_names.index(hand), indices, span
        if monitor:
            self.start_monitors(task)

    def _bind_cloth(self, label, mesh):
        # build_scenes welds the garment's seam duplicates with np.unique.
        # Functional point IDs still index the original, unwelded USD mesh.
        stack = UsdGeom.Mesh(mesh).GetPointsAttr().GetPropertyStack()
        source = next(spec.default for spec in reversed(stack) if spec.HasDefaultValue())
        unique, mapping = np.unique(np.asarray(source), axis=0, return_inverse=True)
        # PhysX 6.3's CPU tensor frontend does not expose deformable positions.
        # Kit writes the simulated mesh back to USD after every rendered step.
        if len(UsdGeom.Mesh(mesh).GetPointsAttr().Get()) != len(unique):
            raise ValueError(f"Unexpected garment topology at {mesh.GetPath()}")
        self.meshes[label] = mesh, mapping.reshape(-1)

    def pose(self, label):
        if label in self.articulations:
            value = tensor_pose(self.articulations[label].get_root_transforms()[0])
        elif isinstance(self.objects[label], Body):
            return self.objects[label].get_local_pose()
        else:
            value = usd_pose(self.prims[label])
        return value[:3], value[3:]

    def joints(self, label):
        view = self.articulations[label]
        positions = view.get_dof_positions()[0]
        limits = view.get_dof_limits()[0]
        return {name: dict(index=i, position=float(positions[i]), lower=float(limits[i, 0]),
                           upper=float(limits[i, 1])) for i, name in enumerate(view.shared_metatype.dof_names)}

    def link_pose(self, label, link):
        view = self.articulations[label]
        index = view.shared_metatype.link_names.index(link)
        return tensor_pose(view.get_link_transforms()[0, index])

    def arm_pose(self, name):
        view, hand, _, _ = self.arm_views[name]
        return tensor_pose(view.get_link_transforms()[0, hand])

    def gripper(self, name):
        view, _, fingers, span = self.arm_views[name]
        positions = view.get_dof_positions()[0, fingers]
        return float(np.clip(np.abs(positions).sum() / span, 0, 1))

    def garment(self, label):
        mesh, mapping = self.meshes[label]
        points = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())[mapping]
        transform = np.asarray(world_transform(mesh))
        return points @ transform[:3, :3] + transform[3, :3]

    def particles(self, label):
        particles = self.prims[label].GetChild("particles")
        points = np.array(UsdGeom.PointInstancer(particles).GetPositionsAttr().Get())
        transform = np.asarray(world_transform(particles))
        return points @ transform[:3, :3] + transform[3, :3]

    def start_monitors(self, task):
        self.env_roots = ["/World"]
        self.env_origins = [np.zeros(3)]
        self._tables = [SimpleNamespace(prim_path="/World/Table")]
        self.layout_manager = self
        if task == "align_blocks":
            cubes = ("cube0", "cube1", "cube2")
            self.contact_monitor = Contacts(1, ("target", *cubes),
                                            contact_pairs=[("target", cube) for cube in cubes])
        elif task == "play_Xylophone":
            self.contact_monitor = Contacts(1, ("mallet", "xylophone"), velocity_labels=("mallet",))
        elif task == "organize_table":
            self.placement_monitor = Placements(1, {"mouse": "mousemat", "keyboard": "table",
                                                    "garage": "cube_cushion", "alarm": "drawer"})
            self.placement_monitor.start(self, self, None)
            self.placement_monitor.reset()
            self.placement_monitor.begin_action([0])
        if self.contact_monitor and not self.contact_monitor.start(self, self, dt=.004):
            raise RuntimeError("Could not resolve monitored objects")

    def get_instance_name(self, env_idx, label):
        return label if label in self.objects else None

    def get_scene_object(self, env_idx, inst_name):
        return self.objects.get(inst_name)

    def get_instance_pose(self, env_idx, inst_name):
        return self.pose(inst_name)

    def close(self):
        for monitor in (self.contact_monitor, self.placement_monitor):
            if monitor is not None:
                monitor.stop()
        self.layout_manager = None
