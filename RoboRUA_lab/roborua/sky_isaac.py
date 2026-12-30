"""Isaac Sim side of SkyRUA. Only Kit's main thread accesses USD and PhysX."""
import time

import numpy as np
import omni.physics.tensors as tensors
import torch
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils
from scipy.spatial.transform import Rotation

from skyrua.geometry import homogeneous
from skyrua.real.frames import rpy_of
from skyrua.real.franka.arm import Fr3, TOOL_AXES

from .sky_motion import Piper


def transform(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T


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


class Arm:
    def __init__(self, view, root, reference, franka):
        self.view = view
        self.reference = reference
        base = reference @ transform(root)
        self.chain = Fr3(base) if franka else Piper(root, base)
        fingers = ("fr3_finger_joint1", "fr3_finger_joint2") if franka else ("gripper_joint1", "gripper_joint2")
        names = view.shared_metatype.dof_names
        self.axes = [names.index(name) for name in self.chain.names]
        self.fingers = [names.index(name) for name in fingers]
        self.sign = 1 if franka else -1
        self.max_mm = 80 if franka else 100
        self.hand = root.GetChild("fr3_hand" if franka else "gripper_base")
        self.hand_index = view.shared_metatype.link_names.index(self.hand.GetName())
        self.tool = (homogeneous(TOOL_AXES[:3, :3], (0, 0, self.chain.tool_length_m))
                     if franka else self.chain.hand_tcp)
        self.targets = view.get_dof_position_targets().clone()
        self.indices = torch.zeros(1, device=self.targets.device, dtype=torch.int32)

    def read(self):
        joints = self.view.get_dof_positions()[0].cpu().numpy()
        q = joints[self.axes].astype(float)
        a, b = joints[self.fingers]
        width = float(np.clip((a + self.sign * b) * 1000, 0, self.max_mm))
        link = self.view.get_link_transforms()[0, self.hand_index].cpu().numpy()
        wrench = self.view.get_link_incoming_joint_force()[0, self.hand_index].cpu().numpy()
        if not all(np.isfinite(a).all() for a in (joints, link, wrench)):
            raise RuntimeError("PhysX returned non-finite robot measurements")
        hand = self.reference @ homogeneous(Rotation.from_quat(link[3:]).as_matrix(), link[:3])
        tcp = hand @ self.tool
        state = {"xyz": tcp[:3, 3].tolist(), "rpy_deg": rpy_of(tcp[:3, :3]),
                 "gripper_mm": width, "joints_deg": np.degrees(q).tolist(), "enabled": True,
                 "wrench": wrench.tolist(), "wrench_frame": self.hand.GetName()}
        return q, state, hand

    def drive(self, q, width=None):
        self.targets[0, self.axes] = self.targets.new_tensor(q)
        if width is not None:
            self.targets[0, self.fingers] = self.targets.new_tensor([width / 2000, self.sign * width / 2000])
        self.view.set_dof_position_targets(self.targets, self.indices)


class Camera:
    """An RTX RGB-D render product in OpenCV optical coordinates."""
    size = (640, 360)

    def __init__(self, stage, parent, name, fixed=None):
        import omni.replicator.core as rep

        self.parent = parent
        self.latest = None
        path = str(parent.hand.GetPath()) + "/SkyWrist" if parent else "/World/Cameras/SkyFixed"
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            camera = UsdGeom.Camera.Define(stage, path)
            if parent:
                # Position the optical centre just in front of the camera mount.
                offset = 0.065 if name == "wrist" else 0.084
                eye = Gf.Vec3d(-offset, 0, 0.057)
                look = Gf.Vec3d(0, 0, parent.chain.tool_length_m + 0.035)
                matrix = Gf.Matrix4d().SetLookAt(eye, look, Gf.Vec3d(1, 0, 0)).GetInverse()
                aperture, focal = 20.955, 10.0
            else:
                head = UsdGeom.Camera(stage.GetPrimAtPath("/World/Cameras/Head"))
                matrix = head.ComputeLocalToWorldTransform(0)
                aperture = head.GetHorizontalApertureAttr().Get()
                focal = head.GetFocalLengthAttr().Get()
            camera.MakeMatrixXform().Set(matrix)
            camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 15))
            camera.CreateFocalLengthAttr(focal)
            camera.CreateHorizontalApertureAttr(aperture)
            camera.CreateVerticalApertureAttr(aperture * self.size[1] / self.size[0])
        w, h = self.size
        f = focal * w / aperture
        self.k = [[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]]
        self.local = np.array(matrix).T @ np.diag([1, -1, -1, 1])
        if fixed is not None:
            self.local = fixed @ self.local
        self.product = rep.create.render_product(path, self.size)
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        for annotator in (self.rgb, self.depth):
            annotator.attach([self.product])

    def update(self, hand):
        rgb, depth = self.rgb.get_data(), self.depth.get_data()
        if rgb is None or depth is None or not rgb.size or not depth.size:
            return
        pose = hand @ self.local if self.parent else self.local
        depth = depth.copy().reshape(self.size[::-1])
        depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
        self.latest = time.time(), rgb[:, :, :3].copy(), depth, pose.tolist()

    def close(self):
        for annotator in (self.rgb, self.depth):
            annotator.detach([self.product])
        self.product.destroy()


class Scene:
    def __init__(self, stage, model, cameras):
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        self.sim = tensors.create_simulation_view("torch", stage_id=stage_id)
        self.sim.set_subspace_roots("/")
        franka = model == "fr3"
        names = {"arm": "FR3"} if franka else {"left": "Left", "right": "Right"}
        roots = {name: stage.GetPrimAtPath("/World/Robots/" + path) for name, path in names.items()}
        # SkyRUA uses the left base as origin for dual-arm URAI sessions.
        origin = transform(roots["arm" if franka else "left"])[:3, 3]
        reference = homogeneous(np.eye(3), -origin)
        self.arms = {}
        for name, root in roots.items():
            articulation = self.sim.create_articulation_view(str(root.GetPath()) + "/root_joint")
            if articulation.count != 1:
                raise RuntimeError(f"Failed to bind articulation at {root.GetPath()}")
            self.arms[name] = Arm(articulation, root, reference, franka)
        self.main = "external" if franka else "head"
        self.cameras = {}
        self.metrics = {}
        self.next_capture = 0
        if not cameras:
            return
        self.cameras = {self.main: Camera(stage, None, self.main, reference)}
        for name, arm in self.arms.items():
            cam = "wrist" if franka else "hand_" + name
            self.cameras[cam] = Camera(stage, arm, cam)

    def sample(self, *, rendered=False):
        readings = {name: arm.read() for name, arm in self.arms.items()}
        now = time.monotonic()
        if self.cameras and rendered and now >= self.next_capture:
            self.cameras[self.main].update(None)
            for name, (_, _, hand) in readings.items():
                cam = "wrist" if name == "arm" else "hand_" + name
                self.cameras[cam].update(hand)
            self.next_capture = now + 0.08
        return readings

    def close(self):
        for camera in self.cameras.values():
            camera.close()
