"""Run RoboDojo's support-arm action queues at the native 250 Hz physics rate."""
from collections import deque
from functools import partial
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = {"imitate_sorting_sequence", "play_tic_tac_toe", "make_kong"}
SUPPORT = "/World/Robots/Support"
JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
# RoboDojo/env/robot_manager/robot_config/franka.py (Panda, not FR3).
HOME = [0.0, math.pi / 16, 0.0, -5 * math.pi / 6, 0.0, math.pi - 0.2, math.pi / 4, 0.04, 0.04]


def prepare_support(stage, task):
    """Use the original robot, mount and motor gains for the recorded Panda paths."""
    if task not in TASKS:
        return
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdPhysics

    asset = ROOT / task / "assets/Panda/Franka.usd"
    if not asset.is_file():
        raise FileNotFoundError(asset)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        root = stage.GetPrimAtPath(SUPPORT)
        root.GetReferences().SetReferences([Sdf.Reference(str(asset))])
        joint = UsdPhysics.FixedJoint(root.GetChild("rootJoint"))
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0.6, 0.765))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(math.sqrt(0.5), 0, 0, -math.sqrt(0.5)))
        settings = PhysxSchema.PhysxArticulationAPI.Apply(root)
        settings.CreateEnabledSelfCollisionsAttr().Set(True)
        settings.CreateSolverPositionIterationCountAttr().Set(8)
        settings.CreateSolverVelocityIterationCountAttr().Set(0)
        if task == "play_tic_tac_toe":
            # Match the 1 mm collider offset on the 10 mm thick chessmen.
            for finger in ("panda_leftfinger", "panda_rightfinger"):
                colliders = root.GetChild(finger).GetChild("collisions")
                colliders.SetInstanceable(False)
                for shape in Usd.PrimRange(colliders):
                    if shape.HasAPI(UsdPhysics.CollisionAPI):
                        PhysxSchema.PhysxCollisionAPI.Apply(shape).CreateContactOffsetAttr().Set(.001)
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                body.CreateDisableGravityAttr().Set(True)
                body.CreateMaxDepenetrationVelocityAttr().Set(5.0)
            if prim.GetName() not in JOINTS:
                continue
            index = JOINTS.index(prim.GetName())
            if index < 7:
                axis = "angular"
                # Drive stiffness/damping are per degree in USD, per radian in Isaac Lab.
                stiffness, damping = (1000, 200) if index < 4 else (400, 80)
                stiffness, damping = math.radians(stiffness), math.radians(damping)
                target = math.degrees(HOME[index])
                max_force = 87 if index < 4 else 12
            else:
                axis = "linear"
                stiffness, damping, max_force = 2000, 100, 200
                target = HOME[index]
            drive = UsdPhysics.DriveAPI.Apply(prim, axis)
            drive.CreateStiffnessAttr().Set(stiffness)
            drive.CreateDampingAttr().Set(damping)
            drive.CreateMaxForceAttr().Set(max_force)
            drive.CreateTargetPositionAttr().Set(target)
            PhysxSchema.JointStateAPI.Apply(prim, axis).CreatePositionAttr().Set(target)


def _plan_ee(*, env_idx, arm_tag, result, need_plan):
    """The no-IK branch of RoboDojo RobotManager.plan_ee for support_arm0."""
    if need_plan or env_idx != 0 or arm_tag != "support_arm0" or result["status"] != "Success":
        raise ValueError("Expected a recorded joint trajectory for support_arm0")
    return ({"arm": q, "velocity": v} for q, v in zip(result["position"], result["velocity"], strict=True))


def _plan_gripper(*, env_idx, arm_tag, result, need_plan, task):
    if need_plan or env_idx != 0 or arm_tag != "support_arm0":
        raise ValueError("Expected a recorded finger trajectory for support_arm0")
    positions = result["position"]
    if task == "play_tic_tac_toe":
        # The recorded -10 mm command squeezes the thin ring onto one finger
        # in PhysX 6.3. Contact starts at ~19 mm per jaw. A 16 mm target gives
        # ~6 N per jaw at the native 2000 N/m without changing release timing.
        positions = np.maximum(positions, .016)
    return ({"fingers": q} for q in positions)


class Opponent:
    """Queue selection, turn triggers and validation belong to the original task class."""

    def __init__(self, task, state):
        self.task = task
        self.subscription = None
        self.phase = ""
        self.unstable = False
        self.error = None
        self.queue = deque()
        self.bound = False
        self.moving = False
        self.finished = False
        self.steps = 0
        if task not in TASKS:
            return

        import omni.physx

        self.view = state.arm_views["support_arm0"][0]
        names = self.view.shared_metatype.dof_names
        self.arm = [names.index(name) for name in JOINTS[:7]]
        self.fingers = [names.index(name) for name in JOINTS[7:]]
        self.indices = np.array([0], dtype=np.int32)
        self.targets = self.view.get_dof_position_targets().copy()
        self.velocity = np.zeros_like(self.targets)
        self.targets[0, self.arm + self.fingers] = HOME
        self.view.set_dof_positions(self.targets, self.indices)
        self.view.set_dof_position_targets(self.targets, self.indices)
        self.view.set_dof_velocities(self.velocity, self.indices)
        self.view.set_dof_velocity_targets(self.velocity, self.indices)
        self.subscription = omni.physx.get_physx_interface().subscribe_physics_on_step_events(
            self._drive, True, 0
        )

    def _drive(self, dt):
        if not self.queue or self.error:
            return
        try:
            if abs(dt - 0.004) > 1e-6:
                raise RuntimeError(f"Expected a 250 Hz simulation for Panda playback, got dt={dt}")
            sample = self.queue.popleft()
            self.targets[0, self.arm] = sample["arm"]
            self.targets[0, self.fingers] = sample["fingers"]
            self.velocity[0, self.arm] = sample["velocity"]
            self.view.set_dof_position_targets(self.targets, self.indices)
            self.view.set_dof_velocity_targets(self.velocity, self.indices)
            self.steps += 1
        except Exception as exc:
            # Kit logs and swallows exceptions in physics callbacks. Surface the error in update.
            self.error = exc

    def update(self, sim_time, env):
        """Check turn boundaries after the native action interval, even during idle simulation."""
        if self.error:
            raise self.error
        if self.task not in TASKS:
            return
        if env.end_flag[0] and not self.unstable:
            self.phase = "对局结束" if self.task == "play_tic_tac_toe" else "交互结束"
            self.finished = True
            self.queue.clear()
        if self.finished:
            return
        if not self.bound:
            env.robot_manager.plan_ee = _plan_ee
            env.robot_manager.plan_endeffector_joint = partial(_plan_gripper, task=self.task)
            env.support_arm_action[0] = self.queue
            self.bound = True
        if self.queue:
            return
        chess = self.task == "play_tic_tac_toe"
        if self.moving:
            self.moving = False
            env.check_support_arm_stable(0)
            self.unstable = env.unstable
            if self.unstable:
                self.phase = "辅助臂物理交互失败，样本无效"
                self.finished = True
                return
            if not chess:
                self.phase = "请按顺序分拣" if self.task == "imitate_sorting_sequence" else "请开杠并补牌"
                self.finished = True
                return
        turn = env.query_support_times[0]
        if chess:
            self.phase = f"等待主臂落子 · 第 {turn + 1} 回合"
            if turn >= 4:
                self.phase = "对手已完成四次落子"
                self.finished = True
                return
        # Tic-tac-toe re-seeds NumPy before picking an empty cell. Keep that
        # draw deterministic without perturbing a controller's random stream.
        rng = np.random.get_state()
        try:
            env.query_support_arm_traj(0)
        finally:
            np.random.set_state(rng)
        if self.queue:
            self.moving = True
            if chess:
                self.phase = f"对手落子 · 第 {turn + 1} 回合"
            else:
                self.phase = "示范臂分拣中" if self.task == "imitate_sorting_sequence" else "等待对手出牌"

    def close(self):
        if self.subscription is not None:
            self.subscription.unsubscribe()
            self.subscription = None
