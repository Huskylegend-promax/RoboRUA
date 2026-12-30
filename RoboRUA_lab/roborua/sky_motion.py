"""Convert SkyRUA poses into time-parameterized Isaac articulation targets."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from skyrua.geometry import angle_between, homogeneous, rot_z, slerp
from skyrua.real.frames import rotation_rpy
from skyrua.real.franka import planner
from skyrua.real.franka.arm import Fr3
from skyrua.real.franka.service import Conflict


def joint_frame(prim, side):
    pos = prim.GetAttribute(f"physics:localPos{side}").Get()
    quat = prim.GetAttribute(f"physics:localRot{side}").Get()
    rotation = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()])
    return homogeneous(rotation.as_matrix(), pos)


class Piper:
    """Use the selected USD's joint frames and limits, in SkyRUA coordinates."""
    tool_length_m = 0.1358

    def __init__(self, root, base):
        from pxr import Usd, UsdPhysics

        self.t_world_base = base
        joints = {p.GetName(): p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint)}
        self.names = [f"joint{i}" for i in range(1, 7)]
        chain = [joints[key] for key in self.names]
        if any(j.GetAttribute("physics:axis").Get() != "Z" for j in chain):
            raise ValueError("Unexpected PiPER-X revolute joint axis")
        self.low, self.high = (np.radians([j.GetAttribute("physics:" + key).Get() for j in chain])
                               for key in ("lowerLimit", "upperLimit"))
        self.origins = [joint_frame(j, 0) for j in chain]
        self.offsets = [np.linalg.inv(joint_frame(j, 1)) for j in chain]
        mount = joints["gripper_base_joint"]
        self.hand = joint_frame(mount, 0) @ np.linalg.inv(joint_frame(mount, 1))
        # SkyRUA's service tool approaches along +Z, fingers close along +X.
        self.hand_tcp = homogeneous(rot_z(-np.pi / 2), (0, 0, self.tool_length_m))
        self.tool = self.hand @ self.hand_tcp

    def frames(self, q):
        frame = self.t_world_base
        links = []
        for origin, offset, angle in zip(self.origins, self.offsets, q):
            frame = frame @ origin @ homogeneous(rot_z(angle), (0, 0, 0)) @ offset
            links.append(frame)
        return links

    def tcp(self, q):
        return self.frames(q)[-1] @ self.tool

    def solve(self, target, q):
        def residual(angles):
            actual = self.tcp(angles)
            delta = Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).as_rotvec()
            return np.r_[target[:3, 3] - actual[:3, 3], 0.15 * delta]

        result = least_squares(residual, np.clip(q, self.low, self.high),
                               bounds=(self.low, self.high), max_nfev=150, gtol=1e-12, xtol=1e-12, ftol=1e-12)
        if (not np.isfinite(result.fun).all() or np.linalg.norm(result.fun[:3]) > planner.POS_TOL_M
                or np.linalg.norm(result.fun[3:]) > 0.15 * planner.ROT_TOL_RAD):
            raise Conflict("PiPER-X cannot reach this pose within its joint limits. Try a smaller move or change the angles.")
        return result.x

    def path(self, q, target, motion, speed):
        if motion == "swing":
            points = np.linspace(q, self.solve(target, q), 32)
        else:
            start = self.tcp(q)
            distance = np.linalg.norm(target[:3, 3] - start[:3, 3])
            angle = angle_between(start[:3, :3], target[:3, :3])
            count = int(np.ceil(max(distance / 0.012, angle / 0.09, 1)))
            points = [q]
            for part in np.linspace(0, 1, count + 1)[1:]:
                goal = homogeneous(slerp(start[:3, :3], target[:3, :3], part),
                                   start[:3, 3] + part * (target[:3, 3] - start[:3, 3]))
                angles = self.solve(goal, points[-1])
                if np.max(np.abs(angles - points[-1])) > 0.55:
                    raise Conflict("The straight line crosses a joint singularity")
                points.append(angles)
        return self.timed(np.asarray(points), speed, motion)

    def timed(self, points, speed, motion):
        if any(self.tcp(q)[2, 3] < -0.004 for q in points):
            raise Conflict("The PiPER-X tool would go below the work surface")
        return planner.time_path(self, points, speed, np.full(6, 1.5), motion)


@dataclass
class Trajectory:
    times: np.ndarray
    joints: np.ndarray
    opening: float | None
    grip_time: float
    delay: float

    @property
    def duration(self):
        return max(float(self.times[-1]) + self.delay, self.grip_time)

    def point(self, elapsed):
        t = np.clip(elapsed - self.delay, 0, self.times[-1])
        i = int(np.clip(np.searchsorted(self.times, t), 1, len(self.times) - 1))
        f = (t - self.times[i - 1]) / (self.times[i] - self.times[i - 1])
        return self.joints[i - 1] + f * (self.joints[i] - self.joints[i - 1])


def plan(arm, current, width, spec):
    q = np.clip(current, arm.low, arm.high)
    speed = float(spec.get("speed_m_s", 0.12))
    if not 0 < speed <= 0.5:
        raise Conflict("Invalid arm speed")
    kind = spec["primitive"]
    opening = spec.get("opening_mm")
    grip_time = 0.0
    if opening is not None:
        if not 0 <= opening <= (80 if isinstance(arm, Fr3) else 100):
            raise Conflict("Invalid gripper opening")
        grip_time = max(0.08, abs(opening - width) / 100)
    if kind in ("gripper", "wait"):
        duration = float(spec["duration_s"]) if kind == "wait" else grip_time
        if not 0 < duration <= 8:
            raise Conflict("Invalid motion duration")
        return Trajectory(np.array([0, duration]), np.array([q, q]), opening, grip_time, 0)
    try:
        if kind == "home":
            goal = np.radians(spec["joints_deg"])
            if goal.shape != q.shape or not np.isfinite(goal).all():
                raise Conflict("Invalid home configuration")
            goal = np.clip(goal, arm.low, arm.high)
            if isinstance(arm, Fr3):
                path = planner.plan_joints(arm, q, goal, speed, kind="home")
            else:
                path = arm.timed(np.linspace(q, goal, 32), speed, "home")
        elif kind == "goto":
            target = homogeneous(rotation_rpy(spec["rpy_deg"]), spec["xyz"])
            if not np.isfinite(target).all() or np.linalg.norm(target[:3, 3] - arm.t_world_base[:3, 3]) > 1.1:
                raise Conflict("Target outside the workspace")
            if isinstance(arm, Piper):
                path = arm.path(q, target, spec["motion"], speed)
            elif spec["motion"] == "line":
                path = planner.plan_line(arm, q, target, speed)
            else:
                goal = planner.goal_of(arm, target, q)
                path = planner.plan_joints(arm, q, goal, speed)
        else:
            raise Conflict(f"Unsupported primitive {kind}")
    except planner.Refusal as exc:
        raise Conflict(str(exc)) from exc
    delay = grip_time if isinstance(arm, Fr3) else 0.0
    return Trajectory(path.t, path.q, opening, grip_time, delay)


def plan_sequence(arm, current, width, steps, check_cancelled):
    """Preflight all segments against the preceding IK endpoint before starting any drive."""
    if not isinstance(steps, list) or not 1 <= len(steps) <= 32:
        raise Conflict("A sequence needs 1 to 32 steps")
    paths = []
    for index, spec in enumerate(steps, 1):
        check_cancelled()
        if not isinstance(spec, dict) or spec.get("primitive") not in ("goto", "gripper"):
            raise Conflict(f"Step {index}: expected goto or gripper")
        try:
            path = plan(arm, current, width, spec)
        except Conflict as exc:
            raise Conflict(f"Step {index}: {exc}") from exc
        paths.append(path)
        current = path.joints[-1]
        if path.opening is not None:
            width = path.opening
    return paths
