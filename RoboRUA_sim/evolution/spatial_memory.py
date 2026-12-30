"""Episode-local world landmarks derived from public RGB-D and measured SkyRUA TCP poses."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
import math
from numbers import Real
import sys
from threading import RLock

import numpy as np

from . import ROOT
from .capture import frame_size
from .program import ARMS, CAMERAS

if str(ROOT.parent / "SkyRUA") not in sys.path:
    sys.path.append(str(ROOT.parent / "SkyRUA"))
from skyrua.real.frames import rotation_rpy, rpy_of


def _label(value, field="name", limit=96):
    if (not isinstance(value, str) or not value or len(value) > limit
            or value != value.strip() or not value.isprintable()):
        raise ValueError(f"{field} must be a nonempty printable string of at most {limit} characters")
    return value


def _number(value, field):
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{field} must be a finite number")


def _vector(value, field, size=3):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (tuple, list)) or len(value) != size:
        raise ValueError(f"{field} must contain {size} numbers")
    return [_number(component, field) for component in value]


def _calibration(camera):
    if not isinstance(camera, dict):
        raise ValueError("Expected a calibrated camera observation")
    k = np.asarray(camera.get("k"))
    pose = np.asarray(camera.get("t_world_camera"))
    if (k.shape != (3, 3) or pose.shape != (4, 4) or k.dtype.kind not in "fiu" or pose.dtype.kind not in "fiu"
            or not np.isfinite(k).all() or not np.isfinite(pose).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1]) or abs(np.linalg.det(k)) < 1e-12
            or not np.allclose(pose[3], [0, 0, 0, 1]) or np.linalg.det(pose[:3, :3]) <= 0
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)):
        raise ValueError("Invalid camera intrinsics or camera-to-world transform")
    return k, pose


def _depth(camera):
    # Saved paths are for the recorder. Geometry only consumes the supplied in-memory frame.
    depth = camera.get("depth_array", camera.get("depth"))
    if not isinstance(depth, np.ndarray) or depth.dtype.kind not in "fiu":
        raise ValueError("This camera has no synchronized metric depth array")
    rgb = camera.get("rgb")
    frame_size(camera, depth, rgb if isinstance(rgb, np.ndarray) else None)
    return depth


def _in_frame(x, y, width, height):
    # SkyRUA projects to pixel centres. The outer edges are half a pixel beyond them.
    return -.5 <= x <= width - .5 and -.5 <= y <= height - .5


def locate(camera, x, y):
    """Back-project a pixel using this frame's optical-axis depth and OpenCV camera axes."""
    k, pose = _calibration(camera)
    depth = _depth(camera)
    x, y = _vector([x, y], "pixel", 2)
    height, width = depth.shape
    if not _in_frame(x, y, width, height):
        raise ValueError("Pixel is outside the camera image")
    z = float(depth[min(height - 1, int(y + .5)), min(width - 1, int(x + .5))])
    if not math.isfinite(z) or z <= 0:
        raise ValueError("No valid depth at this pixel. Choose a visible point on the same object.")
    ray = np.linalg.solve(k, [x, y, 1.])
    return _vector(pose[:3, :3] @ (z * ray) + pose[:3, 3], "xyz")


def markers(items, camera):
    """Project object origins and keypoints into the supplied frame, without inferring visibility."""
    k, pose = _calibration(camera)
    width, height = camera.get("width"), camera.get("height")
    if isinstance(camera.get("depth_array", camera.get("depth")), np.ndarray):
        height, width = _depth(camera).shape
    elif not (type(width) is int and type(height) is int and width > 0 and height > 0):
        raise ValueError("Expected camera dimensions or a depth image")
    if not isinstance(items, (list, tuple)):
        raise ValueError("Expected a list of spatial memories")
    result = []
    for item in items:
        if (not isinstance(item, dict) or "xyz" not in item or not isinstance(item.get("keypoints", {}), dict)
                or item.get("status") not in ("confirmed", "predicted", "needs_review")):
            raise ValueError("Invalid spatial marker")
        name = _label(item.get("name"))
        for key, point in [(None, item["xyz"]), *item.get("keypoints", {}).items()]:
            if key is not None:
                _label(key, "keypoint")
            world = np.asarray(_vector(point, "marker xyz"))
            local = pose[:3, :3].T @ (world - pose[:3, 3])
            if local[2] <= 1e-9:
                continue
            x, y, z = k @ local
            x, y = float(x / z), float(y / z)
            if _in_frame(x, y, width, height):
                result.append(dict(name=name, keypoint=key, xy=[x, y], status=item["status"]))
    return result


def _move(item, old_origin, new_origin, rotation):
    """Apply a rigid change of frame to all world quantities, including directions."""
    def point(xyz):
        return _vector(new_origin + rotation @ (np.asarray(xyz) - old_origin), "xyz")

    moved = dict(item, xyz=point(item["xyz"]),
                 rpy_deg=rpy_of(rotation @ rotation_rpy(item["rpy_deg"])),
                 keypoints={name: point(xyz) for name, xyz in item["keypoints"].items()})
    if item["direction"] is not None:
        moved["direction"] = (rotation @ item["direction"]).tolist()
    return moved


def _measured(observation, arm):
    arms = observation.get("arms")
    state = arms.get(arm) if isinstance(arms, dict) else None
    if not isinstance(state, dict) or state.get("enabled") is False:
        raise ValueError(f"No usable TCP measurement for {arm}")
    point = np.array(_vector(state.get("xyz"), "TCP xyz"))
    rotation = rotation_rpy(_vector(state.get("rpy_deg"), "TCP rpy_deg"))
    width = _number(state.get("gripper_mm"), "gripper_mm")
    if not 0 <= width <= (80 if arm == "arm" else 100):
        raise ValueError("Gripper opening is outside its physical range")
    holding = state.get("holding")
    if holding is not None and not isinstance(holding, (bool, np.bool_)):
        raise ValueError("Expected a boolean or unknown holding state")
    return point, rotation, width, None if holding is None else bool(holding)


def _motion_issue(action, arm):
    """Ignore planning refusals, read-only queries and the other arm's action."""
    if not action or action.get("name") not in ("goto", "both", "home", "gripper", "wait"):
        return None
    options = action.get("kwargs") or {}
    result = action.get("result")
    result = result if isinstance(result, dict) else {}
    if action.get("read_only") or options.get("dry_run") or result.get("dry_run"):
        return None
    args = action.get("args") or []
    if action["name"] == "both":
        part = result.get(arm)
        if part is None and options.get(arm) is None and not args:
            return None
        result = part if isinstance(part, dict) else {}
    else:
        target = result.get("arm", options.get("arm", args[0] if args else None))
        if target in ("arm", "left", "right") and target != arm:
            return None
    grip_lost = any("no longer hold" in note for note in result.get("notes", []))
    if result.get("dropped") or result.get("halt") == "Dropped" or grip_lost:
        return "动作反馈提示物体滑落，请重新定位。"
    if result.get("refused") and action["name"] in ("gripper", "both"):
        return "夹爪未完成操作，请重新检查夹持状态。"
    if result.get("blocked") or result.get("collision") or result.get("halt"):
        return "动作受阻或被中断，请复核物体位置。"
    if result.get("moved") and result.get("reached") is False:
        return "末端未到达目标，请复核夹持状态。"
    if action["name"] == "both" and result:
        return None
    if action.get("error_kind") in ("RobotError", "Stop", "Blocked", "Dropped", "TimeoutError"):
        return "执行反馈异常，请重新观察物体。"
    if (action.get("ok") is False and not result.get("refused") and result.get("moved") is not False
            and action.get("error_kind") not in ("NotExecuted", "NotPlanned", "ValueError", "TypeError")):
        return "动作未正常结束，请复核物体位姿。"
    return None


@dataclass
class _Grasp:
    """Fixed reference at the last explicit binding or measurement, never integrated deltas."""
    item: dict
    origin: np.ndarray
    rotation: np.ndarray
    width: float
    held: bool | None
    first_loss: float | None = None

    def issue(self, observation, action, width, holding):
        arm = self.item["arm"]
        collision = observation.get("collision")
        if collision is True or (isinstance(collision, dict) and collision.get(arm)):
            return "疑似碰撞，请检查夹持和物体位姿。"
        issue = _motion_issue(action, arm)
        if issue:
            return issue
        # SkyRUA estimates holding from requested vs measured gap with a 1.5 mm tolerance.
        if width > self.width + 2:
            return "夹爪已张开，请重新定位或解除绑定。"
        if width < self.width - 2 and (holding is False or width <= 1.5):
            return "夹爪明显闭合，物体可能已滑落。"
        if holding is True:
            self.held = True
        if self.held and holding is False:
            stamp = observation.get("sim_time")
            if stamp is None:
                stamp = observation.get("wall_time")
            if stamp is not None:
                stamp = _number(stamp, "observation time")
                if self.first_loss is not None and stamp > self.first_loss:
                    return "连续两次不同时间的观测均提示夹持丢失。"
                self.first_loss = stamp
        else:
            self.first_loss = None
        return None


class SpatialMemory:
    def __init__(self, robot):
        if not isinstance(robot, str) or robot not in ARMS:
            raise ValueError("Expected fr3 or piper_x")
        self.robot = robot
        self._items = {}
        self._grasps = {}
        self._lock = RLock()

    def items(self):
        with self._lock:
            return deepcopy(list(self._items.values()))

    @contextmanager
    def transaction(self):
        """Roll back both landmarks and grasp baselines if the episode journal fails."""
        with self._lock:
            before, grasps = deepcopy((self._items, self._grasps))
            try:
                yield before
            except Exception:
                self._items, self._grasps = before, grasps
                raise

    def call(self, op, args, kwargs, observation):
        if not isinstance(observation, dict) or not isinstance(args, (list, tuple)) or not isinstance(kwargs, dict):
            raise ValueError("Expected positional arguments, keyword arguments and an observation")
        operations = {
            "save": partial(self._write, observation, True),
            "update": partial(self._write, observation, False),
            "get": self._get, "list": self.items, "delete": self._delete, "relative": self._relative,
            "attach": partial(self._attach, observation), "detach": self._detach,
        }
        if not isinstance(op, str) or op not in operations:
            raise ValueError("Unknown spatial memory operation")
        with self._lock:
            try:
                return deepcopy(operations[op](*args, **kwargs))
            except TypeError as exc:
                raise ValueError(f"Invalid arguments to memory.{op}: {exc}") from None

    def _get(self, name):
        if _label(name) not in self._items:
            raise ValueError(f"Unknown memory: {name}")
        return self._items[name]

    def _delete(self, name):
        item = self._get(name)
        self._grasps.pop(name, None)
        del self._items[name]
        return item

    def _measurement(self, observation, xyz, camera, pixel, image_id):
        cameras = observation.get("cameras", {})
        choices = CAMERAS[self.robot]
        if camera is None:
            camera = choices[0] if pixel is not None or choices[0] in cameras else None
        if camera is not None and (camera not in choices or camera not in cameras):
            raise ValueError(f"Expected an available camera: {', '.join(choices)}")
        frame = cameras[camera] if camera is not None else {}
        if not isinstance(frame, dict):
            raise ValueError("Missing camera observation")
        frame_id = frame.get("image_id")
        if frame_id is not None:
            _label(frame_id, "image_id", 256)
        if image_id is not None and _label(image_id, "image_id", 256) != frame_id:
            raise ValueError("image_id does not identify this camera frame")
        if pixel is not None:
            if xyz is not None:
                raise ValueError("Provide exactly one of xyz or pixel")
            pixel = _vector(pixel, "pixel", 2)
            xyz = locate(frame, *pixel)
        timestamp = frame.get("timestamp", observation.get("wall_time"))
        sim_time = frame.get("sim_time", observation.get("sim_time"))
        return dict(xyz=_vector(xyz, "xyz"), pixel=pixel, camera=camera, image_id=frame_id,
                    timestamp=None if timestamp is None else _number(timestamp, "timestamp"),
                    sim_time=None if sim_time is None else _number(sim_time, "sim_time"))

    def _write(self, observation, create, /, name, xyz=None, *, camera=None, pixel=None, image_id=None,
               rpy_deg=None, keypoints=None, direction=None, status=None, reason=None):
        measured = xyz is not None or pixel is not None
        if create:
            if _label(name) in self._items:
                raise ValueError("This name already exists. Use update() to change its measurement.")
            if not measured:
                raise ValueError("A new memory needs xyz or a camera pixel")
            item = dict(name=name, xyz=[0., 0., 0.], rpy_deg=[0., 0., 0.], keypoints={},
                        arm=None, direction=None, status="confirmed", reason="")
        else:
            item = deepcopy(self._get(name))
        if status not in (None, "confirmed", "needs_review") or (status == "confirmed" and not measured):
            raise ValueError("A confirmed memory needs a new xyz or pixel measurement")
        if reason is not None and status != "needs_review":
            raise ValueError("A reason can only accompany status='needs_review'")
        if not measured and (camera is not None or image_id is not None):
            raise ValueError("Frame references require a new measurement")
        if not measured and all(value is None for value in (rpy_deg, keypoints, direction, status)):
            raise ValueError("No memory changes supplied")
        source = self._measurement(observation, xyz, camera, pixel, image_id) if measured else {}
        angles = _vector(rpy_deg, "rpy_deg") if rpy_deg is not None else item["rpy_deg"]
        if not create and (measured or rpy_deg is not None):
            delta = rotation_rpy(angles) @ rotation_rpy(item["rpy_deg"]).T
            item = _move(item, item["xyz"], np.array(source.get("xyz", item["xyz"])), delta)
        item.update(source, rpy_deg=angles)
        if keypoints is not None:
            if not isinstance(keypoints, dict) or len(keypoints) > 64:
                raise ValueError("Expected up to 64 named world keypoints")
            item["keypoints"] = {_label(k, "keypoint"): _vector(v, "keypoint xyz") for k, v in keypoints.items()}
        if direction is not None:
            direction = _vector(direction, "direction")
            norm = math.hypot(*direction)
            if norm == 0 or not math.isfinite(norm):
                raise ValueError("Expected a nonzero direction")
            item["direction"] = [component / norm for component in direction]
        if measured:
            item.update(status="confirmed", reason="")
        if status == "needs_review":
            item.update(status=status, reason=_label(reason, "reason", 512) if reason is not None else "请重新观察并定位。")
        if item["arm"] and item["status"] != "needs_review":
            self._grasps[name] = _Grasp(deepcopy(item), *_measured(observation, item["arm"]))
        self._items[name] = item
        return item

    def _relative(self, a, b, *, keypoint_a=None, keypoint_b=None):
        def point(name, key):
            item = self._get(name)
            if key is None:
                return item["xyz"]
            if _label(key, "keypoint") not in item["keypoints"]:
                raise ValueError(f"Unknown keypoint {key} on {name}")
            return item["keypoints"][key]

        first, second = point(a, keypoint_a), point(b, keypoint_b)
        vector = [y - x for x, y in zip(first, second)]
        return dict(a=a, b=b, vector=_vector(vector, "relative vector"),
                    distance_m=_number(math.hypot(*vector), "relative distance"))

    def _attach(self, observation, /, name, arm=None):
        item = self._get(name)
        if item["status"] == "needs_review":
            raise ValueError("Re-measure this object before attaching it")
        if arm is None and self.robot == "fr3":
            arm = "arm"
        if arm not in ARMS[self.robot]:
            raise ValueError(f"Expected arm: {' or '.join(ARMS[self.robot])}")
        item = dict(item, arm=arm)
        grasp = _Grasp(deepcopy(item), *_measured(observation, arm))
        if grasp.held is False and grasp.width <= 1.5:
            item.update(status="needs_review", reason="夹爪接近完全闭合，未检测到持物，请重新观察。")
        self._grasps[name] = grasp
        self._items[name] = item
        return item

    def _detach(self, name):
        item = self._get(name)
        item["arm"] = None
        self._grasps.pop(name, None)
        if item["status"] == "predicted":
            item["reason"] = "已解除绑定，保留最后一次预测位置。"
        return item

    def observe(self, observation, action=None):
        """Advance each attached object from its last measurement. A warning freezes its estimate."""
        if not isinstance(observation, dict) or (action is not None and not isinstance(action, dict)):
            raise ValueError("Expected an observation and optional action record")
        with self._lock:
            for name, grasp in self._grasps.items():
                item = self._items[name]
                if item["status"] == "needs_review":
                    continue
                try:
                    origin, rotation, width, holding = _measured(observation, item["arm"])
                    reason = grasp.issue(observation, action, width, holding)
                except (ValueError, TypeError, AttributeError):
                    reason = "缺少有效的机械臂位姿或夹持反馈，请复核。"
                if reason:
                    item.update(status="needs_review", reason=reason)
                    continue
                if (item["status"] == "confirmed" and np.allclose(origin, grasp.origin, atol=1e-8, rtol=0)
                        and np.allclose(rotation, grasp.rotation, atol=1e-8, rtol=0)):
                    continue
                moved = _move(grasp.item, grasp.origin, origin, rotation @ grasp.rotation.T)
                moved.update(status="predicted", reason="根据实测 TCP 位姿和固定夹持关系推算。")
                self._items[name] = moved
