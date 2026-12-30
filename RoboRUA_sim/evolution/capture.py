"""One Kit update's RGB-D, calibration and proprioception, without scene truth."""
from dataclasses import dataclass
import io
import json
import time

import numpy as np


CAMERA_NAMES = {"hand_left": "left_wrist", "hand_right": "right_wrist"}


def wrist_forces(arms):
    """PhysX incoming joint wrench at each hand, local [N, N, N, Nm, Nm, Nm]."""
    result = {}
    for name, arm in arms.items():
        try:
            forces = arm.view.get_link_incoming_joint_force()
            wrench = np.asarray(forces[0, arm.hand_index], dtype=float)
        except (AttributeError, IndexError, TypeError, ValueError, RuntimeError):
            continue  # Some PhysX backends do not supply joint reactions.
        if wrench.shape == (6,) and np.isfinite(wrench).all():
            result[name] = wrench.tolist()
    return result or None


def valid_frame(frame, k):
    stamp, rgb, depth, pose = frame
    if not np.isfinite(stamp) or rgb.shape != (*depth.shape, 3) or depth.ndim != 2:
        return False
    intrinsic, transform = np.asarray(k), np.asarray(pose)
    return (intrinsic.shape == (3, 3) and transform.shape == (4, 4)
            and np.isfinite(intrinsic).all() and np.isfinite(transform).all()
            and intrinsic[0, 0] > 0 and intrinsic[1, 1] > 0
            and np.any(rgb) and np.any(np.isfinite(depth) & (depth > 0)))


def frame_size(frame, depth, rgb=None):
    """Use the recorded array size, including older frames without size metadata."""
    if depth.ndim != 2 or not depth.size:
        raise ValueError("Expected a nonempty depth image")
    height, width = depth.shape
    if rgb is not None and rgb.shape != (height, width, 3):
        raise ValueError("RGB and depth dimensions disagree")
    if frame.get("width", width) != width or frame.get("height", height) != height:
        raise ValueError("Image dimensions do not match the recorded camera frame")
    return width, height


@dataclass(frozen=True)
class Capture:
    sim_time: float
    readings: dict
    frames: dict
    force: dict | None
    impact_at: dict

    def fresh(self):
        return time.time() - min(frame[0] for frame in self.frames.values()) < 1.0

    def snapshot(self, camera=None):
        cameras = {}
        for key, (stamp, rgb, depth, pose, k) in self.frames.items():
            name = CAMERA_NAMES.get(key, key)
            if camera is None or name == camera:
                cameras[name] = {"timestamp": stamp, "rgb": rgb, "depth": depth, "k": k, "t_world_camera": pose,
                                 "width": depth.shape[1], "height": depth.shape[0]}
        if not cameras:
            raise ValueError(f"Unknown simulation camera {camera!r}")
        return {"sim_time": self.sim_time, "arms": {name: data[1] for name, data in self.readings.items()},
                "cameras": cameras, "force": self.force, "contact": None, "impact_at": self.impact_at}


def sample(scene, sim_time, impact_at):
    """Run only on the Kit thread. Camera.update replaces each entire frame."""
    previous = {name: camera.latest for name, camera in scene.cameras.items()}
    readings = scene.sample()
    # Latch brief shocks between RGB-D frames, including motions made without a Web viewer.
    # This is a review cue from the robot's wrist wrench, not a contact or object sensor.
    forces = wrist_forces(scene.arms)
    for name, wrench in (forces or {}).items():
        if np.linalg.norm(wrench[:3]) >= 25:
            impact_at[name] = float(sim_time)
    frames = {}
    for name, camera in scene.cameras.items():
        frame, old = camera.latest, previous[name]
        if frame is None or frame is old or (old is not None and frame[0] <= old[0]):
            return readings, None
        if not valid_frame(frame, camera.k):
            return readings, None
        frames[name] = (*frame, camera.k)
    return readings, Capture(float(sim_time), readings, frames, forces, impact_at.copy())


def encode_snapshot(snapshot):
    """Uncompressed arrays for the loopback service, with JSON-only metadata."""
    arrays, cameras = {}, {}
    for name, frame in snapshot["cameras"].items():
        arrays[name + "_rgb"] = frame["rgb"]
        arrays[name + "_depth"] = frame["depth"]
        width, height = frame_size(frame, frame["depth"], frame["rgb"])
        cameras[name] = {"timestamp": frame["timestamp"], "width": width, "height": height,
                         "k": np.asarray(frame["k"]).tolist(),
                         "t_world_camera": np.asarray(frame["t_world_camera"]).tolist()}
    metadata = json.dumps({**snapshot, "cameras": cameras}, allow_nan=False)
    buffer = io.BytesIO()
    np.savez(buffer, metadata=metadata, **arrays)
    return buffer.getvalue()
