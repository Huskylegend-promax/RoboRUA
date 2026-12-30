"""Local-only implementation of the SkyRUA robot service protocol for Isaac Sim."""
import secrets
import threading
import time

import cv2
import numpy as np

from skyrua.real.franka.server import Server, make_handler
from skyrua.real.franka.service import Conflict, encode_array
from .sky_motion import plan, plan_sequence


def serve(scene, token):
    class Handler(make_handler(token)):
        def _post(self, path, query, body):
            if path == "/api/harness/observe" and body.get("fresh"):
                self._json(200, self.server.service.observe(body["camera"], fresh=True))
            else:
                super()._post(path, query, body)

        def _get(self, path, query, body):
            service = self.server.service
            if path == "/api/live.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while not service.closed.wait(0.1):
                        data = service.jpeg(scene.main)
                        header = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n\r\n"
                        self.wfile.write(header.encode() + data + b"\r\n")
                except (OSError, Conflict):
                    self.close_connection = True
            elif path in ("/api/wrist/left/image.jpg", "/api/wrist/right/image.jpg"):
                self._send(200, service.jpeg("hand_" + path.split("/")[3]), "image/jpeg")
            elif path == "/api/live.jpg":
                self._send(200, service.jpeg(scene.main), "image/jpeg")
            else:
                super()._get(path, query, body)

    server = Server(("127.0.0.1", 0), Handler)
    server.service = SimulationService(scene)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class SimulationService:
    def __init__(self, scene):
        self.scene = scene
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.epoch = self.revision = 0
        self.observation = self.draft = self.pending = self.active = None
        self.execution = {"state": "idle", "id": None}
        self.readings = scene.sample()
        self.started_at = None
        self.after_motion = 0.0
        self.paused = False

    def model(self):
        arms = {}
        for name, arm in self.scene.arms.items():
            chain = arm.chain
            arms[name] = {"t_world_base": chain.t_world_base.tolist(),
                          "max_opening_mm": arm.max_mm, "tcp_offset_mm": chain.tool_length_m * 1000,
                          "tip_past_tcp_mm": 1000 * getattr(chain, "tip_past_tcp_m", 0),
                          "joint_limits_deg": np.degrees([chain.low, chain.high]).T.tolist()}
        label = "Franka FR3" if "arm" in arms else "AgileX PiPER-X"
        return {"name": "Isaac Lab 3.1 · " + label, "arm_names": list(arms), "arms": arms, "lab_skills": True,
                "table_z": 0.0, "cameras": list(self.scene.cameras)}

    def state(self, follow=None):
        with self.lock:
            if self.active and follow == self.execution["id"]:
                self.followed = time.monotonic()
            return {"backend": {"mode": "sim", "name": "Isaac Sim 6.3", "read_only": self.paused},
                    "arms": {name: data[1] for name, data in self.readings.items()}, "task": self.scene.metrics,
                    "execution": self.execution.copy(), "cancel_epoch": self.epoch, "revision": self.revision}

    def picture(self, camera):
        frame = self.scene.cameras[camera].latest
        if not frame or time.time() - frame[0] > 3:
            raise Conflict("Waiting for fresh Isaac Sim camera data")
        return frame

    def jpeg(self, camera):
        rgb = self.picture(camera)[1]
        return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 87])[1].tobytes()

    def observe(self, camera, *, fresh=False):
        # Camera.latest is replaced as a tuple on Kit's thread. Never pair an old
        # wrist image with the pose read after executing a trajectory.
        after = time.time() if fresh else self.after_motion
        deadline = time.monotonic() + 3
        while True:
            frame = self.scene.cameras[camera].latest
            if frame and frame[0] > after and time.time() - frame[0] <= 3:
                break
            if time.monotonic() >= deadline or self.closed.wait(0.005):
                raise Conflict("No fresh RGB-D frame after the last motion")
        timestamp, rgb, depth, pose = frame
        identifier = secrets.token_hex(8)
        with self.lock:
            readings = self.readings
            if camera == self.scene.main:
                self.observation = identifier
                self.pending = self.draft = None
                self.revision += 1
        capsules = {}
        for name, (q, state, hand) in readings.items():
            chain = self.scene.arms[name].chain
            if name == "arm":
                capsules[name] = [{"a": c.a.tolist(), "b": c.b.tolist(), "radius_m": c.radius_m}
                                  for c in chain.capsules(q)]
            else:
                points = [t[:3, 3].tolist() for t in chain.frames(q)] + [hand[:3, 3].tolist(), state["xyz"]]
                capsules[name] = [{"a": a, "b": b, "radius_m": 0.032} for a, b in zip(points, points[1:]) if a != b]
        return {"id": identifier, "timestamp": timestamp, "camera": camera, "rgb": encode_array(rgb),
                "depth": encode_array(depth), "k": self.scene.cameras[camera].k, "t_world_camera": pose,
                "arms": {name: data[1] for name, data in readings.items()}, "capsules": capsules}

    def put_draft(self, body):
        with self.lock:
            if self.active or not self.observation or body["observation_id"] != self.observation:
                raise Conflict("Stale observation or busy robot")
            if not body["arms"] or not set(body["arms"]).issubset(self.scene.arms):
                raise Conflict("Arm does not belong to the selected robot")
            self.revision += 1
            self.pending = None
            self.draft = body["arms"]
            return {"revision": self.revision}

    def preview(self, body, *, full):
        with self.lock:
            version = (self.revision, self.epoch)
            if (body["expected_revision"], body["expected_cancel_epoch"]) != version or not self.draft or self.active:
                raise Conflict("Draft changed or motion cancelled")
            readings, draft = self.readings, self.draft
        # The network thread plans using immutable snapshots. A stop can still
        # arrive while the inverse kinematics solver is running.
        def check_cancelled():
            with self.lock:
                if (self.revision, self.epoch) != version or self.active:
                    raise Conflict("Plan superseded or cancelled")

        if any(spec["primitive"] == "sequence" for spec in draft.values()):
            if len(draft) != 1:
                raise Conflict("A sequence controls one arm at a time")
            name, spec = next(iter(draft.items()))
            q, state, _ = readings[name]
            paths = plan_sequence(self.scene.arms[name].chain, q, state["gripper_mm"], spec["steps"], check_cancelled)
            segments = [{name: path} for path in paths]
        else:
            paths = {}
            for name, spec in draft.items():
                q, state, _ = readings[name]
                paths[name] = plan(self.scene.arms[name].chain, q, state["gripper_mm"], spec)
            segments = [paths]
        duration = 0.0
        summary = {name: {"xyz": [], "time_s": []} for name in draft}
        for index, paths in enumerate(segments, 1):
            check_cancelled()
            for name, path in paths.items():
                chain = self.scene.arms[name].chain
                summary[name]["xyz"].extend(chain.tcp(point)[:3, 3].tolist() for point in path.joints)
                summary[name]["time_s"].extend((duration + path.delay + path.times).tolist())
            length = max(path.duration for path in paths.values())
            if len(self.scene.arms) == 2:
                samples = [np.linspace(0, length, 40), *(p.times + p.delay for p in paths.values())]
                for t in np.unique(np.concatenate(samples)):
                    positions = []
                    for name, arm in self.scene.arms.items():
                        q = paths[name].point(t) if name in paths else readings[name][0]
                        positions.append(arm.chain.tcp(q)[:3, 3])
                    if np.linalg.norm(positions[0] - positions[1]) < 0.075:
                        raise Conflict(f"Step {index}: the grippers would get too close")
            duration += length
        identifier = secrets.token_hex(12)
        with self.lock:
            check_cancelled()
            if not body.get("planning_only"):
                self.pending = (identifier, segments, readings, time.monotonic())
            return {"id": identifier, "arms": summary, "duration_s": duration}

    def execute(self, body):
        with self.lock:
            if self.paused or self.active or not self.pending or body["cancel_epoch"] != self.epoch:
                raise Conflict("Simulation paused, busy or plan invalidated")
            identifier, segments, readings, created = self.pending
            if body["preview_id"] != identifier or time.monotonic() - created > 30:
                raise Conflict("Plan expired")
            if any(np.max(abs(self.readings[name][0] - readings[name][0])) > 0.01 for name in readings):
                raise Conflict("Arm moved since planning")
            waiting = all(spec["primitive"] == "wait" for spec in self.draft.values())
            self.pending = self.draft = None
            self.started_at = None
            self.followed = time.monotonic()
            self.execution = {"id": identifier, "state": "running", "execution_time_s": 0.0,
                              "segment": 0, "segments": len(segments)}
            self.remaining = segments
            self._start_segment()
            if waiting:
                self.settle = 0.0
            return self.execution.copy()

    def _start_segment(self):
        self.active = self.remaining.pop(0)
        self.execution["segment"] += 1
        self.segment_at = self.execution["execution_time_s"]
        self.duration = max(path.duration for path in self.active.values())
        self.widths = {name: self.readings[name][1]["gripper_mm"] for name in self.active}
        self.settle = 0.20
        if self.remaining:
            self.settle = 0.12 if any(p.opening is not None for p in self.active.values()) else 0.03

    def _finish(self, state):
        self.execution["state"] = state
        self.active = None
        self.remaining.clear()
        self.after_motion = time.time()

    def cancel(self):
        with self.lock:
            self.epoch += 1
            self.pending = self.draft = self.observation = None
            if self.active:
                self.execution["state"] = "cancelling"
            return self.state()

    def update(self, sim_time, playing, readings):
        with self.lock:
            self.readings = readings
            self.paused = not playing
            if not self.active:
                return
            if self.started_at is None:
                self.started_at = sim_time
            self.execution["execution_time_s"] = max(0.0, sim_time - self.started_at)
            elapsed = self.execution["execution_time_s"] - self.segment_at
            if time.monotonic() - self.followed > 3 or not playing:
                self.cancel()
            if self.execution["state"] == "cancelling":
                for name in self.active:
                    q, state, _ = readings[name]
                    self.scene.arms[name].drive(q, state["gripper_mm"])
                self._finish("cancelled")
                return
            max_error = 0.0
            for name, path in self.active.items():
                q = path.point(elapsed)
                width = None
                if path.opening is not None:
                    part = min(1.0, elapsed / path.grip_time)
                    width = self.widths[name] + part * (path.opening - self.widths[name])
                self.scene.arms[name].drive(q, width)
                max_error = max(max_error, np.max(np.abs(q - readings[name][0])))
            # Allow drives to settle. A contact can constrain the fingers, so
            # report their measured width instead of assuming the requested gap.
            if elapsed >= self.duration + self.settle and max_error < 0.004:
                if self.remaining:
                    self._start_segment()
                else:
                    self._finish("completed")
            elif elapsed > self.duration + 1.5:
                for name in self.active:
                    q, state, _ = readings[name]
                    self.scene.arms[name].drive(q, state["gripper_mm"])
                self.execution["error"] = f"Step {self.execution['segment']}: joint tracking error, motion obstructed"
                self._finish("failed")
