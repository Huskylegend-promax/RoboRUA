"""Local-only implementation of the SkyRUA robot service protocol for Isaac Sim."""
import secrets
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from skyrua.real.franka.server import Server, make_handler
from skyrua.real.franka.service import Conflict, encode_array
from sky_motion import plan

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evolution.capture import encode_snapshot, sample, wrist_forces


def serve(scene, token, *, automatic=False):
    class Handler(make_handler(token)):
        def _post(self, path, query, body):
            if path == "/api/harness/snapshot":
                packet = self.server.service.snapshot(body.get("camera"), include_capsules=body.get("include_capsules"))
                self._send(200, encode_snapshot(packet), "application/octet-stream")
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
    server.service = SimulationService(scene, automatic=automatic)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class SimulationService:
    def __init__(self, scene, *, automatic=False):
        self.scene = scene
        self.lock = threading.RLock()
        self.captured = threading.Condition(self.lock)
        self.capture = None
        self.impact_at = {}
        self.closed = threading.Event()
        self.epoch = self.revision = 0
        self.observation = self.draft = self.pending = self.active = None
        self.execution = {"state": "idle", "id": None}
        self.readings = scene.sample()
        self.started_at = None
        self.automatic = automatic
        self.paused = automatic
        self.deadline = None
        self.frozen = False

    @property
    def read_only(self):
        # Requests arrive on HTTP threads, including while Kit is still
        # rendering the last accepted motion after a real-time deadline.
        return self.paused or (self.deadline is not None and time.monotonic() >= self.deadline)

    def model(self):
        arms = {}
        for name, arm in self.scene.arms.items():
            chain = arm.chain
            arms[name] = {"t_world_base": chain.t_world_base.tolist(),
                          "max_opening_mm": arm.max_mm, "tcp_offset_mm": chain.tool_length_m * 1000,
                          "tip_past_tcp_mm": 1000 * getattr(chain, "tip_past_tcp_m", 0),
                          "joint_limits_deg": np.degrees([chain.low, chain.high]).T.tolist()}
        label = "Franka FR3" if "arm" in arms else "AgileX PiPER-X"
        return {"name": "Isaac Sim · " + label, "arm_names": list(arms), "arms": arms,
                "table_z": 0.0, "cameras": list(self.scene.cameras), "roborua_sim": True,
                "snapshot_capsules": True}

    def state(self, follow=None):
        with self.lock:
            if self.active and follow == self.execution["id"]:
                self.followed = time.monotonic()
            return {"backend": {"mode": "sim", "name": "Isaac Sim 6.3", "read_only": self.read_only},
                    "arms": {name: data[1] for name, data in self.readings.items()},
                    "execution": self.execution.copy(), "cancel_epoch": self.epoch, "revision": self.revision}

    def _capture(self):
        # Condition.wait releases the control lock, so cancellation stays available.
        until = time.monotonic() + 5.0
        with self.captured:
            while not self.closed.is_set():
                if self.capture is not None and (self.frozen or self.capture.fresh()):
                    return self.capture
                remaining = until - time.monotonic()
                if remaining <= 0:
                    break
                self.captured.wait(min(remaining, 0.2))
        raise Conflict("Waiting for fresh synchronized Isaac Sim RGB-D frames")

    def snapshot(self, camera=None, *, include_capsules=False):
        capture = self._capture()
        packet = capture.snapshot(camera)
        if include_capsules:
            packet["capsules"] = self._capsules(capture.readings)
        return packet

    def trajectory_frame(self, *, between_updates=False):
        """Kit thread only. Read proprioception without requesting a camera render."""
        readings = self.readings
        if between_updates:
            readings = {name: arm.read() for name, arm in self.scene.arms.items()}
        fields = ("joints_deg", "xyz", "rpy_deg", "gripper_mm")
        arms = {name: {key: state[key] for key in fields} for name, (_, state, _) in readings.items()}
        return {"arms": arms, "force": wrist_forces(self.scene.arms)}

    def picture(self, camera):
        return self._capture().frames[camera][:4]

    def jpeg(self, camera):
        rgb = self.picture(camera)[1]
        return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 87])[1].tobytes()

    def observe(self, camera):
        identifier = secrets.token_hex(8)
        with self.lock:
            capture = self._capture()
            timestamp, rgb, depth, pose, k = capture.frames[camera]
            readings = capture.readings
            if camera == self.scene.main:
                self.observation = identifier
                self.pending = self.draft = None
                self.revision += 1
        return {"id": identifier, "timestamp": timestamp, "camera": camera, "rgb": encode_array(rgb),
                "depth": encode_array(depth), "k": k, "t_world_camera": pose,
                "width": depth.shape[1], "height": depth.shape[0],
                "arms": {name: data[1] for name, data in readings.items()}, "capsules": self._capsules(readings)}

    def _capsules(self, readings):
        capsules = {}
        for name, (q, state, hand) in readings.items():
            chain = self.scene.arms[name].chain
            if name == "arm":
                capsules[name] = [{"a": c.a.tolist(), "b": c.b.tolist(), "radius_m": c.radius_m}
                                  for c in chain.capsules(q)]
            else:
                points = [t[:3, 3].tolist() for t in chain.frames(q)] + [hand[:3, 3].tolist(), state["xyz"]]
                capsules[name] = [{"a": a, "b": b, "radius_m": 0.032} for a, b in zip(points, points[1:]) if a != b]
        return capsules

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
            if self.automatic and self.read_only and not body.get("planning_only"):
                raise Conflict("The experiment is read-only. Use dry_run=True to plan.")
            version = (self.revision, self.epoch)
            if (body["expected_revision"], body["expected_cancel_epoch"]) != version or not self.draft or self.active:
                raise Conflict("Draft changed or motion cancelled")
            readings, draft = self.readings, self.draft
        # The network thread plans using immutable snapshots. A stop can still
        # arrive while the inverse kinematics solver is running.
        paths, summary = {}, {}
        for name, spec in draft.items():
            q, state, _ = readings[name]
            chain = self.scene.arms[name].chain
            path = plan(chain, q, state["gripper_mm"], spec)
            paths[name] = path
            summary[name] = {"xyz": [chain.tcp(point)[:3, 3].tolist() for point in path.joints],
                             "time_s": (path.times + path.delay).tolist()}
        duration = max(path.duration for path in paths.values())
        if len(self.scene.arms) == 2:
            for t in np.linspace(0, duration, 40):
                positions = []
                for name, arm in self.scene.arms.items():
                    q = paths[name].point(t) if name in paths else readings[name][0]
                    positions.append(arm.chain.tcp(q)[:3, 3])
                if np.linalg.norm(positions[0] - positions[1]) < 0.075:
                    raise Conflict("The grippers would get too close")
        identifier = secrets.token_hex(12)
        with self.lock:
            if (self.revision, self.epoch) != version or self.active:
                raise Conflict("Plan superseded or cancelled")
            if not body.get("planning_only"):
                self.pending = (identifier, paths, readings, duration, time.monotonic())
            return {"id": identifier, "arms": summary, "duration_s": duration}

    def execute(self, body):
        with self.lock:
            if self.read_only or self.active or not self.pending or body["cancel_epoch"] != self.epoch:
                raise Conflict("Simulation paused, busy or plan invalidated")
            identifier, paths, readings, duration, created = self.pending
            if body["preview_id"] != identifier or time.monotonic() - created > 30:
                raise Conflict("Plan expired")
            if any(np.max(abs(self.readings[name][0] - readings[name][0])) > 0.01 for name in paths):
                raise Conflict("Arm moved since planning")
            self.settle = 0.0 if all(spec["primitive"] == "wait" for spec in self.draft.values()) else 0.20
            self.pending = self.draft = None
            self.active = paths
            self.widths = {name: data[1]["gripper_mm"] for name, data in readings.items()}
            self.started_at = None
            self.duration = duration
            self.followed = time.monotonic()
            self.execution = {"id": identifier, "state": "running", "execution_time_s": 0.0}
            return self.execution.copy()

    def cancel(self):
        with self.lock:
            self.epoch += 1
            self.pending = self.draft = self.observation = None
            if self.active:
                self.execution["state"] = "cancelling"
            return self.state()

    def _stop_active(self):
        """Hold at measured joints. Only the Kit thread may touch the drives."""
        for name in self.active:
            q, state, _ = self.readings[name]
            self.scene.arms[name].drive(q, state["gripper_mm"])
        self.execution["state"] = "cancelled"
        self.active = None
        # A stopped call must journal the settled measurement. Paused scenes
        # already hold that exact frame and will not render again until resumed.
        if not self.frozen:
            self.capture = None

    def set_running(self, running, *, terminal_reason=None, deadline=None):
        """Gate new motions without losing a trajectory suspended by the scheduler."""
        with self.lock:
            paused = not running
            if self.paused != paused or terminal_reason:
                self.revision += 1
                self.pending = self.draft = self.observation = None
            self.paused = paused
            self.deadline = deadline
            if terminal_reason and self.active:
                self.cancel()
                self._stop_active()
                self.execution["termination_reason"] = terminal_reason

    def next_batch(self, sim_time, limit):
        """Choose a bounded slice of an active command, preserving exact wait lengths."""
        with self.lock:
            if self.active and time.monotonic() - self.followed > 3:
                self.cancel()
            if self.active and self.execution["state"] == "cancelling":
                self._stop_active()
            if self.paused or not self.active:
                return 0, False
            if self.started_at is None:
                self.started_at = sim_time
            if self.settle == 0:
                remaining = round((self.duration - (sim_time - self.started_at)) * 250)
                return min(limit, max(1, remaining)), False
            return limit, True

    def freeze_capture(self, sim_time):
        """Hold a synchronized snapshot indefinitely at this exact physics boundary."""
        self.scene.next_capture = 0
        readings, capture = sample(self.scene, sim_time, self.impact_at)
        if capture is None:
            return False
        with self.captured:
            self.frozen = True
            self.readings, self.capture = readings, capture
            self.captured.notify_all()
        return True

    def update(self, sim_time, playing):
        readings, capture = sample(self.scene, sim_time, self.impact_at)
        with self.lock:
            self.readings = readings
            if not self.automatic:
                self.paused = not playing
            self.frozen = False
            if capture is not None:
                self.capture = capture
                self.captured.notify_all()
            if not self.active:
                return
            if self.automatic and self.started_at is None:
                # Accepted while the current batch was rendering. It begins next batch.
                return
            if self.started_at is None:
                self.started_at = sim_time
            elapsed = max(0.0, sim_time - self.started_at)
            self.execution["execution_time_s"] = elapsed
            if time.monotonic() - self.followed > 3 or not playing:
                self.cancel()
            if self.execution["state"] == "cancelling":
                self._stop_active()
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
            waited = self.automatic and self.settle == 0 and elapsed + 1e-9 >= self.duration
            if waited or (elapsed >= self.duration + self.settle and max_error < 0.004):
                self.execution["state"] = "completed"
                self.active = None
                self.capture = None
            elif elapsed > self.duration + 1.5:
                for name in self.active:
                    self.scene.arms[name].drive(readings[name][0])
                self.execution.update(state="failed", error="Joint tracking error: motion obstructed")
                self.active = None
                self.capture = None
