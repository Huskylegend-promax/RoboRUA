"""One episode's calibrated views, image references and spatial event journal."""
import base64
from collections import OrderedDict
from threading import RLock
import time
from uuid import uuid4

import cv2
import numpy as np

from .capture import frame_size
from .spatial_memory import SpatialMemory, locate, markers


def _jpeg(bgr):
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("图像编码失败")
    return data.tobytes()


class SpatialSession:
    """Only the cell API can edit memories. HTTP readers see public fields and opaque IDs."""

    def __init__(self, robot, store, eid, save_frame):
        self.memory = SpatialMemory(robot)
        self.store, self.eid = store, eid
        self.save_frame = save_frame
        self.lock = RLock()
        self.seq = 0
        self.latest = {}
        self.latest_key = (-1, -1)
        self.review_time = {}
        self.frames = OrderedDict()
        self.pinned = OrderedDict()
        self.selected = OrderedDict()
        self.observed = {}
        self.originals = {}

    def register(self, camera, frame):
        """A robot.frame() observation already has durable RGB-D files for this episode."""
        with self.lock:
            self.observed[frame["image_id"]] = (camera, frame)

    def _check_source(self, item, frame, current):
        """An old pixel must not silently reset a grasp at a different wrist pose."""
        if not item:
            return
        if frame["sim_time"] < self.review_time.get(item["name"], -1):
            raise ValueError("此图早于最近一次异常，请用新观测复核")
        arm = item["arm"]
        if not arm:
            return
        old = frame.get("arms", {}).get(arm)
        now = current.get("arms", {}).get(arm)
        if not old or not now:
            raise ValueError("缺少同帧末端位姿，请重新观测")
        turn = (np.subtract(now["rpy_deg"], old["rpy_deg"]) + 180) % 360 - 180
        if np.linalg.norm(np.subtract(old["xyz"], now["xyz"])) > .001 or np.max(abs(turn)) > .5:
            raise ValueError("夹持物已随末端移动，请用当前位置的新图更新记忆")

    def _source(self, observation, kwargs, item):
        image_id = kwargs.get("image_id")
        cameras = observation["cameras"]
        if image_id is not None:
            if not isinstance(image_id, str):
                raise ValueError("请使用本轮相机的 image_id")
            if image_id in self.selected and image_id not in self.observed:
                name, raw = self.selected[image_id]
                self.register(name, self.save_frame(name, raw))
            if image_id not in self.observed:
                raise ValueError("本轮没有这张观测图，请重新定位或获取 robot.frame")
            camera, frame = self.observed[image_id]
            if kwargs.get("camera") not in (camera, None):
                raise ValueError("图像与相机不匹配")
            self._check_source(item, frame, observation)
            kwargs["camera"] = camera
            cameras = {camera: frame}
        if kwargs.get("pixel") is not None:
            cameras = {key: dict(frame, depth_array=np.load(frame["depth"], allow_pickle=False, mmap_mode="r"))
                       for key, frame in cameras.items() if kwargs.get("camera") in (None, key)}
        return dict(observation, cameras=cameras)

    def _record(self, op, before, observation, action_id, cell, error=None, source=None):
        after = {item["name"]: item for item in self.memory.items()}
        changed = sorted(key for key in before.keys() | after.keys() if before.get(key) != after.get(key))
        if op == "observe" and not changed:
            return
        review = [key for key in changed if after.get(key, {}).get("status") == "needs_review"
                  and before.get(key, {}).get("status") != "needs_review"]
        event = dict(seq=self.seq, op=op, action_id=action_id, cell=cell, wall_time=time.time(),
                     sim_time=observation.get("sim_time"), budget_phase=observation.get("budget_phase"),
                     before=[before[k] for k in changed if k in before],
                     after=[after[k] for k in changed if k in after], review=review, error=error)
        if source:
            event["source"] = source
        if op == "observe":
            event.update(arms=observation["arms"], force=observation.get("force"),
                         collision=observation.get("collision"), impact_at=observation.get("impact_at"))
        self.store.event(self.eid, "memory_events", self.seq, event)
        for name in review:
            self.review_time[name] = observation.get("sim_time") or 0.
        for name in changed:
            if name not in after:
                self.review_time.pop(name, None)
        self.seq += 1

    def call(self, op, args, kwargs, action):
        with self.lock, self.memory.transaction() as before:
            observation = action["before"]
            options = dict(kwargs)
            source = None
            error = None
            try:
                if op in ("save", "update"):
                    name = args[0] if args else options.get("name")
                    observation = self._source(observation, options, before.get(name))
                result = self.memory.call(op, args, options, observation)
                if op in ("save", "update") and result.get("image_id"):
                    frame = observation["cameras"].get(result["camera"])
                    if frame and frame["image_id"] == result["image_id"]:
                        source = {k: v for k, v in frame.items() if k != "depth_array"}
            except (TypeError, ValueError, KeyError, OSError) as exc:
                error = "无法读取此观测，请重新获取图像" if isinstance(exc, OSError) else str(exc)
                raise ValueError(error) from None
            finally:
                self._record(op, before, observation, action["id"], action["cell"], error, source)
            if source:
                self.register(result["camera"], source)
                self.originals[result["image_id"]] = source["rgb"]
            return result

    @staticmethod
    def _key(observation):
        stamps = (cam["timestamp"] for cam in observation.get("cameras", {}).values())
        return observation["sim_time"], max(stamps, default=-1)

    def track(self, observation, action_id=None, cell=None, action=None):
        """Never let a slow HTTP response roll an attachment back to an older TCP pose."""
        with self.lock, self.memory.transaction() as before:
            old = self.latest
            key = self._key(observation) if observation.get("sim_time") is not None else None
            current = observation
            if key is None:
                if (not action or action["name"] not in ("goto", "gripper", "both", "home", "wait")
                        or action.get("read_only") or action["kwargs"].get("dry_run")):
                    return list(before.values())
            elif key < self.latest_key:
                if not action:
                    return list(before.values())
                current = old
            if any(item.get("arm") for item in before.values()):
                impacts = current.get("impact_at") or {}
                changed = {arm: True for arm, at in impacts.items()
                           if at > (old.get("impact_at") or {}).get(arm, -1)}
                if changed and not current.get("collision"):
                    current = dict(current, collision=changed)
                self.memory.observe(current, action)
                self._record("observe", before, current, action_id, cell)
            if key is not None and key >= self.latest_key:
                self.latest = {k: v for k, v in observation.items() if k != "cameras"}
                self.latest_key = key
            return self.memory.items()

    def views(self, snapshot, action_id, cell):
        cameras = snapshot["cameras"]
        stamps = tuple((name, frame["timestamp"]) for name, frame in cameras.items())
        with self.lock:
            if self._key(snapshot) < self.latest_key:
                raise ValueError("相机帧已更新，请重新获取同步画面")
            items = self.track(snapshot, action_id, cell)
            latest = next(reversed(self.frames.values()), None)
            if not latest or latest["stamps"] != stamps:
                views = []
                for name, frame in cameras.items():
                    w, h = frame_size(frame, frame["depth"], frame["rgb"])
                    data = _jpeg(cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR))
                    views.append(dict(camera=name, width=w, height=h, timestamp=frame["timestamp"],
                                      image_id=frame["image_id"], jpeg=base64.b64encode(data).decode("ascii")))
                latest = dict(id=uuid4().hex, stamps=stamps, views=views, cameras=cameras)
                self.frames[latest["id"]] = latest
                if len(self.frames) > 16:
                    self.frames.popitem(last=False)
            views = [dict(view, markers=markers(items, cameras[view["camera"]])) for view in latest["views"]]
            return dict(id=latest["id"], sim_time=snapshot["sim_time"], memory=items, views=views)

    def pin(self, frame_id, camera):
        """Retain the selected camera's RGB-D while live views continue rotating."""
        key = (frame_id, camera)
        with self.lock:
            frame = self.frames.get(frame_id, {}).get("cameras", {}).get(camera)
            if frame is None and key not in self.pinned:
                return {"ok": False}
            if frame is not None:
                self.pinned[key] = frame
            self.pinned.move_to_end(key)
            if len(self.pinned) > 4:
                self.pinned.popitem(last=False)
            return {"ok": True}

    def locate(self, frame_id, camera, x, y):
        with self.lock:
            frame = self.pinned.get((frame_id, camera))
            if frame is None:
                frame = self.frames.get(frame_id, {}).get("cameras", {}).get(camera)
            if frame is None:
                return dict(ok=False, error="画面已过期，请在最新画面上重新选点")
            try:
                xyz = locate(frame, x, y)
            except ValueError as exc:
                return dict(ok=False, error=str(exc))
            image_id = frame["image_id"]
            # Pin clicked frames separately so typing a cell can take longer than the live window.
            self.selected[image_id] = (camera, frame)
            self.selected.move_to_end(image_id)
            if len(self.selected) > 12:
                self.selected.popitem(last=False)
            return dict(ok=True, xyz=xyz, camera=camera, pixel=[x, y], image_id=image_id,
                        sim_time=frame["sim_time"])

    def memory_image(self, image_id):
        with self.lock:
            path = self.originals.get(image_id)
        image = cv2.imread(path) if path else None
        return _jpeg(image) if image is not None else None
