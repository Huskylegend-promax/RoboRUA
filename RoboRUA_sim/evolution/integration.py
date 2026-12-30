"""SkyRUA host hooks. No database handles, paths or scene state enter the cell VM."""
import base64
import dataclasses
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from uuid import uuid4

import cv2
import numpy as np

from . import ROOT
from .capture import frame_size
from .program import execute, validate
from .spatial_session import SpatialSession
from .store import Store, fingerprint


def plain(value):
    """Retain fields and small vectors, storing large image arrays separately."""
    if dataclasses.is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, np.ndarray):
        if value.size > 128:
            return {"dtype": str(value.dtype), "shape": list(value.shape)}
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def config(task, robot, seed, variant, eval_seed, result, source="SkyRUA Web"):
    return json.dumps(dict(task=task, robot=robot, seed=seed, variant=variant,
                           eval_seed=eval_seed, result_path=str(result), source=source))


def task_version(task, variant):
    from seed_layout import config_path
    task_files = [config_path(task, variant), ROOT / "scripts/native_rewards.py",
                  ROOT / "scripts/build_scenes.py", ROOT / "scripts/sky_motion.py"]
    return fingerprint([path.read_text() for path in task_files])


def metadata(session, config, version):
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    from seed_layout import load_layout
    task = config["task"]
    scenes = json.loads((ROOT / "scene_manifest.json").read_text())["scenes"]
    info = next(s for s in scenes if s["id"] == task)
    layout = load_layout(task, config["seed"], config["variant"], config["eval_seed"])
    return {**config, "category": info["category"], "description": session.instruction, "version": version,
            "task_version": task_version(task, config["variant"]),
            "layout": layout, "layout_sha256": fingerprint(layout), "session": str(session.folder),
            "model": session.host.model, "speed_m_s": session.host.speed_m_s, "isaac": "6.3"}


def missing(message):
    return {"arms": {}, "cameras": {}, "force": None, "contact": None, "collision": None, "sim_time": None,
            "missing": {"snapshot": message}, "wall_time": time.time()}


def words(text):
    tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())
    return set(tokens + [a + b for a, b in zip(tokens, tokens[1:])])


def public(skill):
    fields = ("name", "id", "description", "robots", "version", "example", "parameters", "limits",
              "preconditions", "perception", "effects", "recovery", "stats", "dependencies", "outputs",
              "failure_modes", "objects", "operations", "origin", "usage")
    return {k: skill[k] for k in fields if k in skill}


class SessionBridge:
    def __init__(self, session):
        self.session = session
        self.store = Store()
        config = json.loads(os.environ["ROBORUA_EPISODE"])
        self.robot, self.task = config["robot"], config["task"]
        if self.robot != session.robot["name"] or not session.host.model.get("roborua_sim"):
            raise ValueError("Incompatible simulation session")
        self.mode = config.get("mode")
        self.native_budget_s = config.get("native_budget_s")
        self.control = Path(config["result_path"]).with_name("control.json") if self.mode else None
        library = self.store.library(config.get("version"), usage=not self.mode)
        if not config.get("skills_enabled", True):
            library["skills"] = []
        # Only an isolated validation process gets a private, unpublished snapshot.
        if config["source"] == "offline-validation":
            library = json.loads((self.store.root / "trial-library.json").read_text())
        self.version = library["version"]
        self.skills = {s["id"]: s for s in library["skills"] if self.robot in s["robots"]}
        for skill in self.skills.values():
            validate(skill)
        meta = metadata(session, config, self.version)
        if self.mode:
            self.eid = config["episode_id"]
            self.store.update_meta(self.eid, **meta)
        else:
            self.eid = self.store.start(meta)
        self.frames = self.store.root / "frames" / self.eid
        self.frames.mkdir(mode=0o700, parents=True)
        self.spatial = SpatialSession(self.robot, self.store, self.eid, self._frame)
        self.cells = self.sequence = 0
        self.parents = []
        self.last_failure = None
        self._panel = self._make_panel()
        if self.mode:
            self.store.update_meta(self.eid, initial_observation=self._observe())
        if "layout" in meta:
            from seed_layout import public_task, reference_photo
            self._panel["task"] = public_task(self.task, meta["layout"], config["variant"])
            self._panel["task"]["title"] = self.task
            photo = reference_photo(self.task, meta["layout"])
            if photo and not self.mode:
                image = cv2.imread(str(photo))
                if image is not None:
                    jpeg = cv2.imencode(".jpg", image)[1]
                    self._panel["task"]["reference"] = base64.b64encode(jpeg).decode("ascii")

    def _rank(self, query=None):
        keys = words(query or self.session.instruction)
        def score(item):
            text = " ".join(str(item.get(k, "")) for k in
                            ("id", "description", "name", "effects", "tasks", "operations", "perception"))
            overlap = keys & words(text)
            if query and len(keys) > 1:
                overlap = {word for word in overlap if len(word) > 1 or word.isascii()}
            return len(overlap) + (2 if self.task in item["tasks"] and not query else 0)
        return sorted((s for s in self.skills.values() if not query or score(s)), key=score, reverse=True)

    def _make_panel(self):
        items = [public(s) for s in self._rank()]
        cameras = ", ".join(self.session.kind.cameras)
        prompt = (f"任务 {self.task} · {self.session.instruction[:350]}\n{self.robot} · 技能库 v{self.version} · 相机 {cameras}。"
                  "仿真持续推进，桌面按原生步数计时和判分。"
                  "先读 robot.state()，用 robot.frame(cam) 获取同帧 RGB-D 和标定。远处全局定位，接近后用腕部复核。"
                  "将操作侧腕部设为主视角，放大后可锁帧并用 2×/4×/8× 检查边缘。直接使用原图像素。"
                  "锁帧期间计时规则照常。孔内深度可能来自背景，用边缘估计孔心，动作前恢复实时并复核。"
                  "用 robot.memory.save 主动记住会被遮挡的抓取点、孔心和方向，使用 image_id 绑定来源帧。"
                  "用 relative 做长距离规划，夹稳后 attach，释放后 detach。预测点、精密操作或异常需复测，"
                  "用 update 校正、delete 清理。"
                  "按子目标用 robot.skills.search('关键词')、describe(id)，核对机型、参数和边界。"
                  "先调用 robot.skills.check(id, **参数)，通过后 run(id, **参数)。"
                  "根据 ok、completed、state 和图像验证实际效果。失败时按 reason 和 recovery 重新观察，避免重复已完成阶段。"
                  "可以组合技能，未覆盖部分用 goto、gripper 等基础接口，先 dry_run 规划。结束时在看板提交结果和经验总结。")
        if self.mode:
            timing = {"training": "技能训练仅动作和显式等待消耗仿真预算，思考时冻结。原生超时后可继续训练，单独记录扩展成绩。",
                      "steps": "动作及显式等待才推进场景，思考时场景冻结，到任务原生步数上限即终判。",
                      "explore": "自由探索按活动墙钟计时，原生超时后可继续采集。",
                      "realtime": "开始后持续推进，观察和推理都计入时间。"}
            prompt = prompt.replace("仿真持续推进，桌面按原生步数计时和判分。", timing[self.mode])
        for item in items[:4]:
            prompt += f"\n{item['id']} · {item['description'][:90]}"
        return {"version": self.version, "skills": items, "prompt": prompt[:1100]}

    def panel(self):
        return self._panel

    def _read_only(self):
        if not self.control:
            return False
        control = json.loads(self.control.read_text())
        if control["command"] != "run":
            return True
        start = control.get("active_since")
        return (self.mode in ("realtime", "explore") and start is not None
                and time.monotonic() >= start + control["budget_s"])

    def begin_cell(self, code):
        self.read_only = self._read_only()
        self.cell = dict(code=code, started=time.time(), result=None)
        self.store.event(self.eid, "cells", self.cells, self.cell)

    def end_cell(self, result):
        self.cell.update(ended=time.time(), result=plain(result))
        self.store.event(self.eid, "cells", self.cells, self.cell)
        self.cells += 1

    def finish(self, report):
        if self.mode:
            final = self._observe()
            self.spatial.track(final)
            # The scheduler commits the scores, metrics and end time together
            # in save_attempt, after SkyRUA and the simulator have closed.
            self.store.finish(self.eid, report, fields={"final_observation": final}, mark_ended=False)
        else:
            self.store.finish(self.eid, report)

    def _frame(self, name, frame):
        width, height = frame_size(frame, frame["depth"], frame["rgb"])
        prefix = self.frames / f"{name}-{int(frame['timestamp'] * 1e9)}"
        png, depth = str(prefix) + ".png", str(prefix) + ".npy"
        if not Path(png).exists():
            if not cv2.imwrite(png, cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR)):
                raise OSError("RGB write failed")
        if not Path(depth).exists():
            np.save(depth, frame["depth"], allow_pickle=False)
        return plain(dict(rgb=png, depth=depth, width=width, height=height, timestamp=frame["timestamp"], k=frame["k"],
                          image_id=frame["image_id"], sim_time=frame["sim_time"], arms=frame.get("arms", {}),
                          t_world_camera=frame["t_world_camera"]))

    def _snapshot(self):
        data = self.session.client.snapshot()
        if self.native_budget_s is not None:
            data["physics_steps"] = round(data["sim_time"] * 250)
            extended = self.mode in ("training", "explore") and data["sim_time"] > self.native_budget_s
            data["budget_phase"] = "extended" if extended else "native"
        for frame in data["cameras"].values():
            frame.update(image_id=uuid4().hex, sim_time=data["sim_time"], arms=data["arms"])
        for name, arm in data["arms"].items():
            arm["holding"] = self.session.host.holding(name, arm)
        data.setdefault("collision", None)
        data["missing"] = {k: "当前观测无此信号" for k, v in data.items() if v is None}
        data["wall_time"] = time.time()
        return data

    def views(self):
        active = self.parents[-1:]
        cell = self.cells
        data = self._snapshot()
        if active and active == self.parents[-1:] and cell == self.cells:
            return self.spatial.views(data, active[0], cell)
        return self.spatial.views(data, None, None)

    def locate(self, frame, camera, x, y):
        return self.spatial.locate(frame, camera, x, y)

    def pin(self, frame, camera):
        return self.spatial.pin(frame, camera)

    def memory_image(self, image_id):
        return self.spatial.memory_image(image_id)

    def _observe(self):
        try:
            data = self._snapshot()
            frames = {}
            for cam, frame in data["cameras"].items():
                try:
                    frames[cam] = self._frame(cam, frame)
                except (OSError, cv2.error, ValueError) as exc:
                    data["missing"][cam] = str(exc)
            data["cameras"] = frames
            return plain(data)
        except Exception as exc:
            return missing(str(exc))

    def _skill(self, name, args, kwargs, raw):
        if name in ("skills.search", "skills.list"):
            query = str(args[0])[:256] if name == "skills.search" and args else ""
            limit = kwargs.get("limit", 8 if query else 64)
            size = max(1, min(limit, 64)) if type(limit) is int else 8
            return [{k: s[k] for k in ("id", "name", "description", "robots")} for s in self._rank(query)[:size]]
        sid = args[0] if len(args) == 1 and isinstance(args[0], str) else ""
        skill = self.skills.get(sid)
        if not skill or name not in ("skills.describe", "skills.check", "skills.run") or len(self.parents) > 4:
            return dict(ok=False, completed=[], reason="未找到此机型可用的技能或调用层数超限",
                        retryable=False, recovery=["查询 robot.skills.list() 或使用基础动作"], state=plain(raw("state", (), {})))
        if name == "skills.describe":
            return public(skill)
        def call(operation, params, options):
            return self.dispatch(operation, params, options, raw)
        return plain(execute(skill, kwargs, call, self.robot, check=name == "skills.check"))

    def dispatch(self, name, args, kwargs, raw):
        seq = self.sequence
        self.sequence += 1
        action = dict(id=seq, cell=self.cells, name=name, args=plain(args), kwargs=plain(kwargs),
                      parent=self.parents[-1] if self.parents else None, started=time.time(),
                      ok=False, error="执行中断", result=None, recovery_of=self.last_failure)
        action["before"] = self._observe()
        action["after"] = missing("未完成")
        self.store.event(self.eid, "actions", seq, action)
        self.parents.append(seq)
        try:
            self.spatial.track(action["before"], seq, self.cells)
            if self.control and name in ("goto", "both", "gripper", "home", "wait", "skills.run"):
                if not (name == "goto" and kwargs.get("dry_run") is True):
                    if self.read_only or self._read_only():
                        from skyrua.kernel.host import CallFailed
                        action["read_only"] = True
                        raise CallFailed("NotExecuted", "实验未开始或已冻结。可观察、查询技能或使用 dry_run=True 试算。")
            if name.startswith("memory."):
                try:
                    result = self.spatial.call(name[7:], args, kwargs, action)
                except ValueError as exc:
                    from skyrua.kernel.host import CallFailed
                    raise CallFailed("ValueError", str(exc)) from None
            elif name.startswith("skills."):
                result = self._skill(name, args, kwargs, raw)
            else:
                result = raw(name, args, kwargs)
            if name == "frame" and isinstance(result, dict):
                result["image_id"] = uuid4().hex
                action["frame"] = self._frame(result["camera"], result)
                self.spatial.register(result["camera"], action["frame"])
            ok = result.get("ok", True) if isinstance(result, dict) else getattr(result, "ok", True)
            ok = bool(ok and not getattr(result, "refused", False) and not getattr(result, "halt", ""))
            detail = plain(result)
            error = None if ok else str(detail.get("reason") or detail.get("notes") or "动作未达到目标")
            action.update(ok=ok, result=detail, error=error)
            return result
        except Exception as exc:
            action["error"] = f"{type(exc).__name__}: {exc}"
            action["error_kind"] = getattr(exc, "kind", type(exc).__name__)
            raise
        finally:
            try:
                self._complete(action)
            finally:
                self.parents.pop()

    def _complete(self, action):
        seq = action["id"]
        if not action["ok"]:
            self.last_failure = seq
        elif action["name"] in ("goto", "home", "gripper", "both", "skills.run") and not action["kwargs"].get("dry_run"):
            self.last_failure = None
        action["ended"] = time.time()
        action["after"] = self._observe()
        if self.native_budget_s is not None:
            start = action["before"].get("sim_time")
            end = action["after"].get("sim_time")
            if start is not None and end is not None:
                action["simulation_s"] = round(end - start, 6)
                action["budget_phase"] = action["after"]["budget_phase"]
                if start < self.native_budget_s < end:
                    action["budget_phase"] = "crossing"
        self.store.event(self.eid, "actions", seq, action)
        self.spatial.track(action["after"], seq, self.cells, action)
