"""One Isaac process, private service, SkyRUA session and sandbox per attempt."""
import json
import os
from pathlib import Path
import secrets
import select
import subprocess
import time

import cv2

from .controller import ROOT, process_id, write, read
from seed_layout import load_layout, public_task, reference_photo
from sky_board import Robot
from skyrua.board.runs import RobotRun


class Cancelled(Exception):
    pass


class SimulationRun(RobotRun):
    def after(self):
        # Runtime owns this private simulator and freezes it on session exit.
        # The hardware supervisor would keep polling a defunct robot port.
        return


class Runtime:
    def __init__(self, folder, meta, store):
        self.folder, self.meta, self.store = folder, meta, store
        self.sim = self.run = self.photo = None
        self.cameras = []
        self.public = {}
        self.active_since = None
        self.loading = "正在准备种子与场景资产"

    def control(self, command):
        timing = {key: self.meta[key] for key in ("mode", "step_budget", "native_step_limit", "budget_s")}
        write(self.folder / "control.json", dict(**timing, command=command, active_since=self.active_since))

    def clock(self):
        return read(self.folder / "clock.json", {})

    def _wait(self, poll, timeout, condition):
        limit = time.monotonic() + timeout
        while True:
            poll()
            if self.sim.poll() is not None:
                raise RuntimeError("Isaac Sim 进程提前退出")
            if self.run and self.run.phase() in ("failed", "over"):
                raise RuntimeError("SkyRUA 会话提前退出")
            if condition():
                return
            if time.monotonic() >= limit:
                raise TimeoutError(self.loading + "超时")
            time.sleep(.07)

    def start(self, poll):
        m = self.meta
        task, model = m["task"], m["robot"]
        layout = load_layout(task, m["seed"], m["variant"], m["eval_seed"])
        self.public = public_task(task, layout, m["variant"])
        self.control("wait")
        self.loading = "正在启动 Isaac Sim，构建并稳定场景"
        stage = ROOT / task / (model + ".usda")
        isaac = os.environ.get("ISAAC_PY") or str(ROOT.parent / "IsaacSim63/bin/python")
        token = secrets.token_urlsafe(32)
        rx, tx = os.pipe()
        with os.fdopen(rx, "rb", buffering=0) as ready:
            with os.fdopen(tx, "wb"), (self.folder / "isaac.log").open("wb") as log, \
                    (self.folder / "progress.log").open("wb") as progress:
                cmd = [isaac, str(ROOT / "scripts/run_scene.py"), str(stage), "--headless", "--skyrua",
                       "--wait-for-board", "--steps", "10000000", "--auto-dir", str(self.folder),
                       "--result", m["result_path"], "--seed", str(m["seed"]), "--variant", m["variant"],
                       "--eval-seed", str(m["eval_seed"]), "--ready-fd", str(tx),
                       "--progress-fd", str(progress.fileno())]
                env = dict(os.environ, ROBORUA_SERVICE_TOKEN=token, OMNI_KIT_ACCEPT_EULA="YES")
                self.sim = subprocess.Popen(cmd, env=env, cwd=ROOT, stdin=subprocess.PIPE, stdout=log,
                                            stderr=subprocess.STDOUT, pass_fds=(tx, progress.fileno()))
                write(self.folder / "processes.json", {"sim": process_id(self.sim.pid)})
            def message():
                return bool(select.select([ready], [], [], 0)[0])
            self._wait(poll, 600, message)
            port = ready.read(64)
            if not port.isdigit():
                raise RuntimeError("仿真未能提供控制接口")
            self.loading = "正在连接 SkyRUA 和相机"
            photo = reference_photo(task, layout)
            if photo:
                image = cv2.imread(str(photo))
                if image is None:
                    raise RuntimeError("缺少传送带公开参考图片")
                self.photo = cv2.imencode(".jpg", image)[1].tobytes()
            os.environ["ROBORUA_SERVICE_TOKEN"] = token
            robot = Robot(model, dict(kind="franka" if model == "fr3" else "urai",
                                      url=f"http://127.0.0.1:{int(port)}", title="Isaac Sim 6.3",
                                      token_env="ROBORUA_SERVICE_TOKEN"))
            path = self.folder / "web"
            path.mkdir()
            note = dict(machine="RoboRUA", robot=model, kind=robot.kind.name, task=model,
                        instruction=self.public["instruction"], created=time.time(), state="starting")
            self.run = SimulationRun(path, note, robot)
            self.run.launch({"SKYRUA_IDLE_LIMIT_S": "604800", "ROBORUA_EPISODE": json.dumps(m),
                             "ROBORUA_DATA": str(self.store.root)}, set())
            write(self.folder / "processes.json", {"sim": process_id(self.sim.pid),
                                                   "session": process_id(self.run.process.pid)})
            self._wait(poll, 100, lambda: self.run.phase() == "running")
            self.sim.stdin.write(b"1")
            self.sim.stdin.flush()
            self._wait(poll, 90, message)
            if ready.read(1) != b"1" or self.clock().get("phase") != "waiting":
                raise RuntimeError("场景未能进入等待状态")
        state = self.run.state(-1, 0) or {}
        if "evolution" not in state or state["evolution"]["version"] != m["version"]:
            raise RuntimeError("SkyRUA 技能库版本握手失败")
        self.cameras = [cam["name"] for cam in state["cams"]]
        if not self.cameras or any(self.run.frame(cam, "any=1")[0] != 200 for cam in self.cameras):
            raise RuntimeError("初始相机尚未就绪")
        self.loading = ""

    def freeze(self):
        if not self.sim or self.sim.poll() is not None:
            return
        self.control("end")
        if not self.clock():
            return
        deadline = time.monotonic() + 12
        while not self.clock().get("ended") and self.sim.poll() is None:
            if time.monotonic() >= deadline:
                raise TimeoutError("冻结本轮场景超时")
            time.sleep(.04)

    def close(self):
        try:
            if self.run and self.run.process and self.run.process.poll() is None:
                self.run.process.stdin.close()
                try:
                    self.run.process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self.run.end("experiment ended")
        finally:
            if self.sim and self.sim.poll() is None:
                self.sim.stdin.close()
                try:
                    self.sim.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.sim.terminate()
                    try:
                        self.sim.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self.sim.kill()
                        self.sim.wait()
