"""Fresh headless Isaac Sim and authenticated SkyRUA Web session for each replay."""
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import secrets
import select
import subprocess
import sys
import time

from . import ROOT
from .integration import config
from .store import Store

sys.path.insert(0, str(ROOT / "scripts"))
from seed_layout import instruction, load_layout
from sky_board import BoardHandler, Server, start_board


class Board:
    def __init__(self, port, key, name):
        self.port = port
        self._key = key
        self.prefix = f"/s/{name}/api/"

    def request(self, method, data=None):
        link = http.client.HTTPConnection("127.0.0.1", self.port, timeout=260)
        try:
            headers = {"X-Board-Key": self._key, "Content-Type": "application/json"}
            link.request("POST" if data is not None else "GET", self.prefix + method,
                         json.dumps(data) if data is not None else None, headers)
            response = link.getresponse()
            obj = json.loads(response.read())
            if response.status != 200:
                raise RuntimeError(f"SkyRUA {method}: {response.status} {obj.get('error')}")
            return obj
        finally:
            link.close()

    def submit(self, code):
        return self.request("code", {"code": code, "timeout_s": 240})


@contextmanager
def board_session(folder, case, *, library=None, source="loopback-Web", measure_objects=True):
    """Use an ephemeral loopback port and a new GPU process, never the live LAN board."""
    task, robot = case["task"], case["robot"]
    seed, variant, draw = case["seed"], case["variant"], case["eval_seed"]
    layout = load_layout(task, seed, variant, draw)
    goal = instruction(task, layout, variant)
    stage = ROOT / task / (robot + ".usda")
    folder = Path(folder).resolve()
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    result = folder / "result.json"
    env = {"ROBORUA_EPISODE": config(task, robot, seed, variant, draw, result, source),
           "ROBORUA_SERVICE_TOKEN": secrets.token_urlsafe(32)}
    if library is not None:
        env["ROBORUA_DATA"] = str(folder)
        (folder / "trial-library.json").write_text(json.dumps(library, ensure_ascii=False, allow_nan=False))
    previous = {k: os.environ.get(k) for k in env}
    isaac = os.environ.get("ISAAC_PY") or str(ROOT.parent / "IsaacSim63/bin/python")
    entry = ["-m", "evolution.score_scene"] if library is not None and measure_objects else [
        str(ROOT / "scripts/run_scene.py")]
    read, write = os.pipe()
    command = [isaac, *entry, str(stage), "--headless", "--skyrua", "--wait-for-board", "--steps", "10000000",
               "--seed", str(seed), "--variant", variant, "--eval-seed", str(draw),
               "--result", str(result), "--ready-fd", str(write), "--progress-fd", "1"]
    sim = server = run = None
    try:
        with os.fdopen(write, "wb"), (folder / "isaac.log").open("wb") as log:
            sim = subprocess.Popen(command, cwd=ROOT, env=dict(os.environ, **env, OMNI_KIT_ACCEPT_EULA="YES"),
                                   stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, pass_fds=(write,))
        if not select.select([read], [], [], 300)[0]:
            raise TimeoutError(f"Isaac Sim 启动超时，查看 {folder / 'isaac.log'}")
        port = os.read(read, 64)
        if not port.isdigit():
            raise RuntimeError(f"Isaac Sim 未能就绪，查看 {folder / 'isaac.log'}")
        os.environ.update(env)
        key = secrets.token_urlsafe(32)
        server = Server(("127.0.0.1", 0), BoardHandler)
        _, run = start_board("127.0.0.1", int(port), stage, folder / "web", key, board=server, goal=goal)
        deadline = time.monotonic() + 90
        while run.phase() != "running":
            if run.phase() in ("failed", "over") or time.monotonic() >= deadline or sim.poll() is not None:
                raise RuntimeError(f"SkyRUA 启动失败，查看 {run.dir / run.log}")
            time.sleep(.1)
        board = Board(server.server_port, key, run.name)
        state = board.request("state")["board"]
        if "evolution" not in state:
            raise RuntimeError("当前仿真服务未提供技能接口")
        sim.stdin.write(b"1")
        sim.stdin.flush()
        if not select.select([read], [], [], 90)[0] or os.read(read, 1) != b"1" or not result.exists():
            raise RuntimeError("原生评分器未启动")
        yield board
    finally:
        os.close(read)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        if server:
            if run:
                server.shutdown()
            server.server_close()
        if sim and sim.poll() is None:
            sim.stdin.close()
            try:
                sim.wait(timeout=25)
            except subprocess.TimeoutExpired:
                sim.terminate()
                try:
                    sim.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    sim.kill()
                    sim.wait()
        if run and run.process and run.process.poll() is None:
            run.process.stdin.close()
            try:
                run.process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                run.end("validation ended")
        store = Store(folder if library is not None else None)
        if result.exists():
            native = json.loads(result.read_text())
            for row in store.episodes():
                if row.get("result_path") == str(result):
                    store.finish(row["id"], native=native)
    if sim.returncode:
        raise RuntimeError(f"Isaac Sim 异常退出，查看 {folder / 'isaac.log'}")
