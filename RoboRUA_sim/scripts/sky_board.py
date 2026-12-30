"""One Isaac Sim process, one private robot service and one authenticated SkyRUA board."""
import argparse
import errno
import fcntl
import json
import os
import re
import secrets
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
SKY = ROOT.parent / "SkyRUA"
BOARD_PORT = 28961
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SKY))

from skyrua.board.manager import Handler, Machine, Manager, Server, check_sandbox
from skyrua.real.robots import Robot
from seed_layout import instruction, load_layout
from experiment import result_path
from evolution.integration import config as episode_config
from evolution.store import Store, occupancy


def board_key(state):
    """Keep the bookmark private to this user, independent of task and robot."""
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
    fd = os.open(state / "board.key", flags, 0o600)
    with os.fdopen(fd, "r+b") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        os.fchmod(file.fileno(), 0o600)
        saved = file.read()
        if saved:
            if not re.fullmatch(rb"[A-Za-z0-9_-]{32,64}\n?", saved):
                raise ValueError("Invalid SkyRUA board.key")
            return saved.strip().decode("ascii")
        key = secrets.token_urlsafe(32)
        file.write((key + "\n").encode("ascii"))
        file.flush()
        os.fsync(file.fileno())
        return key


class BoardHandler(Handler):
    """A short bookmark for the currently running session, with normal SkyRUA auth."""
    def do_GET(self):
        url = urlparse(self.path)
        # A browser bookmark may point to the page after /go redirected.
        # Only redirect a stale page, never a previous session's API calls.
        page = url.path.rstrip("/")
        old_page = (page.startswith("/s/RoboRUA_") and page.count("/") == 2
                    and self.manager.owner(page[3:]) is None)
        if page != "/go" and not old_page:
            return super().do_GET()
        if self._allowed(url):
            machine = self.manager.machine
            run = machine.session_with(next(iter(machine.robots)))
            path = f"/s/{run.name}/" if run else "/"
            self._send(302, b"", "text/plain", {"Location": path})


def start_board(host, port, stage, results, key, *, board=None, goal=None):
    print("[SkyRUA]", check_sandbox(), flush=True)
    robot_name = stage.stem
    kind = {"fr3": "franka", "piper_x": "urai"}[robot_name]
    robot = Robot(robot_name, {"kind": kind, "url": f"http://127.0.0.1:{port}",
                               "title": "Isaac Sim 6.3", "token_env": "ROBORUA_SERVICE_TOKEN"})
    machine = Machine("RoboRUA", results, None, [], 1, 1, 0, {"SKYRUA_IDLE_LIMIT_S": "86400"}, {robot_name: robot})
    manager = Manager(machine, [], {}, key, hosts=[host], idle_minutes=1440)
    handler = type("SessionHandler", (BoardHandler,), {"manager": manager})
    if board is None:
        board = Server((host, BOARD_PORT), handler)
    else:
        board.RequestHandlerClass = handler
    if not goal:
        goal = instruction(stage.parent.name, load_layout(stage.parent.name))
    run = machine.start_robot(robot_name, goal)
    threading.Thread(target=board.serve_forever, daemon=True).start()
    return board, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", type=Path)
    parser.add_argument("--host", required=True)
    parser.add_argument("--ready-fd", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-seed", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--variant", choices=("standard", "random"), default="standard")
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    stage = args.stage.resolve()
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    os.umask(0o077)
    os.environ["ROBORUA_SERVICE_TOKEN"] = secrets.token_urlsafe(32)
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "roborua-sim"
    try:
        key = board_key(state)
        # Reserve the public port before starting Isaac. Never advertise a
        # different endpoint when another process owns the bookmark's port.
        board = Server((args.host, BOARD_PORT), BoardHandler)
    except (OSError, ValueError) as exc:
        message = "SkyRUA 固定链接初始化失败，请查看运行日志"
        if getattr(exc, "errno", None) == errno.EADDRINUSE:
            message = f"SkyRUA 端口 {BOARD_PORT} 已被占用，请释放后重试"
        elif getattr(exc, "errno", None) == errno.EADDRNOTAVAIL:
            message = "所选 IP 已不可用，请重新选择网卡"
        print(f"[SkyRUA] {message} ({exc})", file=sys.stderr, flush=True)
        os.write(args.ready_fd, (json.dumps({"phase": "error", "message": message}) + "\n").encode())
        return 1
    if args.result is None:
        args.result = result_path(state / "results", stage.parent.name, stage.stem)
    args.result = args.result.resolve()
    with board, occupancy(False):
        os.environ["ROBORUA_EPISODE"] = episode_config(
            stage.parent.name, stage.stem, args.seed, args.variant, args.eval_seed, args.result)
        try:
            return run_simulation(args, stage, state, board, key, stop)
        finally:
            Store().sync_result(args.result)


def run_simulation(args, stage, state, board, key, stop):
    results = state / "sessions" / (time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3))
    python = os.environ.get("ISAAC_PY") or str(ROOT.parent / "IsaacSim63/bin/python")
    task = stage.parent.name
    layout = load_layout(task, args.seed, args.variant, args.eval_seed)
    # Only the public instruction goes to the SkyRUA session.
    goal = instruction(task, layout, args.variant)
    options = ["--seed", str(args.seed), "--eval-seed", str(args.eval_seed), "--variant", args.variant,
               "--progress-fd", str(args.ready_fd), "--wait-for-board"]
    if args.result:
        options.extend(["--result", str(args.result)])
    read_fd, write_fd = os.pipe()
    with os.fdopen(write_fd, "wb"):
        sim = subprocess.Popen(
            [python, str(ROOT / "scripts/run_scene.py"), str(stage), "--skyrua", "--ready-fd", str(write_fd), *options],
            stdin=subprocess.PIPE, pass_fds=(write_fd, args.ready_fd), cwd=ROOT,
        )
    serving = False
    try:
        while not stop.is_set() and sim.poll() is None:
            if select.select([read_fd], [], [], 0.2)[0]:
                data = os.read(read_fd, 32)
                if not data:
                    raise RuntimeError("Isaac Sim exited before the robot service was available")
                break
        else:
            return 0 if stop.is_set() else 1
        os.write(args.ready_fd, b'{"phase":"connecting"}\n')
        board, run = start_board(args.host, int(data), stage, results, key, board=board, goal=goal)
        serving = True
        print(f"[SkyRUA] Session log: {run.dir / run.log}", flush=True)
        deadline = time.monotonic() + 90
        while not stop.is_set() and sim.poll() is None:
            phase = run.phase()
            if phase == "running":
                sim.stdin.write(b"1")
                sim.stdin.flush()
                # The session can connect while Kit is paused. Wait for the
                # first live observation and the local evaluator before exposing it.
                while not select.select([read_fd], [], [], .2)[0]:
                    if stop.is_set():
                        return 0
                    if time.monotonic() > deadline:
                        raise TimeoutError("Isaac Sim did not resume after SkyRUA initialization")
                if os.read(read_fd, 1) != b"1":
                    raise RuntimeError("Isaac Sim exited while initializing the experiment")
                address = f"http://{args.host}:{board.server_port}/go?key={key}"
                os.write(args.ready_fd, (json.dumps({"phase": "running", "url": address}) + "\n").encode())
                print(f"[SkyRUA] Ready at {args.host}:{board.server_port} for {stage.stem}", flush=True)
                break
            if phase in ("failed", "over") or time.monotonic() > deadline:
                raise RuntimeError(f"SkyRUA session failed: {run.tail(10)}")
            stop.wait(0.2)
        while sim.poll() is None and not stop.wait(0.3):
            pass
        return 0 if stop.is_set() else sim.returncode
    finally:
        os.close(read_fd)
        os.close(args.ready_fd)
        if serving:
            board.shutdown()
        if sim.poll() is None:
            sim.stdin.close()
            sim.terminate()
            try:
                sim.wait(timeout=12)
            except subprocess.TimeoutExpired:
                sim.kill()
                sim.wait()


if __name__ == "__main__":
    sys.exit(main())
