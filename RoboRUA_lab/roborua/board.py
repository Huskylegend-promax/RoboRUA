"""One private SkyRUA board and motion service per workcell."""
from contextlib import ExitStack
import os
import secrets
import threading
import time

from skyrua.board.manager import Handler, Machine, Manager, Server, check_sandbox
from skyrua.real.robots import Robot

from .sky_service import serve


class Board:
    def __init__(self, scene, model, goal, experiment):
        self.scene = scene
        self.model = model
        self.goal = goal
        self.experiment = experiment
        self.ready = False
        self.cleanup = ExitStack()

    def __enter__(self):
        with self.cleanup:
            print("[SkyRUA]", check_sandbox())
            key = secrets.token_urlsafe(24)
            token = secrets.token_urlsafe(32)
            service = serve(self.scene, token)
            self.service = service.service
            self.cleanup.callback(service.server_close)
            self.cleanup.callback(service.shutdown)
            self.cleanup.callback(self.service.closed.set)
            host = "127.0.0.1"
            kind = "franka" if self.model == "fr3" else "urai"
            token_env = "ROBORUA_LAB_SERVICE_TOKEN"
            os.environ[token_env] = token
            self.cleanup.callback(os.environ.pop, token_env, None)
            robot = Robot(self.model, {"kind": kind, "url": f"http://{host}:{service.server_port}",
                                       "title": "Isaac Lab 3.1", "token_env": token_env})
            result = self.experiment / "sessions" / (time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3))
            machine = Machine("RoboRUA_lab", result, None, [], 1, 1, 0, {"SKYRUA_IDLE_LIMIT_S": "86400"},
                              {self.model: robot})
            manager = Manager(machine, [], {}, key, idle_minutes=1440)
            handler = type("LabHandler", (Handler,), {"manager": manager})
            server = Server((host, 0), handler)
            self.cleanup.callback(server.server_close)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.cleanup.callback(server.shutdown)
            self.run = machine.start_robot(self.model, self.goal)
            self.cleanup.callback(self.stop, machine)
            self.url = f"http://{host}:{server.server_port}/s/{self.run.name}/?key={key}"
            self.deadline = time.monotonic() + 90
            self.next_poll = 0
            self.resources = self.cleanup.pop_all()
        return self

    def update(self, sim_time, readings):
        self.service.update(sim_time, True, readings)
        if self.ready or time.monotonic() < self.next_poll:
            return
        self.next_poll = time.monotonic() + 0.25
        phase = self.run.phase()
        if phase == "running":
            self.ready = True
            print(f"[SkyRUA] {self.url}", flush=True)
        elif phase in ("failed", "over") or time.monotonic() >= self.deadline:
            raise RuntimeError(f"SkyRUA startup failed. See {self.run.dir / self.run.log}")

    @staticmethod
    def stop(machine):
        for run in list(machine.runs.values()):
            if run.alive():
                run.end("workcell closed")

    def __exit__(self, *exc):
        self.resources.close()
