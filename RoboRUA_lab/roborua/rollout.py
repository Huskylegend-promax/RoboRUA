"""Repeatable Isaac Lab trials through the same SkyRUA calls as the board."""
from copy import deepcopy
import time

import numpy as np

from skyrua.kernel.host import CallFailed, Stop
from skyrua.real.client import ServiceError
from skyrua.real.franka.service import Conflict
from skyrua.real.host import RealHost
from skyrua.real.kinds import KINDS
from skyrua.real.proxy import OneArm, TwoArms
from skyrua.robot.proxy import NotExecuted, RobotError
from skyrua.robot.results import NotFound

from .sky_service import SimulationService


def _request(method, *args, **kwargs):
    """Match the HTTP service's refusal semantics, including dry-run failures."""
    try:
        return method(*args, **kwargs)
    except Conflict as exc:
        raise ServiceError(409, str(exc)) from exc


class _LocalClient:
    """Run the service on Kit's main thread, advancing only when needed."""

    def __init__(self, scene, advance):
        self.scene = scene
        self.advance = advance
        self.service = SimulationService(scene)
        self.ticks = 0
        self.rendered = None
        self.endpoints = []

    def _step(self, render):
        readings = self.advance(render=render)
        self.ticks += 1
        self.service.update(self.ticks * self.scene.dt, True, readings)

    def refresh(self):
        # Allow the RTX pipeline to catch up after unrendered physics steps.
        before = time.time()
        for _ in range(5):
            self.scene.next_capture = 0
            self._step(render=True)
        for name, camera in self.scene.cameras.items():
            if camera.latest is None or camera.latest[0] <= before:
                raise RuntimeError(f"Missing fresh RGB-D frame from {name}")
        self.rendered = self.ticks

    def model(self):
        return self.service.model()

    def state(self, follow=""):
        status = self.service.state(follow)
        while follow and self.service.active:
            self._step(render=False)
            # Update the service watchdog even for long simulated trajectories.
            status = self.service.state(follow)
        if follow and status["execution"]["state"] == "completed":
            self.endpoints.append(deepcopy(self.scene.metrics))
        status.pop("task", None)
        return status

    def observe(self, camera, *, fresh=False):
        latest = self.scene.cameras[camera].latest
        if fresh or self.rendered != self.ticks or latest is None or time.time() - latest[0] > 2:
            self.refresh()
        return _request(self.service.observe, camera)

    def draft(self, observation_id, arms):
        body = {"observation_id": observation_id, "completion": "hold", "arms": arms}
        return _request(self.service.put_draft, body)["revision"]

    def plan(self, draft, stops, planning_only=False):
        body = {"expected_revision": draft, "expected_cancel_epoch": stops, "planning_only": planning_only}
        return _request(self.service.preview, body, full=True)

    def execute(self, plan_id, stops):
        return _request(self.service.execute, {"preview_id": plan_id, "cancel_epoch": stops})

    def cancel(self):
        self.service.cancel()
        if self.service.active:
            self._step(render=False)
        return self.state()


class Rollouts:
    """Keep the stage and cameras alive, restoring independent physics trials."""

    def __init__(self, scene, cell, params, advance, model, goal):
        if "cube" not in params or "Cube" not in cell.views:
            raise ValueError("Rollouts require a cube manipulation experiment")
        self.scene, self.cell, self.advance, self.goal = scene, cell, advance, goal
        self.kind, self.proxy = {"fr3": (KINDS["franka"], OneArm), "piper_x": (KINDS["urai"], TwoArms)}[model]
        self.joints = {
            name: (arm.view.get_dof_positions().clone(), arm.view.get_dof_position_targets().clone())
            for name, arm in scene.arms.items()
        }
        self.poses = {name: view.get_transforms().clone() for name, view in cell.views.items()}
        # Break contact with the tabletop on reset. Teleporting an already
        # resting box sideways can carry a cached friction impulse into a trial.
        for name, pose in self.poses.items():
            pose[0, 2] = params["cube" if name == "Cube" else "base"][2]

    def _reset(self, seed, layout):
        if layout is not None:
            xy = layout["xy_m"]
            if set(xy) != set(self.poses):
                raise ValueError("Layout objects do not match the active workcell")
            for name, point in xy.items():
                if np.shape(point) != (2,) or not np.isfinite(point).all():
                    raise ValueError(f"Invalid layout XY for {name}")
        for name, arm in self.scene.arms.items():
            positions, targets = self.joints[name]
            arm.targets.copy_(targets)
            arm.view.set_dof_position_targets(arm.targets, arm.indices)
            arm.view.set_dof_positions(positions, arm.indices)
            arm.view.set_dof_velocities(positions.new_zeros(positions.shape), arm.indices)

        # Separate the old contacts for one tick before placing the bodies.
        indices = next(iter(self.scene.arms.values())).indices
        for name, original in self.poses.items():
            clear = original.clone()
            clear[0, 2] += .05
            view = self.cell.views[name]
            view.set_transforms(clear, indices)
            view.set_velocities(clear.new_zeros((1, 6)), indices)
        self.advance(render=False)
        rng = np.random.default_rng(seed)
        for name, original in self.poses.items():
            view = self.cell.views[name]
            pose = original.clone()
            extent = {"Cube": 0.022, "BaseCube": 0.010}.get(name)
            if layout is not None:
                pose[0, :2] = pose.new_tensor(xy[name])
            elif extent:
                pose[0, :2] += pose.new_tensor(rng.uniform(-extent, extent, 2))
            # All Workcell views address one body, just like each arm view.
            view.set_transforms(pose, indices)
            view.set_velocities(pose.new_zeros((1, 6)), indices)
        for _ in range(36):
            self.advance(render=False)

    def run(self, seed, controller, *, layout=None):
        """Run one trial. A supplied Lab-world layout replaces random XY jitter."""
        self._reset(seed, layout)
        client = _LocalClient(self.scene, self.advance)
        client.refresh()
        host = RealHost(client, self.kind, self.goal)
        host.begin()
        initial = deepcopy(self.scene.metrics)
        if layout is not None:
            for name, xy in layout["xy_m"].items():
                actual = self.cell.position(name)
                if np.linalg.norm(actual[:2] - xy) > .00001:
                    raise RuntimeError(f"{name} moved during layout reset: {actual[:2]} vs {xy}")
        start_tick = client.ticks
        started = time.monotonic()
        stopped = None

        def dispatch(name, args, kwargs):
            nonlocal stopped
            if name == "metrics":
                raise RobotError("Task measurements are reserved for rollout evaluation")
            if stopped is not None:
                raise stopped
            try:
                return host.dispatch(name, args, kwargs)
            except Stop as exc:
                stopped = exc
                raise
            except CallFailed as exc:
                # Mirror the exceptions exposed by SkyRUA's sandbox worker.
                errors = (NotExecuted, NotFound, TypeError, ValueError, RobotError)
                error = next((cls for cls in errors if cls.__name__ == exc.kind), RobotError)
                raise error(exc.text) from None

        try:
            result = controller(self.proxy(dispatch))
            if stopped is not None:
                raise stopped
            if not isinstance(result, dict):
                raise TypeError("A rollout controller must return a result dictionary")
        except (Stop, RobotError) as exc:
            result = getattr(exc, "skill_result", {})
            result["interrupted_at"] = result.get("stage")
            result.update(ok=False, status="failed", reason=str(exc),
                          stage="stop" if isinstance(exc, Stop) else "execution")
        finally:
            host.close()
            client.service.closed.set()
        trial = {"result": result, "initial": initial, "final": deepcopy(self.scene.metrics),
                 "endpoints": client.endpoints,
                 "sim_s": (client.ticks - start_tick) * self.scene.dt, "wall_s": time.monotonic() - started}
        if layout is not None:
            trial["layout"] = deepcopy(layout)
        return trial
