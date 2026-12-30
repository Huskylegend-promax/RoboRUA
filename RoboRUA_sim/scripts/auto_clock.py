"""Kit-thread clock and motion gate for one isolated automatic experiment."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import select
import sys
import time

from experiment import Experiment, write_result


HZ = 250
EVALUATION_HZ = 25
MAX_BATCH = HZ // EVALUATION_HZ  # one native evaluation interval per Kit update at most
ACTION_MODES = ("training", "steps")
EXTENDED_MODES = ("training", "explore")


class Physics:
    """Step the attached stage synchronously. Rendering must consume zero ticks."""

    def __init__(self, timeline):
        import omni.physics.core
        from isaacsim.core.rendering_manager import RenderingManager
        from isaacsim.core.simulation_manager import SimulationManager

        timeline.set_auto_update(False)
        self.renderer = RenderingManager.render
        self.interface = omni.physics.core.get_physics_simulation_interface()
        self.origin = SimulationManager.get_simulation_time()
        self.fabric = None
        if SimulationManager.is_fabric_enabled():
            import omni.physxfabric
            self.fabric = omni.physxfabric.get_physx_fabric_interface()
        self.ticks = 0
        self.invalid_dt = False
        self.subscription = self.interface.subscribe_physics_on_step_events(
            on_update=self._count, pre_step=False, order=100)

    def _count(self, dt, context):
        self.ticks += 1
        if abs(dt - 1 / HZ) > 1e-6:
            self.invalid_dt = True

    def step(self):
        before = self.ticks
        self.interface.simulate(1 / HZ, self.origin + before / HZ)
        if self.ticks != before + 1 or self.invalid_dt:
            raise RuntimeError("Isaac Sim did not advance exactly one 250 Hz physics step")

    def render(self):
        before = self.ticks
        if self.fabric is not None:
            self.fabric.update(self.origin + before / HZ, 1 / HZ)
        self.renderer()
        if self.ticks != before:
            raise RuntimeError("Unexpected physics advance during a render-only update")

    def close(self):
        self.subscription.unsubscribe()


def native_reason(status):
    if not status["ended"]:
        return ""
    if status["invalid"]:
        return "native_invalid"
    if status["success"]:
        return "native_success"
    if status["steps"] >= status["step_limit"]:
        return "native_timeout"
    return "native_failure"


class ExploreExperiment(Experiment):
    """Fork the predicate queues before the native deadline's final-only checks."""
    native_ticks = None
    extension_error = ""
    _continuation = None
    allow_extension = True

    def _support_step(self):
        rewards = self.rewards
        # The native terminal callback records the end of a support-arm turn
        # and clears the live queue. Preserve the exact queue for continuation.
        if self._continuation is not None and native_reason(rewards.status) == "native_timeout":
            arm = self.opponent
            self._support = arm.phase, arm.finished, arm.queue.copy(), len(self.support_history)
        super()._support_step()
        if (not self.allow_extension or rewards.status["ended"] or self.native_ticks is not None
                or self.action_ticks != rewards.env.step_lim * MAX_BATCH):
            return
        if not rewards.env.success[0] or rewards.env.unstable:
            self.extension_error = "原生预算边界已触发任务失败或场景无效条件。"
            return
        # after_action runs after monitor sampling and before terminal checks.
        # Share the live sensor handles only. Queries, milestone history and
        # final-only queues must not be mutated by the native final check.
        try:
            shared = [self.state, self.state.contact_monitor, self.state.placement_monitor,
                      self.opponent.queue, *rewards.manager.func_parser._contact_force_views.values()]
            self._continuation = deepcopy(rewards, {id(item): item for item in shared})
        except Exception as exc:
            self.extension_error = f"无法复制该任务的评测状态，扩展探索仅保存观测与动作。{exc}"

    def _on_saved(self):
        continuation, self._continuation = self._continuation, None
        if continuation is None or native_reason(self.rewards.status) != "native_timeout":
            return super()._on_saved()
        # The native file is now immutable. Keep the same physics subscriptions
        # and monitors, but continue with a separate evaluator and output file.
        self.native_ticks = self.action_ticks
        self.path = self.exploration_path
        self.saved = False
        self.last_write = 0
        self.rewards = continuation
        continuation.env.step_lim = sys.maxsize  # AutoClock enforces the extended budget.
        reward = continuation.manager.get_reward(final_check=False, env_idx_list=[0])[0]
        continuation._evaluate(reward, False)
        arm = self.opponent
        arm.phase, arm.finished, queue, history_size = self._support
        arm.queue.clear()
        arm.queue.extend(queue)
        del self.support_history[history_size:]
        del self._support
        if self.state.placement_monitor:
            self.state.placement_monitor.end_action()
            self.state.placement_monitor.begin_action([0])


class AutoClock:
    def __init__(self, directory, service, physics, start_experiment):
        self.directory = Path(directory)
        self.service = service
        self.physics = physics
        self.start_experiment = start_experiment
        self.experiment = None
        self.phase = "waiting"
        self.reason = ""
        self.native = ""
        self.motion_ticks = 0
        self.last_write = 0
        self.last_control = None
        self.configuration = None
        self.deadline = None
        self.budget_phase = "native"
        self.trajectory = None
        self.trajectory_samples = 0
        self.last_sample = None
        self.command()

    @property
    def sim_s(self):
        return self.physics.ticks / HZ

    @property
    def terminal_reason(self):
        if self.mode not in EXTENDED_MODES or self.native != "native_timeout":
            return self.native
        if self.experiment.native_ticks is not None:
            return native_reason(self.experiment.rewards.status).replace("native_", "explore_")
        return ""

    @property
    def exploration_expired(self):
        return self.mode == "explore" and self.deadline is not None and time.monotonic() >= self.deadline

    def command(self):
        path = self.directory / "control.json"
        stamp = path.stat()
        key = stamp.st_ino, stamp.st_mtime_ns
        if key != self.last_control:
            data = json.loads(path.read_text())
            mode, budget, command = data["mode"], data["step_budget"], data["command"]
            native_limit = data.get("native_step_limit")
            seconds = data.get("budget_s")
            active_since = data.get("active_since")
            if mode not in ("training", "explore", "steps", "realtime") or command not in ("wait", "run", "pause", "end"):
                raise ValueError("Unknown automatic experiment mode or command")
            if mode != "explore" and (type(budget) is not int or budget < 1):
                raise ValueError("Expected a physical step budget")
            if native_limit is not None and (type(native_limit) is not int or native_limit < 1):
                raise ValueError("Expected a positive native evaluation step limit")
            if native_limit is not None and seconds is None:
                raise ValueError("Missing experiment time budget")
            if seconds is not None and (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0):
                raise ValueError("Invalid experiment time budget")
            if active_since is not None and (type(active_since) not in (int, float) or not math.isfinite(active_since)):
                raise ValueError("Invalid experiment clock origin")
            if mode == "training" and (native_limit is None or seconds is None or budget != round(seconds * HZ)):
                raise ValueError("Training budget must match the configured simulation seconds at 250 Hz")
            if mode in ("steps", "realtime") and native_limit is not None:
                if budget != native_limit * MAX_BATCH or seconds != native_limit / EVALUATION_HZ:
                    raise ValueError("The native action limit, physical steps and timing budget disagree")
            configuration = mode, budget, native_limit, seconds
            if self.configuration is not None and self.configuration != configuration:
                raise ValueError("An active experiment cannot change its timing configuration")
            if self.configuration is None:
                self.configuration = configuration
                self.mode, self.budget, self.native_step_limit, self.budget_s = configuration
                self.native_boundary = native_limit * MAX_BATCH if native_limit is not None else None
            self.request, self.active_since = command, active_since
            self.last_control = key
        return self.request

    def publish(self, *, force=False):
        now = time.monotonic()
        if not force and now - self.last_write < 0.1:
            return
        self.last_write = now
        if self.trajectory is not None:
            self.trajectory.flush()
        data = dict(mode=self.mode, phase=self.phase, budget_phase=self.budget_phase,
                    steps=self.physics.ticks, physics_steps=self.physics.ticks, sim_s=self.sim_s,
                    trajectory_samples=self.trajectory_samples,
                    native_step_limit=self.native_step_limit, budget_s=self.budget_s, step_budget=self.budget,
                    motion_s=self.motion_ticks / HZ, reason=self.reason, native_reason=self.native,
                    ended=self.phase in ("ended", "error"))
        write_result(self.directory / "clock.json", data)

    def record_trajectory(self, *, between_updates=False):
        if self.mode not in EXTENDED_MODES or self.last_sample == self.physics.ticks:
            return
        frame = self.service.trajectory_frame(between_updates=between_updates)
        if self.trajectory is None:
            self.trajectory = (self.directory / "trajectory.jsonl").open("x", encoding="utf-8")
        row = dict(physics_steps=self.physics.ticks, sim_s=self.sim_s, budget_phase=self.budget_phase,
                   arms=frame["arms"], force=frame["force"])
        self.trajectory.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        self.last_sample = self.physics.ticks
        self.trajectory_samples += 1

    def close_trajectory(self):
        if self.trajectory is not None:
            self.trajectory.close()
            self.trajectory = None

    def freeze(self):
        # Flush any in-flight RTX image before pairing the final image with the
        # measured wrist pose. No simulation or native scoring occurs here.
        self.physics.render()
        for _ in range(8):
            self.physics.render()
            if self.service.freeze_capture(self.sim_s):
                return
        raise RuntimeError("Frozen stage has no valid synchronized RGB-D observation")

    def initialize(self):
        if self.experiment is not None:
            return
        experiment_type = ExploreExperiment if self.mode in EXTENDED_MODES else Experiment
        experiment = self.experiment = self.start_experiment(experiment_type)
        actual = experiment.rewards.status["step_limit"]
        if self.native_step_limit is not None and self.native_step_limit != actual:
            raise RuntimeError(f"原生评测上限与配置不一致：任务 {actual} 步，配置 {self.native_step_limit} 步")
        self.native_step_limit = actual
        if self.mode in EXTENDED_MODES:
            experiment.exploration_path = self.directory / "exploration.json"
            experiment.allow_extension = self.mode == "explore" or self.budget > actual * MAX_BATCH
        experiment.meta.update(mode=self.mode, native_step_limit=actual, budget_s=self.budget_s, step_budget=self.budget)
        if self.mode in ACTION_MODES:
            notes = experiment.meta["differences"]
            notes[:] = [note for note in notes if not note.startswith("连续仿真每 10 个物理步")]
            notes.append("动作及显式等待才推进物理，每 10 个 250 Hz 子步评测一次。传送带和辅助臂在思考期间同步冻结。")
        self.native = native_reason(experiment.rewards.status)
        # Experiment creates its first checkpoint in __init__, including
        # immediately invalid layouts that will never have another checkpoint.
        record = json.loads(experiment.path.read_text())
        write_result(experiment.path, {**record, **experiment.meta})
        self.record_trajectory()

    def finish(self, reason):
        if self.phase == "ended":
            return
        self.service.set_running(False, terminal_reason=reason)
        if self.experiment is None:
            # A skipped or abandoned handshake has no native evaluation.
            self.phase, self.reason = "ended", reason
            self.publish(force=True)
            return
        self.record_trajectory()
        self.close_trajectory()
        self.experiment.finish()
        if not self.native:
            self.native = native_reason(self.experiment.rewards.status)
        self.freeze()
        if self.mode in EXTENDED_MODES:
            self.save_exploration(reason)
        self.phase, self.reason = "ended", reason
        self.publish(force=True)

    def save_exploration(self, reason):
        capture = self.service.snapshot()
        experiment = self.experiment
        boundary = experiment.native_ticks if experiment.native_ticks is not None else experiment.action_ticks
        extended = self.physics.ticks - boundary
        applicable = experiment.native_ticks is not None and extended > 0
        status = experiment.rewards.status if applicable else {}
        unavailable = experiment.extension_error or "本轮未在原生预算结束后推进物理。"
        history = []
        if applicable:
            history = [dict(entry, step_limit=None) for entry in experiment.rewards.history
                       if entry["steps"] > boundary // MAX_BATCH]
        data = dict(mode=self.mode, ended=True, reason=reason, native_reason=self.native,
                    budget_phase=self.budget_phase, budget_s=self.budget_s, step_budget=self.budget,
                    native_step_limit=self.native_step_limit, physics_steps=self.physics.ticks,
                    steps=self.physics.ticks, sim_s=self.sim_s, motion_s=self.motion_ticks / HZ,
                    extended_steps=extended, native_physics_steps=boundary, applicable=applicable,
                    unavailable_reason="" if applicable else unavailable,
                    score=status.get("score"), success=status.get("success"), invalid=status.get("invalid"),
                    evaluation_steps=status.get("steps"), stage=status.get("stage"),
                    completed=status.get("completed"), history=history, arms=capture["arms"],
                    camera_timestamps={name: frame["timestamp"] for name, frame in capture["cameras"].items()})
        write_result(experiment.exploration_path, data)

    def transition(self, command):
        if command == "end":
            self.finish("end")
        elif command == "run" and (self.phase != "running" or (
                self.mode not in ACTION_MODES and self.active_since is not None and self.active_since != self.origin)):
            self.initialize()
            if self.terminal_reason:
                self.finish(self.terminal_reason)
                return
            self.origin = self.active_since if self.active_since is not None else time.monotonic() - self.sim_s
            if self.mode not in ACTION_MODES and self.budget_s is not None:
                self.deadline = self.origin + self.budget_s
            self.phase = "running"
            self.service.set_running(True, deadline=self.deadline)
            self.publish(force=True)
        elif command in ("wait", "pause") and self.phase == "running":
            self.service.set_running(False)
            self.freeze()
            self.phase = "paused"
            self.publish(force=True)

    def advance(self):
        """Return the time to wait for control or a motion before the next poll."""
        if self.phase == "ended":
            return 0.05
        self.transition(self.command())
        if self.phase != "running":
            # Process an explicit Stop and the follower watchdog even during a pause.
            self.service.next_batch(self.sim_s, 0)
            return 0.02
        if self.mode in ACTION_MODES:
            limit = min(MAX_BATCH, self.budget - self.physics.ticks)
        else:
            # Pace continuous modes against active wall time, excluding explicit pauses.
            now = time.monotonic()
            if self.exploration_expired:
                self.finish("wall_timeout")
                return 0.05
            due = int((now - self.origin) * HZ) - self.physics.ticks
            if due <= 0:
                return 1 / HZ
            limit = min(MAX_BATCH, due)
        if self.native_boundary is not None and not self.native:
            limit = min(limit, self.native_boundary - self.physics.ticks)
        requested, moving = self.service.next_batch(self.sim_s, limit)
        if not requested and self.mode in ACTION_MODES:
            if not self.service.frozen:
                self.freeze()
                self.publish(force=True)
            return 0.01
        for _ in range(requested or limit):
            if self.exploration_expired:
                break
            # A real-time batch can straddle a 25 Hz boundary. Sample that
            # exact state before the next substep, without an extra render.
            if self.physics.ticks % MAX_BATCH == 0 and self.last_sample != self.physics.ticks:
                self.record_trajectory(between_updates=True)
            self.physics.step()
            if moving:
                self.motion_ticks += 1
            if self.experiment.error:
                raise self.experiment.error
            if self.experiment.rewards.status["ended"] and (not self.native or self.terminal_reason):
                if not self.native:
                    self.native = native_reason(self.experiment.rewards.status)
                break
        if self.native_boundary is not None and not self.native and self.physics.ticks >= self.native_boundary:
            raise RuntimeError("原生评分器未在配置的物理步数边界返回终判")
        at_budget = self.mode in ACTION_MODES and self.physics.ticks >= self.budget
        if self.terminal_reason or at_budget:
            # Reject a new plan during final scoring and rendering. The current
            # motion can still report completion if it reached this boundary.
            self.service.set_running(False)
        self.experiment.update()
        crossed = (self.mode in EXTENDED_MODES and self.native == "native_timeout"
                   and self.budget_phase == "native" and not at_budget)
        self.physics.render()
        self.service.update(self.sim_s, True)
        if self.physics.ticks % MAX_BATCH == 0:
            self.record_trajectory()
        if crossed:
            self.budget_phase = "extended"
        if self.terminal_reason:
            self.finish(self.terminal_reason)
        elif at_budget:
            self.finish("training_timeout" if self.mode == "training" else "step_budget")
        elif self.exploration_expired:
            self.finish("wall_timeout")
        elif self.mode in ACTION_MODES and not self.service.active:
            self.freeze()
            self.publish(force=True)
        else:
            self.publish(force=crossed)
        return 0


def run_automatic(args, server, timeline, start_experiment, alive):
    """The pipe acknowledges a usable, frozen board. Only control.json can start it."""
    physics = clock = None
    ready = args.ready_fd
    try:
        physics = Physics(timeline)
        clock = AutoClock(args.auto_dir, server.service, physics, start_experiment)
        clock.freeze()
        os.write(ready, str(server.server_port).encode())
        while alive():
            if select.select([0], [], [], 0.05)[0]:
                if os.read(0, 1) != b"1":
                    return
                break
            if clock.command() == "end":
                clock.finish("end")
        else:
            return
        clock.publish(force=True)
        os.write(ready, b"1")
        os.close(ready)
        ready = None
        delay = 0
        while alive():
            if select.select([0], [], [], delay)[0] and not os.read(0, 1):
                break
            delay = clock.advance()
        clock.finish("end")
    except Exception as exc:
        server.service.set_running(False, terminal_reason="error")
        if clock is None:
            write_result(args.auto_dir / "clock.json", dict(phase="error", reason=str(exc), ended=True,
                                                           budget_phase="native", trajectory_samples=0,
                                                           steps=0, physics_steps=0,
                                                           sim_s=0.0, motion_s=0.0))
        elif clock.phase != "ended":
            clock.phase, clock.reason = "error", str(exc)
            clock.publish(force=True)
        raise
    finally:
        if ready is not None:
            os.close(ready)
        if clock is not None:
            clock.close_trajectory()
        if physics is not None:
            physics.close()
