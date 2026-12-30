"""One local evaluation per simulation. No evaluator is attached to the robot RPC service."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from types import SimpleNamespace
from uuid import uuid4


PHYSICS_NOTES = {
    "play_tic_tac_toe": "对侧 Panda 指尖接触偏移 1 mm，单指闭合目标下限 16 mm，沿用原生轨迹时序。",
    "fill_egg_holder": "蛋篮使用原生简化网格，鸡蛋使用凸包，接触生成偏移 20 mm，静止偏移为零。",
    "organize_table": "四件物品关闭自动休眠，以便每个动作窗口都能采集到持续的支撑接触。",
    "fold_clothes": "使用 PhysX 表面可变形体，由焊接后网格映射回原生功能点编号。",
    "plug_in_charger": "插座使用独立孔壁碰撞体，插脚分别使用凸包碰撞。",
    "fasten_screws": "螺母默认使用原模型的凸碰撞体，精细接触受网格近似影响。",
    "insert_key": "钥匙默认使用原模型的凸碰撞体，精细接触受网格近似影响。",
}


def differences(task, robot_notes):
    notes = [*robot_notes, "连续仿真每 10 个物理步计一次评测动作，空闲时间也计入步数上限。"]
    if task in PHYSICS_NOTES:
        notes.append(PHYSICS_NOTES[task])
    if task in ("pour_liquid_into_cup", "pour_by_language"):
        notes.append("使用 PhysX 粒子流体，瓶中初始粒子体积位置按瓶肩修正，各颜色独立模拟。")
    return notes


def result_path(folder, task, model):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return folder / f"{stamp}_{task}_{model}_{uuid4().hex[:10]}.json"


def write_result(path, data):
    """GTK may read a checkpoint while the simulator is writing the next one."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as out:
        temp = Path(out.name)
        try:
            json.dump(data, out, ensure_ascii=False, allow_nan=False, indent=2)
            out.write("\n")
            out.flush()
            if data["ended"]:
                os.fsync(out.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def interrupt_result(path, reason):
    """Preserve the last observations after a crash, without awarding a final score."""
    if not path or not path.is_file():
        return
    data = json.loads(path.read_text())
    if not data["ended"]:
        data.update(ended=True, invalid=True, stage="实验中断", success=False, failed=False,
                    score=None, reason=reason, ended_at=datetime.now(timezone.utc).isoformat())
        write_result(path, data)


class SettlingTrace:
    """Preserve individual PhysX samples when Kit advances several steps per frame."""
    def __init__(self, state):
        from native_rewards import _Layout

        self.state = state
        self.layout = _Layout(state.layout, self)
        self.names = [record["inst_name"] for kind in ("Rigid", "Articulation")
                      for record in self.layout.object_records_by_type[kind].layout_records_by_env[0]]
        self.samples = []
        self.ticks = 0
        self.error = None

    def capture(self, dt, context):
        self.ticks += 1
        if self.error or self.ticks > 300:
            return
        try:
            self.samples.append({name: self.state.pose(name) for name in self.names})
        except Exception as exc:
            self.error = exc

    def check(self):
        # Use the native filtering, first-pose and last-window checks verbatim.
        # No nested simulate() calls are permitted in the Kit physics callback.
        frames = iter(self.samples)

        def advance(render):
            self.frame = next(frames)

        env = SimpleNamespace(sim_step=advance, success=[True], end_flag=[False])
        stable, _ = self.layout.check_layout_stability(env)
        return stable

    def pose(self, name):
        return self.frame[name]


class Experiment:
    """Sample at the native 25 Hz action boundary, retaining every PhysX contact step."""
    def __init__(self, context, task, model, layout, seed, variant, eval_seed, result,
                 *, settled_state=None, layout_stable=None):
        import omni.physics.core
        from isaac_state import IsaacState
        from native_rewards import NativeRewards
        from opponent import Opponent

        self.path = result
        self.state = settled_state or IsaacState(context, task, model, layout, monitor=False)
        self.subscriptions = []
        self.action_ticks = 0
        self.error = None
        self.opponent = None
        self.support_history = []
        self.last_write = 0
        self.saved = False
        self.closed = False
        try:
            self.state.start_monitors(task)
            self.opponent = Opponent(task, self.state)
            self.rewards = NativeRewards(task, layout, self.state, variant, seed, eval_seed)
            if layout_stable is False:
                self.rewards.env.mark_env_unstable(0)
                self.rewards.finish()
            else:
                self._support_step()
            self.started = time.monotonic()
            self.meta = {
                "task": task, "robot": model, "seed": seed, "eval_seed": eval_seed,
                "variant": variant, "native_task": self.rewards.native_task,
                "instruction": self.rewards.instruction, "started_at": datetime.now(timezone.utc).isoformat(),
                "layout_sha256": hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest(),
                "physics_hz": 250, "evaluation_hz": 25, "layout_stable": layout_stable,
                "differences": differences(task, self.rewards.differences),
            }
            if layout_stable is False:
                self.meta["reason"] = "未通过原生布局稳定性检查"
            phys = omni.physics.core.get_physics_simulation_interface()
            if self.state.contact_monitor:
                self.subscriptions.append(phys.subscribe_physics_on_step_events(
                    on_update=self._pre_step, pre_step=True, order=10))
            self.subscriptions.append(phys.subscribe_physics_on_step_events(
                on_update=self._post_step, pre_step=False, order=10))
            self.update()
        except Exception:
            self.close()
            raise

    def _support_step(self):
        self.opponent.update(self.action_ticks * .004, self.rewards.env)
        phase = self.opponent.phase
        if phase and (not self.support_history or phase != self.support_history[-1]["phase"]):
            self.support_history.append({"step": self.rewards.steps, "phase": phase})

    def _pre_step(self, dt, context):
        if self.error is None and not self.rewards.status["ended"]:
            try:
                self.state.contact_monitor.capture_pre_step()
            except Exception as exc:
                self.error = exc

    def _post_step(self, dt, context):
        if self.error is not None or self.rewards.status["ended"]:
            return
        try:
            if abs(dt - .004) > 1e-6:
                raise RuntimeError(f"RoboDojo requires 250 Hz physics, got dt={dt}")
            if self.state.post_physics_step_callback:
                self.state.post_physics_step_callback()
            self.action_ticks += 1
            if self.action_ticks % 10 == 0:
                self.rewards.step(after_action=self._support_step)
                if self.rewards.status["ended"]:
                    self._support_step()
                if self.state.placement_monitor and not self.rewards.status["ended"]:
                    self.state.placement_monitor.end_action()
                    self.state.placement_monitor.begin_action([0])
        except Exception as exc:
            # Kit reports exceptions from step callbacks but keeps simulating.
            # Propagate to the main loop and invalidate the incomplete sample.
            self.error = exc

    def update(self):
        if self.error:
            raise self.error
        if self.saved:
            return
        now = time.monotonic()
        status = self.rewards.status
        if not status["ended"] and now - self.last_write < .25:
            return
        record = {**self.meta, **status, "elapsed_s": round(now - self.started, 3),
                  "simulation_s": round(self.action_ticks * .004, 3),
                  "support_phase": self.opponent.phase, "support_history": self.support_history,
                  "support_samples": self.opponent.steps, "history": self.rewards.history}
        if status["ended"]:
            record["ended_at"] = datetime.now(timezone.utc).isoformat()
            if self.opponent.unstable:
                record["reason"] = "未通过原生辅助臂交互检查"
        write_result(self.path, record)
        self.last_write = now
        self.saved = status["ended"]
        if self.saved:
            self._on_saved()

    def _on_saved(self):
        self.close()

    def finish(self):
        if not self.saved:
            if self.action_ticks % 10:
                self.rewards.step(final=True, after_action=self._support_step)
            else:
                self.rewards.finish()
            self._support_step()
            self.update()

    def close(self):
        if self.closed:
            return
        for subscription in self.subscriptions:
            subscription.unsubscribe()
        self.subscriptions.clear()
        if self.opponent:
            self.opponent.close()
        self.state.close()
        self.closed = True
