"""CPU checks for the Kit scheduler. The native replay uses Isaac's Python without starting Kit."""
from collections import deque
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS.parent / "scripts"), str(TESTS), str(TESTS.parents[1] / "SkyRUA")]
from auto_clock import AutoClock, ExploreExperiment
from experiment import write_result


class ClockTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.path = self.folder / "result.json"
        self.service = Mock(frozen=True, active=False)
        self.service.next_batch.return_value = (0, False)
        self.service.snapshot.return_value = {"arms": {}, "cameras": {}}
        self.service.trajectory_frame.side_effect = self.trajectory_frame
        self.physics = SimpleNamespace(ticks=0, step=self.step, render=Mock())
        self.status = dict(ended=False, success=False, invalid=False, steps=0, step_limit=1)
        self.settings = dict(step_budget=37)  # compatibility with saved legacy queues
        self.active_since = None

    def step(self):
        self.physics.ticks += 1
        self.clock.experiment._post_step(.004, None)

    def trajectory_frame(self, *, between_updates=False):
        measured = {"joints_deg": [self.physics.ticks], "xyz": [0., 0., 0.],
                    "rpy_deg": [0., 0., 0.], "gripper_mm": 40}
        return {"arms": {"left": measured, "right": measured}, "force": {"left": [1., 2., 3., 4., 5., 6.]}}

    def trajectory(self):
        rows = [json.loads(line) for line in (self.folder / "trajectory.jsonl").read_text().splitlines()]
        clock = json.loads((self.folder / "clock.json").read_text())
        self.assertEqual(clock["trajectory_samples"], len(rows))
        self.assertEqual([row["sim_s"] for row in rows], [row["physics_steps"] / 250 for row in rows])
        return rows

    def start(self, experiment_type):
        write_result(self.path, self.status)
        return SimpleNamespace(path=self.path, meta={"differences": []}, error=None,
                               rewards=SimpleNamespace(status=self.status), extension_error="",
                               native_ticks=None, action_ticks=0, update=Mock(), finish=Mock(),
                               _post_step=Mock(side_effect=self.evaluate))

    def evaluate(self, dt, context):
        self.clock.experiment.action_ticks += 1
        if self.physics.ticks % 10 == 0:
            self.status["steps"] += 1
            self.status["ended"] = self.status["steps"] == self.status["step_limit"]

    def command(self, value):
        temp = self.folder / "next.json"
        temp.write_text(json.dumps(dict(mode=self.mode, command=value, **self.settings,
                                        active_since=self.active_since if value != "wait" else None)))
        temp.replace(self.folder / "control.json")

    def setup_clock(self, mode, factory=None):
        self.mode = mode
        self.command("wait")
        self.clock = AutoClock(self.folder, self.service, self.physics, factory or self.start)
        self.addCleanup(self.clock.close_trajectory)
        self.clock.freeze()
        self.clock.advance()
        self.assertFalse(self.path.exists())
        self.assertFalse((self.folder / "trajectory.jsonl").exists())
        self.assertEqual(self.physics.ticks, 0)
        self.command("run")
        self.clock.transition(self.clock.command())

    def use_motion_service(self):
        """Run the real simulator motion gate without a listener or a physical robot."""
        import numpy as np
        from sky_service import SimulationService
        from skyrua.real.franka.arm import Fr3

        chain = Fr3()
        q = (chain.low + chain.high) / 2
        def read():
            state = dict(gripper_mm=30, xyz=chain.tcp(q)[:3, 3].tolist(), rpy_deg=[0., 0., 0.],
                         joints_deg=np.degrees(q).tolist(), enabled=True)
            return q.copy(), state, chain.flange(q)

        arm = SimpleNamespace(chain=chain, drive=Mock(), read=read)
        camera = SimpleNamespace(k=np.eye(3).tolist(), latest=None)

        def sample():
            camera.latest = (time.time(), np.ones((3, 4, 3), np.uint8), np.ones((3, 4)), np.eye(4).tolist())
            return {"arm": read()}

        scene = SimpleNamespace(main="external", arms={"arm": arm}, cameras={"external": camera}, sample=sample)
        self.service = SimulationService(scene, automatic=True)

    def submit(self, **spec):
        observation = self.service.observe("external")
        draft = self.service.put_draft(dict(observation_id=observation["id"], arms={"arm": spec}))
        plan = self.service.preview(dict(expected_revision=draft["revision"], expected_cancel_epoch=0), full=True)
        return self.service.execute(dict(preview_id=plan["id"], cancel_epoch=0))

    def test_idle_pause_and_nonmultiple_budget(self):
        self.status["step_limit"] = 10
        self.setup_clock("steps")
        self.clock.advance()
        self.assertEqual(self.physics.ticks, 0)
        self.service.next_batch.return_value = (10, False)  # one explicit robot.wait(1)
        self.clock.advance()
        self.assertEqual((self.physics.ticks, self.clock.motion_ticks), (10, 0))
        self.command("pause")
        self.clock.advance()
        self.clock.advance()
        self.service.freeze_capture.assert_called_with(.04)
        self.assertEqual(self.physics.ticks, 10)
        self.command("run")
        self.service.next_batch.side_effect = lambda elapsed, limit: (limit, True)
        for _ in range(5):
            self.clock.advance()
        self.assertEqual((self.physics.ticks, self.clock.motion_ticks), (37, 27))
        self.assertEqual(self.clock.reason, "step_budget")
        self.service.set_running.assert_called_with(False, terminal_reason="step_budget")
        self.service.freeze_capture.assert_called_with(37 / 250)
        self.clock.experiment.finish.assert_called_once()

    def test_end_before_handshake_never_creates_a_native_verdict(self):
        self.mode = "steps"
        self.command("wait")
        self.clock = AutoClock(self.folder, self.service, self.physics, self.start)
        self.command("end")
        self.clock.advance()
        self.assertEqual(self.clock.phase, "ended")
        self.assertEqual(self.physics.ticks, 0)
        self.assertIsNone(self.clock.experiment)
        self.assertFalse(self.path.exists())

    def test_realtime_continues_without_commands_and_stops_at_native_boundary(self):
        self.status["step_limit"] = 2
        self.settings = dict(step_budget=20, budget_s=.08, native_step_limit=2)
        self.active_since = time.monotonic() - 1
        self.setup_clock("realtime")
        self.clock.advance()
        self.assertEqual(self.physics.ticks, 10)
        self.clock.advance()
        self.assertEqual((self.clock.reason, self.physics.ticks), ("native_timeout", 20))
        self.clock.advance()
        self.assertEqual(self.physics.ticks, 20)
        self.assertFalse((self.folder / "trajectory.jsonl").exists())

    def test_steps_use_native_limit_and_ignore_wall_time(self):
        self.settings = dict(step_budget=10, budget_s=.04, native_step_limit=1)
        self.active_since = time.monotonic() - 100
        self.setup_clock("steps")
        self.clock.advance()
        self.assertEqual(self.physics.ticks, 0)
        self.service.next_batch.return_value = (10, False)
        self.clock.advance()
        self.assertEqual((self.clock.reason, self.physics.ticks), ("native_timeout", 10))
        self.assertFalse((self.folder / "exploration.json").exists())
        self.assertFalse((self.folder / "trajectory.jsonl").exists())

    def test_reject_inconsistent_limits_before_permitting_motion(self):
        self.settings = dict(step_budget=20, budget_s=.08, native_step_limit=2)
        with self.assertRaisesRegex(RuntimeError, "原生评测上限"):
            self.setup_clock("steps")
        self.service.set_running.assert_not_called()
        self.settings["step_budget"] = 21
        self.command("run")
        with self.assertRaises(ValueError):
            self.clock.command()

    @patch("auto_clock.time.monotonic", return_value=100.)
    def test_explore_deadline_accounts_for_pause_and_stops_even_with_render_lag(self, now):
        self.status["step_limit"] = 100
        self.settings = dict(step_budget=None, budget_s=.2, native_step_limit=100)
        self.active_since = 100.
        self.setup_clock("explore")
        now.return_value = 100.05
        self.clock.advance()
        self.command("pause")
        self.clock.advance()
        now.return_value += 1
        self.clock.advance()
        self.assertEqual(self.physics.ticks, 10)
        self.active_since += 1
        self.command("run")
        self.clock.advance()
        self.assertEqual(self.clock.deadline, 101.2)
        self.assertEqual(self.physics.ticks, 12)
        now.return_value = 101.25
        self.clock.advance()
        self.assertEqual((self.physics.ticks, self.clock.reason), (12, "wall_timeout"))
        self.assertEqual([row["physics_steps"] for row in self.trajectory()], [0, 10, 12])

    @patch("auto_clock.time.monotonic", return_value=100.)
    def test_record_exact_boundaries_inside_variable_render_batches(self, now):
        self.status["step_limit"] = 100
        self.settings = dict(step_budget=None, budget_s=1, native_step_limit=100)
        self.active_since = 100.
        self.setup_clock("explore")
        for ticks in (6, 16, 21):
            now.return_value = 100. + (ticks + .5) / 250
            self.clock.advance()
        self.assertEqual(self.physics.render.call_count, 5)  # initial two, then one per batch
        self.command("end")
        self.clock.advance()
        self.clock.advance()
        rows = self.trajectory()
        self.assertEqual([row["physics_steps"] for row in rows], [0, 10, 20, 21])
        for row in rows:
            self.assertEqual(set(row), {"physics_steps", "sim_s", "budget_phase", "arms", "force"})
            self.assertEqual(row["arms"]["right"]["joints_deg"], [row["physics_steps"]])
            self.assertEqual(row["force"]["left"], [1., 2., 3., 4., 5., 6.])
        self.assertEqual(self.service.trajectory_frame.call_count, 4)

    @unittest.skipUnless(find_spec("scipy") and find_spec("cv2"), "Use IsaacSim63 Python for motion planning")
    def test_camera_set_preserves_planning_revision_and_robot_mask(self):
        self.use_motion_service()
        self.assertTrue(self.service.freeze_capture(0.))
        observation = self.service.observe("external")
        draft = self.service.put_draft(dict(observation_id=observation["id"], arms={"arm": {"primitive": "wait"}}))
        packet = self.service.snapshot(include_capsules=True)
        self.assertEqual(packet["capsules"], observation["capsules"])
        self.assertNotIn("capsules", self.service.snapshot())
        self.assertEqual(packet["cameras"]["external"]["timestamp"], observation["timestamp"])
        self.assertEqual(self.service.revision, draft["revision"])
        self.assertIsNotNone(self.service.draft)

    @unittest.skipUnless(find_spec("scipy") and find_spec("cv2"), "Use IsaacSim63 Python for motion planning")
    def test_realtime_late_render_keeps_an_accepted_motion_but_closes_admission(self):
        self.use_motion_service()
        from sky_service import Conflict

        self.status["step_limit"] = 2
        self.settings = dict(step_budget=20, budget_s=.08, native_step_limit=2)
        self.active_since = 100.
        with patch("auto_clock.time.monotonic", return_value=100.) as now:
            self.setup_clock("realtime")
            motion = self.submit(primitive="wait", duration_s=.08)
            now.return_value = 100.5
            self.assertTrue(self.service.state()["backend"]["read_only"])
            self.clock.advance()
            self.assertEqual(self.service.execution["state"], "running")
            self.clock.advance()
            self.assertEqual(self.service.execution["id"], motion["id"])
            self.assertEqual(self.service.execution["state"], "completed")
            self.assertEqual(self.clock.reason, "native_timeout")
            with self.assertRaises(Conflict):
                self.submit(primitive="wait", duration_s=.04)

    def replay(self, mode):
        from native_reward_replay import load_layout, new_replay, samples

        task = "general_pickup"
        rewards, state = new_replay(task, load_layout(task), "standard", True)
        rewards.env.step_lim = rewards.status["step_limit"] = 1  # only for the synthetic sensor replay
        frames = samples(task, state, rewards.env)
        next(frames)
        state.close = Mock()
        state.post_physics_step_callback = None

        def replay(experiment_type):
            self.assertIs(experiment_type, ExploreExperiment)
            experiment = experiment_type.__new__(experiment_type)
            # Use real physics callbacks and native predicates with CPU sensor samples.
            experiment.__dict__.update(path=self.path, action_ticks=0, error=None, rewards=rewards,
                                       state=state, support_history=[], subscriptions=[], started=time.monotonic(),
                                       last_write=0, closed=False, saved=False, meta={"differences": []},
                                       opponent=Mock(queue=deque(), phase="", steps=0, finished=False, unstable=False))
            experiment.update()
            return experiment

        self.setup_clock(mode, replay)
        return frames, state

    @unittest.skipUnless(find_spec("torch") and find_spec("scipy"), "Use IsaacSim63 Python for native replay")
    def test_exploration_keeps_native_timeout_and_scores_later_success(self):
        self.settings = dict(step_budget=None, native_step_limit=1, budget_s=60)
        frames, state = self.replay("explore")
        self.clock.origin -= 1
        self.clock.advance()
        original = self.path.read_bytes()
        self.assertEqual(self.clock.native, "native_timeout")
        self.assertFalse(json.loads(original)["success"])
        self.assertEqual(self.clock.phase, "running")
        self.command("pause")
        self.clock.advance()
        self.command("run")
        self.clock.transition("run")
        next(frames)
        self.clock.origin -= 1
        self.clock.advance()
        extension = json.loads((self.folder / "exploration.json").read_text())
        self.assertEqual(self.clock.reason, "explore_success")
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual((extension["extended_steps"], extension["score"], extension["success"]), (10, 100, True))
        self.assertEqual([row["physics_steps"] for row in self.trajectory()], [0, 10, 20])
        state.close.assert_called_once()

    @unittest.skipUnless(find_spec("torch") and find_spec("scipy") and find_spec("cv2"), "Use IsaacSim63 Python")
    def test_training_spans_native_boundary_then_truncates_at_exact_physical_budget(self):
        self.use_motion_service()
        self.settings = dict(step_budget=37, budget_s=37 / 250, native_step_limit=1)
        self.active_since = time.monotonic() - 100
        _, state = self.replay("training")
        self.clock.advance()
        self.assertEqual(self.physics.ticks, 0)
        motion = self.submit(primitive="wait", duration_s=.12)
        self.clock.advance()
        original = self.path.read_bytes()
        progress = json.loads((self.folder / "clock.json").read_text())
        self.assertEqual((progress["physics_steps"], progress["budget_phase"]), (10, "extended"))
        self.assertEqual(self.clock.native, "native_timeout")
        self.assertEqual(self.service.execution["state"], "running")
        self.command("pause")
        self.clock.advance()
        self.command("run")
        for _ in range(4):
            self.clock.advance()
        self.assertEqual((self.physics.ticks, self.clock.motion_ticks), (30, 0))
        self.assertEqual(self.service.execution["id"], motion["id"])
        self.assertEqual(self.service.execution["state"], "completed")
        self.submit(primitive="gripper", opening_mm=10)
        self.clock.advance()
        self.assertEqual(self.service.execution["termination_reason"], "training_timeout")
        self.assertEqual((self.clock.reason, self.clock.motion_ticks), ("training_timeout", 7))
        self.assertEqual(self.path.read_bytes(), original)
        extension = json.loads((self.folder / "exploration.json").read_text())
        self.assertEqual((extension["physics_steps"], extension["extended_steps"]), (37, 27))
        self.assertTrue(extension["applicable"])
        self.assertFalse(extension["success"])
        rows = self.trajectory()
        self.assertEqual([row["physics_steps"] for row in rows], [0, 10, 20, 30, 37])
        self.assertEqual([row["budget_phase"] for row in rows], ["native"] * 2 + ["extended"] * 3)
        self.assertEqual(set(rows[-1]["arms"]["arm"]), {"joints_deg", "xyz", "rpy_deg", "gripper_mm"})
        self.assertIsNone(rows[-1]["force"])
        state.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
