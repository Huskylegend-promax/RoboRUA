"""Regression checks for the boundary between recording, validation and release."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evolution.integration import SessionBridge
from evolution.program import validate
from evolution.catalog import _stage
from evolution.store import Store, occupancy, program_hash
from evolution.validation import _observations


def candidate(sid="increment", offset=.02):
    skill = dict(id=sid, name=sid, robots=["fr3"], parameters={}, description="relative motion",
                 sources=["source"], tasks=["insert_key"], preconditions=[], limits=[], effects=[],
                 perception=[], dependencies=[], stats={}, examples=[dict(kwargs={})], analysis={"failures": []},
                 program=[dict(op="goto", arm="arm", base="tcp", offset=[offset, 0, 0])])
    validate(skill)
    skill.update(version=1, requires={}, recovery=[], example=f"result = robot.skills.run({sid!r})")
    skill["validation"] = dict(passed=True, hash=program_hash(skill), robots={"fr3": {"passed": True, "pairs": []}})
    return skill


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(os.environ, {"ROBORUA_DATA": temp.name, "ROBORUA_SKILLS": temp.name + "/skills"})
        env.start()
        self.addCleanup(env.stop)
        self.db = Store()

    def propose(self, *candidates):
        run = _stage(self.db, candidates[0], "test")
        self.db.update_run(run, candidates=list(candidates), status="review")
        return run["id"]

    def test_native_verdict_and_shared_experiment(self):
        path = self.db.root / "result.json"
        first = self.db.start({"result_path": str(path)})
        self.db.finish(first, {"done": True, "note": "summary"})
        self.db.annotate(first, True, "check")
        self.assertIsNone(self.db.episode(first)["success"])
        path.write_text(json.dumps(dict(ended=True, invalid=True, success=False)))
        self.db.sync_result(path)
        self.assertIsNone(self.db.episode(first)["success"])
        path.write_text(json.dumps(dict(ended=True, invalid=False, success=True)))
        self.db.sync_result(path)
        self.assertTrue(self.db.episode(first)["success"])
        second = self.db.start({"result_path": str(path)})
        self.db.sync_result(path)
        for eid in (first, second):
            saved = self.db.episode(eid)
            self.assertTrue(saved["native"]["success"])
            self.assertTrue(saved["shared_result"])
            self.assertIsNone(saved["success"])
        self.assertEqual(self.db.episode(first)["summary"], "summary")
        self.assertTrue(self.db.episode(first)["marked"])

    def test_recording_and_validation_locks(self):
        with occupancy(False), self.assertRaises(RuntimeError), occupancy(True):
            self.fail("validation must wait for a recording")
        with occupancy(True), self.assertRaises(RuntimeError), occupancy(False):
            self.fail("recording must wait for validation")

    def test_atomic_review_and_immutable_rollback(self):
        a, b = candidate(), candidate("other", .04)
        b["program"][0]["offset"][0] = .08
        run = self.propose(a, b)
        with self.assertRaises(ValueError):
            self.db.publish(run, ["increment", "other"])
        self.assertNotIn("published", self.db.run(run)["candidates"][0])
        self.assertEqual(self.db.versions(), [0])
        self.db.reject(run, ["other"])
        self.assertEqual(self.db.publish(run, ["increment"]), 1)
        before = self.db.library()
        self.assertEqual(self.db.deprecate("increment"), 2)
        self.assertFalse(self.db.library()["skills"])
        self.assertEqual(self.db.rollback(1), 3)
        self.assertEqual(before["skills"], self.db.library()["skills"])
        self.assertEqual(self.db.library(1), before)
        with self.assertRaises(ValueError):
            self.db.publish(run, ["increment"])

    def test_unverified_stale_and_dependent_programs(self):
        failing = candidate()
        failing["validation"]["passed"] = False
        with self.assertRaises(ValueError):
            self.db.publish(self.propose(failing), ["increment"])
        run = self.propose(candidate())
        stale = self.propose(candidate("other", .05))
        self.db.publish(run, ["increment"])
        with self.assertRaises(ValueError):
            self.db.publish(stale, ["other"])
        parent = candidate("parent")
        parent.update(program=[{"op": "skill", "id": "increment", "kwargs": {}}], dependencies=["increment"],
                      requires={"increment": program_hash(candidate())})
        parent["validation"]["hash"] = program_hash(parent)
        self.db.publish(self.propose(parent), ["parent"])
        with self.assertRaises(ValueError):
            self.db.deprecate("increment")
        with self.assertRaises(ValueError):
            self.db.publish(self.propose(candidate(offset=.04)), ["increment"])
        self.assertEqual(self.db.library()["version"], 2)

    def test_merge_reuses_identifier_and_preserves_evidence(self):
        self.db.publish(self.propose(candidate()), ["increment"])
        current = self.db.library()["skills"][0]
        other = candidate()
        other["sources"] = ["second"]
        other["validation"] = deepcopy(current["validation"])
        self.db.publish(self.propose(other), ["increment"])
        item, = self.db.library()["skills"]
        self.assertEqual(set(item["sources"]), {"source", "second"})
        self.assertEqual(len(item["history"]), 2)

    def test_runtime_usage_is_separate_from_frozen_evidence(self):
        self.db.publish(self.propose(candidate()), ["increment"])
        original = self.db.library()
        eid = self.db.start({"version": 1, "result_path": "trial.json"})
        self.assertEqual(self.db.session_version("trial.json"), 1)
        self.assertIsNone(self.db.session_version("other.json"))
        for index, op in enumerate(("skills.run", "skills.run", "skills.check", "skills.run")):
            self.db.event(eid, "actions", index, dict(name=op, args=["increment"], started=1, ended=2+index,
                                                      ok=index == 0, parent=1 if index == 3 else None))
        skill, = self.db.library(usage=True)["skills"]
        self.assertEqual(skill["usage"], dict(attempts=2, success_rate=.5, wall_s=1.5))
        self.assertEqual(self.db.library(), original)
        self.db.rollback(1)
        self.assertEqual(self.db.library(usage=True)["skills"][0]["usage"], {"attempts": 0})

    def test_session_snapshot_and_prompt(self):
        config = dict(task="insert_key", robot="fr3", source="test")
        session = SimpleNamespace(robot={"name": "fr3"}, instruction="inspect",
                                  kind=SimpleNamespace(cameras=["wrist", "external"]),
                                  host=SimpleNamespace(model={"roborua_sim": True}))
        with patch.dict(os.environ, {"ROBORUA_EPISODE": json.dumps(config)}), \
                patch("evolution.integration.metadata", side_effect=lambda _, cfg, version: dict(cfg, version=version)):
            initial = SessionBridge(session)
            self.db.publish(self.propose(candidate()), ["increment"])
            later = SessionBridge(session)
            self.assertEqual(initial.panel()["version"], 0)
            self.assertEqual(initial.panel()["skills"], [])
            self.assertEqual(later.panel()["skills"][0]["id"], "increment")
            self.assertLessEqual(len(later.panel()["prompt"]), 1100)
            self.assertNotIn("sources", later.panel()["skills"][0])
            session.host.model.clear()
            with self.assertRaises(ValueError):
                SessionBridge(session)

    def test_timing_gate_and_boundary_observation(self):
        bridge = SessionBridge.__new__(SessionBridge)
        bridge.mode = "explore"
        bridge.control = self.db.root / "control.json"
        bridge.control.write_text(json.dumps(dict(command="run", active_since=10, budget_s=13)))
        bridge.native_budget_s = 8.
        with patch("evolution.integration.time.monotonic", return_value=23):
            self.assertTrue(bridge._read_only())
            bridge.mode = "training"
            self.assertFalse(bridge._read_only())
        for tick, phase in ((2000, "native"), (2001, "extended")):
            bridge.session = SimpleNamespace(client=SimpleNamespace(
                snapshot=lambda: dict(arms={}, cameras={}, sim_time=tick / 250)))
            frame = bridge._observe()
            self.assertEqual((frame["physics_steps"], frame["budget_phase"]), (tick, phase))

    def test_baseline_only_reports_explicit_visual_measurements(self):
        observation = dict(cell=0, name="frame", args=["wrist"], id=0)
        motion = dict(cell=1, name="goto", args=["arm", [.14, .25, .35]], id=1)
        ep = dict(cells=[{"code": "target = measure('wrist')"},
                         {"code": "assert robot.goto((target + [.04,0,.1]).tolist()).ok"}],
                  actions=[observation, motion])
        marker = dict(camera="wrist", demonstrated_offset=[.04, 0, .1])
        view, = _observations(ep, ep["actions"], [marker], "sandboxed_visual_cells")
        self.assertAlmostEqual(view["xyz"][0], .10)
        self.assertAlmostEqual(view["xyz"][2], .25)
        self.assertEqual(_observations(ep, ep["actions"], [marker], "recorded_calls"), [])
        ep["cells"][1]["code"] = "robot.goto(other)"
        self.assertEqual(_observations(ep, ep["actions"], [marker], "sandboxed_visual_cells"), [])


if __name__ == "__main__":
    unittest.main()
