"""No-GPU regression checks for validation isolation and publication gating."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evolution.catalog import import_bundle, revalidate
from evolution.integration import task_version
from evolution.store import Store, occupancy
from evolution.validate_skill import validate_run


class ValidationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        private = patch.dict(os.environ, {"ROBORUA_DATA": tmp.name, "ROBORUA_SKILLS": str(Path(tmp.name) / "packages")})
        private.start()
        self.addCleanup(private.stop)
        self.store = Store(tmp.name)
        self.run_data = import_bundle(self.store, ROOT.parent / "RoboRUA_Skills" / "_template")
        self.candidate = self.run_data["candidates"][0]
        board = patch("evolution.validation.board_session", side_effect=AssertionError("unexpected simulation"))
        self.board = board.start()
        self.addCleanup(board.stop)

    def validate(self, **options):
        return validate_run(self.store, self.run_data["id"], self.candidate["id"], **options)

    def test_busy_experiment_and_library_leave_draft_untouched(self):
        for lock in (occupancy(False, root=self.store.root), self.store.library_lock()):
            with lock, self.assertRaises(RuntimeError):
                self.validate()
        self.assertEqual(self.store.run(self.run_data["id"]), self.run_data)
        self.assertFalse((self.store.root / "validation").exists())

    def test_failure_is_private_and_retry_preserves_attempt(self):
        first = self.validate(params={"delta": [0, 0, 1]})
        self.assertEqual(first["status"], "failed")
        self.assertIn("参数", first["error"])
        first_evidence = first["candidates"][0]["validation"]
        second = self.validate(robot="piper_x")
        self.assertIn("机型", second["error"])
        second_evidence = second["candidates"][0]["validation"]
        self.assertNotEqual(first_evidence["folder"], second_evidence["folder"])
        original = Path(first_evidence["folder"]) / "validation.json"
        self.assertEqual(json.loads(original.read_text()), first_evidence)
        self.assertEqual(json.loads(Path(second_evidence["evidence_path"]).read_text()), second_evidence)
        with self.assertRaises(ValueError):
            self.store.publish(self.run_data["id"], [self.candidate["id"]])
        self.board.assert_not_called()

    def test_missing_historical_source_refuses_paired_validation(self):
        self.candidate.update(sources=["deleted"], examples=[dict(episode="deleted")])
        run = revalidate(self.store, self.candidate)
        finished = validate_run(self.store, run["id"], self.candidate["id"], paired=True)
        self.assertIn("缺少原始示范实验", finished["error"])
        self.assertIn("deleted", finished["error"])
        self.assertFalse(finished["candidates"][0]["validation"]["passed"])
        self.board.assert_not_called()

    def test_imported_goal_must_match_source_measurement(self):
        task = "general_pickup"
        eid = self.store.start(dict(task=task, variant="standard", robot="fr3", version=0,
                                    task_version=task_version(task, "standard")))
        arm = dict(xyz=[0, 0, 0], rpy_deg=[0, 0, 0], gripper_mm=80)
        state = {"arms": {"arm": arm}}
        self.store.event(eid, "actions", 0, dict(parent=None, ok=True, before=state, after=state))
        self.store.finish(eid)
        # The package claims a two-centimetre lift, while both snapshots are identical.
        example = dict(episode=eid, start=0, end=1, kwargs=self.candidate["example_kwargs"],
                       meta={"arms": {"arm": {"delta_xyz": [0, 0, .02]}}})
        self.candidate.update(sources=[eid], examples=[example])
        run = revalidate(self.store, self.candidate)
        finished = validate_run(self.store, run["id"], self.candidate["id"], paired=True)
        self.assertIn("实测值不一致", finished["error"])
        self.board.assert_not_called()

    def test_invalid_identifier_never_creates_a_directory(self):
        with self.assertRaises(ValueError):
            validate_run(self.store, self.run_data["id"], "../untrusted")
        self.assertFalse((self.store.root / "validation").exists())


if __name__ == "__main__":
    unittest.main()
