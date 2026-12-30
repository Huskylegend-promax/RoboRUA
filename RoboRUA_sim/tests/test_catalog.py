"""Regression checks for staged bundles, immutable SQL snapshots and the AI-facing index."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evolution import ROOT
from evolution.catalog import candidate_list, import_bundle, revalidate, sync_catalog
from evolution.skill_bundle import FILES, load_bundle
from evolution.store import Store, program_hash


class CatalogTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.store = Store(base / "data")
        self.root = base / "catalog"
        self.draft = shutil.copytree(ROOT.parent / "RoboRUA_Skills" / "_template", base / "draft")
        env = patch.dict(os.environ, ROBORUA_SKILLS=str(self.root))
        env.start()
        self.addCleanup(env.stop)

    def approved_fixture(self):
        # The GPU entry point is exercised in verify_skill_validation.py.
        run = import_bundle(self.store, self.draft)
        item, = run["candidates"]
        item["validation"] = dict(passed=True, library_version=run["base"], hash=program_hash(item),
                                  robots={"fr3": {"passed": True}})
        self.store.update_run(run, status="review")
        return run["id"], [item["id"]]

    def test_untrusted_results_duplicate_imports_and_source_snapshot(self):
        (self.draft / "validation.json").write_text('{"passed":true}')
        run = import_bundle(self.store, self.draft)
        self.assertEqual(run, import_bundle(self.store, self.draft))
        candidate, = run["candidates"]
        self.assertFalse(candidate["validation"]["passed"])
        with self.assertRaises(ValueError):
            self.store.publish(run["id"], [candidate["id"]])
        path = self.draft / "skill.py"
        path.write_text(path.read_text() + "    ctx.wait(n=1)\n")
        changed = import_bundle(self.store, self.draft)
        self.assertNotEqual(changed["id"], run["id"])
        self.assertEqual(self.store.run(run["id"]), run)
        self.assertEqual(len(candidate_list(self.store)), 2)
        self.assertEqual(self.store.versions(), [0])

    def test_archive_failure_rolls_back_review_and_retry_succeeds(self):
        rid, ids = self.approved_fixture()
        with patch("evolution.catalog.write_bundle", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.store.publish(rid, ids)
        self.assertEqual(self.store.versions(), [0])
        self.assertEqual(self.store.run(rid)["status"], "review")
        self.store.publish(rid, ids)
        self.assertEqual(self.store.run(rid)["base"], 0)
        item = self.store.library()["skills"][0]
        folder = self.root / "skills" / ids[0]
        self.assertEqual(sorted(p.name for p in folder.iterdir()), sorted(FILES))
        self.assertEqual(program_hash(load_bundle(folder)), program_hash(item))
        self.assertEqual(json.loads((folder / "validation.json").read_text()), item["validation"])
        self.assertNotIn("source_code", (self.root / "index.json").read_text())

    def test_sync_preserves_manual_edits_and_recovers_index_from_sql(self):
        self.store.publish(*self.approved_fixture())
        sid = self.store.library()["skills"][0]["id"]
        path = self.root / "skills" / sid / "skill.py"
        original = path.read_text()
        path.write_text("work in progress")
        (self.root / "index.json").unlink()
        sync_catalog(self.store.root)
        self.assertEqual(path.read_text(), original)
        self.assertEqual(json.loads((self.root / "index.json").read_text())["version"], 1)
        backup, = (self.root / "drafts").glob("recovered-*/skills/*/skill.py")
        self.assertEqual(backup.read_text(), "work in progress")
        sync_catalog(self.store.root)
        self.assertEqual(len(list((self.root / "drafts").iterdir())), 1)

    def test_skill_version_survives_rollback_and_retirement(self):
        for expected in (1, 2):
            self.store.publish(*self.approved_fixture())
            self.assertEqual(self.store.library()["skills"][0]["version"], expected)
        self.store.rollback(1, expected_version=2)
        self.assertEqual(self.store.library()["skills"][0]["version"], 1)
        self.store.publish(*self.approved_fixture())
        item, = self.store.library()["skills"]
        self.assertEqual(item["version"], 3)
        with self.assertRaises(ValueError):
            self.store.deprecate(item["id"], expected_version=3)
        with self.assertRaises(ValueError):
            self.store.rollback(0, expected_version=3)
        self.store.deprecate(item["id"])
        self.assertEqual(import_bundle(self.store, self.draft)["candidates"][0]["version"], 4)
        other = deepcopy(item)
        other.update(robots=["piper_x"], program=[dict(op="wait", n=1)], parameters={})
        with self.assertRaisesRegex(ValueError, "另一机型"):
            revalidate(self.store, other)

    def test_same_program_retains_replay_data_and_honors_current_tasks(self):
        (self.draft / "sources.json").write_text(json.dumps(dict(sources=["demo"], examples=[
            dict(episode="demo", start=0, end=1, kwargs={}, meta={})])))
        manifest = self.draft / "manifest.json"
        old = manifest.read_text()
        data = json.loads(old)
        data["tasks"].append("insert_key")
        manifest.write_text(json.dumps(data))
        self.store.publish(*self.approved_fixture())
        manifest.write_text(old)
        (self.draft / "sources.json").write_text('{"sources": []}')
        self.store.publish(*self.approved_fixture())
        item, = self.store.library()["skills"]
        self.assertEqual(item["tasks"], ["general_pickup"])
        self.assertEqual(item["sources"], ["demo"])
        self.assertEqual(item["examples"][0]["episode"], "demo")
        self.assertNotEqual(program_hash(item), program_hash(dict(item, transfer_from="other")))


if __name__ == "__main__":
    unittest.main()
