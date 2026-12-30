"""Batch identity, historical aliases and bounded offline analysis while recording."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from automation.controller import Controller, read, write
from evolution.store import Store, occupancy


class BatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(os.environ, ROBORUA_DATA=temp.name, XDG_STATE_HOME=temp.name)
        env.start()
        self.addCleanup(env.stop)
        self.controller = Controller()
        self.store = self.controller.store
        self.batch = uuid4().hex
        self.config = dict(tasks=["general_pickup"], robots=["fr3"], batch_name="  测试泛化性  ")

    def test_named_config_and_automatic_name_at_launch(self):
        path = self.controller.root / "preset.json"
        self.controller.save_config(self.config, path)
        self.assertEqual(self.controller.load_config(path)["batch_name"], "测试泛化性")
        with patch.object(self.controller, "_launch", side_effect=lambda bid, config, rows: (bid, config)):
            first, config = self.controller.start(self.config)
            second, other = self.controller.start(self.config)
            self.assertNotEqual(first, second)
            self.assertEqual(config["batch_name"], other["batch_name"])
            _, auto = self.controller.start(dict(self.config, batch_name="   "))
            self.assertTrue(auto["batch_name"].startswith("自动实验 "))
        for bad in ("a" * 81, "ab\ncd", None, 5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.controller.preview(dict(self.config, batch_name=bad))

    def test_legacy_alias_is_persistent_across_resume_and_export(self):
        folder = self.controller.path(self.batch)
        folder.mkdir()
        write(folder / "batch.json", dict(config={}, created=1., batch_id=self.batch))
        write(folder / "queue.json", [])
        attempt = folder / uuid4().hex
        attempt.mkdir()
        write(attempt / "record.json", dict(batch_id=self.batch, index=0, attempt=1))
        eid = self.store.start(dict(batch_id=self.batch, metrics={"index": 0}))
        self.store.finish(eid)
        before = self.store.episode(eid)
        self.assertEqual(before["index"], 0)
        self.assertEqual(before["batch_name"], self.controller.history()[0]["batch_name"])
        self.assertTrue(before["batch_name"])
        self.assertEqual(self.store.rename_batch(self.batch, " 新名称 "), "新名称")
        # A subsequent attempt can still carry an earlier, cached name.
        self.store.start(dict(batch_id=self.batch, batch_name="旧名称", index=1))
        self.assertEqual(Store().batch_name(self.batch), "新名称")
        status = self.controller.status(self.batch)
        self.assertEqual(status["config"]["batch_name"], "新名称")
        self.assertEqual(self.controller.history()[0]["batch_name"], "新名称")
        self.assertEqual({e["batch_name"] for e in self.store.episodes(self.batch)}, {"新名称"})
        table, detail = self.controller.export(self.batch, folder)
        self.assertEqual(read(Path(detail))["batch_name"], "新名称")
        with open(table, encoding="utf-8-sig") as file:
            self.assertEqual(next(csv.DictReader(file))["batch_name"], "新名称")
        self.assertNotIn("batch_name", read(attempt / "record.json"))
        self.assertNotIn("batch_name", read(folder / "batch.json")["config"])
        with self.store.connection() as db:
            meta, = db.execute("SELECT meta FROM episodes WHERE id=?", (eid,)).fetchone()
        self.assertNotIn("batch_name", json.loads(meta))
        with self.assertRaises(ValueError):
            self.store.update_meta(eid, batch_id=uuid4().hex)

    def test_frozen_selection_excludes_new_records_and_same_name_batches(self):
        other = uuid4().hex
        name = "测试泛化性"
        manual = self.store.start(dict(task="insert_key"))
        self.store.finish(manual)
        ids = []
        for index in range(100):
            eid = self.store.start(dict(batch_id=self.batch, batch_name=name, task="insert_key", index=index,
                                        experiment_id=uuid4().hex, seed=index, mode="training",
                                        session="SENSITIVE", layout={"object": "PRIVATE"}))
            self.store.finish(eid)
            ids.append(eid)
        first = self.store.start(dict(batch_id=other, batch_name=name))
        self.assertEqual(self.store.batch_for_episode(manual), "")
        self.assertEqual(self.store.batch_for_episode(first), other)
        self.assertEqual([r["id"] for r in self.store.episodes("")], [manual])
        self.assertEqual(len(self.store.episodes()), 102)
        self.assertEqual(self.store.episodes(self.batch, episode_ids=[]), [])
        self.assertEqual(len(self.store.episodes(self.batch, episode_ids=[manual, first, ids[0]])), 1)
        groups = self.store.batches()
        self.assertEqual([(row["batch_id"], row["count"], row["ended"]) for row in groups],
                         [(other, 1, 0), (self.batch, 100, 100), ("", 1, 1)])
        self.assertEqual(groups[0]["batch_name"], groups[1]["batch_name"])
        with occupancy(True, root=self.store.root):
            with ThreadPoolExecutor(max_workers=1) as worker:
                writing = worker.submit(self._append, other, 18)
                manifest = self.store.analysis_manifest(self.batch, set(ids))
                writing.result()
        self._append(self.batch, 2)
        self.assertEqual(len(self.store.episodes(self.batch, episode_ids=ids)), 100)
        self.assertEqual(len(self.store.episodes(self.batch)), 102)
        self.assertEqual(self.store.batches()[1]["count"], 19)
        data = read(manifest)
        self.assertEqual(data["count"], 100)
        self.assertEqual(data["episode_ids"], ids)
        self.assertEqual([ep["index"] for ep in data["episodes"]], list(range(100)))
        self.assertEqual(data["database"], str(self.store.path))
        self.assertEqual(data["batch_name"], name)
        self.assertFalse(manifest.stat().st_mode & 0o222)
        self.assertNotIn("SENSITIVE", manifest.read_text())
        self.assertNotIn("PRIVATE", manifest.read_text())
        self.assertNotEqual(manifest, self.store.analysis_manifest(self.batch, ids))

    def _append(self, bid, count):
        for _ in range(count):
            self.store.finish(self.store.start(dict(batch_id=bid)))

    def test_manifest_rejects_cross_batch_deleted_unfinished_or_empty_ids(self):
        completed = self.store.start(dict(batch_id=self.batch))
        self.store.finish(completed)
        running = self.store.start(dict(batch_id=self.batch))
        other = self.store.start(dict(batch_id=uuid4().hex))
        self.store.finish(other)
        self.assertEqual(read(self.store.analysis_manifest(self.batch))["episode_ids"], [completed])
        for ids in ([], [completed, running], [completed, other], [completed, "missing"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.store.analysis_manifest(self.batch, ids)
        self.store.delete_episodes([completed])
        with self.assertRaises(ValueError):
            self.store.analysis_manifest(self.batch, [completed])
        self.assertEqual(len(list((self.store.root / "analysis").iterdir())), 1)
        for bid, name in (("", "手动"), (self.batch, " "), ("missing", "名称")):
            with self.subTest(bid=bid), self.assertRaises(ValueError):
                self.store.rename_batch(bid, name)


if __name__ == "__main__":
    unittest.main()
