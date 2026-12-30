"""Regression coverage for cross-round isolation, scheduling and immutable evidence."""
import csv
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from automation.controller import Controller, SCENES, read, write
from automation.metrics import budget_status, save_attempt
from automation.worker import Batch, Conflict, Trial
from seed_layout import available_seeds, load_layout, native_step_limit, public_task, reference_photo, variants


class AutomationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env = patch.dict(os.environ, XDG_STATE_HOME=directory.name, ROBORUA_DATA=directory.name + "/data")
        env.start()
        self.addCleanup(env.stop)
        self.controller = Controller()
        self.config = dict(tasks=["general_pickup"], robots=["fr3"], seeds="1", step_budget=500)

    def test_four_modes_use_per_task_limits_instead_of_legacy_caps(self):
        self.assertEqual(native_step_limit("general_pickup"), 200)
        self.assertEqual(native_step_limit("insert_key"), 300)
        self.assertEqual(native_step_limit("fasten_screws"), 1900)
        self.assertEqual(sum(len(variants(key)) for key in SCENES), 54)
        preset = self.controller.root / "legacy.json"
        write(preset, self.config)
        config = self.controller.load_config(preset)
        self.assertNotIn("step_budget", config)
        row, = self.controller.preview(config)
        self.assertEqual((row["mode"], row["budget_s"], row["step_budget"]), ("training", 300, 75000))
        for mode in ("steps", "training", "realtime", "explore"):
            for variant in ("standard", "random"):
                rows = self.controller.preview(dict(self.config, tasks=list(SCENES), robots=["fr3", "piper_x"],
                                                    variant=variant, mode=mode, timeout_s=13.5))
                for row in rows:
                    limit = native_step_limit(row["task"], row["variant"])
                    self.assertEqual(row["native_budget_s"], limit / 25)
                    native = mode in ("steps", "realtime")
                    self.assertEqual(row["budget_s"], limit / 25 if native else 13.5)
                    ticks = {"steps": 10 * limit, "realtime": 10 * limit, "training": 3375, "explore": None}
                    self.assertEqual(row["step_budget"], ticks[mode])
                    remaining = budget_status(row, dict(sim_s=2), 5)["remaining_s"]
                    self.assertEqual(remaining, row["budget_s"] - (2 if mode in ("steps", "training") else 5))

    def test_extended_verdict_survives_archive_and_does_not_replace_native(self):
        batch, trial = self.batch()
        row = batch.rows[0]
        folder = trial.rt.folder
        store = batch.store
        store.start(dict(trial.rt.meta, batch_id=batch.batch_id))
        write(folder / "clock.json", dict(steps=3300, sim_s=13.2, budget_phase="extended",
                                           native_reason="native_timeout", trajectory_samples=331))
        write(folder / "result.json", dict(ended=True, invalid=False, steps=200, score=0, success=False))
        write(folder / "exploration.json", dict(ended=True, applicable=True, invalid=False, score=100, success=True))
        trial.reason, trial.outcome = "explore_success", "SUCCESS"
        result = save_attempt(store, folder, row, trial.stats(0))
        self.assertEqual((result["native_score"], result["exploration_score"]), (0, 100))
        self.assertEqual((result["remaining_s"], result["native_remaining_s"]), (286.8, 0))
        ep = store.episode(row["episode_id"])
        self.assertFalse(ep["success"])
        self.assertTrue(ep["extended_success"])
        self.assertTrue(ep["learning_success"])
        self.assertEqual(ep["native"]["steps"], 200)
        store.update_meta(ep["id"], exploration=dict(ep["exploration"], invalid=True))
        self.assertIsNone(store.episode(ep["id"])["extended_success"])
        self.assertFalse(store.episode(ep["id"])["learning_success"])

    def test_old_queue_keeps_ids_but_gets_new_native_budget_on_resume(self):
        batch, trial = self.batch()
        saved = read(batch.folder / "batch.json")
        saved["config"].update(mode="steps", step_budget=3000, timeout_s=1)
        write(batch.folder / "batch.json", saved)
        row = batch.rows[0]
        row.update(mode="steps")
        for key in ("step_budget", "native_budget_s", "native_step_limit", "budget_clock", "budget_s"):
            row.pop(key)
        write(batch.folder / "queue.json", [row])
        restored = Batch(batch.batch_id)
        row, = restored.rows
        self.assertEqual((row["episode_id"], row["experiment_id"]), (trial.episode, trial.id))
        self.assertEqual((row["step_budget"], row["budget_s"]), (2000, 8.))

    def test_worker_keeps_queue_index_and_name_across_rename(self):
        self.config.update(batch_name="测试泛化性", repeats=2)
        batch, _ = self.batch()
        with patch.object(batch, "operate", return_value="skipped"), patch.object(batch, "log"):
            first = batch.execute(batch.rows[0])
            self.assertEqual((first["batch_name"], first["index"]), ("测试泛化性", 0))
            batch.store.rename_batch(batch.batch_id, "泛化性复测")
            batch.index = 1
            second = batch.execute(batch.rows[1])
        self.assertEqual((second["batch_name"], second["index"]), ("泛化性复测", 1))
        self.assertEqual(self.controller.status(batch.batch_id)["batch_name"], "泛化性复测")
        with batch.store.connection() as db:
            saved = db.execute("""
                SELECT json_extract(meta,'$.batch_name'), json_extract(meta,'$.index') FROM episodes WHERE id=?
            """, (first["episode_id"],)).fetchone()
        self.assertEqual(tuple(saved), ("测试泛化性", 0))

    def test_all_public_draws_and_photos(self):
        self.assertEqual(len(SCENES), 42)
        for task in SCENES:
            for variant in variants(task):
                for group in range(3):
                    for seed in available_seeds(task, variant, group):
                        layout = load_layout(task, seed, variant, group)
                        public = public_task(task, layout, variant)
                        self.assertEqual(set(public), {"instruction", "description", "success_condition"})
                        self.assertTrue(all(public.values()))
                        self.assertNotIn("<target>", str(public))
                        if task == "pick_from_conveyor_by_image":
                            self.assertTrue(reference_photo(task, layout).is_file())

    def test_queue_draws_once_for_both_robots_and_preserves_order(self):
        c = self.controller
        config = dict(self.config, tasks=list(SCENES), robots=["fr3", "piper_x"], seeds="random",
                      random_count=2, repeats=2, variant="random")
        path = c.root / "experiment.json"
        c.save_config(config, path)
        rows = c.preview(c.load_config(path))
        self.assertEqual(len(rows), 336)
        for i in range(0, len(rows), 8):
            group = rows[i:i + 8]
            self.assertEqual({r["task"] for r in group}, {config["tasks"][i // 8]})
            self.assertEqual(len({r["seed"] for r in group}), 2)
            for part in group[:4], group[4:]:
                self.assertEqual(len({r["seed"] for r in part}), 1)
                self.assertEqual([r["robot"] for r in part], ["fr3", "fr3", "piper_x", "piper_x"])
        self.assertEqual(len({r[k] for r in rows for k in ("experiment_id", "episode_id")}), 672)
        self.assertEqual([r["seed"] for r in c.preview(dict(self.config, seeds="1,0,2-4"))], [1, 0, 2, 3, 4])
        for field in (dict(seeds="-1"), dict(seeds="5-2"), dict(version=99), dict(mode="bad"), dict(retries=-1)):
            with self.assertRaises(ValueError):
                c.preview({**self.config, **field})

    def batch(self):
        bid = uuid4().hex
        folder = self.controller.path(bid)
        folder.mkdir()
        (folder / "commands").mkdir()
        self.controller.save_config(self.config, folder / "draft.json")
        write(folder / "batch.json", dict(config=read(folder / "draft.json"), batch_id=bid, created=1.))
        write(folder / "queue.json", self.controller.preview(self.config))
        batch = Batch(bid)
        row = batch.rows[0]
        attempt = folder / row["experiment_id"]
        attempt.mkdir()
        t = batch.trial = Trial(attempt, {**batch.config, **row}, self.controller.store)
        t.rt.run = Mock(process=SimpleNamespace(pid=1))
        batch.state = "WAITING_AGENT"
        return batch, t

    def test_rejected_requests_never_reach_the_next_session(self):
        batch, trial = self.batch()
        body = dict(code="print(robot.state())", request_id="once", phase="WAITING_AGENT")
        run = trial.rt.run
        run.ask.return_value = (200, b'{"ok":true,"cell":1}', "application/json")
        self.assertTrue(batch.action(trial.id, "code", body)["ok"])
        with self.assertRaises(Conflict):
            batch.action(trial.id, "code", body)
        batch.state = "RUNNING"
        with self.assertRaises(Conflict):
            batch.action(trial.id, "code", dict(body, request_id="delayed"))
        batch.state = "PAUSED"
        with self.assertRaises(Conflict):
            batch.action(trial.id, "code", dict(body, request_id="paused", phase="RUNNING"))
        run.ask.assert_called_once()
        old = trial.id
        batch.advance(batch.rows[0], dict(outcome="ERROR", termination="interrupted", elapsed_s=3))
        self.assertNotEqual(batch.rows[0]["experiment_id"], old)
        self.assertNotEqual(batch.rows[0]["episode_id"], trial.episode)
        batch.trial = None
        for action in ("end", "give_up", "start", "report", "halt", "go_on", "code", "camera"):
            with self.assertRaises(Conflict):
                batch.action(old, action, body)

    def test_wall_deadline_denies_new_code_during_final_render(self):
        batch, trial = self.batch()
        batch.state = "RUNNING"
        trial.rt.meta.update(mode="realtime", budget_clock="wall", budget_s=8)
        trial.started = trial.rt.active_since = 10.
        trial.paused = 13.
        with patch("automation.worker.time.monotonic", return_value=17.):
            trial.resume()
            self.assertEqual(trial.times()["elapsed_s"], 3)
            control = read(trial.rt.folder / "control.json")
            self.assertEqual(control["active_since"], 14.)
        self.assertFalse(trial.wall_expired(21.999))
        with patch("automation.worker.time.monotonic", return_value=22.):
            with self.assertRaisesRegex(Conflict, "时间预算已用尽"):
                batch.action(trial.id, "code", dict(request_id="late", phase="RUNNING", code="robot.wait(1)"))
        trial.rt.run.ask.assert_not_called()

    def test_unknown_result_is_not_replayed_and_review_is_locked(self):
        batch, trial = self.batch()
        body = dict(code="print(robot.task)", request_id="ambiguous", phase="WAITING_AGENT")
        trial.rt.run.ask.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            batch.action(trial.id, "code", body)
        with self.assertRaises(Conflict):
            batch.action(trial.id, "code", body)
        trial.rt.run.ask.assert_called_once()
        with batch.store.library_lock(automatic=True):
            with self.assertRaises(RuntimeError):
                batch.store.rollback(0)
            self.assertEqual(batch.store.library(0)["version"], 0)

    def test_recovery_preserves_all_attempts_in_export(self):
        batch, trial = self.batch()
        row = batch.rows[0]
        batch.store.start({**row, **{k: batch.config[k] for k in
                            ("version", "agent_name", "agent_model", "skills_enabled")}, "batch_id": batch.batch_id})
        record = batch.recover(row)
        self.assertEqual(record["termination"], "interrupted")
        # Simulate a crash after SQLite committed but before the export snapshot.
        (trial.rt.folder / "record.json").unlink()
        self.assertEqual(batch.recover(row)["termination"], "interrupted")
        batch.advance(row, record)
        self.assertFalse(row["final"])
        self.assertEqual(row["attempt"], 2)
        folder = batch.folder / row["experiment_id"]
        folder.mkdir()
        second = dict(record, **row, termination="agent_end")
        write(folder / "record.json", second)
        batch.advance(row, second)
        self.assertTrue(row["final"])
        table, data = self.controller.export(batch.batch_id, batch.folder)
        self.assertEqual(len(read(Path(data))["attempts"]), 2)
        with open(table, encoding="utf-8-sig") as file:
            self.assertEqual([r["attempt"] for r in csv.DictReader(file)], ["1", "2"])
