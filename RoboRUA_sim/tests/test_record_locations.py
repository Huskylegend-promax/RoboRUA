"""Exercise the desktop data browser against isolated, mixed-generation journals."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evolution.record_locations import location_groups
from evolution.store import Store


class RecordLocations(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="records #")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = Store(self.root)

    def test_manual_shared_result_and_lost_frames(self):
        result = self.root / "manual.json"
        (self.root / "trajectory.jsonl").touch()
        (self.root / "report.json").touch()
        first = self.db.start({"result_path": str(result)})
        self.db.start({"result_path": str(result)})
        missing = self.root / "lost.png"
        self.db.event(first, "actions", 0, {"before": {"cameras": {"external": {"rgb": str(missing)}}}})
        self.db.event(first, "cells", 0, {"code": "robot.state()"})
        groups = location_groups(self.db.episode(first), self.db.path)
        self.assertEqual(groups["动作轨迹"].paths, [("SQLite · events", self.db.path)])
        self.assertEqual(groups["执行代码"].paths, [("SQLite · events", self.db.path)])
        self.assertEqual(groups["空间记忆"].paths, [("SQLite · events", self.db.path)])
        self.assertIn("0 条", groups["空间记忆"].description)
        self.assertIn("共用", groups["评分记录"].description)
        self.assertEqual([p for _, p in groups["评分记录"].paths], [self.db.path, result])
        self.assertIn(missing, [p for _, p in groups["RGB-D 观测"].paths])
        self.assertFalse(missing.exists())

    def test_per_mode_explicit_links_and_session_files(self):
        for mode in ("training", "steps", "realtime", "explore"):
            with self.subTest(mode=mode):
                folder = self.root / mode
                record = folder / "web" / "record"
                record.mkdir(parents=True)
                (record.parent / "worker.json").write_text(json.dumps({"record": str(record), "token": "REDACT"}))
                for name in ("events.jsonl", "cells.jsonl"):
                    (record / name).touch()
                (record / "cells").mkdir()
                (folder / "record.json").touch()
                if mode in ("training", "explore"):
                    (folder / "trajectory.jsonl").touch()
                meta = dict(mode=mode, batch_id="batch", experiment_id=mode, session=str(record.parent),
                            result_path=str(folder / "result.json"))
                if mode == "explore":
                    meta["metrics"] = dict(trajectory_path=str(folder / "archived.jsonl"), trajectory_samples=3)
                eid = self.db.start(meta)
                item = self.db.episode(eid)
                groups = location_groups(item, self.db.path)
                self.assertNotIn("REDACT", repr(groups))
                self.assertIn(record / "cells.jsonl", dict(groups["执行代码"].paths).values())
                self.assertIn(record / "cells", dict(groups["执行代码"].paths).values())
                self.assertIn(folder / "record.json", dict(groups["评分记录"].paths).values())
                paths = dict(groups["动作轨迹"].paths)
                self.assertIn(record / "events.jsonl", paths.values())
                if mode == "explore":
                    self.assertEqual(paths["连续轨迹"], folder / "archived.jsonl")
                elif mode == "training":
                    self.assertEqual(paths["连续轨迹"], folder / "trajectory.jsonl")
                else:
                    self.assertNotIn("连续轨迹", paths)

    def test_observation_sources_and_partial_session(self):
        def frame(label):
            return {"rgb": str(self.root / (label + ".png")), "depth": str(self.root / (label + ".npy"))}

        def observation(label):
            return {"cameras": {"left_wrist": frame(label)}}

        (self.root / "worker.json").write_text("{")
        episode = dict(session=str(self.root), initial_observation=observation("start"),
                       final_observation=observation("end"), memory_events=[dict(source=frame("memory"))],
                       actions=[dict(before=observation("pre"), after=observation("post"), frame=frame("frame"))])
        group = location_groups(episode, self.db.path)["RGB-D 观测"]
        paths = [p for _, p in group.paths]
        self.assertEqual(paths[0], self.root)
        self.assertEqual(paths[-1], self.db.path)
        self.assertEqual([p.name for p in paths[1:-1]],
                         [name + ext for name in ("start", "pre", "frame", "post", "memory", "end")
                          for ext in (".png", ".npy")])

    def test_gtk_copy_open_and_switch_records(self):
        try:
            import gi
            gi.require_version("Gdk", "3.0")
            from evolution.desktop import Gtk, Records
        except ModuleNotFoundError as exc:
            if exc.name != "gi":
                raise
            self.skipTest("GTK bindings unavailable")
        if not Gtk.init_check()[0]:
            self.skipTest("requires a display")

        def query(key, read, display, on_error=None):
            display(read(self.db))

        window = Gtk.Window()
        self.addCleanup(window.destroy)
        records = Records(SimpleNamespace(window=window, query=query, error=self.fail))
        window.add(records)
        records.show_all()
        records.refresh()
        self.assertEqual(records.database.get_text(), str(self.db.path))
        self.assertEqual(records.data_path.get_text(), "")
        first = self.db.start({"robot": "fr3", "task": "insert_key"})
        self.db.finish(first)
        second = self.db.start({"robot": "piper_x", "batch_id": "batch", "experiment_id": "trial",
                                "task": "insert_key", "mode": "training"})
        frame = self.root / "depth #1.npy"
        frame.touch()
        self.db.event(second, "actions", 0, {"frame": {"depth": str(frame)}})
        records.refresh()
        self.assertIn("trial", records.identifiers.get_text())
        self.assertIn(second, records.identifiers.get_text())
        self.assertNotIn(second, records.selectable_ids)
        records.location_type.set_active_id("RGB-D 观测")
        records.source_list.get_selection().select_path(1)
        self.assertEqual(records.data_path.get_text(), str(frame))
        _, copy_path, open_folder = records.data_path.get_parent().get_children()
        with patch.object(Gtk.Clipboard, "get") as get, patch.object(Gtk, "show_uri_on_window") as show:
            copy_path.clicked()
            get.return_value.set_text.assert_called_once_with(str(frame), -1)
            open_folder.clicked()
            self.assertEqual(show.call_args.args[1], self.root.as_uri())
        self.assertEqual(records.batches.current, "batch")
        records.batches.selector.set_active_id("")
        records.search.set_text(first)
        self.assertEqual(records.data_path.get_text(), str(self.db.path))
        self.assertIn("未记录 RGB-D", records.storage_note.get_text())
        records.search.set_text("no matching experiment")
        self.assertFalse(copy_path.get_sensitive())
        self.assertFalse(open_folder.get_sensitive())
        self.assertEqual(records.data_path.get_text(), "")


if __name__ == "__main__":
    unittest.main()
