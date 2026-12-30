"""Regressions around late frames, anomalous grasps and durable per-episode observations."""
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evolution.capture import Capture, encode_snapshot
from evolution.integration import SessionBridge, missing
from evolution.mining_vision import frame_data
from evolution.spatial_memory import locate, markers
from evolution.validation import _commands
from skyrua.kernel.host import CallFailed
from skyrua.real.client import Client, ServiceError, calibrated_frame
from skyrua.real.host import RealHost
from skyrua.real.kinds import KINDS


class SpatialSessionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        cfg = json.dumps(dict(robot="fr3", task="hang_mugs", source="test"))
        env = patch.dict(os.environ, ROBORUA_EPISODE=cfg, ROBORUA_DATA=folder.name)
        env.start()
        self.addCleanup(env.stop)
        self.tick = 0
        self.impact = {}
        self.session = SimpleNamespace(
            robot={"name": "fr3"}, instruction="observe", client=SimpleNamespace(snapshot=self.snapshot),
            kind=SimpleNamespace(cameras=["external", "wrist"]),
            host=SimpleNamespace(model={"roborua_sim": True}, holding=lambda *args: True))
        self.bridge = self.new_bridge()

    def new_bridge(self):
        with patch("evolution.integration.metadata", side_effect=lambda _, cfg, version: dict(cfg, version=version)):
            return SessionBridge(self.session)

    def snapshot(self):
        tick = self.tick
        arm = dict(xyz=[tick * .01, .2, .3], rpy_deg=[0, 0, 0], gripper_mm=30., enabled=True)
        frames = {}
        for name in ("external", "wrist"):
            pose = np.eye(4)
            if name == "wrist":
                pose[0, 3] = tick * .01
            frames[name] = dict(timestamp=10. + tick, rgb=np.full((10, 12, 3), 190, np.uint8),
                                depth=np.full((10, 12), .5 + tick / 10),
                                k=np.array([[10, 0, 6], [0, 10, 5], [0, 0, 1]]), t_world_camera=pose)
        return dict(sim_time=tick / 25, cameras=frames, arms={"arm": arm}, impact_at=self.impact.copy())

    def memory(self, op, *args, **kwargs):
        return self.bridge.dispatch("memory." + op, args, kwargs, None)

    def test_batch_waits_for_final_scores_before_including_session_in_analysis(self):
        store = self.bridge.store
        self.bridge.finish({"note": "manual"})
        self.assertIsNotNone(store.episode(self.bridge.eid)["ended"])
        config = dict(robot="fr3", task="hang_mugs", source="SkyRUA Automatic", mode="steps",
                      batch_id="batch", result_path=str(store.root / "result.json"))
        eid = store.start(config)
        with patch.dict(os.environ, ROBORUA_EPISODE=json.dumps(dict(config, episode_id=eid))):
            automatic = self.new_bridge()
        automatic.finish({"note": "session closed"})
        record = store.episode(eid)
        self.assertIn("final_observation", record)
        self.assertEqual(record["summary"], "session closed")
        self.assertIsNone(record["ended"])
        with self.assertRaises(ValueError):
            store.analysis_manifest("batch")
        store.finish(eid, native={"ended": True, "score": 0}, fields={"metrics": {"index": 0}})
        self.assertEqual(json.loads(store.analysis_manifest("batch").read_text())["episode_ids"], [eid])

    def test_native_and_legacy_frames_keep_their_own_pixel_grid(self):
        for width, height, focal in ((640, 480, 397.04), (640, 360, 305.42), (81, 61, 50.)):
            with self.subTest(width=width, height=height):
                k = [[focal, 0, (width-1)/2], [0, focal, (height-1)/2], [0, 0, 1]]
                rgb = np.full((height, width, 3), 98, np.uint8)
                depth = np.full((height, width), .5, np.float32)
                frame = (float(height), rgb, depth, np.eye(4).tolist(), k)
                packet = Capture(.04, {}, {"hand_left": frame}, None, {}).snapshot()
                client = Client("http://localhost")
                with patch.object(client, "_ask", return_value=encode_snapshot(packet)):
                    decoded = client.snapshot()["cameras"]["left_wrist"]
                saved = self.bridge._frame("left_wrist", dict(decoded, image_id="source", sim_time=.04))
                self.assertEqual((saved["width"], saved["height"]), (width, height))
                if height == 360:
                    del saved["width"], saved["height"]
                image, metric, recorded_k, _, _ = frame_data(saved)
                np.testing.assert_array_equal(image, rgb)
                np.testing.assert_array_equal(metric, depth)
                np.testing.assert_array_equal(recorded_k, k)
                old = dict(saved, depth_array=metric)
                for pixel in ([width - 1, height - 1], [-.3, height - .7], [width - .7, -.3]):
                    point = locate(old, *pixel)
                    item = dict(name="point", xyz=point, status="confirmed")
                    np.testing.assert_allclose(markers([item], decoded)[0]["xy"], pixel)
                with self.assertRaises(ValueError):
                    locate(old, width - .3, 0)
                with self.assertRaises(ValueError):
                    locate(old, 0, height)
                with self.assertRaises(ValueError):
                    frame_data(dict(saved, height=height+1))
                with self.assertRaises(ServiceError):
                    calibrated_frame(decoded, rgb, depth[:-1])

    def test_multiview_look_and_triangulation_share_one_sample_and_mask(self):
        client = Client("http://localhost")
        kind = KINDS["franka"]
        frames = self.snapshot()["cameras"]
        frames["wrist"]["t_world_camera"][0, 3] = .10
        for frame in frames.values():
            frame.update(width=12, height=10)
        capsules = {"arm": [dict(a=[0, 0, .53], b=[0, 0, .6], radius_m=.03)]}
        packet = dict(cameras=frames, capsules=capsules)
        images = []
        with patch.object(client, "model", return_value=dict(roborua_sim=True, snapshot_capsules=True,
                          arm_names=["arm"], arms={"arm": {"max_opening_mm": 80}})), \
                patch.object(client, "state", return_value=self.snapshot()), \
                patch.object(client, "snapshot", return_value=packet) as snapshot, \
                patch.object(client, "observe", side_effect=AssertionError("separate exposures")):
            host = RealHost(client, kind, "test", attach=lambda _, image, *args: images.append(image))
            snapshot.reset_mock()
            host.dispatch("look", ("all",), {})
            snapshot.assert_called_once_with(include_capsules=True)
            self.assertEqual([image.shape for image in images], [(10, 12, 3)] * 2)
            snapshot.reset_mock()
            spot = host.dispatch("to_world", ("external", (6, 5)), dict(pair=("wrist", (4, 5))))
            snapshot.assert_called_once_with(include_capsules=True)
            np.testing.assert_allclose(spot.xyz, [0., 0., .5])
            self.assertTrue(host.views(list(kind.cameras))["external"].robot[5, 6])

    def test_selection_retains_original_depth_and_calibration_across_refreshes(self):
        b = self.bridge
        view = b.views()
        selected = b.locate(view["id"], "wrist", 6, 5)
        self.assertEqual(selected["xyz"], [0, 0, .5])
        self.assertFalse(b.locate(view["id"], "external", 12, 5)["ok"])
        for self.tick in range(1, 20):
            b.views()
        self.assertFalse(b.locate(view["id"], "wrist", 6, 5)["ok"])
        image_id = selected["image_id"]
        item = self.memory("save", "杯柄", pixel=(6, 5), image_id=image_id)
        self.assertEqual((item["xyz"], item["sim_time"], item["camera"]), (selected["xyz"], 0., "wrist"))
        self.assertTrue(b.memory_image(image_id).startswith(b"\xff\xd8"))
        public = json.dumps(b.views())
        self.assertNotIn(str(b.frames), public)
        self.assertNotIn("layout", public)
        with self.assertRaises(CallFailed):
            self.memory("update", "杯柄", camera="external", pixel=(6, 5), image_id=image_id)
        ep = b.store.episode(b.eid)
        self.assertEqual([m["op"] for m in ep["memory_events"]], ["save", "update"])
        self.assertTrue(ep["memory_events"][1]["error"])
        self.assertTrue(Path(ep["memory_events"][0]["source"]["rgb"]).is_file())
        self.assertEqual(_commands(ep["actions"], "fr3", "fr3"), [])
        self.bridge = self.new_bridge()
        self.assertEqual(self.bridge.store.episode(self.bridge.eid)["memory_events"], [])
        self.assertEqual(self.bridge.views()["memory"], [])
        self.assertIsNone(self.bridge.memory_image(image_id))
        with self.assertRaises(CallFailed):
            self.memory("save", "杯柄", pixel=(6, 5), image_id=image_id)

    def test_precision_view_keeps_only_pinned_camera_and_original_depth(self):
        b = self.bridge
        frame = b.views()["id"]
        self.assertTrue(b.pin(frame, "wrist")["ok"])
        self.assertFalse(b.pin(frame, "other")["ok"])
        for self.tick in range(1, 21):
            b.views()
        self.assertFalse(b.locate(frame, "external", 6, 5)["ok"])
        selected = b.locate(frame, "wrist", 6, 5)
        self.assertEqual(selected["xyz"], [0, 0, .5])
        self.assertFalse(self.new_bridge().pin(frame, "wrist")["ok"])
        for self.tick in range(21, 25):
            self.assertTrue(b.pin(b.views()["id"], "wrist")["ok"])
        self.assertFalse(b.locate(frame, "wrist", 6, 5)["ok"])
        item = self.memory("save", "孔", pixel=(6, 5), image_id=selected["image_id"])
        self.assertEqual(item["xyz"], selected["xyz"])

    def test_old_views_and_pre_impact_frames_do_not_reconfirm_a_grasp(self):
        b = self.bridge
        stale = b._snapshot()
        src = self.memory("save", "杯", pixel=[6, 5])
        self.memory("attach", "杯")
        self.tick = 1
        frame = b.views()
        self.assertEqual(frame["memory"][0]["status"], "predicted")
        with self.assertRaises(ValueError):
            b.spatial.views(stale, None, None)
        with self.assertRaises(CallFailed):
            self.memory("update", "杯", pixel=[6, 5], image_id=src["image_id"])
        self.tick = 2
        self.impact = {"arm": .06}
        self.assertEqual(b.views()["memory"][0]["status"], "needs_review")
        self.assertEqual(b.views()["memory"][0]["status"], "needs_review")
        self.assertEqual(self.memory("update", "杯", pixel=[6, 5])["status"], "confirmed")
        self.assertEqual(self.memory("get", "杯")["status"], "confirmed")
        events = b.store.episode(b.eid)["memory_events"]
        self.assertEqual([e["review"] for e in events if e["review"]], [["杯"]])

    def test_missing_feedback_and_failed_journal(self):
        b = self.bridge
        self.memory("save", "杯", [.2, .2, .3])
        self.memory("attach", "杯")
        with patch.object(b.store, "event", side_effect=sqlite3.OperationalError("disk full")):
            action = dict(before=b._observe(), id=2, cell=0)
            with self.assertRaises(sqlite3.OperationalError):
                b.spatial.call("delete", ("杯",), {}, action)
        self.tick = 1
        self.assertEqual(b.views()["memory"][0]["status"], "predicted")
        move = dict(name="goto", kwargs={}, args=["arm"], ok=True)
        b.spatial.track(missing("no feedback"), 3, 0, move)
        self.assertEqual(self.memory("get", "杯")["status"], "needs_review")


if __name__ == "__main__":
    unittest.main()
