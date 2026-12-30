"""CPU-only memory and projection checks using public synthetic observations."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evolution.spatial_memory import SpatialMemory, locate, markers
from skyrua.real.frames import rotation_rpy


def camera(name, offset=0., rotation=(0., 0., 0.)):
    pose = np.eye(4)
    pose[:3, :3] = rotation_rpy(rotation)
    pose[:3, 3] = [offset, .02, .1]
    return dict(image_id=name, sim_time=1., timestamp=17., depth_array=np.full((61, 81), .5),
                k=[[200, 0, 40], [0, 180, 30], [0, 0, 1]], t_world_camera=pose)


def tcp():
    return dict(xyz=[.1, .2, .3], rpy_deg=[0, 0, 0], gripper_mm=20., holding=True, enabled=True)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.memory = SpatialMemory("fr3")
        self.obs = dict(sim_time=2., wall_time=24., arms={"arm": tcp()},
                        cameras={"external": camera("a"), "wrist": camera("b", .04)})

    def call(self, op, *args, **kwargs):
        return self.memory.call(op, args, kwargs, self.obs)

    def attach(self):
        self.call("save", "夹持物", [.11, .2, .3], direction=[2, 0, 0], keypoints={"尖端": [.13, .2, .3]})
        self.call("attach", "夹持物")

    def test_same_frame_geometry_and_source(self):
        wrist = self.obs["cameras"]["wrist"]
        wrist["depth_array"][12, 60] = .25
        obj = self.call("save", "物体", pixel=[60, 12], camera="wrist", image_id="b")
        np.testing.assert_allclose(obj["xyz"], [.065, -.005, .35])
        self.assertEqual((obj["timestamp"], obj["sim_time"], obj["image_id"]), (17., 1., "b"))
        self.assertEqual(self.call("save", "slot", [.1, .2, .3])["image_id"], "a")
        with self.assertRaises(ValueError):
            self.call("update", "物体", pixel=[60, 12], camera="wrist", image_id="a")
        self.assertEqual(self.call("get", "物体"), obj)
        second = self.call("update", "物体", pixel=[40, 30])
        self.assertEqual((second["camera"], second["image_id"]), ("external", "a"))

    def test_projection_across_views_and_invalid_depth(self):
        a, b = self.obs["cameras"].values()
        obj = self.call("save", "part", pixel=(40, 30), keypoints={"hole": locate(a, 44, 30),
                                                                  "behind": [0, 0, -1], "outside": [3, 0, .5]})
        projected = markers([obj], b)
        self.assertEqual([m["keypoint"] for m in projected], [None, "hole"])
        np.testing.assert_allclose([m["xy"] for m in projected], [[24, 30], [28, 30]])
        rotated = camera("r", .21, (23, -37, 145))
        point = locate(rotated, 72.2, 18.3)
        origin = dict(obj, xyz=point, keypoints={})
        np.testing.assert_allclose(markers([origin], rotated)[0]["xy"], [72.2, 18.3])
        for invalid in (0, -1, np.nan, np.inf):
            a["depth_array"][10, 10] = invalid
            with self.assertRaises(ValueError):
                locate(a, 10, 10)
        for xy in ((81, 0), (-1, 0), (4, np.nan), (True, 0), ("5", 0)):
            with self.subTest(xy=xy), self.assertRaises(ValueError):
                locate(a, *xy)
        for invalid in (dict(a, depth_array="file.npy"), dict(a, k=np.zeros((3, 3))),
                        dict(a, t_world_camera=np.diag([1, -1, 1, 1]))):
            with self.assertRaises(ValueError):
                locate(invalid, 10, 12)

    def test_snapshot_isolation_relative_and_atomic_rejection(self):
        original = dict(tip=[.1, .2, .3])
        saved = self.call("save", "key", np.array([0., .2, .3]), keypoints=original)
        original["tip"][0] = 100
        saved["xyz"][1] = 100
        self.memory.items()[0]["keypoints"]["tip"][2] = 100
        self.call("list")[0]["keypoints"].clear()
        self.call("get", "key")["xyz"].clear()
        self.call("save", "hole", [.13, .24, .3])
        delta = self.call("relative", "key", "hole", keypoint_a="tip")
        np.testing.assert_allclose(delta["vector"], [.03, .04, 0])
        self.assertAlmostEqual(delta["distance_m"], .05)
        previous = self.memory.items()
        for options in ({"direction": [0, 0, 0]}, {"xyz": [0, 1, True]}, {"keypoints": {"": [0, 0, 0]}},
                        {"xyz": [0, 0, 0], "pixel": [0, 0]}, {"rpy_deg": [0, float("nan"), 0]},
                        {"camera": "head", "pixel": [0, 0]}, {"status": "predicted"}, {"unexpected": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.call("update", "key", **options)
            self.assertEqual(self.memory.items(), previous)
        with self.assertRaises(ValueError):
            self.call("save", "key", [0, 0, 0])
        self.call("delete", "key")
        self.assertEqual([row["name"] for row in self.memory.items()], ["hole"])
        self.assertEqual(SpatialMemory("fr3").items(), [])
        json.dumps(self.memory.items(), allow_nan=False)

    def test_tcp_rigid_transform_and_independent_measurement_correction(self):
        self.attach()
        hand = self.obs["arms"]["arm"]
        hand.update(xyz=[.2, .3, .4], rpy_deg=[0, 0, 90])
        self.memory.observe(self.obs)
        obj = self.call("get", "夹持物")
        self.assertEqual((obj["status"], obj["arm"]), ("predicted", "arm"))
        np.testing.assert_allclose(obj["xyz"], [.2, .31, .4], atol=1e-12)
        np.testing.assert_allclose(obj["keypoints"]["尖端"], [.2, .33, .4], atol=1e-12)
        np.testing.assert_allclose(obj["direction"], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(obj["rpy_deg"], [0, 0, 90], atol=1e-12)
        for angle in (45, 60, -33, 150, 90):
            hand["rpy_deg"] = [0, 0, angle]
            self.memory.observe(self.obs)
        self.assertEqual(self.call("get", "夹持物"), obj)
        fixed = self.call("update", "夹持物", [.22, .3, .4], rpy_deg=[0, 0, 0])
        np.testing.assert_allclose(fixed["keypoints"]["尖端"], [.24, .3, .4])
        self.assertEqual(fixed["status"], "confirmed")
        hand.update(xyz=[.3, .3, .4], rpy_deg=[0, 0, 180])
        self.memory.observe(self.obs)
        final = self.call("detach", "夹持物")
        np.testing.assert_allclose(final["xyz"], [.3, .32, .4])
        hand["xyz"] = [0, 0, 0]
        self.memory.observe(self.obs)
        self.assertEqual(self.call("get", "夹持物"), final)
        self.assertIsNone(final["arm"])

    def test_piper_arm_specific_collision_sticks_until_explicit_remeasurement(self):
        self.memory = SpatialMemory("piper_x")
        self.obs.update(arms={"left": tcp(), "right": tcp()}, cameras={"head": camera("head-1")})
        for arm in ("left", "right"):
            self.call("save", arm, [.1, .2, .3])
            with self.assertRaises(ValueError):
                self.call("attach", arm)
            self.call("attach", arm, arm=arm)
        self.obs["arms"]["right"]["xyz"][1] += .05
        self.obs["collision"] = {"left": True}
        self.memory.observe(self.obs)
        warning, moved = self.memory.items()
        self.assertEqual((warning["status"], moved["status"]), ("needs_review", "predicted"))
        self.assertIn("碰撞", warning["reason"])
        self.obs["collision"] = None
        self.obs["arms"]["left"]["xyz"][1] += .05
        self.memory.observe(self.obs)
        self.assertEqual(self.call("get", "left"), warning)
        with self.assertRaises(ValueError):
            self.call("update", "left", status="confirmed")
        fixed = self.call("update", "left", pixel=[40, 30])
        self.assertEqual((fixed["arm"], fixed["status"]), ("left", "confirmed"))
        self.assertEqual(fixed["camera"], "head")
        self.memory.observe(self.obs, {"name": "both", "result": {"right": {"dropped": True}}})
        self.assertEqual(self.call("get", "right")["status"], "needs_review")
        self.assertEqual(self.call("get", "left"), fixed)

    def test_uncertain_holding_requires_separate_samples(self):
        self.attach()
        self.obs["arms"]["arm"]["holding"] = False
        for _ in range(3):
            self.memory.observe(deepcopy(self.obs))
        self.assertNotEqual(self.call("get", "夹持物")["status"], "needs_review")
        self.obs["sim_time"] += .04
        self.memory.observe(self.obs)
        self.assertEqual(self.call("get", "夹持物")["status"], "needs_review")
        self.call("update", "夹持物", [.1, .2, .3])
        for _ in range(3):
            self.obs["sim_time"] += .04
            self.memory.observe(self.obs)
        self.assertEqual(self.call("get", "夹持物")["status"], "confirmed")

    def test_release_fault_and_explicit_review(self):
        self.attach()
        self.memory.observe(self.obs, {"name": "goto", "kwargs": {"dry_run": True}, "ok": False})
        self.memory.observe(self.obs, {"name": "goto", "result": {"moved": False, "reached": False}})
        self.assertEqual(self.call("get", "夹持物")["status"], "confirmed")
        self.obs["arms"]["arm"]["gripper_mm"] = 80
        self.memory.observe(self.obs)
        self.assertIn("张开", self.call("get", "夹持物")["reason"])
        self.call("update", "夹持物", [.1, .2, .3])
        self.memory.observe(self.obs, {"name": "goto", "args": ["arm"], "result": {"blocked": True}})
        self.assertEqual(self.call("get", "夹持物")["status"], "needs_review")
        reviewed = self.call("update", "夹持物", status="needs_review", reason="发现滑移")
        self.assertEqual(reviewed["reason"], "发现滑移")
        self.call("detach", "夹持物")
        with self.assertRaises(ValueError):
            self.call("attach", "夹持物")
        self.call("update", "夹持物", [.1, .2, .3])
        self.call("attach", "夹持物")
        self.memory.observe({"arms": {}})
        self.assertEqual(self.call("get", "夹持物")["status"], "needs_review")


if __name__ == "__main__":
    unittest.main()
