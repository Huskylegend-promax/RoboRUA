"""Synthetic unit tests for visual skill execution and historical replay. No experience is persisted."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evolution.mining_segments import learning_trace
from evolution.mining_vision import frame_data, locate
from evolution.program import execute, validate


def camera(x=0., wrist=False):
    """A coloured square on a plane at world z = 0.20 m."""
    distance = .2 if wrist else 1.
    pose = np.diag([1., -1., -1., 1.])
    pose[:3, 3] = [x if wrist else 0., 0, .2 + distance]
    rgb = np.full((101, 101, 3), 110, np.uint8)
    u = 50 if wrist else 50 + int(round(400 * x))
    r = 18 if wrist else 4
    rgb[50-r:51+r, u-r:u+r] = [240, 40, 25]
    return {"rgb": rgb, "depth": np.full((101, 101), distance), "k": [[400, 0, 50], [0, 400, 50], [0, 0, 1]],
            "t_world_camera": pose, "timestamp": 1.}


def relief(x, wrist=False, radius=None):
    """Uncoloured raised square, with no object label or segmentation mask."""
    packet = camera(x, wrist)
    packet["rgb"][:] = 95
    depth = packet["depth"]
    depth += .07
    u = 50 if wrist else 50 + int(round(400 * x))
    r = radius or (20 if wrist else 4)
    depth[50-r:51+r, u-r:u+r+1] -= .07
    return packet


class Trace:
    def __init__(self, number, cameras=None):
        self.data = {"id": str(number), "task": f"task_{number}", "robot": "fr3", "success": False,
                     "actions": [], "cells": []}
        self.xyz, self.width, self.cameras = np.array([.0, .0, .45]), 80., cameras or {}

    def snapshot(self):
        return {"arms": {"arm": {"xyz": self.xyz.tolist(), "gripper_mm": self.width}},
                "cameras": self.cameras, "sim_time": len(self.data["cells"]) * .3}

    def add(self, name, args, kwargs=None, *, failed=False, parent=None):
        before, cell = self.snapshot(), len(self.data["cells"])
        self.data["cells"].append({"code": f"robot.{name}(by=offset)"})
        if not failed:
            if name == "goto":
                self.xyz = np.array(args[1]) if args[1] is not None else self.xyz + kwargs["by"]
            if name == "gripper":
                self.width = args[1] * 80
            if name == "skills.run":
                self.xyz[1] += .02
        self.data["actions"].append({"name": name, "args": args, "kwargs": kwargs or {}, "cell": cell,
                                     "ok": not failed, "error": "occluded" if failed else None,
                                     "before": before, "after": self.snapshot(), "parent": parent, "id": cell})
        return self


class Host:
    def __init__(self, x=.0):
        self.xyz = [.0, .0, .45]
        self.width = 80.
        self.calls = []
        self.x = x

    def __call__(self, name, args, kwargs):
        self.calls.append((name, args, kwargs))
        if name == "state":
            return {"arms": {"arm": {"xyz": self.xyz, "gripper_mm": self.width}}}
        if name == "frame":
            return camera(self.x, args[0] == "wrist")
        if name == "goto" and not kwargs["dry_run"]:
            self.xyz = args[1]
        if name == "gripper":
            self.width = args[1] * 80
        return {"ok": True}


def visual_skill():
    feature = dict(top_z_m=[.198, .202], short_m=[.018, .023], long_m=[.018, .023])
    return dict(id="approach", robots=["fr3"], parameters={}, dependencies=[], program=[
        dict(op="sense", camera="external", feature=feature, save="top"),
        dict(op="goto", arm="arm", base="top", offset=[0., 0., .11]),
        dict(op="sense", camera="wrist", feature=feature, prior="top", save="fine"),
        dict(op="goto", arm="arm", base="fine", offset=[0., 0., .02]),
    ])


class ReplayTests(unittest.TestCase):
    def test_terminal_grasp_uses_measured_translation_only_after_verified_success(self):
        for i in range(2):
            ep = Trace(i).add("gripper", ["arm", .4]).add("goto", ["arm", None], {"by": [0, 0, .11]}).data
            ep.update(termination="explore_success", learning_success=True, extended_success=True)
            last = ep["actions"][-1]
            last.update(ok=False, error_kind="Stop", budget_phase="extended",
                        error="Stop: Simulation ended during motion (explore_success). Check the final result")
            last["kwargs"]["by"] = [0, 0, .14]
            trace = learning_trace(ep)
            self.assertFalse(last["ok"])
            self.assertAlmostEqual(trace["actions"][-1]["kwargs"]["by"][2], .11)
            self.assertFalse(learning_trace(dict(ep, learning_success=False))["actions"][-1]["ok"])
            self.assertFalse(learning_trace(dict(ep, termination="training_timeout"))["actions"][-1]["ok"])

    def test_no_fixed_world_program_and_no_arbitrary_code(self):
        skill = visual_skill()
        for unsafe in ({"op": "eval", "code": "1"}, {"op": "goto", "arm": "arm", "xyz": [0, 0, 0]},
                       {"op": "goto", "arm": "arm", "base": "tcp", "offset": [1e15, 0, 0]},
                       {"op": "skill", "id": skill["id"], "kwargs": {}}):
            with self.assertRaises(ValueError):
                validate(dict(skill, program=[unsafe]))

    def test_neutral_top_changes_layout_and_refines_despite_coarse_error(self):
        skill = visual_skill()
        host = Host()

        def observe(name, args, kwargs):
            if name == "frame":
                return relief(-.034, True) if args[0] == "wrist" else relief(-.03)
            return host(name, args, kwargs)

        check = execute(skill, {}, observe, "fr3", check=True)
        self.assertTrue(check["ok"])
        self.assertEqual(check["deferred"], ["3.sense"])
        result = execute(skill, {}, observe, "fr3")
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(result["observations"]), 2)
        np.testing.assert_allclose(host.xyz, [-.034, 0, .22], atol=1e-6)
        for invalid in ({"top_z_m": [-2, 2]}, {"short_m": [.16, .03]}, {"x_m": .025}):
            bad = deepcopy(skill)
            bad["program"][0]["feature"].update(invalid)
            with self.assertRaises(ValueError):
                validate(bad)

    def test_top_requires_unique_height_size_and_prior(self):
        feature = visual_skill()["program"][0]["feature"]
        twin = relief(.05)
        twin["depth"][46:55, 26:35] = 1.
        frame = frame_data(twin)
        with self.assertRaisesRegex(ValueError, "found 2"):
            locate(frame, feature)
        point, _, _ = locate(frame, feature, prior=[.043, 0, .20])
        np.testing.assert_allclose(point, [.05, 0, .20], atol=1e-6)
        with self.assertRaisesRegex(ValueError, "found 0"):
            locate(frame, feature, prior=[0., 0., .20])
        with self.assertRaisesRegex(ValueError, "found 0"):
            locate(frame_data(relief(.01, radius=8)), feature)
        shifted = relief(.01)
        shifted["depth"] += .015
        with self.assertRaisesRegex(ValueError, "found 0"):
            locate(frame_data(shifted), feature)

    def test_composition_does_not_duplicate_child_actions(self):
        skill = visual_skill()
        skill["dependencies"] = ["sub_a", "sub_b"]
        skill["program"] = [dict(op="skill", id=sid, kwargs={}) for sid in skill["dependencies"]]
        host = Host()
        self.assertTrue(execute(skill, {}, host, "fr3", check=True)["ok"])
        self.assertEqual([n for n, _, _ in host.calls if n != "state"], ["skills.check"] * 2)

    def test_no_continuation_across_failure_or_stop(self):
        skill = visual_skill()
        skill["program"] = [dict(op="goto", arm="arm", base="tcp", offset=[0, 0, .01])]

        class Stop(Exception):
            pass

        def halt(name, args, kwargs):
            if name == "goto":
                raise Stop()
            return Host()(name, args, kwargs)

        with self.assertRaises(Stop):
            execute(skill, {}, halt, "fr3")


if __name__ == "__main__":
    unittest.main()
