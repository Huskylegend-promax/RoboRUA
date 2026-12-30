"""Exercise the visual replay selector without executing demonstration source."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evolution.baseline import audited_cells


def episode(*entries):
    cells, actions = [], []
    for index, (code, names) in enumerate(entries):
        result = dict(code=code, error=None, stopped=False, restarted=False,
                      calls=[{"name": name} for name in names])
        cells.append(dict(code=code, result=result))
        for name in names:
            actions.append(dict(id=len(actions), cell=index, name=name, parent=None, ok=True, error=None))
    return dict(cells=cells, actions=actions)


class BaselineTests(unittest.TestCase):
    def test_camera_helper_preserves_source_and_actions(self):
        helper = """import numpy as np
def center(cam, prior=None):
    frame = robot.frame(cam)
    depth = frame['depth']
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    points = np.column_stack((u, v, np.ones(len(v)))) @ np.linalg.inv(frame['k']).T
    points = points * depth[v, u, None]
    if prior is not None:
        points = points[np.linalg.norm(points[:, :2] - prior[:2], axis=1) < .04]
    assert len(points) > 10
    mode = np.argmax(np.bincount(np.rint(points[:, 2] * 1000).astype(int)))
    print(cam, mode)
    return np.percentile(points, [10, 90], axis=0).mean(axis=0)
start = center('external')"""
        source = episode((helper, ["frame"]), ("offset = [0, 0, .1]", []),
                         ("assert robot.goto((start + offset).tolist()).ok", ["goto"]),
                         ("closeup = center('wrist', start)", ["frame"]),
                         ("assert robot.goto((closeup + [0,0,.05]).tolist()).ok", ["goto"]),
                         ("f = robot.frame('wrist'); print(f['timestamp'])", ["frame"]))
        self.assertEqual(audited_cells(source, dict(start=0, end=5)), [c["code"] for c in source["cells"]])
        for start in (1, 2, 3):
            self.assertIsNone(audited_cells(source, dict(start=start, end=5)))
        self.assertEqual(audited_cells(source, dict(start=4, end=5)), [source["cells"][-1]["code"]])

    def test_whole_cells_and_journal_agreement(self):
        entry = ("f = robot.frame('head'); robot.gripper('left', .5)", ["frame", "gripper"])
        source = episode(entry)
        self.assertEqual(audited_cells(source, dict(start=0, end=2)), [entry[0]])
        for start, end in [(0, 1), (1, 2), (-1, 2), (0, 3), (0, 0), (False, 2)]:
            self.assertIsNone(audited_cells(source, dict(start=start, end=end)))
        for changes in (dict(parent=0), dict(ok=False), dict(error="failed"), dict(name="goto"), dict(id=5)):
            source = episode(entry)
            source["actions"][1].update(changes)
            self.assertIsNone(audited_cells(source, dict(start=0, end=2)))
        for changes in (dict(restarted=True), dict(stopped=True), dict(error="failed"), dict(calls=[]), dict(code="")):
            source = episode(entry)
            source["cells"][0]["result"].update(changes)
            self.assertIsNone(audited_cells(source, dict(start=0, end=2)))

    def test_unsupported_code_and_incomplete_scope(self):
        for extra in [
            "import os", "from numpy import load", "import numpy as np, sys",
            "getattr(f, 'depth')", "print(f.__class__)", "print(np.load)", "x = robot.goto",
            "open('depth')", "np.save('depth', f)", "np.fromfile('rgb')", "np.ones(1000000)",
            "exec('rgb')", "eval('rgb')", "__import__('socket')", "print(f, file=f)",
            "robot = f", "np = f", "len = 0", "f['depth'] = 0", "f.x = 1",
            "f['depth'].tofile('depth')", "f['depth'].astype(str)", "np.rint(f, out=f)",
            "robot.skills.run('xyz')", "robot.goto(*f)", "robot.goto(**f)", "f = missing",
            "for x in f: print(x)", "x = lambda: 1", "x = 1e999", "x = 2**10000",
            "if f: x = 1\nprint(x)", "if f: robot.goto([0,0,0])", "assert f, robot.goto([0,0,0])",
            "def bad(x): return f", "def bad(x): return bad(x)", "def bad(x): return robot.goto(x)",
            "def bad(robot): return robot.frame()", "def bad(x=robot.frame()): return x",
            "def bad(x): return x\nbad = 1", "@print\ndef bad(x): return x",
            "def bad(x: robot.frame()): return x", "def bad(x):\n if x: return 1\n return 0",
            "def bad(:", "x = 2\n" * 2000,
        ]:
            with self.subTest(code=extra[:80]):
                source = episode(("f = robot.frame('head')\n" + extra, ["frame"]))
                self.assertIsNone(audited_cells(source, dict(start=0, end=1)))

    def test_hidden_or_extra_calls_are_rejected_even_with_matching_records(self):
        for code in ["if f: robot.gripper(.5)", "def act(): return robot.gripper(.5)\nact()",
                     "f and robot.gripper(.5)", "1 < 0 < robot.gripper(.5)"]:
            source = episode(("f = robot.frame('wrist')\n" + code, ["frame", "gripper"]))
            self.assertIsNone(audited_cells(source, dict(start=0, end=2)))
        source = episode(("robot.frame('wrist'); robot.gripper(.5)", ["frame"]))
        self.assertIsNone(audited_cells(source, dict(start=0, end=1)))


if __name__ == "__main__":
    unittest.main()
