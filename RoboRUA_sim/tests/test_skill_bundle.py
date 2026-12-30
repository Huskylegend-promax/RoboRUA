"""Round-trip the portable contract and enforce the data-only execution boundary."""

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evolution import ROOT
from evolution.skill_bundle import FILES, load_bundle, parse_program, read_manifest, render_program, write_bundle
from evolution.store import program_hash


TEMPLATE = ROOT.parent / "RoboRUA_Skills" / "_template"


class SkillBundleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.draft = shutil.copytree(TEMPLATE, self.root / "draft")
        self.skill = load_bundle(self.draft)

    def put(self, filename, content):
        body = content if isinstance(content, str) else json.dumps(content)
        (self.draft / filename).write_text(body, encoding="utf-8")

    def test_discovery_reads_only_manifest(self):
        (self.draft / "skill.py").unlink()
        self.assertEqual(read_manifest(self.draft)["id"], self.skill["id"])
        with self.assertRaisesRegex(ValueError, "skill.py"):
            load_bundle(self.draft)

    def test_template_survives_roundtrip_without_importing_verdict(self):
        self.assertEqual(self.skill["example_kwargs"], {"delta": [0, 0, .02]})
        self.skill["validation"] = {"passed": True, "hash": program_hash(self.skill)}
        self.skill["stats"] = {"fr3": {"attempts": 1}}
        self.skill["source_code"] = "# 保留源码注释\n" + self.skill["source_code"]
        out = write_bundle(self.skill, self.root / "out")
        self.assertEqual(set(p.name for p in out.iterdir()), set(FILES))
        self.assertTrue(json.loads((out / "validation.json").read_text())["passed"])
        checked = load_bundle(out)
        self.assertFalse(checked["validation"]["passed"])
        self.assertEqual(checked["stats"], {})
        self.assertEqual(checked["source_code"], self.skill["source_code"])
        self.assertEqual(checked["skill_md"], self.skill["skill_md"])
        self.assertEqual(program_hash(checked), program_hash(self.skill))
        with self.assertRaises(FileExistsError):
            write_bundle(checked, out)

    def test_dual_arm_and_historical_provenance(self):
        skill = deepcopy(self.skill)
        skill.update(id="piper_grasp", robots=["piper_x"], perception=["head"], parameters={},
                     program=[dict(op="sense", camera="head"), dict(op="both", together=True, parts=[
                         dict(op="gripper", arm="left", opening="open"),
                         dict(op="gripper", arm="right", opening="close", expected_mm=[0, 10])])],
                     sources=["23a9"], examples=[dict(episode="23a9", start=1, end=3, kwargs={}, meta={})],
                     example="result = robot.skills.run('piper_grasp', **{})")
        for key in ("source_code", "skill_md", "example_kwargs", "experience", "changelog", "start_width_mm"):
            del skill[key]
        out = write_bundle(skill, self.root / "versions" / "v1" / "skills" / skill["id"])
        (self.root / "skills").symlink_to(out.parent)
        imported = load_bundle(self.root / "skills" / skill["id"])
        self.assertEqual(imported["examples"], skill["examples"])
        self.assertEqual(imported["sources"], skill["sources"])
        self.assertEqual(imported["operations"], ["sense", "both"])
        self.assertEqual(program_hash(imported), program_hash(skill))

    def test_program_cannot_read_truth_or_run_arbitrary_python(self):
        marker = self.root / "executed"
        for source in (
            f"open({str(marker)!r}, 'w')\n" + self.skill["source_code"],
            "@side_effect\ndef run(ctx): ctx.wait(n=1)",
            "def run(ctx=side_effect()): ctx.wait(n=1)",
            "def run(ctx: side_effect()): ctx.wait(n=1)",
            "def run(ctx): return ctx.scene.get_object_pose('block')",
            "def run(ctx): ctx.sense(camera=ctx.__dict__['ground_truth'])",
            "def run(ctx): ctx.goto(base=__import__('omni.usd'))",
            "def run(ctx): ctx.wait(n=1, n=2)",
            "def run(ctx): ctx.wait(n=1, op='goto')",
            "def run(ctx): ctx.wait(**{'n': 1})",
            "def run(ctx): ctx.goto(options={'path':'line', 'path':'auto'})",
            "def run(ctx): ctx.goto(offset=[0, 0, 1e999])",
            "def run(ctx): ctx.wait(n=1)\n" + " " * 131072,
        ):
            with self.subTest(source=source[:80]), self.assertRaises(ValueError):
                parse_program(source)
        self.assertFalse(marker.exists())

    def test_sample_is_bound_to_id_and_exact_parameter_limits(self):
        for sample in ("robot.state()", "robot.skills.run('other', delta=[0,0,0.02])",
                       "robot.skills.run('fr3_lift_tcp')", "robot.skills.run('fr3_lift_tcp', delta=[0,0,0.04])",
                       "robot.skills.run('fr3_lift_tcp', delta=read_scene())",
                       "robot.skills.run('fr3_lift_tcp', delta=[0,0,0.02])\nprint('side effect')"):
            self.put("examples.py", "result = " + sample)
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                load_bundle(self.draft)

    def test_reject_invalid_metadata_and_sources(self):
        manifest = json.loads((self.draft / "manifest.json").read_text())
        for change in ({"id": "../outside"}, {"robots": ["fr3", "piper_x"]}, {"tasks": ["unknown"]},
                       {"version": True}, {"published": 5}, {"perception": []}, {"dependencies": ["cycle"]}):
            self.put("manifest.json", {**manifest, **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_bundle(self.draft)
        self.put("manifest.json", manifest)
        for invalid in ({"sources": ["../bad"]}, {"sources": [], "examples": [{"episode": "foreign"}]},
                        '{"sources": [], "sources": []}', '{"sources": [], "extra": NaN}'):
            self.put("sources.json", invalid)
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                load_bundle(self.draft)

    def test_paths_must_be_local_regular_files(self):
        link = self.root / "link"
        link.symlink_to(self.draft)
        with self.assertRaises(ValueError):
            load_bundle(link)
        path = self.draft / "skill.py"
        path.unlink()
        path.symlink_to(TEMPLATE / "skill.py")
        with self.assertRaises(ValueError):
            load_bundle(self.draft)
        path.unlink()
        os.mkfifo(path)
        with self.assertRaises(ValueError):
            load_bundle(self.draft)

    def test_changed_program_replaces_stale_source_and_failed_export_is_clean(self):
        self.skill["program"][1]["options"]["path"] = "swing"
        self.assertEqual(parse_program(render_program(self.skill)), self.skill["program"])
        self.skill["example"] = "result = robot.skills.run('wrong')"
        with self.assertRaises(ValueError):
            write_bundle(self.skill, self.root / "out")
        self.assertEqual(list(self.root.iterdir()), [self.draft])


if __name__ == "__main__":
    unittest.main()
