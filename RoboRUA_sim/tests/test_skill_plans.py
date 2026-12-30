"""Exercise named skill selections against isolated review runs and a real on-disk catalog."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evolution.catalog import _stage
from evolution.integration import SessionBridge
from evolution.skill_bundle import write_bundle
from evolution.skill_plans import (activate_plan, delete_skill, disable_plan, plan_choices, remove_plan,
                                   save_plan, workspace)
from evolution.store import Store, occupancy, program_hash


class SkillPlanTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.catalog = Path(temp.name) / "skills"
        env = patch.dict(os.environ, ROBORUA_DATA=temp.name, ROBORUA_SKILLS=str(self.catalog))
        env.start()
        self.addCleanup(env.stop)
        self.db = Store()

    def propose(self, sid, delay=1, *, robot="fr3", mode="direct", dependency=None):
        step = dict(op="skill", id=dependency, kwargs={}) if dependency else dict(op="wait", n=delay)
        skill = dict(id=sid, name=sid, description="Test program", tasks=["insert_key"], robots=[robot],
                     program=[step], parameters={}, preconditions=[], limits=[], effects=[], perception=[],
                     dependencies=[dependency] if dependency else [], recovery=[], sources=[])
        run = _stage(self.db, skill, "bundle")
        item, = run["candidates"]
        if mode:
            item["validation"] = dict(passed=True, mode=mode, library_version=run["base"],
                                      hash=program_hash(item), robots={robot: {"passed": True}})
            self.db.update_run(run, status="review")
        return run["id"] + "/" + sid

    def test_draft_validation_and_rejection(self):
        member = self.propose("lift", mode=None)
        key = save_plan(self.db, "  抓取  ", [member])
        state = workspace(Store())
        self.assertEqual(state["plans"][key], dict(id=key, name="抓取", members=[member], version=None))
        self.assertEqual(state["active"], "")
        self.assertEqual(self.db.versions(), [0])
        self.assertEqual(list(plan_choices(self.db)), [0])
        for name in ("抓取", " ", "a\nb", "a" * 61):
            with self.subTest(name=name), self.assertRaises(ValueError):
                save_plan(self.db, name, [member])
        for members in ([], ["absent"], [member, member]):
            with self.subTest(members=members), self.assertRaises(ValueError):
                save_plan(self.db, "新方案", members)
        with self.assertRaises(ValueError):
            activate_plan(self.db, key, expected_version=0)
        self.db.reject(member.split("/")[0], ["lift"])
        with self.assertRaises(ValueError):
            activate_plan(self.db, key, expected_version=0)
        remove_plan(self.db, key)
        self.assertFalse(workspace(self.db)["plans"])
        self.assertFalse(self.db.library()["skills"])

    def test_two_runs_one_release_and_rollback_if_second_directory_fails(self):
        refs = [self.propose("lift"), self.propose("relocate", 2)]
        plan = save_plan(self.db, "试提与移位", refs)

        def write(skill, path):
            if skill["id"] == "relocate":
                raise OSError("disk full")
            write_bundle(skill, path)

        with patch("evolution.catalog.write_bundle", write), self.assertRaises(OSError):
            activate_plan(self.db, plan, expected_version=0)
        self.assertEqual(self.db.versions(), [0])
        self.assertFalse((self.catalog / "current").exists())
        self.assertIsNone(workspace(self.db)["plans"][plan]["version"])
        for ref in refs:
            run = self.db.run(ref.split("/")[0])
            self.assertEqual(run["status"], "review")
            self.assertNotIn("published", run["candidates"][0])
        self.assertEqual(activate_plan(self.db, plan, expected_version=0), 1)
        self.assertEqual(activate_plan(self.db, plan, expected_version=1), 1)
        self.assertEqual(self.db.versions(), [1, 0])
        index = json.loads((self.catalog / "index.json").read_text())
        self.assertEqual((index["plan_id"], index["plan_name"]), (plan, "试提与移位"))
        self.assertEqual([s["id"] for s in index["skills"]], ["lift", "relocate"])
        for ref in refs:
            run = self.db.run(ref.split("/")[0])
            self.assertEqual(run["status"], "published")
            self.assertEqual(run["candidates"][0]["published"], 1)
            self.assertEqual(run["base"], 0)

    def test_reuse_independent_trial_switch_disable_remove_and_reuse_name(self):
        lift, move = self.propose("lift"), self.propose("move", 2)
        first = save_plan(self.db, "单项", [lift])
        second = save_plan(self.db, "组合", [move, lift])
        activate_plan(self.db, first, expected_version=0)
        baseline = self.db.library()
        self.assertEqual([s["id"] for s in baseline["skills"]], ["lift"])
        self.assertFalse(workspace(self.db)["items"][move]["stale"])
        activate_plan(self.db, second, expected_version=1)
        self.assertEqual([s["id"] for s in self.db.library()["skills"]], ["move", "lift"])
        self.assertEqual(self.db.library()["skills"][0]["validation"]["library_version"], 0)
        activate_plan(self.db, first, expected_version=2)
        self.assertEqual(self.db.library()["skills"], baseline["skills"])
        self.assertEqual(list(plan_choices(self.db)), [3, 2])
        with self.assertRaises(ValueError):
            remove_plan(self.db, first)
        self.assertEqual(disable_plan(self.db, expected_version=3), 4)
        self.assertFalse(self.db.library()["skills"])
        remove_plan(self.db, first)
        replacement = save_plan(self.db, "单项", [move])
        self.assertNotEqual(first, replacement)
        with self.assertRaises(ValueError):
            activate_plan(self.db, first, expected_version=4)
        activate_plan(self.db, replacement, expected_version=4)
        self.assertEqual(list(plan_choices(self.db)), [5, 2])
        self.assertIn("已归档", plan_choices(self.db, include_archived=True)[3])
        self.assertEqual(self.db.library(1), baseline)
        self.assertEqual([s["id"] for s in self.db.library()["skills"]], ["move"])

    def test_manual_session_and_stale_window_cannot_replace_current_plan(self):
        a = save_plan(self.db, "A", [self.propose("first")])
        b = save_plan(self.db, "B", [self.propose("second", 2)])
        with occupancy(False), self.assertRaises(RuntimeError):
            activate_plan(self.db, a, expected_version=0)
        activate_plan(self.db, b, expected_version=0)
        with occupancy(False), self.assertRaises(RuntimeError):
            disable_plan(self.db, expected_version=1)
        with self.assertRaises(ValueError):
            activate_plan(self.db, a, expected_version=0)
        with self.assertRaises(ValueError):
            disable_plan(self.db, expected_version=0)
        self.assertEqual(workspace(self.db)["active"], b)
        self.assertEqual(self.db.versions(), [1, 0])

    def test_delete_pending_with_drafts_and_import_identical_skill_again(self):
        candidate = self.propose("lift")
        draft = save_plan(self.db, "试提", [candidate])
        delete_skill(self.db, candidate, expected_version=0, affected_plans={draft})
        self.assertEqual(self.db.run(candidate.split("/")[0])["status"], "rejected")
        self.assertFalse(workspace(self.db)["plans"])
        self.assertFalse(workspace(self.db)["items"])
        self.assertEqual(self.db.versions(), [0])
        new = self.propose("lift", mode=None)
        self.assertNotEqual(new, candidate)
        self.assertEqual(list(workspace(self.db)["items"]), [new])
        self.assertEqual(workspace(self.db)["items"][new]["run"]["status"], "draft")
        with self.assertRaises(ValueError):
            delete_skill(self.db, candidate, expected_version=0, affected_plans=set())

    def test_delete_active_skill_disables_only_affected_plans_and_preserves_old_version(self):
        lift, move = self.propose("lift"), self.propose("move", 2)
        both = save_plan(self.db, "组合", [lift, move])
        draft = save_plan(self.db, "仅试提", [lift])
        other = save_plan(self.db, "仅移位", [move])
        activate_plan(self.db, other, expected_version=0)
        activate_plan(self.db, both, expected_version=1)
        released = self.db.library()
        delete_skill(self.db, lift, expected_version=2, affected_plans={both, draft})
        state = workspace(Store())
        self.assertEqual((state["active"], state["latest"]), ("", 3))
        self.assertEqual(list(state["items"]), [move])
        self.assertEqual(list(state["plans"]), [other])
        self.assertEqual(list(plan_choices(self.db)), [3, 1])
        self.assertFalse(self.db.library()["skills"])
        self.assertEqual(self.db.library(2), released)
        self.assertFalse(json.loads((self.catalog / "index.json").read_text())["skills"])
        self.assertTrue((self.catalog / "versions/v2/skills/lift/skill.py").is_file())
        new = self.propose("lift")
        replacement = save_plan(self.db, "仅试提", [new])
        # The deleted revision must not shadow a fresh, independent validation
        # just because an unrelated plan became active before its review.
        activate_plan(self.db, other, expected_version=3)
        self.assertFalse(workspace(self.db)["items"][new]["stale"])
        activate_plan(self.db, replacement, expected_version=4)
        self.assertEqual(self.db.library()["skills"][0]["version"], 2)
        self.assertNotIn(lift, workspace(self.db)["items"])

    def test_delete_refuses_changed_references_and_interrupted_write(self):
        lift = self.propose("lift")
        plan = save_plan(self.db, "试提", [lift])
        activate_plan(self.db, plan, expected_version=0)
        extra = save_plan(Store(), "刚保存的方案", [lift])
        before = workspace(self.db)
        with self.assertRaises(ValueError):
            delete_skill(self.db, lift, expected_version=1, affected_plans={plan})
        with self.assertRaises(ValueError):
            delete_skill(self.db, lift, expected_version=0, affected_plans={plan, extra})
        with occupancy(False), self.assertRaises(RuntimeError):
            delete_skill(self.db, lift, expected_version=1, affected_plans={plan, extra})
        with patch("evolution.catalog.archive", side_effect=OSError("disk full")), self.assertRaises(OSError):
            delete_skill(self.db, lift, expected_version=1, affected_plans={plan, extra})
        self.assertEqual(workspace(self.db), before)
        self.assertEqual(self.db.versions(), [1, 0])

    def test_delete_inactive_revision_keeps_active_revision_of_same_id(self):
        old = self.propose("lift")
        first = save_plan(self.db, "旧版", [old])
        activate_plan(self.db, first, expected_version=0)
        new = self.propose("lift", 2)
        second = save_plan(self.db, "新版", [new])
        activate_plan(self.db, second, expected_version=1)
        delete_skill(self.db, old, expected_version=2, affected_plans={first})
        state = workspace(self.db)
        self.assertEqual((state["active"], state["latest"]), (second, 2))
        self.assertEqual(list(state["items"]), [new])
        self.assertEqual(list(plan_choices(self.db)), [2])
        self.assertEqual(self.db.library()["skills"][0]["version"], 2)

    def test_deleted_plan_cannot_start_a_new_batch_from_an_old_preset(self):
        from automation.controller import Controller

        member = self.propose("lift")
        plan = save_plan(self.db, "历史方案", [member])
        activate_plan(self.db, plan, expected_version=0)
        preset = dict(tasks=["insert_key"], robots=["fr3"], version=1)
        controller = Controller()
        with patch.object(controller, "_launch") as launch:
            controller.start(preset)
            launch.assert_called_once()
            launch.reset_mock()
            delete_skill(self.db, member, expected_version=1, affected_plans={plan})
            with self.assertRaisesRegex(ValueError, "归档"):
                controller.start(preset)
            launch.assert_not_called()
            controller.resume("historical-batch")
            launch.assert_called_once_with("historical-batch")

    def test_selector_excludes_retired_legacy_skills_but_keeps_historical_snapshot(self):
        rid, sid = self.propose("legacy").split("/")
        self.db.publish(rid, [sid])
        pending = self.propose("standalone", 2)
        self.db.deprecate(sid)
        items = workspace(self.db)["items"]
        self.assertEqual(list(items), [pending])
        self.assertTrue(items[pending]["stale"])
        self.assertEqual(self.db.library(1)["skills"][0]["id"], "legacy")
        self.assertEqual(list(plan_choices(self.db)), [2])
        plan = save_plan(self.db, "待复验", [pending])
        with self.assertRaises(ValueError):
            activate_plan(self.db, plan, expected_version=2)

    def test_only_independent_direct_trials_can_follow_a_plan_change(self):
        lift = self.propose("lift")
        changed = self.propose("lift", 2)
        paired = self.propose("paired", 3, mode="paired")
        with self.assertRaises(ValueError):
            save_plan(self.db, "版本冲突", [lift, changed])
        activate_plan(self.db, save_plan(self.db, "A", [lift]), expected_version=0)
        for ref in (changed, paired):
            with self.subTest(ref=ref):
                self.assertTrue(workspace(self.db)["items"][ref]["stale"])
                key = save_plan(self.db, ref, [ref])
                with self.assertRaises(ValueError):
                    activate_plan(self.db, key, expected_version=1)

    def test_saved_plan_after_legacy_rollback_and_usage(self):
        member = self.propose("lift")
        plan = save_plan(self.db, "旧库兼容", [member])
        activate_plan(self.db, plan, expected_version=0)
        self.db.rollback(0)
        self.assertIn(member, workspace(self.db)["items"])
        activate_plan(self.db, plan, expected_version=2)
        eid = self.db.start({"version": 3})
        self.db.event(eid, "actions", 0, dict(name="skills.run", args=["lift"], ok=True, started=0, ended=1))
        self.assertEqual(workspace(self.db)["items"][member]["skill"]["usage"]["attempts"], 1)
        self.assertNotIn("usage", self.db.library()["skills"][0])

    def test_evidence_and_program_are_rechecked_after_draft_save(self):
        lift, move = self.propose("lift"), self.propose("move", 2)
        plan = save_plan(self.db, "审核", [lift, move])
        original = self.db.run(move.split("/")[0])
        for edit in ("program", "model", "failed", "version", "status"):
            run = deepcopy(original)
            item, = run["candidates"]
            proof = item["validation"]
            if edit == "program":
                item["program"][0]["n"] += 1
            elif edit == "model":
                proof["robots"] = {"piper_x": {"passed": True}}
            elif edit == "failed":
                proof["robots"]["fr3"]["passed"] = False
            elif edit == "version":
                proof["library_version"] = 1
            else:
                run["status"] = "running"
            self.db.update_run(run)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                activate_plan(self.db, plan, expected_version=0)
            self.assertEqual(self.db.versions(), [0])
            self.assertEqual(self.db.run(lift.split("/")[0])["status"], "review")

    def test_dependencies_must_be_present_at_the_tested_revision(self):
        lift = self.propose("lift")
        activate_plan(self.db, save_plan(self.db, "A", [lift]), expected_version=0)
        parent = self.propose("parent", dependency="lift")
        changed = self.propose("lift", 2)
        with self.assertRaises(ValueError):
            save_plan(self.db, "缺少依赖", [parent])
        with self.assertRaises(ValueError):
            save_plan(self.db, "错误版本", [parent, changed])
        plan = save_plan(self.db, "包含依赖", [parent, lift])
        self.assertEqual(activate_plan(self.db, plan, expected_version=1), 2)

    def test_runtime_filters_models_and_keeps_open_session_pinned(self):
        fr3 = self.propose("lift")
        piper = self.propose("observe", robot="piper_x")
        self.propose("unused", 3)
        key = save_plan(self.db, "双机型", [fr3, piper])
        activate_plan(self.db, key, expected_version=0)

        def bridge(robot, **options):
            cfg = dict(task="insert_key", robot=robot, source="test", **options)
            session = SimpleNamespace(robot={"name": robot}, instruction="inspect",
                                      kind=SimpleNamespace(cameras=["external"]),
                                      host=SimpleNamespace(model={"roborua_sim": True}))
            with patch.dict(os.environ, ROBORUA_EPISODE=json.dumps(cfg)), patch(
                    "evolution.integration.metadata", side_effect=lambda _, c, version: dict(c, version=version)):
                return SessionBridge(session)

        opened = bridge("fr3")
        self.assertEqual(list(bridge("piper_x").skills), ["observe"])
        self.assertFalse(bridge("fr3", skills_enabled=False).skills)
        disable_plan(self.db, expected_version=1)
        self.assertFalse(bridge("fr3").skills)
        self.assertEqual(list(bridge("fr3", version=1).skills), ["lift"])
        self.assertEqual([s["id"] for s in opened.panel()["skills"]], ["lift"])


if __name__ == "__main__":
    unittest.main()
