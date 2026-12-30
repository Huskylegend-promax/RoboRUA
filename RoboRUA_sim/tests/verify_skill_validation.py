"""GPU smoke test for the staged-skill CLI. Keep its private state for GUI review."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evolution.catalog import import_bundle
from evolution.skill_bundle import load_bundle, write_bundle
from evolution.store import Store, directory, occupancy


def run_candidate(store, bundle, *options):
    run = import_bundle(store, bundle)
    candidate, = run["candidates"]
    sid = candidate["id"]
    robot, = candidate["robots"]
    result = subprocess.run(
        [sys.executable, "-B", "-m", "evolution.validate_skill", "--run", run["id"], "--skill", sid,
         "--task", "general_pickup", "--robot", robot, "--variant", "standard", "--eval-seed", "2", "--seed", "0",
         *options],
        cwd=ROOT, env=dict(os.environ, ROBORUA_DATA=str(store.root),
                           ROBORUA_SKILLS=str(store.root / "RoboRUA_Skills")))
    updated = store.run(run["id"])
    assert result.returncode == 0 and updated["status"] == "review", updated["error"]
    evidence = updated["candidates"][0]["validation"]
    assert json.loads(Path(evidence["evidence_path"]).read_text()) == evidence
    return robot, evidence["robots"][robot]


def verify(store, bundle):
    robot, evidence = run_candidate(store, bundle)
    trial = evidence["trial"]
    assert trial["ok"] and trial["motion_calls"] == 1 and trial["native_score"] is not None
    for arm, before in trial["initial_arms"].items():
        dz = trial["final_arms"][arm]["xyz"][2] - before["xyz"][2]
        target = 0 if arm == "right" else 0.02
        assert abs(dz - target) <= 0.005, (robot, arm, dz)
        print(f"{robot} {arm} measured dz={1000 * dz:.2f} mm", flush=True)
    assert not store.episodes() and store.versions() == [0]


def verify_paired(root, template):
    from evolution.replay import board_session

    source = root / "source"
    case = dict(task="general_pickup", robot="fr3", seed=0, variant="standard", eval_seed=2)
    with board_session(source, case, library={"version": 0, "skills": []},
                       source="offline-validation", measure_objects=False) as board:
        for code in ("robot.frame('external')", "assert robot.goto(by=[0, 0, .01], path='line').ok",
                     "assert robot.goto(by=[0, 0, .01], path='line').ok"):
            assert board.submit(code)["ok"], code

    store = Store(source)
    ep = store.episode(store.episodes()[0]["id"])
    actions = ep["actions"]
    before = actions[0]["before"]["arms"]["arm"]
    after = actions[-1]["after"]["arms"]["arm"]
    effect = dict(before_mm=before["gripper_mm"], after_mm=after["gripper_mm"], after_xyz=after["xyz"],
                  delta_xyz=[b - a for a, b in zip(before["xyz"], after["xyz"])],
                  delta_rpy_deg=[(b - a + 180) % 360 - 180 for a, b in zip(before["rpy_deg"], after["rpy_deg"])],
                  holding=after["holding"])
    skill = load_bundle(template)
    example = dict(episode=ep["id"], start=0, end=len(actions), kwargs=skill["example_kwargs"],
                   meta={"arms": {"arm": effect}})
    skill.update(sources=[ep["id"]], examples=[example])
    bundle = write_bundle(skill, root / "paired_lift")
    _, evidence = run_candidate(store, bundle, "--paired")
    pairs = evidence["pairs"]
    assert len(pairs) == 2 and pairs[0]["baseline"]["layout"] != pairs[1]["baseline"]["layout"]
    assert pairs[1]["skill"]["recovered_from_refusal"]
    print("paired trials", len(pairs), "TCP error (mm)", evidence["skill"]["operation_mm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", action="store_true", help="record a new demonstration and replay it")
    args = parser.parse_args()
    with occupancy(True, root=directory()):
        root = Path(tempfile.mkdtemp(prefix="roborua-verify-skills-"))
        print(root, flush=True)
        template = ROOT.parent / "RoboRUA_Skills" / "_template"
        if args.paired:
            return verify_paired(root, template)
        store = Store(root)
        verify(store, template)
        skill = load_bundle(template)
        skill.update(id="piper_lift_tcp", name="PiPER-X 左臂小幅抬升", robots=["piper_x"], perception=["head"])
        skill["program"][0]["camera"] = "head"
        skill["program"][1]["arm"] = "left"
        for key in ("source_code", "example", "skill_md", "experience", "changelog"):
            skill.pop(key, None)
        verify(store, write_bundle(skill, root / "piper_lift_tcp"))


if __name__ == "__main__":
    main()
