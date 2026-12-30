"""Exercise the production scene builder, 250 Hz callbacks and final JSON on a real GPU."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_scene import Experiment, run
from seed_layout import TASKS, variants, load_layout, instruction

parser = argparse.ArgumentParser()
parser.add_argument("tasks", nargs="*")
parser.add_argument("--variant", choices=["standard", "random"], default="standard")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--eval-seed", type=int, default=2)
parser.add_argument("--model", choices=["fr3", "piper_x"])
parser.add_argument("--replay-seed", type=int, help="Repeat the first seed, then compare a second layout")
parser.add_argument("--steps", type=int, default=14, help="Kit frames to run after warm-up")
args = parser.parse_args()
del sys.argv[1:]
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "multi_gpu": False,
                     "extra_args": ["--/app/settings/persistent=false", "--/app/extensions/registryEnabled=false"]})
import omni.usd


def verify(task, model, seed, folder):
    result = folder / "result.json"
    options = SimpleNamespace(task=task, model=model, seed=seed, eval_seed=args.eval_seed,
                              variant=args.variant, result=result, headless=True, skyrua=False,
                              steps=args.steps, ready_fd=None)
    poses = {}

    def snapshot(*params, **kwargs):
        experiment = Experiment(*params, **kwargs)
        state = experiment.state
        for name, prim in state.prims.items():
            if prim.GetParent().GetName() in ("Rigid", "Articulation"):
                poses[name] = np.concatenate(state.pose(name))
        return experiment

    if args.replay_seed is None:
        run(app, options, folder)
    else:
        with patch("run_scene.Experiment", snapshot):
            run(app, options, folder)
    record = json.loads(result.read_text())
    assert record["ended"] and record["steps"] > 0 and record["step_limit"] > 0, record
    assert record["task"] == task and record["robot"] == model and record["seed"] == seed
    layout = load_layout(task, seed, args.variant, args.eval_seed)
    assert record["instruction"] == instruction(task, layout, args.variant)
    assert record["layout_stable"], record
    assert not record["invalid"] and 0 <= record["score"] <= 100, record
    assert record["success"] or record["failed"]
    print("PASS", task, model, record["steps"], record["score"], record["layout_sha256"],
          record["support_samples"], record["support_history"], flush=True)
    return record, poses


def trial(task, model, seed):
    with tempfile.TemporaryDirectory(prefix="roborua-test-") as folder:
        try:
            print("TEST", task, model, seed, flush=True)
            return verify(task, model, seed, Path(folder))
        finally:
            for _ in range(3):
                app.update()
            omni.usd.get_context().close_stage()
            for _ in range(3):
                app.update()
            gc.collect()


def replay(task, model, original, poses):
    repeat, again = trial(task, model, args.seed)
    other, changed = trial(task, model, args.replay_seed)
    assert original["layout_sha256"] == repeat["layout_sha256"] != other["layout_sha256"]
    assert original["instruction"] == repeat["instruction"]
    assert poses and poses.keys() == again.keys()
    error = max(float(np.max(np.abs(poses[name] - again[name]))) for name in poses)
    assert error < 1e-5, error
    moved = poses.keys() != changed.keys() or any(
        not np.allclose(poses[name], changed[name], atol=1e-5) for name in poses)
    assert moved or original["instruction"] != other["instruction"]
    print("REPLAY", task, model, "max pose delta", error, "changed poses", moved,
          "changed instruction", original["instruction"] != other["instruction"], flush=True)


failed = []
try:
    for task in args.tasks or sorted(TASKS):
        if args.variant not in variants(task):
            continue
        for model in ([args.model] if args.model else ["fr3", "piper_x"]):
            try:
                record, poses = trial(task, model, args.seed)
                if args.replay_seed is not None:
                    replay(task, model, record, poses)
            except Exception:
                print("FAIL", task, model, flush=True)
                traceback.print_exc()
                failed.append((task, model))
finally:
    print("FAILURES", failed, flush=True)
    app.close(exit_code=int(bool(failed)))
sys.exit(int(bool(failed)))
