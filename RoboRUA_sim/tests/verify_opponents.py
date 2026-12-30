"""Headless PhysX regression: Panda demonstrations and two full, nine-piece games.

Run with Isaac Sim's Python. Tests drive only the main robot's motor targets.
The opponent, turns, invalid-sample checks and scores use the production Experiment.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT.parent / "SkyRUA")]

from experiment import Experiment, SettlingTrace
from opponent import TASKS, prepare_support
from seed_layout import build_stage, load_layout
from sky_motion import Piper
from skyrua.geometry import homogeneous, rot_z
from skyrua.real.franka.arm import Fr3


class Player:
    """IK motion fixture for the released chessboard. No object-state writes."""
    def __init__(self, state, model, arm_name, advance):
        self.advance = advance
        self.view, _, self.fingers, _ = state.arm_views[arm_name]
        self.indices = np.array([0], dtype=np.int32)
        self.franka = model == "fr3"
        if self.franka:
            self.chain = Fr3(homogeneous(rot_z(np.pi / 2), [0, -.46, .765]))
        else:
            side = "Left" if arm_name == "left_arm" else "Right"
            base = state.stage.GetPrimAtPath("/World/Robots/" + side)
            origin = [-.3 if side == "Left" else .3, -.45, .765]
            self.chain = Piper(base, homogeneous(rot_z(np.pi / 2), origin))
        self.axes = [self.view.shared_metatype.dof_names.index(key) for key in self.chain.names]
        self.targets = self.view.get_dof_position_targets().copy()
        self.home = self.targets[0, self.axes].copy()

    def drive(self, goal, opening, ticks):
        start = self.targets[0, self.axes].copy()
        width = self.targets[0, self.fingers].copy()
        gripper = np.array([opening, opening if self.franka else -opening])
        for k in range(ticks):
            fraction = (1 - np.cos((k + 1) * np.pi / ticks)) / 2
            self.targets[0, self.axes] = start + fraction * (goal - start)
            self.targets[0, self.fingers] = width + fraction * (gripper - width)
            self.view.set_dof_position_targets(self.targets, self.indices)
            self.advance(1)
        self.advance(14)

    def move(self, x, y, z, opening, ticks=78, tilt=0):
        start = self.targets[0, self.axes].copy()
        xyz = np.array([x, y, z])
        if self.franka:
            orientation = Rotation.from_euler("x", tilt).as_matrix() @ self.chain.tcp(self.home)[:3, :3]

            def residual(q):
                current = self.chain.tcp(q)
                angle = Rotation.from_matrix(current[:3, :3] @ orientation.T).as_rotvec()
                return np.r_[current[:3, 3] - xyz, .15 * angle, .0002 * (q - start)]

            goal = least_squares(residual, start, bounds=(self.chain.low, self.chain.high),
                                 max_nfev=70, gtol=1e-9).x
            assert np.linalg.norm(residual(goal)[:6]) < .002, xyz
        else:
            goal = self.chain.solve(homogeneous(np.diag([1., -1., -1.]), xyz), start)
        self.drive(goal, opening, ticks)

    def grip(self, opening):
        self.drive(self.targets[0, self.axes].copy(), opening, 42)

    def place(self, pickup, cell, turn):
        x, y = pickup[:2]
        dest_x = (cell % 3 - 1) * .074
        dest_y = (cell // 3 - 1) * .074 - .075
        if self.franka:
            # The middle pieces sit very close to the base. Tilt on approach
            # so the elbow stays within the actual FR3 joint limits.
            tilt = (0, -.22, -.45, -.22, 0)[turn]
            self.move(x, y, .88, .036, 168, tilt)
            if turn == 2:
                self.move(x, y, .774, .036, 120, -.26)
            else:
                self.move(x, y, .772, .036)
            self.grip(.011)
            self.move(x, y, .875, .011, 120 if turn == 2 else 78, tilt)
            self.move(dest_x, dest_y, .88, .011, 126)
            self.move(dest_x, dest_y, .798, .011, 72)
            self.grip(.035)
            self.move(dest_x, dest_y, .89, .035)
            self.drive(self.home, .04, 198)
        else:
            self.move(x, y, .855, .04, 168)
            self.move(x, y, .767, .04)
            self.grip(.014)
            self.move(x, y, .844, .014)
            self.move(dest_x, dest_y, .816, .014, 126)
            self.move(dest_x, dest_y, .791, .014, 72)
            self.grip(.043)
            self.move(dest_x, dest_y, .824, .043)
            self.drive(self.home, .048, 198)


def play_game(experiment, model, advance):
    env = experiment.rewards.env
    state = experiment.state
    for turn in range(5):
        advance(35)
        count, free = env.check_chessboard_state(0)
        assert count == 2 * turn and env.query_support_times[0] == turn, (turn, count, free)
        side = "left_arm"
        piece = turn
        if model == "piper_x":
            piece = (0, 1, 3, 2, 4)[turn]
            if turn in (2, 4):
                side = "right_arm"
        player = Player(state, model, side, advance)
        player.place(state.pose(f"player_piece{piece}")[0], free[0], turn)
        for _ in range(180):
            advance(10)
            if not experiment.opponent.moving and (turn == 4 or env.query_support_times[0] > turn):
                break
        else:
            raise AssertionError(f"No completed opponent move after turn {turn + 1}")
    assert env.check_chessboard_state(0) == (9, [])
    assert env.query_support_times == [4] and env.pending_support_check == [None]
    assert experiment.rewards.status["success"], experiment.rewards.status
    scores = {entry["score"] for entry in experiment.rewards.history}
    assert {10, 30, 50, 75, 100} <= scores, scores


def verify(task, model, folder, seed, eval_seed):
    import omni.physics.core
    from pxr import Usd, UsdUtils
    from isaac_state import IsaacState, prepare_stage

    layout = load_layout(task, seed=seed, eval_seed=eval_seed)
    stage = Usd.Stage.Open(str(build_stage(task, model, layout, folder)))
    prepare_support(stage, task)
    prepare_stage(stage, model)
    assert not stage.GetCompositionErrors()
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage)
    context = SimpleNamespace(get_stage=lambda: stage, get_stage_id=stage_id.ToLongInt)
    physics = omni.physics.core.get_physics_simulation_interface()
    experiment = None
    state = None
    tick = 0

    def advance(count):
        nonlocal tick
        for _ in range(count):
            physics.simulate(.004, tick * .004)
            tick += 1
            if experiment is not None and tick % 10 == 0:
                experiment.update()
                if experiment.opponent.unstable:
                    positions = {key: experiment.state.pose(key)[0].round(4).tolist()
                                 for key in experiment.state.objects
                                 if key.startswith(("aim", "mahjong", "opponent_piece", "player_piece"))}
                    raise AssertionError((experiment.support_history, positions))

    try:
        if not physics.initialize(stage_id.ToLongInt()):
            raise RuntimeError("PhysX could not initialize the test stage")
        advance(10)
        state = IsaacState(context, task, model, layout, monitor=False)
        trace = SettlingTrace(state)
        subscription = physics.subscribe_physics_on_step_events(
            on_update=trace.capture, pre_step=False, order=10)
        try:
            advance(500)
            if trace.error:
                raise trace.error
            stable = trace.check()
            assert stable, "Failed the native layout stability check"
        finally:
            subscription.unsubscribe()
            trace.layout = None
        result = folder / "result.json"
        experiment = Experiment(context, task, model, layout, seed, "standard", eval_seed, result,
                                settled_state=state, layout_stable=stable)
        if task == "play_tic_tac_toe":
            play_game(experiment, model, advance)
        else:
            env = experiment.rewards.env
            duration = len(env.traj["arm"][0]["position"])
            advance(duration + 20)
            assert experiment.opponent.steps == duration
            assert env.support_checked == [True] and not env.unstable
            assert env.query_support_times == [1] and not env.support_arm_action[0]
            assert not experiment.rewards.status["success"]
        experiment.finish()
        record = json.loads(result.read_text())
        assert record["ended"] and not record["invalid"]
        assert record["support_samples"] > 0 and record["steps"] > 0
        print("PASS", task, model, f"{eval_seed}/{seed}", record["support_samples"],
              "Panda samples,", record["steps"], "evaluation steps, score", record["score"], flush=True)
    finally:
        if experiment is not None:
            experiment.close()
        elif state is not None:
            state.close()
        physics.close()
        cache.Erase(stage_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASKS))
    parser.add_argument("--model", choices=["fr3", "piper_x"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-seed", type=int, choices=[0, 1, 2], default=2)
    options = parser.parse_args()
    del sys.argv[1:]
    from isaacsim import AppFramework

    app = AppFramework(argv=[
        "--no-window", "--ext-folder", os.environ["ISAAC_PATH"] + "/extscache",
        "--ext-folder", os.environ["ISAAC_PATH"] + "/exts", "--enable", "omni.physics.physx",
        "--enable", "omni.physx.tensors", "--/app/extensions/registryEnabled=false",
        "--/app/settings/persistent=false", "--/app/fastShutdown=false",
    ])
    failures = []
    try:
        for task in [options.task] if options.task else sorted(TASKS):
            for model in [options.model] if options.model else ["fr3", "piper_x"]:
                with TemporaryDirectory(prefix="roborua-opponents-") as folder:
                    try:
                        verify(task, model, Path(folder), options.seed, options.eval_seed)
                    except Exception:
                        failures.append((task, model))
                        traceback.print_exc()
    finally:
        print("FAILURES", failures, flush=True)
        app.close()
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
