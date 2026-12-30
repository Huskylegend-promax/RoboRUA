"""Run local RoboRUA workcells or the matching Isaac Lab 3.1 reference task."""
import argparse
from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
sys.path.insert(0, str(ROOT / "third_party/SkyRUA"))
TASKS = {p.parent.name: json.loads(p.read_text()) for p in sorted(EXPERIMENTS.glob("*/task.json"))}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS, nargs="?")
    parser.add_argument("--list", action="store_true", help="List experiments and upstream Gym IDs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--robot", choices=["fr3", "piper_x"])
    mode.add_argument("--official", action="store_true", help="Run the registered Isaac Lab task with zero actions")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, help="Limit simulation steps after initialization")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--test-seed", type=int, help="Separate held-out sampling seed for --learn")
    parser.add_argument("--skyrua", action="store_true", help="Start the local authenticated SkyRUA board")
    parser.add_argument("--capture", type=Path, help="Save calibrated RGB-D arrays to this directory")
    parser.add_argument("--check", action="store_true", help="Exercise IK, joint tracking and wrench feedback")
    training = parser.add_mutually_exclusive_group()
    training.add_argument("--collect", action="store_true", help="Record source demonstrations for skill mining")
    training.add_argument("--skills", action="store_true", help="Display the active program library without starting Kit")
    training.add_argument("--batch", type=Path, help=argparse.SUPPRESS)
    training.add_argument("--learn", action="store_true", help="Learn, compare and consolidate a cube skill in simulation")
    training.add_argument("--evaluate", action="store_true", help="Compare a published skill with SkyRUA primitives")
    parser.add_argument("--trials", type=int, default=2, help="Number of layouts per split for learning or evaluation")
    parser.add_argument("--from-run", type=Path, help="Reuse the training partition of a prior run with --learn")
    args = parser.parse_args()
    if args.list:
        for name, cfg in TASKS.items():
            print(f"{name:20s} {cfg['official']:44s} {cfg['goal']}")
        sys.exit(0)
    if args.skills:
        from skyrua.skills import read_library

        print(json.dumps(read_library(args.robot or "fr3"), indent=2, ensure_ascii=False))
        sys.exit(0)
    if not args.task and not (args.learn or args.evaluate or args.collect):
        parser.error("select an experiment or use --list")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.test_seed is not None and (not args.learn or args.test_seed < 0):
        parser.error("--test-seed requires --learn and a nonnegative number")
    if args.from_run and not args.learn:
        parser.error("--from-run requires --learn")
    if args.learn or args.evaluate or args.collect or args.batch:
        if args.task and args.task not in {"lift_cube", "pick_and_place", "stack_cube"}:
            parser.error("skill experiments require lift_cube, pick_and_place or stack_cube")
        if args.learn and args.task:
            parser.error("use --learn without a single task to mine shared skills across all workcells")
        if args.official or args.skyrua or args.capture or args.check or args.steps is not None:
            parser.error("skill experiments own the simulated robot and episode length")
        if args.trials < (2 if args.learn else 1):
            parser.error("learning needs at least two layouts per split, evaluation at least one")
        args.headless = True
    if args.official and (args.skyrua or args.capture or args.check):
        parser.error("SkyRUA, capture and IK checks require a local robot")
    if args.steps is None and (args.check or (args.headless and not args.skyrua)):
        args.steps = 120
    return args


def official(args):
    assets = ROOT.parent / "IsaacLab31/cache/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3"
    if assets.is_dir():
        os.environ.setdefault("ISAACSIM_ASSET_ROOT", str(assets))
    import warp as wp

    wp.config.enable_backward = False
    from isaaclab_rl.entrypoints import run_zero_agent_cli

    task_id = TASKS[args.task]["official"]
    if args.task == "nist":
        from experiments.nist.play import run

        return run(task_id, args)
    options = ["--task", task_id, "--num_envs", "1"]
    if args.steps:
        options.extend(["--max_steps", str(args.steps)])
    if not args.headless:
        options.extend(["--viz", "kit"])
    if args.task in {"reach", "lift_cube", "stack_cube", "open_drawer"}:
        options.append("physics=isaacsim_physx")
    if args.task == "pick_and_place":
        # Dense SimReady contacts can exhaust this task's 15 line-search iterations.
        options.append("env.sim.physics.solver_cfg.ls_iterations=50")
    options.append(f"env.seed={args.seed}")
    return run_zero_agent_cli(options)


def capture(scene, target):
    import numpy as np

    target.mkdir(parents=True, exist_ok=True)
    for name, cam in scene.cameras.items():
        timestamp, rgb, depth, pose = cam.latest
        valid = np.isfinite(depth)
        if not valid.any() or rgb.max() == rgb.min():
            raise RuntimeError(f"Invalid RGB-D output on {name}")
        np.savez_compressed(target / f"{name}.npz", rgb=rgb, depth_m=depth, K=cam.k,
                            T_world_camera=pose, timestamp=timestamp)
        print(f"[RGB-D] {name} {rgb.shape} valid depth {valid.mean():.1%}")


def check_motion(scene, advance):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from skyrua.real.frames import rpy_of
    from roborua.sky_motion import plan

    paths = {}
    targets = {}
    for name, arm in scene.arms.items():
        joints, state, hand = arm.read()
        target = hand @ arm.tool
        target[2, 3] += 0.01
        path = plan(arm.chain, joints, state["gripper_mm"], {
            "primitive": "goto", "motion": "line",
            "xyz": target[:3, 3], "rpy_deg": rpy_of(target[:3, :3]), "speed_m_s": 0.06,
        })
        goal = arm.chain.tcp(path.joints[-1])
        residual = np.linalg.norm(goal[:3, 3] - target[:3, 3])
        rotation_error = Rotation.from_matrix(goal[:3, :3].T @ target[:3, :3]).magnitude()
        if residual > 5e-5 or rotation_error > np.deg2rad(0.05):
            raise RuntimeError(f"{name} IK failed tolerance")
        paths[name], targets[name] = path, target
        print(f"[IK] {name} residual {residual * 1e6:.3f} um, {np.degrees(rotation_error):.5f} deg")
    peak = dict.fromkeys(paths, 0.0)
    dt = scene.dt
    for i in range(1, int((max(path.duration for path in paths.values()) + 0.45) / dt) + 1):
        for name, path in paths.items():
            scene.arms[name].drive(path.point(i * dt))
        readings = advance()
        for name, (_, state, _) in readings.items():
            peak[name] = max(peak[name], float(np.linalg.norm(state["wrench"][:3])))
    for name, (_, state, _) in readings.items():
        error = np.linalg.norm(targets[name][:3, 3] - state["xyz"])
        print(f"[TRACK] {name} measured error {error * 1000:.4f} mm, peak force {peak[name]:.4f} N")
        if error > 0.001 or peak[name] < 1e-6:
            raise RuntimeError(f"{name} failed tracking or wrench check")


def local(args):
    import warp as wp

    wp.config.enable_backward = False
    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab_isaacsim.physics import PhysxCfg

    cameras = bool(args.skyrua or args.capture or args.batch)
    kit = {"enable_cameras": cameras, "visualizer": [] if args.headless else ["kit"]}
    cfg = SimulationCfg(device="cuda:0", dt=1 / 240, physics=PhysxCfg(solve_articulation_contact_last=True))
    with launch_simulation(cfg, kit), ExitStack() as cleanup:
        from roborua.sky_isaac import Scene, prepare_stage
        from roborua.workcell import Workcell

        task = importlib.import_module(f"experiments.{args.task}.task")
        params = TASKS[args.task]
        model = args.robot or "fr3"
        sim = SimulationContext(cfg)
        cleanup.callback(SimulationContext.clear_instance)
        cell = Workcell(sim.stage, model, args.seed)
        task.build(cell, params)
        prepare_stage(sim.stage, model)
        if sim.stage.GetCompositionErrors():
            raise RuntimeError(str(sim.stage.GetCompositionErrors()))
        sim.reset()
        if not args.headless:
            sim.set_camera_view([1.18, -0.92, 0.88], [0.33, 0, 0.17])
        scene = Scene(sim.stage, model, cameras)
        cleanup.callback(scene.close)
        cell.bind(scene.sim)
        scene.dt = cfg.dt
        if cameras:
            from isaaclab_isaacsim.renderers.isaac_rtx_renderer_utils import ensure_isaac_rtx_render_update

        def advance(render=None):
            if render is None:
                render = sim.get_physics_step_count() % 4 == 0
            sim.step(render=render)
            if cameras and render:
                ensure_isaac_rtx_render_update(force=True)
            readings = scene.sample(rendered=render)
            scene.metrics = task.measure(cell, params, readings)
            return readings

        for _ in range(24):
            advance()
        if cameras:
            for _ in range(240):
                if all(cam.latest is not None for cam in scene.cameras.values()):
                    break
                advance()
            else:
                raise RuntimeError("Missing RTX camera frames")
        if args.batch:
            from roborua.learning import experiment
            from roborua.rollout import Rollouts

            runner = Rollouts(scene, cell, params, advance, model, params["goal"])
            return experiment(runner, args, model)
        if args.check:
            check_motion(scene, advance)
        if args.capture:
            # Request a fresh render and matching wrist pose after the optional motion.
            scene.next_capture = 0
            for _ in range(4):
                advance()
                if scene.next_capture:
                    break
            capture(scene, args.capture)
        board = None
        if args.skyrua:
            from roborua.board import Board

            board = cleanup.enter_context(Board(scene, model, params["goal"], EXPERIMENTS / args.task))
        frame = 0
        stopping = False

        def stop(*_):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        while board and not board.ready and not stopping and sim.is_running():
            board.update(0.0, advance())
        if not stopping and sim.is_running():
            print(f"[RoboRUA] READY {args.task} {model} {sim.device} dt={cfg.dt:.8f}")
        while not stopping and sim.is_running() and (args.steps is None or frame < args.steps):
            readings = advance()
            frame += 1
            if board:
                board.update(frame * cfg.dt, readings)
        print("[RoboRUA] " + json.dumps({"steps": frame, **scene.metrics}, allow_nan=False))
    return 0


if __name__ == "__main__":
    options = parse_args()
    del sys.argv[1:]
    if options.learn or options.collect or options.evaluate:
        from roborua.learning import run_suite

        sys.exit(run_suite(options))
    sys.exit(official(options) if options.official else local(options))
