#!/usr/bin/env python3
"""Open one isolated RoboDojo layout, run physics, score locally and optionally serve SkyRUA."""
import argparse
import json
import os
from pathlib import Path
import secrets
import select
import signal
import sys
from tempfile import TemporaryDirectory
import traceback

from experiment import Experiment, SettlingTrace, interrupt_result, result_path
from seed_layout import TASKS, available_seeds, build_stage, load_layout

ROOT = Path(__file__).resolve().parents[1]
stopping = False


def request_stop(_signal, _frame):
    global stopping
    stopping = True


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", type=Path, help="Path to fr3.usda or piper_x.usda")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, default=0, help="Kit frame limit (default one headless frame)")
    parser.add_argument("--ready-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--progress-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--skyrua", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--wait-for-board", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--auto-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--seed", default="0", help="Native layout ID, or random")
    parser.add_argument("--variant", choices=["standard", "random"], default="standard")
    parser.add_argument("--eval-seed", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--result", type=Path, help="Experiment JSON destination")
    args = parser.parse_args()
    args.stage = args.stage.resolve()
    args.task, args.model = args.stage.parent.name, args.stage.stem
    if not args.stage.is_file() or args.task not in TASKS or args.model not in ("fr3", "piper_x"):
        parser.error(f"Unknown RoboRUA scene: {args.stage}")
    if args.steps < 0:
        parser.error("--steps must be non-negative")
    if args.auto_dir is not None:
        if not (args.skyrua and args.wait_for_board and args.ready_fd is not None):
            parser.error("--auto-dir requires --skyrua, --wait-for-board and --ready-fd")
        args.auto_dir = args.auto_dir.resolve()
        if not (args.auto_dir / "control.json").is_file():
            parser.error("Automatic experiment control.json is missing")
    try:
        seeds = available_seeds(args.task, args.variant, args.eval_seed)
        args.seed = secrets.choice(seeds) if args.seed == "random" else int(args.seed)
        if args.seed not in seeds:
            parser.error(f"Available layout IDs: {seeds[0]}..{seeds[-1]}")
    except ValueError as exc:
        parser.error(str(exc))
    if not args.result:
        state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
        args.result = result_path(state / "roborua-sim/results", args.task, args.model)
    if args.result.exists():
        parser.error(f"Result already exists: {args.result}")
    return args


def open_scene(app, context, stage, task, model, headless):
    import carb
    from opponent import prepare_support
    from isaac_state import prepare_stage

    settings = carb.settings.get_settings()
    if task in ("pour_by_language", "pour_liquid_into_cup", "fold_clothes"):
        settings.set_bool("/physics/updateToUsd", True)
        settings.set_bool("/physics/updateParticlesToUsd", True)
    if not context.open_stage(str(stage)):
        raise RuntimeError(f"Could not load {stage}")
    scene = context.get_stage()
    if not scene or Path(scene.GetRootLayer().realPath).resolve() != stage:
        raise RuntimeError(f"Isaac Sim could not open {stage}")
    prepare_support(scene, task)
    prepare_stage(scene, model)
    if scene.GetCompositionErrors():
        raise RuntimeError(f"Unresolved scene dependencies: {scene.GetCompositionErrors()}")
    if not headless:
        from omni.kit.viewport.utility import get_active_viewport
        viewport = get_active_viewport()
        if viewport and scene.GetPrimAtPath("/World/Cameras/Overview"):
            viewport.camera_path = "/World/Cameras/Overview"
    for _ in range(4):
        app.update()
    return scene


def settle(app, state, bridge, timeline):
    import omni.physics.core

    trace = SettlingTrace(state)
    phys = omni.physics.core.get_physics_simulation_interface()
    subscription = phys.subscribe_physics_on_step_events(on_update=trace.capture, pre_step=False, order=10)
    try:
        # EvalEnv.setup_scene checks 300 physics ticks and then warms up the
        # observation stream for another 200 before initializing the scorer.
        while trace.ticks < 500:
            if stopping or not app.is_running() or timeline.is_stopped():
                return None
            app.update()
            if trace.error:
                raise trace.error
            if bridge:
                bridge.sample()
        if bridge and any(camera.latest is None for camera in bridge.cameras.values()):
            raise RuntimeError("Isaac Sim did not produce the required RGB-D images")
        return trace.check()
    finally:
        subscription.unsubscribe()
        trace.layout = None


def notify_ready(fd, server):
    if fd is not None:
        try:
            os.write(fd, str(server.server_port).encode() if server else b"1")
        finally:
            os.close(fd)


def run(app, args, folder):
    import omni.timeline
    import omni.usd
    from isaac_state import IsaacState
    if args.skyrua:
        from sky_isaac import Scene
        from sky_service import serve

    context = omni.usd.get_context()
    timeline = omni.timeline.get_timeline_interface()
    layout = load_layout(args.task, args.seed, args.variant, args.eval_seed)
    stage = build_stage(args.task, args.model, layout, folder)
    scene = open_scene(app, context, stage, args.task, args.model, args.headless)
    bridge = server = experiment = state = None
    try:
        timeline.play()
        for _ in range(3):
            app.update()
        if args.skyrua:
            bridge = Scene(context, args.model)
        state = IsaacState(context, args.task, args.model, layout, monitor=False)
        stable = settle(app, state, bridge, timeline)
        if stable is None:
            return

        def start_experiment(experiment_type=Experiment):
            nonlocal experiment
            experiment = experiment_type(context, args.task, args.model, layout, args.seed,
                                         args.variant, args.eval_seed, args.result,
                                         settled_state=state, layout_stable=stable)
            print(f"[RoboRUA] {experiment.rewards.instruction}", flush=True)
            print(f"[RoboRUA] Result: {args.result}", flush=True)
            return experiment

        ready_fd = args.ready_fd
        if bridge:
            automatic = getattr(args, "auto_dir", None) is not None
            server = serve(bridge, os.environ.pop("ROBORUA_SERVICE_TOKEN"), automatic=automatic)
            if automatic:
                from auto_clock import run_automatic

                def alive():
                    return not stopping and app.is_running() and context.get_stage() == scene and not timeline.is_stopped()

                return run_automatic(args, server, timeline, start_experiment, alive)
            if getattr(args, "wait_for_board", False):
                # Board bootstrap must not consume the demonstration or action budget.
                timeline.pause()
                os.write(ready_fd, str(server.server_port).encode())
                while not select.select([0], [], [], 0)[0]:
                    if stopping or not app.is_running() or timeline.is_stopped():
                        return
                    app.update()
                    server.service.update(timeline.get_current_time(), False)
                if os.read(0, 1) != b"1":
                    return
                timeline.play()
        start_experiment()
        limit = args.steps or (1 if args.headless else 0)
        frame = 0
        while not stopping and app.is_running():
            app.update()
            frame += 1
            if context.get_stage() != scene or timeline.is_stopped():
                break
            experiment.update()
            if server:
                if select.select([0], [], [], 0)[0] and not os.read(0, 1):
                    break
                server.service.update(timeline.get_current_time(), timeline.is_playing())
            if frame == 1:
                print(f"[RoboRUA] READY {args.task} {args.model} {args.variant} {args.eval_seed}/{args.seed}", flush=True)
                notify_ready(ready_fd, None if getattr(args, "wait_for_board", False) else server)
            if frame == limit:
                break
        experiment.finish()
    finally:
        if experiment:
            experiment.close()
        elif state:
            state.close()
        if server:
            server.service.closed.set()
            server.shutdown()
            server.server_close()
        if bridge and app.is_running():
            bridge.close()
        if app.is_running():
            timeline.stop()


def prepare_assets(args):
    from seed_layout import ensure_assets
    progress_fd = args.progress_fd
    if progress_fd is None and not getattr(args, "auto_dir", None):
        progress_fd = args.ready_fd

    def notify(phase, message):
        print(f"[RoboRUA] {message}", flush=True)
        if progress_fd is not None:
            event = json.dumps(dict(phase=phase, message=message)) + "\n"
            os.write(progress_fd, event.encode())

    def progress(done, total):
        if done < total:
            notify("loading", f"正在获取原生资产  {done / 1e6:.1f} / {total / 1e6:.1f} MB")
        else:
            notify("loading", "正在启动 Isaac Sim…")

    layout = load_layout(args.task, args.seed, args.variant, args.eval_seed)
    try:
        ensure_assets(args.task, layout, cancelled=lambda: stopping, progress=progress)
    except InterruptedError:
        if not stopping:
            raise
    except Exception:
        notify("error", "原生资产加载失败，请检查网络及运行日志")
        raise


def main():
    args = parse_args()
    del sys.argv[1:]
    if args.skyrua:
        # The board, batch runner or validation worker owns the activity lock.
        return simulate(args)
    sys.path.insert(0, str(ROOT))
    from evolution.store import occupancy
    with occupancy(False):
        return simulate(args)


def simulate(args):
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    prepare_assets(args)
    if stopping:
        return 0
    if args.skyrua:
        sys.path.insert(0, str(ROOT.parent / "SkyRUA"))
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless, "renderer": "RayTracedLighting",
                         "width": 1280, "height": 720})
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    exit_code = 0
    try:
        with TemporaryDirectory(prefix=f"roborua-{args.task}-") as folder:
            run(app, args, Path(folder))
    except Exception as exc:
        traceback.print_exc()
        interrupt_result(args.result, str(exc))
        exit_code = 1
    finally:
        app.close(exit_code=exit_code)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
