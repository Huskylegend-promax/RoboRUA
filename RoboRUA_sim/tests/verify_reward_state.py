"""Replay sensor fixtures through isolated Isaac Sim stages and production IsaacState.

This tests the evaluator, not robot skill. Only temporary stages are used.
Rigid and articulation samples are set through PhysX and cloth and particles
through USD. Contact-dependent tasks measure actual collisions and support
forces after releasing the test objects at specified poses and velocities.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from seed_layout import TASKS, build_stage, load_layout, variants
from opponent import prepare_support

INDEX = np.array([0], dtype=np.int32)
CONTACT_TASKS = {"play_Xylophone", "align_blocks", "organize_table"}


def set_points(prim, attribute, positions):
    from pxr import Vt
    from isaac_state import world_transform
    inverse = np.linalg.inv(np.asarray(world_transform(prim)))
    local = positions @ inverse[:3, :3] + inverse[3, :3]
    attribute.Set(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))


def set_frame(state, sample):
    from pxr import UsdGeom
    from isaac_state import Body
    from utils.transformer import matrix_to_pose, pose_to_matrix

    # PhysX selected the lid as the root of this free articulation. Keep
    # the lower carton stationary while assigning the lid hinge angle.
    carton = None
    if "egg_holder" in state.articulations:
        carton = pose_to_matrix(state.link_pose("egg_holder", "E_body_5"))
    for label, body in state.objects.items():
        position, quat = sample.pose(label)
        pose = np.array([[*position, *quat[1:], quat[0]]], dtype=np.float32)
        if label in state.articulations:
            view = state.articulations[label]
            if not np.allclose(view.get_root_transforms(), pose, atol=1e-5):
                view.set_root_transforms(pose, INDEX)
            # Auxiliary toaster axes are unbounded. Apply the normalized
            # sensor sample only to joints referenced by native metadata.
            names = {entry.get("parent_joint") for entry in sample.metadata(label)["functional"].values()}
            limits = view.get_dof_limits()[0]
            joints = view.get_dof_positions().copy()
            for i, name in enumerate(view.shared_metatype.dof_names):
                if name in names:
                    low, high = limits[i]
                    joints[0, i] = low + sample.ratios[label] * (high - low)
            assert np.all(np.isfinite(joints)), label
            view.set_dof_positions(joints, INDEX)
        elif isinstance(body, Body):
            if not np.allclose(body.view.get_transforms(), pose, atol=1e-5):
                body.view.set_transforms(pose, INDEX)
        elif label in state.meshes:
            mesh, mapping = state.meshes[label]
            attr = UsdGeom.Mesh(mesh).GetPointsAttr()
            points = np.zeros((len(attr.Get()), 3))
            ids = [entry["id"] for entry in sample.metadata(label)["functional"].values() if "id" in entry]
            points[mapping[ids]] = sample.cloth[ids]
            set_points(mesh, attr, points)
        elif label in sample.fluid:
            particles = state.prims[label].GetChild("particles")
            attr = UsdGeom.PointInstancer(particles).GetPositionsAttr()
            points = np.resize(sample.fluid[label], (len(attr.Get()), 3))
            set_points(particles, attr, points)
    for arm, (view, _, fingers, span) in state.arm_views.items():
        if arm == "support_arm0":
            continue
        q = view.get_dof_positions().copy()
        distance = span * sample.aperture / 2
        q[0, fingers] = [distance, -distance if span == .1 else distance]
        view.set_dof_positions(q, INDEX)
        if state.placement_monitor:
            targets = view.get_dof_position_targets().copy()
            targets[0, fingers] = q[0, fingers]
            view.set_dof_position_targets(targets, INDEX)
    state.sim.update_articulations_kinematic()
    if carton is not None:
        current = pose_to_matrix(state.link_pose("egg_holder", "E_body_5"))
        root = pose_to_matrix(np.concatenate(state.pose("egg_holder")))
        pose = matrix_to_pose(carton @ np.linalg.inv(current) @ root)
        transform = np.array([[*pose[:3], *pose[4:], pose[3]]], dtype=np.float32)
        state.articulations["egg_holder"].set_root_transforms(transform, INDEX)
        state.sim.update_articulations_kinematic()


def contact_frames(task, state, sample):
    import omni.physics.core
    from native_reward_replay import UP, Y_UP, yaw
    physics = omni.physics.core.get_physics_simulation_interface()
    tick = 55

    def release(label, pos, quat=UP, velocity=(0., 0., 0.)):
        view = state.objects[label].view
        view.set_transforms(np.array([[*pos, *quat[1:], quat[0]]], np.float32), INDEX)
        view.set_velocities(np.array([[*velocity, 0., 0., 0.]], np.float32), INDEX)

    def advance():
        nonlocal tick
        if state.placement_monitor:
            state.placement_monitor.begin_action([0])
        for _ in range(10):
            if state.contact_monitor:
                state.contact_monitor.capture_pre_step()
            physics.simulate(.004, tick * .004)
            tick += 1
            state.post_physics_step_callback()
        if state.placement_monitor:
            state.placement_monitor.end_action()

    if task == "play_Xylophone":
        for i in range(8):
            center = sample.frames("xylophone", f"hit_{i}")[:, :3].mean(0)
            release("mallet", center + [0, 0, .031], Y_UP, (0, 0, -.8))
            yield advance()
            if i < 7:
                release("mallet", center + [0, 0, .09], Y_UP)
                yield advance()
    elif task == "align_blocks":
        for i in range(3):
            release(f"cube{i}", [-.08 + i * .08, 0, .7826])
        release("target", [0, -.045, .777], UP, (0, 1.5, 0))
        yield advance()
    elif task == "organize_table":
        for label, support, height in (("alarm", "drawer", .25), ("mouse", "mousemat", .024),
                                       ("keyboard", "frame", .018), ("garage", "cube_cushion", .106)):
            release(label, state.pose(support)[0] + [0, 0, height], yaw(-90) if label == "mouse" else UP)
            # Hold long enough to catch loss of resting contacts on sleeping bodies.
            for _ in range(12):
                yield advance()


def replay(task, model, variant, state, layout):
    from native_reward_replay import NativeRewards, Samples, samples
    sample = Samples(task, layout, model == "fr3")
    for label in state.objects:
        sample.set(label, *state.pose(label))
    rewards = NativeRewards(task, layout, state, variant)
    sample.layout = rewards.env.scene_manager.layout_manager
    if task in CONTACT_TASKS:
        frames = contact_frames(task, state, sample)
    else:
        frames = samples(task, sample, rewards.env)
        next(frames)
    set_frame(state, sample)
    failed = NativeRewards(task, layout, state, variant)
    assert failed.step(final=True)["failed"] and failed.status["score"] == 0, failed.status
    assert not rewards.history and rewards.status["steps"] == 0
    scores = {rewards.step()["score"]}
    partial = None
    if rewards.manager.score_meta[0]["mode"]:
        partial = NativeRewards(task, layout, state, variant)
        assert partial.step()["score"] == 0
    for _ in frames:
        if task not in CONTACT_TASKS:
            set_frame(state, sample)
        status = rewards.step()
        scores.add(status["score"])
        if partial is not None:
            assert partial.step()["score"] == status["score"]
            if 0 < status["score"] < 100:
                assert partial.finish()["failed"] and partial.status["score"] == status["score"]
                partial = None
        if status["ended"]:
            break
    if not rewards.finish()["success"]:
        pending = rewards.manager.check_list[0]
        for predicate in pending[0] if pending else []:
            if not rewards.manager.check_once(predicate, 0):
                print("UNSATISFIED", str(predicate)[:256], flush=True)
        print("JOINTS", {name: state.joints(name) for name in state.articulations}, flush=True)
        raise AssertionError(rewards.status)
    assert partial is None, scores
    json.dumps(rewards.history, allow_nan=False)
    print("PASS", task, model, variant, sorted(scores), flush=True)


def verify(task, model, variant, directory):
    import omni.physics.core
    from pxr import Usd, UsdUtils
    from isaac_state import IsaacState, prepare_stage

    layout = load_layout(task, variant=variant)
    stage = Usd.Stage.Open(str(build_stage(task, model, layout, directory)))
    prepare_stage(stage, model)
    prepare_support(stage, task)
    assert not stage.GetCompositionErrors()
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage)
    context = SimpleNamespace(get_stage=lambda: stage, get_stage_id=stage_id.ToLongInt)
    physics = omni.physics.core.get_physics_simulation_interface()
    state = None
    try:
        assert physics.initialize(stage_id.ToLongInt())
        for tick in range(55 if task in CONTACT_TASKS else 5):
            physics.simulate(.004, tick * .004)
        state = IsaacState(context, task, model, layout)
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            replay(task, model, variant, state, layout)
    finally:
        if state is not None:
            state.close()
            state.sim.invalidate()
        physics.close()
        cache.Erase(stage_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*")
    parser.add_argument("--model", choices=["fr3", "piper_x"])
    parser.add_argument("--variant", choices=["standard", "random"], default="standard")
    args = parser.parse_args()
    del sys.argv[1:]
    # The minimal framework needs Kit's editor metadata for particle prims.
    plugins = list(Path(sys.prefix).glob(
        "lib/python*/site-packages/isaacsim/extscache/omni.usd.core-*/bin/usd/omniKit/resources"))
    if plugins:
        paths = [str(plugins[0]), os.environ.get("PXR_PLUGINPATH_NAME", "")]
        os.environ["PXR_PLUGINPATH_NAME"] = os.pathsep.join(filter(None, paths))
    from isaacsim import AppFramework

    app = AppFramework(argv=[
        "--no-window", "--ext-folder", os.environ["ISAAC_PATH"] + "/extscache",
        "--ext-folder", os.environ["ISAAC_PATH"] + "/exts", "--enable", "omni.physics.physx",
        "--enable", "omni.physx.tensors", "--/app/extensions/registryEnabled=false",
        "--/app/settings/persistent=false", "--/app/fastShutdown=false",
    ])
    failures = []
    try:
        for task in args.tasks or sorted(TASKS):
            if args.variant not in variants(task):
                continue
            for model in [args.model] if args.model else ["fr3", "piper_x"]:
                with TemporaryDirectory(prefix="roborua-state-") as directory:
                    try:
                        print("TEST", task, model, args.variant, flush=True)
                        verify(task, model, args.variant, Path(directory))
                    except Exception:
                        failures.append((task, model))
                        traceback.print_exc()
                    finally:
                        gc.collect()
    finally:
        print("FAILURES", failures, flush=True)
        app.close()
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
