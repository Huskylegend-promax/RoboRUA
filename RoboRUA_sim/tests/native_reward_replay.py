"""Offline predicate tests with synthetic sensor samples at observation boundaries.

Run with IsaacSim63/bin/python -B tests/native_reward_replay.py [task ...].
Add --all-layouts to verify registration, instructions and initial scoring
on every released evaluation layout instead of replaying success fixtures.
No simulation, robot commands or precomputed rewards are used. The success
fixtures deliberately supply individual measurements, including joint edges,
contact traces and particle motion. They test scoring, not physical reachability.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from native_rewards import KINDS, NativeRewards, _task_class
from seed_layout import TASKS, available_seeds, instruction, load_layout, native_name, variants
from env.scene_manager.contact_monitor import ContactMonitor
from env.scene_manager.placement_monitor import PlacementContactMonitor
from utils.transformer import matrix_to_pose, pose_to_matrix

UP = np.array([1., 0., 0., 0.])
Y_UP = np.array([2**-0.5, 2**-0.5, 0., 0.])


def yaw(degrees):
    return Rotation.from_euler("z", degrees, degrees=True).as_quat()[[3, 0, 1, 2]]


class Samples:
    def __init__(self, task, layout, single):
        self.arms = ["left_arm"] if single else ["left_arm", "right_arm"]
        if task in ("play_tic_tac_toe", "make_kong", "imitate_sorting_sequence"):
            self.arms.append("support_arm0")
        self.hand = {name: np.r_[0., 0., 1., UP] for name in self.arms}
        self.aperture = 1.
        self.records = {}
        self.positions, self.rotations = {}, {}
        self.ratios, self.fluid = {}, {}
        self.contact_monitor = self.placement_monitor = None
        for kind in KINDS:
            for category, items in layout.get(kind, {}).items():
                for index, item in enumerate(items):
                    label = item.get("label") or f"clutter_{category}_{index}"
                    self.records[label] = item
                    self.set(label, item["default_pos"], item["default_ori"])
                    if kind == "Articulation":
                        self.ratios[label] = 1. if label.startswith("button") else 0.
                    if kind == "Fluid":
                        self.fluid[label] = np.tile(self.positions[label], (40, 1))
        if task == "organize_table":
            self.placement_monitor = PlacementContactMonitor(1, {
                "mouse": "mousemat", "keyboard": "table", "garage": "cube_cushion", "alarm": "drawer"})
        if task in ("play_Xylophone", "align_blocks"):
            labels = ("mallet", "xylophone") if task == "play_Xylophone" else ("target", "cube0", "cube1", "cube2")
            self.contact_monitor = ContactMonitor(1, labels)
            self.contact_monitor._env_ready = [True]
        if task == "fold_clothes":
            self.cloth = np.zeros((20000, 3))

    def set(self, name, pos, quat=UP):
        self.positions[name] = np.array(pos, dtype=float)
        self.rotations[name] = np.array(quat, dtype=float)

    def pose(self, name):
        return self.positions[name], self.rotations[name]

    def arm_pose(self, name):
        return self.hand[name]

    def gripper(self, name):
        return self.aperture

    def particles(self, name):
        return self.fluid[name]

    def garment(self, name):
        return self.cloth

    def joints(self, name):
        # Values are normalized samples of the named revolute/prismatic sensors.
        return {joint: dict(position=self.ratios[name], lower=0., upper=1.) for joint in (
            "PrismaticJoint_orangeswitch_up", "joint_0", "joint_1", "RevoluteJoint_computer_9_up",
            "RevoluteJoint_4compartmenteggcartons_up")}

    def link_pose(self, label, link):
        return np.concatenate(self.pose(label))

    def metadata(self, name, role="passive"):
        return self.layout.get_instance_metadata(0, name).get(role, {})

    def frames(self, name, tag, role="passive"):
        return np.asarray(self.layout.get_functional_points(
            tag, role, self.layout.get_instance_metadata(0, name), obj_name=name, env_idx=0))

    def support(self, name, tag):
        points, _ = self.layout.get_support_points(
            tag, "passive", self.layout.get_instance_metadata(0, name), obj_name=name, env_idx=0)
        return np.asarray(points[0][:3])

    def attach(self, item, point, support, target, index=0):
        local = self.metadata(item, "active")["functional"][point]["frame"][0]
        slot = self.frames(support, target)[index]
        pose = matrix_to_pose(pose_to_matrix(slot) @ np.linalg.inv(pose_to_matrix(local)))
        self.set(item, pose[:3], pose[3:])

    def bounds(self, name):
        verts = self.layout.get_instance_bbox_vertices(name, 0)
        rot = Rotation.from_quat(self.rotations[name][[1, 2, 3, 0]])
        world = rot.apply(verts) + self.positions[name]
        return world.min(axis=0), world.max(axis=0)

    def inside(self, item, container, gap=.008, offset=(0., 0.)):
        low, high = self.bounds(container)
        center = (low + high) / 2
        self.set(item, (0, 0, 0))
        center[:2] += offset
        center[2] = low[2] - self.bounds(item)[0][2] + gap
        self.set(item, center)

    def press(self, label):
        self.ratios[label] = .1
        yield
        self.ratios[label] = 1.
        yield


def samples(task, state, env):
    """Supply complete sensor windows starting with the original layout."""
    p = state.positions
    q = state.rotations
    records = state.records
    if task == "fold_clothes":
        tags = state.metadata("target")["functional"]
        for i, side in enumerate(("left", "right")):
            for part, y in (("shoulder", .2), ("chest", 0), ("sleeve", -.3), ("hem", -.2)):
                state.cloth[tags[f"{side}_{part}"]["id"]] = (.2 * i, y, .8)
    yield
    if task in ("stack_blocks", "stack_blocks_by_language", "stack_bowls"):
        base = "bowl" if task == "stack_bowls" else "block_"
        start = p[base + "0"]
        for i in (1, 2):
            state.set(base + str(i), start + [0, 0, .035 * i])
            yield
    elif task == "push_T":
        state.set("t", [*p["target_t"][:2], p["t"][2]], q["target_t"])
    elif task == "swap_T":
        p["t0"], p["t1"] = p["t1"], p["t0"]
        q["t0"], q["t1"] = q["t1"], q["t0"]
    elif task == "general_pickup":
        p["target"][2] += .11
    elif task == "match_and_pick_from_conveyor":
        p["target1"][2] += .11
    elif task == "insert_key":
        p["key"][2] += .08
        yield
        angle = Rotation.from_quat(q["slot"][[1, 2, 3, 0]]) * Rotation.from_euler("z", -60, degrees=True)
        state.set("key", p["slot"] + [0, 0, .022], angle.as_quat()[[3, 0, 1, 2]])
    elif task == "insert_tubes":
        for i in range(3):
            state.set(f"tube{i}", p["slot"] + [.05*(i-1), 0, -.023], Y_UP)
            yield
    elif task == "plug_in_charger":
        state.set("charger", p["socket"] + [0, 0, .018], Y_UP)
    elif task == "fasten_screws":
        for i in range(3):
            state.set(f"nut{i}", p[f"bolt{i}"] + [0, 0, .005])
            yield
    elif task == "deposit_coin":
        p["coin0"][2] += .1
        yield
        state.set("coin0", p["piggy_bank"] + [0, 0, .027])
    elif task == "arrange_largest_number":
        digits = (name for name in p if name.startswith("digit_"))
        for i, label in enumerate(sorted(digits, key=lambda s: records[s]["category_idx"] % 10, reverse=True)):
            state.set(label, p[f"mat_{i}"] + [0, 0, .01])
            yield
    elif task == "sort_nesting_dolls_by_size":
        dolls = sorted((name for name in p if name.startswith("doll")),
                       key=lambda s: records[s]["category_idx"] % 5, reverse=True)
        for i, label in enumerate(dolls):
            state.set(label, [-.3 + i * .15, -.04, p[label][2]])
            yield
    elif task == "solve_equation":
        mats = [[name for name in p if name.startswith("mat")]]
        tiles = [[name for name in p if name.startswith("t")]]
        missing = env.find_missing_list(mats, tiles)[0]
        state.set(missing["missing_list"][0], p[missing["missing_mat"]] + [0, 0, .01])
    elif task in ("classify_objects", "classify_objects_by_language"):
        for i in range(3):
            for label in p:
                if label.startswith(f"cat{i}"):
                    state.set(label, p[f"basket{i}"] + [.035*(int(label[-1])-1), 0, .005])
            yield
    elif task == "put_bottles_into_dustbin":
        for i in range(4):
            state.inside(f"bottle{i}", "dustbin", offset=((i%2-.5)*.08, (i//2-.5)*.08))
            yield
    elif task == "pick_from_conveyor_by_image":
        p["basket"][2] += .25
        yield
        state.inside("target", "basket")
    elif task == "pour_balls_into_vase":
        for i in range(7):
            state.set(f"sphere_{i}", p["vase"] + [0, 0, .015*i])
            yield
    elif task == "pour_liquid_into_cup":
        cavity = state.metadata("cup")["functional"]["fluid_cavity"]
        top, bottom = cavity["opening_z"], cavity["floor_z"]
        state.fluid["wine"][:] = p["cup"] + [0, 0, top + .01]
        yield
        state.fluid["wine"][:] = p["cup"] + [0, 0, (top + bottom) / 2]
        for _ in range(11):
            yield
    elif task == "pour_by_language":
        for i in range(3):
            low, high = state.bounds(f"bowl_{i}")
            state.fluid[f"wine_{i}"][:] = (low + high) / 2
            yield
    elif task == "make_toast":
        for i in range(2):
            slot = state.frames("toaster", f"toast_slot{i+1}")[:, :3].mean(0)
            state.set(f"bread_{i}", slot + [0, 0, .05], Y_UP)
            yield
        state.ratios["toaster"] = .96
    elif task == "fill_egg_holder":
        center = state.frames("egg_holder", "egg_placement_bbox")[:, :3].mean(0)
        for i in range(4):
            state.set(f"target{i}", center + [(i%2-.5)*.04, (i//2-.5)*.045, 0])
            yield
        state.ratios["egg_holder"] = .96
    elif task == "fill_pen_holder":
        for i in range(4):
            state.set(f"target{i}", p["pen_holder"] + [(i%2-.5)*.022, (i//2-.5)*.022, .08])
            yield
    elif task == "pack_objects_into_box":
        state.set("box", p["box"], yaw(-90))
        for i, name in enumerate(("car", "hammer", "electric_toothbrush", "shoe")):
            quat = UP
            if name != "shoe":
                frame = state.metadata(name, "active")["functional"]["checkpoint"]["frame"][0]
                quat = matrix_to_pose(pose_to_matrix([0, 0, 0, *yaw(180)]) @ np.linalg.inv(pose_to_matrix(frame)))[3:]
            state.set(name, p["box"] + [0, .03*(i-1.5), .04], quat)
            yield
    elif task == "hang_mugs":
        for i in range(3):
            state.attach(f"mug{i}", "handle", "cup_holder", "handle_support_point", i)
            yield
            yield
    elif task == "store_tools_in_toolbox":
        for name in ("pliers", "hammer", "tape_measure", "wrench"):
            state.attach(name, "center", "toolbox", name + "_slot")
            yield
    elif task == "store_laptop_and_headphones":
        state.attach("headset", "headband_bridge", "stand", "support_cradle")
        yield
        state.ratios["laptop"] = .96
        state.set("laptop", p["vertical_laptop_storage_rack"], Y_UP)
    elif task == "align_blocks":
        for i in range(3):
            label = f"cube{i}"
            state.set(label, [-.08+i*.08, 0, p[label][2]])
            state.contact_monitor._contacted_pairs[0].add(frozenset((label, "target")))
            yield
    elif task == "sweep_blocks":
        c = state.support("broom_shovel", "broom_shovel/0")
        targets = [name for name in p if name.startswith(("cube_", "target_"))]
        for i, name in enumerate(targets):
            state.set(name, c + [(i%3-1)*.022, (i//3-.5)*.022, .01])
            yield
    elif task == "play_stacking_toy":
        for pole, ids in enumerate(((0, 1, 2, 3), (4, 5, 6), (7, 8), (9,))):
            center = state.support("stack_base", f"pole/{pole}")
            for j, i in enumerate(ids):
                state.set(f"block{i}", [*center[:2], p["stack_base"][2] + .01 + .014*j])
            yield
    elif task == "press_by_number":
        for i in range(2):
            for _ in range(records[f"num{i}"]["category_idx"]):
                yield from state.press(f"button{i}")
            yield from state.press("button2")
    elif task == "swap_blocks":
        a, b = (records["target" + str(i)]["relative_plane"] for i in range(2))
        empty = next(label for label in ("mat0", "mat1", "mat2") if label not in (a, b))
        for item, dest in (("target0", empty), ("target1", a), ("target0", b)):
            p[item][2] += .06
            yield
            state.set(item, p[dest] + [0, 0, .015])
            yield
            yield from state.press("button0")
    elif task == "cover_blocks":
        colors = sorted(("red", "green", "blue"), key=lambda name: p[name][0])
        starts = [p[f"cup{i}"].copy() for i in range(3)]
        for i, label in enumerate(colors):
            p[f"cup{i}"][:2] = p[label][:2]
            yield
        for label in ("red", "green", "blue"):
            i = colors.index(label)
            p[f"cup{i}"] = starts[i]
            yield
    elif task == "play_tic_tac_toe":
        for i in range(9):
            cell = state.support("checkerboard", f"cell/{i}")
            name = ("opponent_piece" if i % 2 else "player_piece") + str(i // 2)
            state.set(name, [*cell[:2], p["checkerboard"][2] + .016])
            yield
    elif task == "make_kong":
        for row in env.kong:
            q[row[0]] = UP
        q["mahjong9_0"] = np.array([0, 2**-.5, 2**-.5, 0])
        yield
        state.set("mahjong9_0", [.319, -.15, .79], Y_UP)
    elif task == "imitate_sorting_sequence":
        for i in range(5):
            state.set(f"aim{i}", p["basket1"] + [(i-2)*.035, 0, .015])
        for i, label in enumerate(env.target_label):
            state.set(label[0], p["basket0"] + [(i-2)*.035, 0, .015])
            yield
    elif task == "build_tower":
        for i, x, z in ((1, -.12, .80), (5, .12, .80), (0, 0, .85)):
            state.set(f"block{i}", [x, -.05, z])
        yield
        yield
        for i, x, z in ((2, -.1, .9), (6, .1, .9), (7, 0, .95)):
            state.set(f"block{i}", [x, -.05, z])
        yield
        yield
        state.set("block3", [0, -.05, .98])
        state.set("block4", [0, -.05, 1.01], Y_UP)
    elif task == "fold_clothes":
        state.aperture = 0.
        yield
        for side, other in (("left", "right"), ("right", "left")):
            state.cloth[tags[f"{side}_sleeve"]["id"]] = state.cloth[tags[f"{other}_chest"]["id"]]
        state.aperture = 1.
        yield
        state.aperture = 0.
        yield
        for side in ("left", "right"):
            state.cloth[tags[f"{side}_hem"]["id"]] = state.cloth[tags[f"{side}_shoulder"]["id"]]
        state.aperture = 1.
    elif task == "organize_table":
        for item, on, height, z in (("mouse", "mousemat", .022, .004), ("keyboard", "frame", .013, 0.),
                                     ("garage", "cube_cushion", .09, 0.), ("alarm", "drawer", .25, .21)):
            state.set(item, p[on] + [0, 0, height], yaw(-90) if item == "mouse" else UP)
            state.placement_monitor._support_points[0][item] = [p[on] + [0, 0, z]]
            yield
            yield
    elif task == "play_Xylophone":
        contacts = state.contact_monitor
        for i in range(8):
            center = state.frames("xylophone", f"hit_{i}")[:, :3].mean(0)
            head = state.metadata("mallet", "active")["functional"]["beat"]["frame"]
            state.set("mallet", center + [0, 0, .013] - np.mean(head, axis=0)[:3])
            contacts._step += 2
            contacts._sampled_step = contacts._step
            contacts._samples[0].append(dict(
                pair=frozenset(("mallet", "xylophone")), step=contacts.current_step,
                positions=center[None, :], forces=np.array([3.]), prev_positions=np.empty((0, 3)),
                prev_forces=np.empty(0), states={"mallet": dict(
                    pos=p["mallet"].copy(), quat=UP, lin=[0, 0, -.5], ang=np.zeros(3), com_local=np.zeros(3))}))
            yield
            p["mallet"][2] += .04
            yield
    else:
        raise ValueError(task)
    yield


def new_replay(task, layout, variant, single, seed=0, eval_seed=2):
    state = Samples(task, layout, single)
    wrapper = NativeRewards(task, layout, state, variant=variant, seed=seed, eval_seed=eval_seed)
    env = wrapper.env
    state.layout = env.scene_manager.layout_manager
    if state.placement_monitor:
        state.placement_monitor.scene_manager = env.scene_manager
        state.placement_monitor.reset()
    assert not wrapper.history and not wrapper.status["completed"]
    assert not any(wrapper.status["queries"]) and not any(wrapper.status["triggers"])
    return wrapper, state


def check_failure(task, layout, variant, single):
    """Reject interrupted trials and specific wrong actions or timing violations."""
    episode, state = new_replay(task, layout, variant, single)
    frames = samples(task, state, episode.env)
    next(frames)
    assert episode.step()["score"] == 0
    if task in ("general_pickup", "match_and_pick_from_conveyor"):
        target = "target" if task == "general_pickup" else "target1"
        wrong = next(name for name in episode.manager.func_parser.pre_state[0] if name != target)
        state.positions[wrong][2] += .08
        assert episode.step()["failed"]
        state.positions[wrong][2] -= .08
        state.positions[target][2] += .12
        assert episode.step()["failed"]
    elif task == "press_by_number":
        for _ in range(3):
            for _ in state.press("button2"):
                episode.step()
        assert episode.status["failed"] and episode.status["queries"][2] == 3
    elif task == "play_Xylophone":
        next(frames)
        # Same 3 N contact and valid mallet position, but too slow to count.
        state.contact_monitor._samples[0][-1]["states"]["mallet"]["lin"][2] = -.02
        assert not episode.step()["completed"]
    elif task == "pour_liquid_into_cup":
        for _ in range(8):
            next(frames)
            assert not episode.step()["ended"]
    elif task == "pour_by_language":
        low, high = state.bounds("bowl_1")
        state.fluid["wine_1"][:] = (low + high) / 2
        assert episode.step()["failed"]
    elif "support_arm0" in state.arms:
        state.hand["support_arm0"][0] += .4
        state.hand["left_arm" if single else "right_arm"][0] += .4
        assert episode.step()["failed"]
    elif task == "align_blocks":
        state.positions["cube1"][2] += .01
        assert episode.step()["failed"]
    assert episode.finish()["failed"] and episode.status["score"] == 0
    json.dumps(episode.history, allow_nan=False)


def check_terminal_calls(task, layout, variant, single):
    episode, _ = new_replay(task, layout, variant, single)
    episode.steps = episode.env.step_lim - 1
    phases = []
    get_reward = episode.manager.get_reward

    def observe(**kwargs):
        phases.append(kwargs["final_check"])
        return get_reward(**kwargs)

    with patch.object(episode.manager, "get_reward", side_effect=observe):
        assert episode.step(after_action=lambda: phases.append("support"))["failed"]
        assert episode.finish()["steps"] == episode.env.step_lim
    assert phases == ["support", False, True], phases

    episode, _ = new_replay(task, layout, variant, single)
    with patch.object(episode.manager, "get_reward", wraps=episode.manager.get_reward) as method:
        result = episode.step(after_action=lambda: episode.env.mark_env_unstable(0))
        assert result["invalid"] and not result["failed"] and result["score"] is None
        method.assert_not_called()


def check_task(task, variant="standard", single=False):
    layout = load_layout(task, variant=variant)
    wrapper, state = new_replay(task, layout, variant, single)
    env = wrapper.env
    assert wrapper.instruction == instruction(task, layout, variant)
    # A second fresh task calls RoboDojo directly, without the wrapper's step,
    # terminal, progress and score projection logic.
    config = SimpleNamespace(layout=layout, seed=0, eval_seed=2)
    raw = _task_class(native_name(task, variant))(config, state)
    rm = raw.reward_manager
    rm.initialize(raw)
    rm.init_state()
    raw.run_reward()
    if hasattr(raw, "get_score"):
        raw.get_score()
    seen = set()
    partial = None
    for _ in samples(task, state, env):
        result = wrapper.step()
        rm.step([0])
        if state.placement_monitor:
            state.placement_monitor.snapshot_positions([0], rm.func_parser)
        success = rm.get_reward(final_check=False)[0] > 1 - 1e-3
        score = 100.0 if success else rm.get_score(reward_lst=[0.0])[0]
        assert result["score"] == score and result["success"] == success, (result, score, success)
        seen.add(result["score"])
        if 0 < score < 100 and partial is None:
            partial = (wrapper.steps, score)
        if result["ended"]:
            break
    if not result["success"]:
        print("PENDING", task, result, flush=True)
        for rule in (rm.check_list[0] or [[]])[0]:
            if not rm.check_once(rule, 0):
                print("FAILED CHECK", str(rule)[:320])
        raise AssertionError(f"{task} replay incomplete")
    assert wrapper.finish()["score"] == 100 and wrapper.status["completed"]
    json.dumps(wrapper.history, allow_nan=False)
    assert not rm.score_meta[0]["mode"] or partial, (task, seen)
    if partial:
        end_at, expected = partial
        stopped, state = new_replay(task, layout, variant, single)
        frames = samples(task, state, stopped.env)
        for _ in range(end_at):
            next(frames)
            stopped.step()
        assert stopped.finish()["failed"] and stopped.status["score"] == expected
        assert stopped.status["completed"] and stopped.history[-1] == stopped.status
    check_failure(task, layout, variant, single)
    if task == "insert_key":
        check_terminal_calls(task, layout, variant, single)
    fresh = NativeRewards(task, layout, Samples(task, layout, single), variant=variant)
    assert not fresh.history and not fresh.status["completed"] and not any(fresh.status["queries"])
    assert fresh.finish()["failed"] and fresh.status["score"] == 0 and fresh.steps == 0
    return sorted(seen)


def check_layouts(tasks, eval_seeds):
    """Exercise both arm adapters in alternation across the complete layout bank."""
    passed = 0
    for task in tasks:
        for variant in variants(task):
            for eval_seed in eval_seeds:
                seeds = available_seeds(task, variant, eval_seed)
                for seed in seeds:
                    layout = load_layout(task, seed, variant, eval_seed)
                    key = (task, variant, eval_seed, seed)
                    episode, state = new_replay(task, layout, variant, seed % 2 == 0, seed, eval_seed)
                    assert episode.instruction == instruction(task, layout, variant), key
                    assert episode.status["steps"] == 0 and episode.status["score"] == 0, key
                    # A layout records the garment's root, not its mesh vertices.
                    # The real cloth shape is covered by verify_reward_state.py.
                    if task != "fold_clothes":
                        result = episode.step()
                        assert not result["ended"] and result["score"] == 0, (key, result)
                    passed += 1
                    if passed % 30 == 0:
                        gc.collect()
                print("PASS", task, variant, "eval_seed", eval_seed, "layouts", len(seeds), flush=True)
    print("Layouts passed:", passed, flush=True)


if __name__ == "__main__":
    import traceback
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*")
    parser.add_argument("--all-layouts", action="store_true")
    parser.add_argument("--eval-seed", type=int, choices=(0, 1, 2), help="Limit --all-layouts to one seed bank")
    args = parser.parse_args()
    tasks = args.tasks or sorted(TASKS)
    if args.all_layouts:
        check_layouts(tasks, [args.eval_seed] if args.eval_seed is not None else range(3))
        sys.exit(0)
    if args.eval_seed is not None:
        parser.error("--eval-seed requires --all-layouts")
    failed, passed = [], 0
    for task in tasks:
        for variant in variants(task):
            for single in (True, False):
                try:
                    scores = check_task(task, variant, single)
                except Exception:
                    traceback.print_exc()
                    failed.append((task, variant, single))
                    break
                print("PASS", task, variant, "FR3" if single else "PiPER-X", scores, flush=True)
                passed += 1
    print("Passed:", passed, "Failed:", failed, flush=True)
    sys.exit(bool(failed))
