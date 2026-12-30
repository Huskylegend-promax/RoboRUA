"""Isolated SkyRUA trials. Only the paired scorer can inspect object poses."""
from collections import defaultdict
import json
import math
from statistics import mean
import time

from .integration import task_version
from .program import ARMS, _value_ok, validate
from .baseline import audited_cells, visual_offset
from .replay import board_session
from .store import Store, fingerprint, program_hash
from seed_layout import TASKS, available_seeds, load_layout

MOTIONS = {"goto", "gripper", "both", "wait", "home"}
SENSORS = {"frame", "state", "image", "look", "camera", "to_world", "to_pixel"}
PROFILES = {"fr3": (80, "arm", "external", "wrist"), "piper_x": (100, "left", "head", "left_wrist")}


def _validate_params(skill, params):
    if (not isinstance(params, dict) or set(params) != set(skill["parameters"])
            or any(not _value_ok(params[k], spec) for k, spec in skill["parameters"].items())):
        raise ValueError("验证参数名称或取值超出技能约束")


def _verify_effects(skill, example, ep):
    """Verify imported goals against the journal, independently of the manifest."""
    target, = skill["robots"]
    source = ep["robot"]
    first = ep["actions"][example["start"]]
    last = ep["actions"][example["end"] - 1]
    if any(action.get("parent") is not None or not action["ok"] for action in (first, last)):
        raise ValueError("示范片段边界必须是已完成的顶层动作")
    meta = example["meta"]
    if not meta.get("arms") or not set(meta["arms"]) <= set(ARMS[target]):
        raise ValueError("示范缺少可验证的机械臂状态")
    for arm, effect in meta["arms"].items():
        original = arm if source == target else meta["transfer"]["source_arm"]
        if original not in ARMS[source]:
            raise ValueError("示范来源手臂不匹配")
        before, after = first["before"]["arms"][original], last["after"]["arms"][original]
        delta = [b - a for a, b in zip(before["xyz"], after["xyz"])]
        angles = [(b - a + 180) % 360 - 180 for a, b in zip(before["rpy_deg"], after["rpy_deg"])]
        scale = PROFILES[target][0] / PROFILES[source][0]
        if (math.dist(delta, effect["delta_xyz"]) > 1e-6
                or math.dist(angles, effect["delta_rpy_deg"]) > 1e-4
                or abs(before["gripper_mm"] * scale - effect["before_mm"]) > 1e-4
                or abs(after["gripper_mm"] * scale - effect["after_mm"]) > 1e-4
                or effect.get("holding") != after.get("holding")
                or source == target and effect["after_xyz"] != after["xyz"]):
            raise ValueError("来源片段的目标状态与实验实测值不一致")


def check_sources(store, skill, episodes, existing):
    """A paired trial must replay the same physical experiment and dependencies."""
    if any(spec["type"] == "point" for spec in skill["parameters"].values()):
        raise ValueError("目标点缺少可复现的在线测量步骤，无法验证留出布局")
    if not skill.get("examples"):
        raise ValueError("缺少可复现的历史示范片段")
    for example in skill["examples"]:
        ep = episodes[example["episode"]]
        _validate_params(skill, example["kwargs"])
        if not ep["ended"] or ep.get("shared_result"):
            raise ValueError("示范实验仍在进行或由多个会话共享")
        start, end = example["start"], example["end"]
        if not (type(start) is int and type(end) is int and 0 <= start < end <= len(ep["actions"])):
            raise ValueError("示范动作区间无效")
        if ep.get("task_version") != task_version(ep["task"], ep["variant"]):
            raise ValueError("演示使用的场景或评分版本已经变化")
        _verify_effects(skill, example, ep)
        prior = {s["id"]: s for s in store.library(ep["version"])["skills"]}
        for action in ep["actions"][:end]:
            if action["name"] != "skills.run":
                continue
            sid = action["args"][0]
            if sid not in existing or sid not in prior or program_hash(existing[sid]) != program_hash(prior[sid]):
                raise ValueError(f"演示依赖的技能已更新或淘汰，无法复现 {sid}")


def _trial_library(library, skill):
    return dict(library, skills=[s for s in library["skills"] if s["id"] != skill["id"]] + [skill])


def _read_trial(folder):
    store = Store(folder)
    rows = store.episodes()
    if len(rows) != 1:
        raise ValueError(f"隔离验证需要一个完整会话，实际记录 {len(rows)} 个")
    return store.episode(rows[0]["id"])


def _direct_metrics(skill, case, params, folder, response, wall, submissions):
    ep = _read_trial(folder)
    native = ep["native"]
    if (not native.get("ended") or native.get("invalid") or ep["native_score"] is None
            or ep.get("shared_result") or not ep["ended"]):
        raise ValueError(f"原生评分无效或会话未结束，{native.get('reason', '')}")
    if (any(ep.get(k) != v or native.get(k) != v for k, v in case.items())
            or ep["layout_sha256"] != native.get("layout_sha256")):
        raise ValueError("验证任务、机型或原生布局与实验记录不匹配")
    top = [a for a in ep["actions"] if a["parent"] is None]
    if not top:
        raise ValueError(f"未捕获技能调用，{response.get('error', '')}")
    expected = ["skills.check", "skills.run"]
    if ([a["name"] for a in top] != expected[:submissions] or
            any(a["args"] != [skill["id"]] or a["kwargs"] != params for a in top)):
        raise ValueError("验证调用与候选技能或参数不匹配")
    action = top[-1]
    result = action["result"] or {}
    start, end = action["before"], action["after"]
    for snapshot in (start, end):
        if set(snapshot["arms"]) != set(ARMS[case["robot"]]) or snapshot.get("sim_time") is None:
            raise ValueError("缺少验证前后的机械臂观测")
        for arm in snapshot["arms"].values():
            if len(arm["xyz"]) != 3 or not all(math.isfinite(x) for x in [*arm["xyz"], arm["gripper_mm"]]):
                raise ValueError("机械臂末端观测无效")
    steps = [f"{i}.{step['op']}" for i, step in enumerate(skill["program"], 1)]
    ok = bool(response["ok"] and submissions == 2 and all(a["ok"] for a in top)
              and top[0]["result"].get("stage") == "checked" and result.get("stage") == "complete"
              and result.get("completed") == steps)
    error = result.get("reason") or action.get("error") or response.get("error")
    motions = [a for a in ep["actions"] if a["name"] in MOTIONS and not a["kwargs"].get("dry_run")]
    return dict(ok=ok, error=None if ok else str(error or "预检或执行步骤不完整"),
                wall_s=round(wall, 4), simulation_s=round(end["sim_time"] - start["sim_time"], 6),
                submissions=submissions, motion_calls=len(motions), calls=len(ep["actions"]),
                episode=ep["id"], layout=ep["layout_sha256"], folder=str(folder),
                initial_arms=start["arms"], final_arms=end["arms"], completed=result.get("completed", []),
                stage=result.get("stage"), native_success=ep["success"], native_score=ep["native_score"])


def evaluate_direct(skill, case, params, library, folder, progress):
    """Verify an imported skill's bounded program, independently of whole-task success."""
    validate(skill)
    robot, = skill["robots"]
    if case["robot"] != robot or case["task"] not in skill["tasks"]:
        raise ValueError("请选择技能声明的机型与任务")
    _validate_params(skill, params)
    # Reconstruct JSON literals only. Never import a package's Python modules here.
    arguments = f"{skill['id']!r}, **{params!r}"
    progress(f"{robot} · {case['task']} · 布局 {case['seed']} · 启动隔离仿真")
    with board_session(folder, case, library=_trial_library(library, skill),
                       source="offline-validation", measure_objects=False) as board:
        started = time.monotonic()
        for count, method in enumerate(("check", "run"), 1):
            progress(f"{robot} · {case['task']} · robot.skills.{method}")
            response = board.submit(f"r = robot.skills.{method}({arguments})\nassert r['ok'], r['reason']")
            if not response["ok"]:
                break
        wall = time.monotonic() - started
    trial = _direct_metrics(skill, case, params, folder, response, wall, count)
    stats = {k: trial[k] for k in ("wall_s", "simulation_s", "motion_calls", "calls", "submissions")}
    stats.update(trials=1, success_rate=float(trial["ok"]), failure_rate=float(not trial["ok"]))
    reasons = [] if trial["ok"] else [trial["error"]]
    evidence = dict(passed=trial["ok"], reasons=reasons, case=case, params=params, trial=trial, pairs=[],
                    baseline=None, skill=stats, complexity=len(skill["program"]),
                    metric="SkyRUA preflight and completion of all declared skill steps")
    skill["stats"] = {robot: stats}
    skill["validation"] = dict(passed=trial["ok"], hash=program_hash(skill), robots={robot: evidence}, reasons=reasons)


def _commands(actions, source, target):
    """Rebuild only primitive calls from JSON values. Never evaluate recorded code."""
    cells = defaultdict(list)
    for action in actions:
        name = action["name"]
        args, kwargs = list(action["args"]), action["kwargs"]
        if action.get("parent") is not None or kwargs.get("dry_run") or name.startswith("skills.") and name != "skills.run":
            continue
        if name == "task" or name.startswith("memory."):
            # Motion arguments in the journal already contain the resolved coordinates.
            continue
        if name not in MOTIONS | SENSORS | {"skills.run"}:
            raise ValueError(f"暂不支持复现 {name}")
        if source != target:
            _, arm, external, wrist = PROFILES[target]
            if name == "both" or name == "skills.run":
                raise ValueError("无法迁移双臂或依赖调用")
            if name in ("goto", "gripper", "home"):
                args[0] = arm
            if name in SENSORS - {"state"} and args:
                if name == "to_pixel":
                    raise ValueError("投影依赖原机型参考系")
                if not isinstance(args[0], str):
                    raise ValueError("需指定单个相机")
                args[0] = wrist if "wrist" in args[0] else external
        if target == "fr3" and name in ("goto", "gripper", "home"):
            args = args[1:]
        # Values come exclusively from JSON decoding. Argument names also stay inside a literal.
        line = f"_value = robot.{name}(*{args!r}, **{kwargs!r})"
        if name in ("goto", "home", "both"):
            line += "\nassert _value.ok"
        if name == "skills.run":
            line += "\nassert _value['ok']"
        cells[action["cell"]].append(line)
    return ["\n".join(lines) for lines in cells.values()]


def _variants(layout):
    return {p["label"]: (p.get("default_pos"), p.get("default_ori"))
            for section in ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment")
            for group in layout.get(section, {}).values() for p in group if p.get("label")}


def cases(skill, episodes, transfer_task=None, tested=()):
    first = skill["examples"][0]
    source = episodes[first["episode"]]
    original = {k: source[k] for k in ("task", "variant", "seed", "eval_seed")}
    original["robot"] = skill["robots"][0]
    if fingerprint(load_layout(**{k: original[k] for k in ("task", "variant", "seed", "eval_seed")})) != source["layout_sha256"]:
        raise ValueError("源布局已经变化，不能复现")
    yield {**original, "kind": "reproduction"}, first

    def held_out(task, variant, draw, reference):
        used = {e["layout_sha256"] for e in episodes.values()}
        choices = []
        for seed in available_seeds(task, variant, draw):
            layout = load_layout(task, seed, variant, draw)
            digest = fingerprint(layout)
            if digest in used:
                continue
            poses = _variants(layout)
            changes = [any(poses[k][i] != reference[k][i] for k in poses.keys() & reference.keys())
                       for i in (0, 1)]
            choices.append((digest not in tested, sum(changes), -seed, changes))
            if all(changes) and digest not in tested:
                break
        if not choices:
            raise ValueError("没有独立留出布局")
        fresh, _, negative, changes = max(choices)
        return dict(task=task, seed=-negative, variant=variant, eval_seed=draw, robot=original["robot"],
                    position_changed=changes[0], orientation_changed=changes[1], new_to_validation=fresh)

    case = held_out(original["task"], original["variant"], original["eval_seed"], _variants(source["layout"]))
    yield {**case, "kind": "held_out", "bias_m": [0, .003, .002]}, first
    other = next((ex for ex in skill["examples"] if episodes[ex["episode"]]["task"] != original["task"]), None)
    task = transfer_task or (episodes[other["episode"]]["task"] if other else None)
    if task and task != original["task"]:
        if task not in TASKS:
            raise ValueError("未知迁移场景")
        example = next((ex for ex in skill["examples"] if episodes[ex["episode"]]["task"] == task), first)
        if first["meta"].get("landmarks"):
            # Landmark identities and offsets are bound in the reproduction
            # trial. A different demonstration cannot silently replace them.
            example = first
        source = episodes[example["episode"]]
        variant = source["variant"] if task == source["task"] else "standard"
        case = held_out(task, variant, source["eval_seed"], _variants(source["layout"]))
        yield {**case, "kind": "cross_task", "unseen_task": task not in skill["tasks"]}, example


def _setup(case, example, source, board):
    robot = case["robot"]
    commands = _commands(source["actions"][:example["start"]], source["robot"], robot)
    for cell in commands:
        if not board.submit(cell)["ok"]:
            raise ValueError("无法复现候选片段之前的操作")
    cap, arm, _, _ = PROFILES[robot]
    arg = "" if robot == "fr3" else f"{arm!r}, "
    if robot != source["robot"] and arm in example["meta"]["arms"]:
        width = example["meta"]["arms"][arm]["before_mm"] / cap
        if not board.submit(f"robot.gripper({arg}{min(1.,max(0.,width))!r})")["ok"]:
            raise ValueError("无法复现初始开度")
        commands.append("width")
    if "bias_m" in case:
        if not board.submit(f"assert robot.goto({arg}by={case['bias_m']!r}).ok")["ok"]:
            raise ValueError("无法产生指定的 TCP 初始偏差")
        commands.append("bias")
    return len(commands)


def _control(folder, case, skill, example, source, library, learned):
    trial_library = _trial_library(library, skill) if learned else library
    sid, kwargs = skill["id"], example["kwargs"]
    method = "skill" if learned else "recorded_calls"
    if learned:
        commands = [f"r = robot.skills.run({sid!r}, **{kwargs!r})\nprint(r)\nassert r['ok']"]
    else:
        commands = None
        if source["robot"] == case["robot"] and example["meta"].get("landmarks"):
            commands = audited_cells(source, example)
        if commands:
            method = "sandboxed_visual_cells"
        else:
            commands = _commands(source["actions"][example["start"]:example["end"]], source["robot"], case["robot"])
    if not commands:
        raise ValueError("基线没有可复现的操作")
    with board_session(folder, case, library=trial_library, source="offline-validation") as board:
        offset = _setup(case, example, source, board)
        probe = None
        if case["kind"] == "held_out":
            if learned:
                probe = board.submit(f"bad = robot.skills.run({sid!r}, unexpected_input=True)\n"
                                     "assert not bad['ok'] and not bad['completed'] and bad['retryable']")
            else:
                board.submit("robot.state()")
            offset += 1
        (folder / "measure-start").touch()
        deadline = time.monotonic() + 10
        while not (folder / "initial.json").is_file():
            if time.monotonic() > deadline:
                raise RuntimeError("评分器未返回片段初态")
            time.sleep(.01)
        started = time.monotonic()
        submissions = 0
        for code in commands:
            response = board.submit(code)
            submissions += 1
            if not response["ok"]:
                break
        wall = time.monotonic() - started
    ep = _read_trial(folder)
    actions = [a for a in ep["actions"] if a["cell"] >= offset]
    recovery = None
    if probe is not None:
        failed = [a for a in ep["actions"] if a["cell"] == offset - 1]
        recovery = bool(probe["ok"] and failed and not any(a["name"] in MOTIONS for a in failed)
                        and response["ok"])
        if recovery:
            before, after = failed[0]["before"]["arms"], failed[0]["after"]["arms"]
            recovery = bool(before) and before.keys() == after.keys() and all(
                math.dist(arm["xyz"], after[name]["xyz"]) < .001
                and abs(arm["gripper_mm"] - after[name]["gripper_mm"]) < 1
                for name, arm in before.items())
    metrics = _measure(folder, ep, actions, response, wall, submissions, recovery, example, skill, method)
    return dict(metrics, method=method)


def _visual_score(folder, positions, example, observations):
    """Bind once to the demonstrated object, independently of each trial's predictions."""
    markers = example["meta"].get("landmarks", [])
    if not markers:
        return {}, []
    original = json.loads((folder.parent / "0-baseline/initial.json").read_text())
    bindings, measurements = {}, []
    for i, marker in enumerate(markers):
        name = marker["name"]
        if name not in bindings:
            distances = sorted((math.dist(marker["reference_xyz"][:2], p["xyz"][:2]), label)
                               for label, p in original.items())
            if not distances or distances[0][0] > .06 or (len(distances) > 1 and distances[1][0] - distances[0][0] < .01):
                raise ValueError("无法唯一关联演示目标，暂不计为验证通过")
            label = distances[0][1]
            if label not in positions:
                raise ValueError("迁移场景缺少可独立评分的同一目标")
            shift = [a - b for a, b in zip(positions[label]["xyz"], original[label]["xyz"])]
            bindings[name] = dict(label=label, shift=shift)
        if i < len(observations):
            obs = observations[i]
            label = bindings[name]["label"]
            measurements.append(dict(camera=obs["camera"], label=label, mm_per_pixel=obs["mm_per_pixel"],
                                     error_mm=1000 * math.dist(obs["xyz"][:2], positions[label]["xyz"][:2])))
    return bindings, measurements


def _observations(ep, actions, markers, method):
    if method == "skill":
        return [view for a in actions if a["name"] == "skills.run" and a.get("result")
                for view in a["result"].get("observations", []) if "xyz" in view]
    if method != "sandboxed_visual_cells" or not markers:
        return []
    # For an audited goto(point + offset), the actual argument minus the
    # demonstrated constant is the point computed by the baseline itself.
    views = []
    for action in actions:
        if action["name"] != "goto" or len(action["args"]) < 2 or not action["args"][1]:
            continue
        marker = markers[len(views)]
        vector = visual_offset(ep, action["id"], marker["camera"])
        if vector is None or vector != marker.get("demonstrated_offset"):
            return []
        point = [x - dx for x, dx in zip(action["args"][1], vector)]
        views.append(dict(camera=marker["camera"], xyz=point, mm_per_pixel=None))
        if len(views) == len(markers):
            return views
    return []


def _measure(folder, ep, actions, response, wall, submissions, recovery, example, skill, method):
    if not actions:
        raise ValueError(f"没有可评分的动作，{response.get('error')}")
    top = [a for a in actions if a.get("parent") is None]
    start, end = top[0]["before"], top[-1]["after"]
    native = ep["native"]
    if not native.get("ended") or native.get("invalid") or not start["arms"] or not end["arms"]:
        raise ValueError(f"原生实验无效或观测缺失，{native.get('reason', '')}")
    motions = [a for a in actions if a["name"] in MOTIONS and not a["kwargs"].get("dry_run")]
    tracking = [a["result"]["err_mm"] for a in motions if isinstance(a["result"], dict) and "err_mm" in a["result"]]
    errors, widths, angles = [], [], []
    positions = json.loads((folder / "initial.json").read_text())
    observations = _observations(ep, top, example["meta"].get("landmarks"), method)
    bindings, measurements = _visual_score(folder, positions, example, observations)
    final_distances = []
    final_objects = json.loads((folder / "final.json").read_text())
    displacements = {name: [a - b for a, b in zip(final_objects[name]["xyz"], p["xyz"])]
                     for name, p in positions.items()}
    ok = bool(response["ok"] and all(a["ok"] for a in top))
    for name, arm in start["arms"].items():
        if name not in example["meta"]["arms"]:
            other = end["arms"][name]
            ok &= math.dist(arm["xyz"], other["xyz"]) <= .003 and abs(arm["gripper_mm"] - other["gripper_mm"]) < 2
    for arm, effect in example["meta"]["arms"].items():
        initial, final = start["arms"][arm], end["arms"][arm]
        target = [x + dx for x, dx in zip(initial["xyz"], effect["delta_xyz"])]
        label = None
        for step in skill["program"]:
            for part in step.get("parts", [step]):
                if part.get("arm") == arm and part.get("base") in bindings:
                    binding = bindings[part["base"]]
                    shift = binding["shift"]
                    target = [t + dx for t, dx in zip(effect["after_xyz"], shift)]
                    label = binding["label"]
        if label is not None:
            final_distances.append(1000 * math.dist(final["xyz"][:2], positions[label]["xyz"][:2]))
        errors.append(math.dist(target, final["xyz"]) * 1000)
        widths.append(abs(effect["after_mm"] - final["gripper_mm"]))
        changes = [a - b for a, b in zip(final["rpy_deg"], initial["rpy_deg"])]
        angles.append(max(abs((x - y + 180) % 360 - 180) for x, y in zip(changes, effect["delta_rpy_deg"])))
        if effect.get("holding") is not None:
            ok &= final.get("holding") == effect["holding"]
    if not errors:
        raise ValueError("缺少可独立验证的末端状态变化")
    ok &= max(errors) <= 5 and max(widths) <= 3 and max(angles) <= 2 and recovery is not False
    return {"ok": bool(ok), "wall_s": round(wall, 4), "simulation_s": end["sim_time"] - start["sim_time"],
            "submissions": submissions, "motion_calls": len(motions), "calls": len(actions),
            "operation_mm": max(errors), "gripper_error_mm": max(widths), "orientation_error_deg": max(angles),
            "tracking_mm": max(tracking, default=None),
            "final_tcp_xy_mm": max(final_distances, default=None),
            "localization_xy_mm": measurements[-1]["error_mm"] if measurements else None,
            "localization_by_camera": measurements, "object_deltas": displacements,
            "recovered_from_refusal": recovery, "native_success": ep["success"], "native_score": native.get("score"),
            "layout": ep["layout_sha256"], "episode": ep["id"], "folder": str(folder),
            "error": response.get("error"), "initial_arms": start["arms"]}


def summarize(rows):
    stats = {"trials": len(rows), "success_rate": mean(int(r["ok"]) for r in rows)}
    stats["failure_rate"] = 1 - stats["success_rate"]
    for key in ("wall_s", "simulation_s", "submissions", "motion_calls", "calls", "operation_mm",
                "gripper_error_mm", "orientation_error_deg", "tracking_mm", "localization_xy_mm", "final_tcp_xy_mm"):
        values = [r[key] for r in rows if r[key] is not None]
        stats[key] = round(mean(values), 5) if values else None
    return stats


def evaluate(skill, episodes, library, folder, progress, transfer_task=None, tested=()):
    validate(skill)
    robot, = skill["robots"]
    pairs = []
    reasons = []
    try:
        for index, (case, example) in enumerate(cases(skill, episodes, transfer_task, tested)):
            source = episodes[example["episode"]]
            pair = dict(case=case, source=source["id"])
            for method in ("baseline", "skill"):
                progress(f"{robot} · {case['task']} · 布局 {case['seed']} · {case['kind']} · {method}")
                path = folder / f"{index}-{method}"
                pair[method] = _control(path, case, skill, example, source, library, method == "skill")
            a, b = pair["baseline"], pair["skill"]
            initial = [json.loads((folder / f"{index}-{k}/initial.json").read_text()) for k in ("baseline", "skill")]
            if initial[0].keys() != initial[1].keys() or any(
                math.dist(p["xyz"], initial[1][name]["xyz"]) > .003 for name, p in initial[0].items()
            ):
                raise ValueError("配对场景在动作开始时的物体位置不一致")
            if a["layout"] != b["layout"] or any(
                math.dist(p["xyz"], b["initial_arms"][name]["xyz"]) > .002
                or abs(p["gripper_mm"] - b["initial_arms"][name]["gripper_mm"]) > 2
                for name, p in a["initial_arms"].items()
            ):
                raise ValueError("配对初态不一致")
            pairs.append(pair)
            for name, movement in a["object_deltas"].items():
                if math.hypot(*movement) > .01 and math.dist(movement, b["object_deltas"][name]) > .01:
                    reasons.append(f"未复现物体 {name} 的位移效果")
            if b["native_score"] < a["native_score"]:
                reasons.append("复现时原生过程得分下降")
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        reasons.append(str(exc))
    if len(pairs) < 2 or not any(p["case"]["kind"] == "held_out" for p in pairs):
        reasons.append("缺少独立的原始复现和留出布局对照")
    stats = {}
    if pairs:
        base, learned = [summarize([p[k] for p in pairs]) for k in ("baseline", "skill")]
        stats = {robot: learned}
        if not all(p["skill"]["ok"] for p in pairs) or not pairs[0]["baseline"]["ok"]:
            reasons.append("复现基线或候选子目标失败")
        if any(p["baseline"]["native_success"] and not p["skill"]["native_success"] for p in pairs):
            reasons.append("原生任务出现回退")
        location = learned["localization_xy_mm"]
        baseline_location = base["localization_xy_mm"]
        comparable = location is not None and baseline_location is not None
        if comparable and location > baseline_location + .5:
            reasons.append("视觉定位误差较原始代码增加超过 0.5 mm")
        if not (learned["success_rate"] > base["success_rate"] or learned["submissions"] < base["submissions"]
                or learned["motion_calls"] < base["motion_calls"] or learned["wall_s"] < .9 * base["wall_s"]
                or learned["operation_mm"] < base["operation_mm"] - .5
                or (comparable and location < baseline_location - .5)):
            reasons.append("未观察到成功率、轮次、动作数、耗时或精度收益")
    else:
        base = learned = None
    evidence = dict(passed=not reasons, reasons=reasons, pairs=pairs, baseline=base, skill=learned,
                    complexity=len(skill["program"]), metric="TCP displacement, orientation and measured opening")
    skill["stats"] = stats
    skill["validation"] = dict(passed=not reasons, hash=program_hash(skill), robots={robot: evidence}, reasons=reasons)
