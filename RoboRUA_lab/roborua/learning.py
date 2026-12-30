"""Collect paired RGB-D/SkyRUA rollouts and select reusable, checked subprograms."""
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import datetime
import fcntl
from itertools import groupby
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import tempfile

from skyrua.skills import EFFECTS, LIBRARY, MOVES, Episode, Failed, Policy, read_library, replay, valid_program
from skyrua.skill_vision import VisionError
from .dojo_data import sample_layouts, training_layouts

TASKS = {"lift_cube": None, "pick_and_place": "green", "stack_cube": "blue"}
ROOT = Path(__file__).resolve().parents[1]


def save(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def score(trial, model):
    outcome = trial["result"]
    trace = outcome.get("trace", [])
    first = trial["initial"]
    x, y, _ = first.get("cube_xyz", first.get("top_xyz"))
    # Ground truth is visible to the evaluator only, after the controller returns.
    if model == "piper_x":
        y -= .30
    error = {}
    for op in ("survey", "refine"):
        event = next((e for e in trace if e["op"] == op and "xyz" in e), None)
        if event:
            error[op + "_mm"] = 1000 * math.dist(event["xyz"][:2], [x, y])
            error[op + "_mm_per_px"] = event["mm_per_px"]
    final = trial["final"]
    if "base_xyz" in final:
        error["placement_mm"] = 1000 * math.dist(final["base_xyz"][:2], final["top_xyz"][:2])
    if "xy_error_m" in final:
        error["placement_mm"] = 1000 * final["xy_error_m"]
    reached = final["success"]
    if trial.get("objective") == "pick":
        reached = final.get("cube_xyz", final.get("top_xyz"))[2] > .12
        error.pop("placement_mm", None)
    if trial["variant"] == "calibration":
        reached = "refine_mm" in error
    return {"success": bool(outcome["ok"] and reached), **error}


def experiment(runner, args, model):
    """One Kit process owns a workcell, multiple independent reset episodes."""
    job = json.loads(args.batch.read_text())
    log = args.batch.with_suffix(".jsonl")
    with log.open("x") as stream:
        for item in job:
            variant = item["variant"]
            program = {key: item[key] for key in ("policy", "skills", "public")}
            target = None if item.get("objective") == "pick" else TASKS[args.task]

            def controller(robot):
                if variant == "calibration":
                    episode = Episode(robot, model, Policy(**program["policy"]))
                    try:
                        episode.check("survey")
                        episode.move(("approach",))
                        episode.check("refine")
                        return episode.result()
                    except (Failed, VisionError) as exc:
                        return episode.result(str(exc))
                if variant not in {"primitive", "repair"}:
                    return replay(robot, model, program, "carry" if target else "pick", target=target)
                return Episode(robot, model, Policy(**program["policy"])).carry(target)

            trial = runner.run(args.seed, controller, layout=item["layout"])
            trial.update(task=args.task, robot=model, variant=variant, policy=item["policy"],
                         objective=item.get("objective") or ("carry" if target else "pick"))
            trial.update(score(trial, model))
            stream.write(json.dumps(trial, allow_nan=False) + "\n")
            stream.flush()
            result = trial["result"]
            print(f"[rollout] {model} {args.task} {item['variant']} {item['layout']['id']} "
                  f"ok={trial['success']} sim={trial['sim_s']:.2f}s wall={trial['wall_s']:.2f}s "
                  f"{result['stage']} {result.get('reason') or ''}", flush=True)
    return 0


def batch(directory, model, task, split, variants, args, layouts=None, *, objective=None):
    job = directory / f"{split}-{task}.json"
    if layouts is None:
        seed = args.test_seed if split == "test" and args.test_seed is not None else args.seed
        layouts = sample_layouts(task, split, args.trials, seed)
    rows = [dict(variant=name, layout=layout, objective=objective, policy=variant["policy"], skills=variant["skills"],
                 public=variant.get("public", []))
            for layout in layouts for name, variant in variants.items()]
    save(job, rows)
    cmd = [sys.executable, str(ROOT / "run.py"), task, "--robot", model, "--batch", str(job),
           "--seed", str(args.seed)]
    subprocess.run(cmd, check=True)
    trials = [json.loads(row) for row in job.with_suffix(".jsonl").read_text().splitlines()]
    if len(trials) != len(rows):
        raise RuntimeError(f"Incomplete Isaac Lab trial log for {job.name}")
    job.unlink()
    return trials


def run_suite(args):
    model = args.robot or "fr3"
    tasks = [args.task] if args.task else list(TASKS)
    version = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + model
    directory = LIBRARY / "runs" / version
    directory.mkdir(parents=True)
    print(f"[skills] {directory}", flush=True)
    reference = {"policy": asdict(Policy.baseline(model)), "skills": {}}
    current = read_library(model)
    if args.evaluate:
        if not current["skills"]:
            raise ValueError(f"Train a library for {model} first")
        trials = []
        for task in tasks:
            name = "carry" if TASKS[task] else "pick"
            if name not in current["public"]:
                if args.task:
                    raise ValueError(f"Library has no validated {name} for {model}")
                continue
            trials.extend(batch(directory, model, task, "test", {"primitive": reference, "active": current}, args))
        report = summarize(trials)
        save(directory / "summary.json", report)
        print(json.dumps(report, indent=2))
        return 0
    if args.from_run:
        train = load_training(args.from_run, model)
    else:
        train = []
        for task in tasks:
            train.extend(batch(directory, model, task, "train", {"primitive": reference}, args))
    if args.collect:
        print(f"[skills] Collected {len(train)} demonstrations in {directory}")
        return 0
    return learn(args, directory, version, model, reference, current, train)


def load_training(path, model):
    rows, known, seen = [], {}, set()
    for file in sorted(path.glob("train-*.jsonl")):
        for line in file.read_text().splitlines():
            row = json.loads(line)
            if (row["robot"] != model or row["layout"]["split"] != "train"
                    or row["layout"]["source_seed"] != 0 or row["variant"] != "primitive"):
                raise ValueError(f"Unexpected training data in {file}")
            task, layout = row["task"], row["layout"]
            if task not in known:
                known[task] = training_layouts(task)
            expected = known[task].get(layout["id"])
            if expected is None or any(layout[k] != expected[k] for k in ("task", "source_task", "source_xyz_m", "xy_m")):
                raise ValueError(f"Unknown or modified training layout in {file}")
            key = task, layout["id"]
            if key in seen:
                raise ValueError(f"Repeated example in {file}: {key}")
            seen.add(key)
            if row["success"] != score(row, model)["success"]:
                raise ValueError(f"Inconsistent reward in {file}")
            rows.append(row)
    if not rows:
        raise ValueError(f"No source demonstrations in {path}")
    return rows


def blocks(trial):
    """End a potential subprogram only on an observed state change with a check."""
    ops = []
    endpoint = None
    for event in trial["result"].get("trace", []):
        op = event["op"]
        if op in ("goal", "inspect", "clear_handoff") or event.get("error"):
            continue
        ops.append(op)
        if "call" in event:
            endpoint = event["call"] - 1
        if op in EFFECTS:
            # A later placement failure need not disqualify a physically
            # verified grasp. Older logs without checkpoints need full success.
            verified = trial["success"]
            if op == "check_lift" and endpoint is not None and endpoint < len(trial.get("endpoints", [])):
                sample = trial["endpoints"][endpoint]
                verified = sample.get("cube_xyz", sample.get("top_xyz"))[2] > .070
            if verified and event.get("verified"):
                yield EFFECTS[op], tuple(ops)
            ops = []


def propose(train, model, parent=None):
    # Evidence is counted once per task and layout. Repeated grasps by
    # both arms in a single episode must not inflate cross-task support.
    support = defaultdict(dict)
    compositions = defaultdict(set)
    failures = Counter()
    successful = []
    for trial in train:
        if trial["layout"]["split"] != "train" or trial["robot"] != model:
            raise ValueError("Mining requires model-specific training records")
        if not trial["success"]:
            failures[trial["result"]["stage"]] += 1
        else:
            successful.append(trial)
        key = trial["task"], trial["layout"]["id"]
        sequence = list(blocks(trial))
        for name, ops in sequence:
            support[name, ops][key] = trial["layout"]["source_task"]
        if trial["success"]:
            effects = [name for name, ops in sequence]
            for first, second in zip(effects, effects[1:]):
                compositions[first, second].add(key)
    base = Policy(**parent["policy"]) if parent else Policy.baseline(model)
    events = [e for row in successful for e in row["result"]["trace"]]
    errors = [e["err_mm"] for e in events if e.get("err_mm") is not None]
    scale = [row["survey_mm_per_px"] for row in successful if "survey_mm_per_px" in row]
    # Use the observed tracking margin to propose a bounded speed increase
    # in free space. Contact speed stays separate. A failed IK approach
    # proposes a lower viewing pose, never an unchecked joint swing.
    tracking = max(errors, default=1.)
    factor = min(1.15 if parent else 2.25, max(1., .5 / max(.05, tracking)))
    if failures["stop"]:
        factor = .85 if parent else 1.
    wrist = base.wrist or bool(scale and median(scale) > 1.0) or bool(failures["check_grip"])
    widths = [event["width_m"] for event in events if event["op"] == "check_lift"]
    centre = median(widths) if widths else base.held_width_m
    radius = max((abs(w - centre) for w in widths), default=0.)
    fallback = base.inspect_fallback or any(row["variant"] == "repair" and row["policy"].get("inspect_fallback")
                                            for row in successful)
    speed = min(.35, max(.06, round(base.speed * factor, 3)))
    policy = replace(base, speed=speed, wrist=wrist, inspect_fallback=fallback,
                     held_width_m=round(centre, 6), grip_tolerance_m=min(.010, .002 + 2 * radius),
                     retries=int(wrist or fallback or bool(failures["survey"])),
                     view_m=max(.065, base.view_m - .01 * int(bool(failures["preflight"]))))
    audit = {"training_failures": dict(failures), "worst_tracking_mm": tracking,
             "median_sampling_mm_per_px": median(scale) if scale else None, "patterns": []}
    skills = {}
    for (name, ops), sources in sorted(support.items(), key=lambda item: -len(item[1])):
        tasks = sorted({t for t, layout in sources})
        layouts = {layout for t, layout in sources}
        source_tasks = sorted(set(sources.values()))
        pattern = dict(effect=name, trace=list(ops), support=len(sources), tasks=tasks, sources=source_tasks)
        audit["patterns"].append(pattern)
        if min(len(tasks), len(layouts), len(source_tasks)) < 2:
            pattern["decision"] = "insufficient independent task or layout support"
            continue
        if name in skills:
            pattern["decision"] = "less frequent alternative for the same effect"
            continue
        if not valid_program(name, ops):
            pattern["decision"] = "unsupported preconditions or missing checks"
            continue
        program = list(ops)
        if wrist and "approach" in program and "refine" not in program:
            program.insert(program.index("descend"), "refine")
        # Factorize recurrent motion runs. Never fold across a sensor
        # observation, gripper check, or verified subgoal.
        batches = []
        for moving, group in groupby(program, key=MOVES.__contains__):
            sequence = list(group)
            if moving and len(sequence) > 1:
                batches.append(sequence)
        if not batches:
            pattern["decision"] = "no motion calls saved"
            continue
        pattern["decision"] = "replay"
        skills[name] = dict(ops=program, batches=batches, support=len(sources), tasks=tasks, sources=source_tasks)
    # Adjacent effects, not the mere presence of both operations, establish
    # whether the combined call has ever been demonstrated across tasks.
    public = []
    audit["compositions"] = []
    for effects, examples in compositions.items():
        tasks = sorted({task for task, layout in examples})
        audit["compositions"].append({"effects": list(effects), "tasks": tasks, "support": len(examples)})
    if "pick" in skills:
        public.append("pick")
        paired = compositions["pick", "place"]
        if "place" in skills and len({task for task, layout in paired}) >= 2:
            public.append("carry")
        else:
            skills.pop("place", None)
    return {"policy": asdict(policy), "skills": skills, "public": public}, audit


def summarize(trials):
    groups = defaultdict(list)
    for row in trials:
        groups[row["variant"]].append(row)
    summary = {}
    for variant, rows in groups.items():
        metrics = {"episodes": len(rows), "successes": sum(r["success"] for r in rows)}
        for key in ("sim_s", "wall_s", "survey_mm", "refine_mm", "survey_mm_per_px",
                    "refine_mm_per_px", "placement_mm"):
            values = [r[key] for r in rows if key in r]
            if values:
                metrics[key] = round(mean(values), 5)
        metrics["motion_calls"] = round(mean(r["result"].get("motion_calls", 0) for r in rows), 3)
        metrics["failures"] = dict(Counter(r["result"]["stage"] for r in rows if not r["success"]))
        summary[variant] = metrics
    return summary


def effect_cost(row, name):
    """Elapsed controller time and motion calls up to each checked effect."""
    elapsed = calls = 0
    samples = []
    for event in row["result"]["trace"]:
        if event["op"] in MOVES and "duration_s" in event:
            elapsed += event["duration_s"]
            calls += 1
        if event["op"] in EFFECTS:
            if EFFECTS[event["op"]] == name:
                samples.append((elapsed, calls))
            elapsed = calls = 0
    if not samples:
        raise ValueError(f"No verified {name} in a successful trace")
    return mean(s for s, n in samples), mean(n for s, n in samples)


def fit_wrist(rows):
    """Learn a bounded primary-wrist offset from training observations only."""
    residuals = []
    for row in rows:
        if row["layout"]["split"] != "train" or row["variant"] != "calibration":
            raise ValueError("Use calibration trials from the training split only")
        if not row["success"]:
            continue
        sample = next(e for e in row["result"]["trace"] if e["op"] == "refine" and "xyz" in e)
        x, y, _ = row["initial"]["cube_xyz"]
        if row["robot"] == "piper_x":
            y -= .30
        u, v, _ = sample.get("raw_xyz", sample["xyz"])
        residuals.append((x - u, y - v))
    if len(residuals) < 4:
        raise ValueError("Too few successful calibration observations")
    offset = [median(values) for values in zip(*residuals)]
    if math.hypot(*offset) > .0005:
        raise ValueError("Wrist offset exceeds 0.5 mm, check the camera transform")
    before = mean(math.hypot(*xy) for xy in residuals)
    after = mean(math.dist(offset, xy) for xy in residuals)
    return {"observations": len(residuals), "offset_m": offset, "before_mm": before * 1000,
            "after_mm": after * 1000, "improved": after < before}


def validate(trials, candidate):
    """Paired selection on validation only. Each effect must transfer and save work."""
    if any(row["layout"]["split"] != "validation" for row in trials):
        raise ValueError("Selection may only use validation trials")
    paired = defaultdict(dict)
    for row in trials:
        paired[row["task"], row["layout"]["id"]][row["variant"]] = row
    decisions = {}
    for name, skill in candidate["skills"].items():
        reasons, costs = [], {}
        pairs = [item for (task, layout), item in paired.items() if task in skill["tasks"]]
        if not pairs or any("primitive" not in item or "candidate" not in item for item in pairs):
            raise ValueError("Missing paired validation rollouts")
        wins = [item["candidate"] for item in pairs if item["candidate"]["success"]]
        if len({r["task"] for r in wins}) < 2:
            reasons.append("fewer than two successful transfer tasks")
        for baseline in ("primitive", "incumbent"):
            matched = [(item[baseline], item["candidate"]) for item in pairs if baseline in item]
            if not matched:
                continue
            if any(a["success"] and not b["success"] for a, b in matched):
                reasons.append(f"regression on a previously solved {baseline} layout")
            common = [(a, b) for a, b in matched if a["success"] and b["success"]]
            if not common:
                reasons.append(f"no comparable successes against {baseline}")
                continue
            compare = {}
            for index, label in enumerate((baseline, "candidate")):
                samples = [effect_cost(pair[index], name) for pair in common]
                compare[label] = {"seconds": mean(s for s, n in samples), "calls": mean(n for s, n in samples)}
            costs[baseline] = compare
            if compare["candidate"]["seconds"] >= compare[baseline]["seconds"]:
                reasons.append(f"no time saved for {name} over {baseline}")
            if baseline == "primitive" and compare["candidate"]["calls"] >= compare[baseline]["calls"]:
                reasons.append(f"no calls saved for {name}")
            if sum(b["sim_s"] for a, b in common) >= sum(a["sim_s"] for a, b in common):
                reasons.append(f"no simulated execution time saved over {baseline}")
            if baseline == "primitive":
                if sum(b["result"]["motion_calls"] for a, b in common) >= sum(a["result"]["motion_calls"] for a, b in common):
                    reasons.append("no motion-call reduction")
            if name == "pick":
                before = mean(a.get("refine_mm", a["survey_mm"]) for a, b in common)
                after = mean(b.get("refine_mm", b["survey_mm"]) for a, b in common)
                if after > before + .05:
                    reasons.append("worse grasp localization")
            else:
                if mean(b["placement_mm"] for a, b in common) > mean(a["placement_mm"] for a, b in common) + .5:
                    reasons.append("placement error increased by over 0.5 mm")
        decisions[name] = {"accepted": not reasons, "reasons": reasons, "effect_costs": costs,
                           "validation_successes": len(wins),
                           "validation_episodes": len(pairs)}
    return decisions


def learn(args, directory, version, model, reference, current, train):
    # A physically correct placement rejected by wrist vision is a failed
    # demonstration. Test an alternate camera on the same training layout
    # before it can contribute any positive evidence to the library.
    repairs = defaultdict(list)
    for row in train:
        if row["result"]["stage"] == "inspect" and not row["result"]["ok"] and row["final"]["success"]:
            repairs[row["task"]].append(row["layout"])
    for task, layouts in repairs.items():
        recovery = replace(Policy.baseline(model), retries=1, inspect_fallback=True)
        train.extend(batch(directory, model, task, "repair",
                           {"repair": {"policy": asdict(recovery), "skills": {}}}, args, layouts))
    # Reuse the retained strategy on fresh source data before a later
    # generation proposes changes. Held-out records are never mined.
    parent = current if current["skills"] else None
    if parent:
        for task in TASKS:
            name = "carry" if TASKS[task] else "pick"
            cases = [r["layout"] for r in train if r["task"] == task and r["variant"] == "primitive"]
            if cases and name in current["public"]:
                train.extend(batch(directory, model, task, "parent", {"parent": current}, args, cases))
    candidate, audit = propose(train, model, parent)
    report = {"model": model, "version": version, "seed": args.seed, "trials_per_split": args.trials,
              "test_seed": args.test_seed if args.test_seed is not None else args.seed,
              "training_source": str((args.from_run or directory).resolve()), "train": summarize(train),
              "parent": current.get("version"), "mining": audit}
    save(directory / "candidate.json", candidate)
    if "pick" not in candidate["public"]:
        save(directory / "summary.json", report)
        print("[skills] No repeated, verified subprograms qualified for replay")
        return 1
    validation = []
    for task in TASKS:
        name = "carry" if TASKS[task] else "pick"
        if name not in candidate["public"]:
            name = "pick"
        variants = {"primitive": reference, "candidate": candidate}
        if name in current.get("public", []):
            variants["incumbent"] = current
        validation.extend(batch(directory, model, task, "validation", variants, args, objective=name))
    return select(args, directory, report, current, candidate, validation)


def select(args, directory, report, current, candidate, validation, calibration=None):
    """Replay a revised policy and publish only the independently tested subset."""
    model, version = report["model"], report["version"]
    decisions = validate(validation, candidate)
    if "worse grasp localization" in decisions["pick"]["reasons"] and candidate["policy"]["wrist"]:
        if calibration is None:
            calibration = batch(directory, model, "lift_cube", "calibration", {"calibration": candidate}, args,
                                sample_layouts("lift_cube", "train", 10, args.seed), objective="calibration")
        fit = report["calibration"] = fit_wrist(calibration)
        if fit["improved"]:
            report["before_calibration"] = {"validation": summarize(validation), "decisions": decisions}
            candidate["policy"]["wrist_correction_m"] = fit["offset_m"]
            save(directory / "calibrated.json", candidate)
            validation = [r for r in validation if r["variant"] != "candidate"]
            for task in TASKS:
                cases = [r["layout"] for r in validation if r["task"] == task and r["variant"] == "primitive"]
                name = "carry" if TASKS[task] and "carry" in candidate["public"] else "pick"
                validation.extend(batch(directory, model, task, "calibrated", {"candidate": candidate},
                                        args, cases, objective=name))
            decisions = validate(validation, candidate)
    report.update(validation=summarize(validation), decisions=decisions)
    report["physical_successes"] = {v: sum(r["final"]["success"] for r in validation if r["variant"] == v)
                                    for v in ("primitive", "candidate")}
    accepted = {name: spec for name, spec in candidate["skills"].items() if decisions[name]["accepted"]}
    public = [name for name in candidate["public"] if name == "pick" or "place" in accepted]
    artifact = {"format": 1, "model": model, "version": version, "policy": candidate["policy"],
                "skills": accepted, "public": public}
    # A partial replacement must not discard a previously validated capability.
    if "pick" not in accepted or not current["skills"].keys() <= accepted.keys():
        report["published"] = False
        save(directory / "summary.json", report)
        print("[skills] Candidate rejected", decisions)
        return 1
    save(directory / "selected.json", artifact)
    # Freeze the selection before looking at the independent test partition.
    test = []
    for task in TASKS:
        if task == "lift_cube" and "pick" not in accepted:
            continue
        if task != "lift_cube" and "carry" not in public:
            continue
        test.extend(batch(directory, model, task, "test", {"selected": artifact}, args))
    report.update(test=summarize(test), published=False)
    report["per_task"] = {name: {"validation": summarize([r for r in validation if r["task"] == name]),
                                 "test": summarize([r for r in test if r["task"] == name])} for name in TASKS}
    save(directory / "summary.json", report)
    if not test or not all(row["success"] for row in test):
        print("[skills] Independent test failed, preserving the active version")
        return 1
    with (LIBRARY / f".{model}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if read_library(model).get("version") != current.get("version"):
            raise RuntimeError("Active library changed during evaluation, preserving the newer version")
        save(LIBRARY / f"{model}.json", artifact)
    report["published"] = True
    save(directory / "summary.json", report)
    print(f"[skills] Published {model}: {public} in {directory}")
    print(json.dumps(report["test"], indent=2))
    return 0
