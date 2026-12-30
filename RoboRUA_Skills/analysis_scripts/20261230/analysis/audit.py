"""Recheck the 165 finalized FR3 records in the pinned 泛化性 batch.

Run with IsaacSim63/bin/python -B analysis/audit.py.
Never overwrite the initial audit, including records removed from the source
after the manifest was frozen. Read historical cells as text only.
"""
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import ast
import json
import math
import sqlite3

import numpy as np
from PIL import Image

SCOPE_HASH = "08d16bd0edf45de35d7b3aa7b3afe69fd63c655c4d371f9b8eb047739bfce466"
INVENTORY_HASH = "09234c15f8322b3c3b0cb20354b488183bf5702945567388b29dcc9a8912da31"
out_dir = Path(__file__).resolve().parent
scope_file = out_dir.parent / "scope.json"
raw_scope = scope_file.read_bytes()
if sha256(raw_scope).hexdigest() != SCOPE_HASH:
    raise SystemExit("Sample manifest changed. Refusing to discover or add records.")
scope = json.loads(raw_scope)
db_file = Path(scope["database"])
data_root = db_file.parent
if [r["id"] for r in scope["episodes"]] != scope["episode_ids"] or len(set(scope["episode_ids"])) != scope["count"]:
    raise ValueError("Pinned IDs do not match episodes")
if any(r["batch_id"] != scope["batch_id"] for r in scope["episodes"]):
    raise ValueError("Mixed batches")
Motion = {"goto", "home", "gripper", "wait"}


def fetch(e):
    with closing(sqlite3.connect(db_file.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("pragma query_only=on")
        db.execute("begin")
        found = db.execute("select meta, native, started, ended from episodes where id=? and json_extract(meta,'$.batch_id')=?",
                           (e["id"], scope["batch_id"])).fetchone()
        if not found:
            return None
        if found[2:] != (e["started"], e["ended"]) or not e["ended"]:
            raise ValueError(f"Changed record {e['id']}")
        meta = json.loads(found[0])
        for key in ("experiment_id", "batch_id", "robot", "task", "seed", "eval_seed", "variant", "mode",
                    "index", "attempt", "layout_sha256", "result_path"):
            if meta.get(key) != e[key]:
                raise ValueError(f"Record mismatch {e['id']} {key}")
        events = defaultdict(list)
        for name, seq, payload in db.execute("select kind,seq,data from events where episode=? order by kind,seq", (e["id"],)):
            events[name].append(dict(json.loads(payload), seq=seq))
    native = json.loads(found[1] or "{}")
    path = data_root / "automation" / scope["batch_id"] / e["experiment_id"] / "result.json"
    if path != Path(e["result_path"]):
        raise ValueError("Unexpected score path")
    if not native.get("ended") and path.is_file():
        native = json.loads(path.read_text())
    if native.get("ended") and any(native.get(key) != e[key] for key in ("task", "robot", "seed", "eval_seed", "variant", "layout_sha256")):
        raise ValueError("Score identity mismatch")
    return meta, native, events


def summary(values):
    if not values:
        return None
    return {f"p{q}": round(float(np.percentile(values, q)), 5) for q in (10, 50, 90, 95, 100)}


def feature_cells(cells):
    counts = Counter()
    for c in cells:
        try:
            tree = ast.parse(c["code"])
        except SyntaxError:
            counts["parse_error"] += 1
            continue
        tokens = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                tokens.add(node.func.attr)
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                tokens.add(node.value)
        if "depth" in tokens and "t_world_camera" in tokens and "k" in tokens:
            counts["calibrated_cloud"] += 1
        for feature in ("to_world", "to_pixel", "frame", "goto", "gripper", "state", "wrist", "external"):
            if feature in tokens:
                counts[feature] += 1
    return counts


def trajectory(e, meta):
    metrics = meta.get("metrics") or {}
    root = data_root / "automation" / (e["batch_id"] or "") / (e["experiment_id"] or "")
    path = root / "trajectory.jsonl"
    recorded = metrics.get("trajectory_path") or meta.get("trajectory_path")
    if not e["batch_id"] or not path.is_file() or recorded and Path(recorded) != path:
        return None
    last = {}
    travelled = Counter()
    phases = Counter()
    widened = Counter()
    t0 = last_t = None
    out_of_order = 0
    malformed = 0
    with path.open("rb") as reader:
        for line in reader:
            try:
                sample = json.loads(line)
                t = sample["sim_s"]
                arms = sample["arms"]
            except (ValueError, KeyError):
                malformed += 1
                continue
            if t0 is None:
                t0 = t
            if last_t is not None and last_t > t:
                out_of_order += 1
            last_t = t
            phases[sample.get("budget_phase", "unknown")] += 1
            for side, arm in arms.items():
                if side in last:
                    travelled[side] += math.dist(last[side]["xyz"], arm["xyz"])
                    if arm["gripper_mm"] - last[side]["gripper_mm"] > 2:
                        widened[side] += 1
                last[side] = arm
    return dict(samples=sum(phases.values()), expected=metrics.get("trajectory_samples"),
                phases=phases, out_of_order=out_of_order, malformed=malformed,
                duration_s=round(last_t-t0, 4) if t0 is not None else None,
                tcp_path_m={side: round(x, 4) for side, x in travelled.items()},
                widening_gt_2mm_samples=widened)


def pair_paths(e, f):
    expected = data_root / "frames" / e["id"]
    rgb, depth = Path(f["rgb"]), Path(f["depth"])
    if rgb.resolve().parent != expected or depth.resolve().parent != expected or rgb.stem != depth.stem:
        raise ValueError(f"Frame outside the episode {e['id']}")
    return rgb, depth


def images(e, meta, events):
    refs = {}
    def add(f):
        if f and f.get("rgb") and f.get("depth"):
            refs[f["rgb"]] = f

    def observe(obs):
        for f in ((obs or {}).get("cameras") or {}).values():
            add(f)

    observe(meta.get("initial_observation"))
    for action in events["actions"]:
        observe(action.get("before"))
        add(action.get("frame"))
        observe(action.get("after"))
    for item in events["memory_events"]:
        add(item.get("source"))
    observe(meta.get("final_observation"))
    by_camera = defaultdict(list)
    shape = Counter()
    bad = 0
    samples = []
    for f in refs.values():
        rgb, depth = pair_paths(e, f)
        camera = rgb.name.split("-")[0]
        try:
            d = np.load(depth, mmap_mode="r", allow_pickle=False)
            h, w = d.shape
            with Image.open(rgb) as im:
                if im.size != (w, h) or im.mode != "RGB" or (w, h) != (f["width"], f["height"]):
                    bad += 1
                    continue
        except (OSError, ValueError):
            bad += 1
            continue
        shape[f"{camera} {w}x{h}"] += 1
        by_camera[camera].append(f)
    for camera, entries in by_camera.items():
        entries.sort(key=lambda f: f["timestamp"])
        for i in sorted({0, len(entries)//2, len(entries)-1}):
            f = entries[i]
            rgb, depth = pair_paths(e, f)
            d = np.load(depth, mmap_mode="r", allow_pickle=False)
            with Image.open(rgb) as im:
                color = np.asarray(im)
                valid = np.isfinite(d) & (d > .02) & (d < 8)
                foreground = (color.max(axis=2).astype(int) - color.min(axis=2)) > 30
                samples.append(dict(frame=rgb.stem, valid_depth_ratio=round(float(valid.mean()), 4),
                                    chromatic_valid_ratio=round(float((foreground & valid).mean()), 4)))
    return dict(referenced_pairs=len(refs), valid_pairs=shape, invalid_pairs=bad, decoded_samples=samples)


def err_kind(a):
    s = str(a.get("error") or "")
    for text, label in [
        ("Joint tracking error", "obstructed"), ("explore_success", "completed_task"),
        ("native_success", "completed_task"), ("step_budget", "budget"),
        ("wall_timeout", "budget"), ("Stop was pressed", "manual_stop"),
        ("fresh synchronized", "camera"), ("未开始或已冻结", "clock"),
        ("NOT executed", "planning"), ("未达到目标", "missed_target"),
    ]:
        if text in s:
            return label
    return "other"


def status(result):
    if result is None:
        return "unknown"
    return "success" if result else "failed"


def analyse(e):
    source = fetch(e)
    if source is None:
        return None
    meta, n, events = source
    native_valid = n.get("ended") and not n.get("invalid") and not meta.get("shared_result")
    ext = meta.get("exploration") or {}
    extended_valid = native_valid and ext.get("applicable") and ext.get("ended") and not ext.get("invalid")
    native = n.get("success") if native_valid else None
    extended = ext.get("success") if extended_valid else None
    actions = events["actions"]
    cells = events["cells"]
    memory = events["memory_events"]
    top = [a for a in actions if a.get("parent") is None and not a.get("read_only")]
    dry = [a for a in top if a["kwargs"].get("dry_run")]
    real = [a for a in top if a["name"] in Motion and not a["kwargs"].get("dry_run")]
    errors = Counter(err_kind(a) for a in real if not a["ok"])
    meta_metrics = meta.get("metrics") or {}
    call_names = Counter(a["name"] for a in actions)
    flags = Counter()
    for a in real:
        if a["name"] == "goto" and a.get("ok"):
            before = (a.get("before") or {}).get("arms", {}).get("arm", {})
            after = (a.get("after") or {}).get("arms", {}).get("arm", {})
            if before.get("holding") is True and after.get("holding") is False:
                flags["holding_lost"] += 1
        if a["name"] == "gripper" and a.get("ok"):
            before = a["before"]["arms"]["arm"]
            after = a["after"]["arms"]["arm"]
            if after["gripper_mm"] < 1 and before["gripper_mm"] >= 10 and not after["holding"]:
                flags["closed_under_1mm"] += 1
    r = dict(**e, category=meta.get("category"), active_actions=sum(a.get("ended") is None for a in actions),
             active_cells=sum(c.get("ended") is None for c in cells), event_kinds=Counter({k:len(v) for k,v in events.items()}),
             call_names=call_names, flags=flags, sim_s=meta_metrics.get("sim_s"), steps=meta_metrics.get("steps"),
             valid_native=bool(native_valid), valid_extended=bool(extended_valid),
             native=status(native), extended=status(extended), combined=status(extended if extended is not None else native),
             native_score=n.get("score") if native_valid else None, extended_score=ext.get("score") if extended_valid else None,
             termination=meta.get("termination"), submitted=len(cells), cell_errors=sum(bool((c.get("result") or {}).get("error")) for c in cells),
             code_cells=feature_cells(cells), calls=len(actions), top_level_physical_attempts=len(real),
             dry_runs=len(dry), dry_failures=sum(not a.get("ok") for a in dry), motion_errors=errors,
             successful_attempts=sum(bool(a.get("ok")) for a in real), trajectory=trajectory(e, meta), images=images(e, meta, events),
             memory=Counter(m["op"] for m in memory), memory_status=Counter(v["status"] for m in memory for v in m["after"]),
             memory_review=Counter(v.get("reason", "") for m in memory for v in m["after"] if v["status"] == "needs_review"),
             memory_errors=sum(bool(m.get("error")) for m in memory),
             recovery_links=sum(a.get("recovery_of") is not None for a in real),
             feedback_goto_err_mm=[a["result"]["err_mm"] for a in real if a.get("ok") and a["name"] == "goto"])
    return r


def total(rows):
    def count(name):
        return sum((Counter(r[name]) for r in rows), Counter())
    def tally(name):
        return Counter(r[name] or "unspecified" for r in rows)
    paths = [r["trajectory"] for r in rows if r["trajectory"]]
    errors = [v for r in rows for v in r["feedback_goto_err_mm"]]
    return dict(records=len(rows), tasks=len(set(r["task"] for r in rows)),
                task_seed_pairs=len({(r["task"], r["seed"]) for r in rows}),
                layouts=len({r["layout_sha256"] for r in rows if r["layout_sha256"]}),
                missing_layout=sum(not r["layout_sha256"] for r in rows),
                actions=count("call_names"), flags=count("flags"),
                native=tally("native"), extended=tally("extended"), combined=tally("combined"),
                robots=tally("robot"), modes=tally("mode"), terminations=tally("termination"),
                code_cells=count("code_cells"), motion_errors=count("motion_errors"), memory=count("memory"),
                memory_status=count("memory_status"), memory_review=count("memory_review"),
                trajectories=len(paths), trajectory_samples=sum(t["samples"] for t in paths),
                trajectory_phases=sum((Counter(t["phases"]) for t in paths), Counter()),
                trajectory_disagreements=sum(t["samples"] != t["expected"] for t in paths),
                trajectory_out_of_order=sum(t["out_of_order"] for t in paths),
                trajectory_malformed=sum(t["malformed"] for t in paths),
                valid_pairs=sum((Counter(r["images"]["valid_pairs"]) for r in rows), Counter()),
                invalid_pairs=sum(r["images"]["invalid_pairs"] for r in rows),
                decoded_samples=sum(len(r["images"]["decoded_samples"]) for r in rows),
                with_motion=sum(r["top_level_physical_attempts"]>0 for r in rows),
                with_cells=sum(r["submitted"]>0 for r in rows),
                with_memory=sum(bool(r["memory"]) for r in rows),
                goto_feedback=dict(n=len(errors), err_mm=summary(errors)),
                **{name: sum(r[name] for r in rows) for name in (
                    "submitted", "cell_errors", "calls", "top_level_physical_attempts",
                    "active_cells", "active_actions",
                    "successful_attempts", "dry_runs", "dry_failures", "recovery_links", "memory_errors")})


def group(rows, key):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r[key] or "manual"].append(r)
    return {value: total(bucket) for value, bucket in buckets.items()}


def verify():
    raw = (out_dir / "inventory.json").read_bytes()
    if sha256(raw).hexdigest() != INVENTORY_HASH:
        raise ValueError("Initial inventory was changed")
    records = json.loads(raw)
    if [r["id"] for r in records] != scope["episode_ids"]:
        raise ValueError("Record list mismatch")
    indices = {(r["batch_id"], r["index"]) for r in records}
    if len(indices) != len(records):
        raise ValueError("Resolve retries before aggregating")
    stats = dict(captured_at=scope["captured_at"], sha256=SCOPE_HASH, all=total(records),
                 missing_indices=sorted(set(range(max(r["index"] for r in records)+1))-{r["index"] for r in records}),
                 attempts=Counter(r["attempt"] for r in records), task=group(records, "task"),
                 termination=group(records, "termination"))
    if json.loads(json.dumps(stats)) != json.loads((out_dir / "summary.json").read_text()):
        raise ValueError("Summary mismatch")
    missing = []
    for expected, entry in zip(records, scope["episodes"], strict=True):
        actual = analyse(entry)
        if actual is None:
            missing.append(entry["index"])
        elif actual != expected:
            raise ValueError(f"Record {entry['id']} differs from the frozen analysis")
    print(json.dumps(dict(checked=len(records)-len(missing), missing_indices=missing,
                          frozen=stats["all"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    verify()
