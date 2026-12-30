"""Audit the 2026-12-29 closed sample, never discover batches in a live store.

Run with IsaacSim63/bin/python -B audit.py <scope.json> <frozen.sqlite3> <out-dir>.
The lab snapshot may be replaced by the original read-only database. Only IDs
from the exact allowlist are queried, and membership is checked before use.
"""
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import ast
import json
import math
import sqlite3
import sys

import numpy as np
from PIL import Image

SCOPE_HASH = "d89f847aea0de63c5d714b5d60ef863a55536173c16d4a9cd258ad6399b21daa"
scope_file, db_file, out_dir = map(Path, sys.argv[1:])
raw_scope = scope_file.read_bytes()
if sha256(raw_scope).hexdigest() != SCOPE_HASH:
    raise SystemExit("Sample manifest changed. Refusing to discover or add records.")
scope = json.loads(raw_scope)
data_root = Path(scope["database"]).parent
out_dir.mkdir(parents=True, exist_ok=True)
Motion = {"goto", "home", "gripper", "wait"}


def fetch(e):
    with closing(sqlite3.connect(db_file.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("pragma query_only=on")
        db.execute("begin")
        found = db.execute("select meta, native, started, ended from episodes where id=?", (e["id"],)).fetchone()
        if not found or found[2:] != (e["started"], e["ended"]) or not e["ended"]:
            raise ValueError(f"Missing or changed record {e['id']}")
        meta = json.loads(found[0])
        for key in ("experiment_id", "batch_id", "robot", "task", "seed", "eval_seed", "variant", "mode"):
            if meta.get(key) != e[key]:
                raise ValueError(f"Record mismatch {e['id']} {key}")
        events = defaultdict(list)
        for name, seq, payload in db.execute("select kind,seq,data from events where episode=? order by kind,seq", (e["id"],)):
            events[name].append(dict(json.loads(payload), seq=seq))
    return meta, json.loads(found[1] or "{}"), events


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
        for feature in ("to_world", "to_pixel", "frame", "goto", "gripper", "state", "wrist", "left_wrist", "right_wrist"):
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
    if rgb.parent != expected or depth.parent != expected or rgb.stem != depth.stem:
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
                if im.size != (w, h) or im.mode != "RGB":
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


def project(e, a):
    result = a.get("result") or {}
    if result.get("source") != "the depth picture" or not result.get("xyz"):
        return None
    camera = result["cam"]
    f = a["before"]["cameras"][camera]
    _, depth = pair_paths(e, f)
    d = np.load(depth, mmap_mode="r", allow_pickle=False)
    u, v = result["px"]
    y, x = round(v), round(u)
    center = d[y, x]
    patch = d[max(0, y-2):y+3, max(0, x-2):x+3]
    good = np.isfinite(patch) & (patch > .02) & (patch < 8)
    if .02 < center < 8:
        good &= np.abs(patch - center) < .02
    if not good.any():
        return None
    T = np.asarray(f["t_world_camera"])
    ray = np.linalg.solve(f["k"], [u, v, 1])
    def residual(z):
        p = T[:3, :3] @ (ray*z) + T[:3, 3]
        return round(1000*math.dist(p, result["xyz"]), 6)
    return dict(episode=e["id"], seq=a["seq"], camera=camera, mm_per_px=result["mm_per_px"],
                raw_mm=residual(center) if np.isfinite(center) else None, filtered_mm=residual(np.median(patch[good])))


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
    meta, n, events = fetch(e)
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
    deltas = []
    for a in top:
        if a["name"] == "to_world":
            delta = project(e, a)
            if delta:
                deltas.append(delta)
    r = dict(**e, category=meta.get("category"), batch_index=meta.get("index", (meta.get("metrics") or {}).get("index")),
             native=status(native), extended=status(extended), combined=status(extended if extended is not None else native),
             native_score=n.get("score") if native_valid else None, extended_score=ext.get("score") if extended_valid else None,
             termination=meta.get("termination"), submitted=len(cells), cell_errors=sum(bool((c.get("result") or {}).get("error")) for c in cells),
             code_cells=feature_cells(cells), calls=len(actions), top_level_physical_attempts=len(real),
             dry_runs=len(dry), dry_failures=sum(not a.get("ok") for a in dry), motion_errors=errors,
             successful_attempts=sum(bool(a.get("ok")) for a in real), trajectory=trajectory(e, meta), images=images(e, meta, events),
             memory=Counter(m["op"] for m in memory), memory_status=Counter(v["status"] for m in memory for v in m["after"]),
             memory_review=Counter(v.get("reason", "") for m in memory for v in m["after"] if v["status"] == "needs_review"),
             memory_errors=sum(bool(m.get("error")) for m in memory), to_world=deltas,
             recovery_links=sum(a.get("recovery_of") is not None for a in real),
             feedback_goto_err_mm=[a["result"]["err_mm"] for a in real if a.get("ok") and a["name"] == "goto"])
    return r


def total(rows):
    def count(name):
        return sum((Counter(r[name]) for r in rows), Counter())
    def tally(name):
        return Counter(r[name] or "unspecified" for r in rows)
    paths = [r["trajectory"] for r in rows if r["trajectory"]]
    checks = [v for r in rows for v in r["to_world"]]
    errors = [v for r in rows for v in r["feedback_goto_err_mm"]]
    return dict(records=len(rows), tasks=len(set(r["task"] for r in rows)),
                layouts=len(set((r["task"], r["robot"], r["variant"], r["seed"], r["eval_seed"]) for r in rows)),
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
                rgbd_replay={camera: dict(n=sum(v["camera"]==camera for v in checks),
                    **{key: summary([v[key] for v in checks if v["camera"] == camera and v[key] is not None])
                       for key in ("mm_per_px", "raw_mm", "filtered_mm")}) for camera in sorted({v["camera"] for v in checks})},
                **{name: sum(r[name] for r in rows) for name in (
                    "submitted", "cell_errors", "calls", "top_level_physical_attempts",
                    "successful_attempts", "dry_runs", "dry_failures", "recovery_links", "memory_errors")})


def group(rows, key):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r[key] or "manual"].append(r)
    return {value: total(bucket) for value, bucket in buckets.items()}


records = [analyse(e) for e in scope["included"]]
if len(set(r["id"] for r in records)) != len(records):
    raise ValueError("Duplicate sample ID")
indices = [(r["batch_id"], r["batch_index"]) for r in records if r["batch_id"]]
if len(set(indices)) != len(indices):
    raise ValueError("Resolve retries before aggregating")
stats = dict(captured_at=scope["captured_at"], sha256=SCOPE_HASH, all=total(records),
             **{key: group(records, key) for key in ("robot", "task", "category", "batch_id")})
for key, payload in (("inventory", records), ("summary", stats)):
    (out_dir / (key + ".json")).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
print(json.dumps(stats["all"], ensure_ascii=False, indent=2))
