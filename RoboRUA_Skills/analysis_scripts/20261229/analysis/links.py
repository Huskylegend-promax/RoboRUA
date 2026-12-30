"""Join task milestones to unique open-gripper intervals for the fixed records."""
import json
import math
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path

scope, snapshot, output = map(Path, sys.argv[1:])
raw = scope.read_bytes()
if sha256(raw).hexdigest() != "d89f847aea0de63c5d714b5d60ef863a55536173c16d4a9cd258ad6399b21daa":
    raise SystemExit("Unexpected sample manifest")

# Per-item event labels, excluding task completion and aggregate class scores.
tasks = {
    "fill_pen_holder": "笔入筒",
    "hang_mugs": "杯子挂好",
    "fill_egg_holder": "鸡蛋入盒",
    "pack_objects_into_box": "物品装箱",
    "put_bottles_into_dustbin": "瓶子入桶",
    "play_stacking_toy": "套柱完成",
}


def releases(actions):
    for i, a in enumerate(actions):
        if a["name"] != "gripper" or not a["ok"]:
            continue
        start = a["before"]["arms"].get("arm", {})
        end = a["after"]["arms"].get("arm", {})
        if not start.get("holding") or end.get("holding") is not False or end["gripper_mm"]-start["gripper_mm"] < 8:
            continue
        event = dict(seq=a["seq"], cell=a.get("cell"), start_s=a["before"]["sim_time"], end_s=a["after"]["sim_time"],
                     before_mm=round(start["gripper_mm"], 2), after_mm=round(end["gripper_mm"], 2))
        if i > 0:
            prev = actions[i-1]
            if prev["name"] == "goto" and prev["ok"] and prev["before"]["arms"]["arm"]["holding"] and prev["after"]["arms"]["arm"]["holding"]:
                p = prev["before"]["arms"]["arm"]["xyz"]
                q = prev["after"]["arms"]["arm"]["xyz"]
                event.update(prev_seq=prev["seq"], xy_mm=round(1000*math.dist(p[:2], q[:2]), 3),
                             dz_mm=round(1000*(q[2]-p[2]), 3), pitch=prev["kwargs"].get("pitch"))
        yield event


def milestones(native, extended, label):
    seen = set()
    hz = native["evaluation_hz"]
    for phase, data in (("native", native), ("extended", extended)):
        for history in data.get("history", []):
            for mark in history.get("completed", []):
                if mark not in seen and re.fullmatch(label + r" \d+/\d+", mark):
                    yield dict(mark=mark, phase=phase, time_s=round(history["steps"]/hz, 5))
                    seen.add(mark)


def join(db, e):
    row = db.execute("select meta,native,ended from episodes where id=?", (e["id"],)).fetchone()
    meta = json.loads(row[0])
    if row[2] != e["ended"] or meta.get("batch_id") != e["batch_id"] or meta.get("experiment_id") != e["experiment_id"]:
        raise ValueError("Sample membership changed")
    native = json.loads(row[1] or "{}")
    extended = meta.get("exploration") or {}
    if not native.get("ended") or native.get("invalid") or meta.get("shared_result"):
        return None
    if not (extended.get("ended") and extended.get("applicable") and not extended.get("invalid")):
        extended = {}
    calls = []
    for seq, payload in db.execute("select seq,data from events where episode=? and kind='actions' order by seq", (e["id"],)):
        a = json.loads(payload)
        if a["name"] in ("goto", "gripper", "home", "wait") and a.get("parent") is None and not a.get("read_only") and not a["kwargs"].get("dry_run"):
            calls.append(dict(a, seq=seq))
    items = list(milestones(native, extended, tasks[e["task"]]))
    opened = list(releases(calls))
    pairs = []
    for h in items:
        hits = [r for r in opened if r["start_s"]-0.04 <= h["time_s"] <= r["end_s"]+1.]
        if len(hits) == 1:
            pairs.append({**hits[0], **h})
    linked = [p for p in pairs if sum(d["seq"] == p["seq"] for d in pairs) == 1]
    return dict(id=e["id"], task=e["task"], seed=e["seed"], eval_seed=e["eval_seed"], variant=e["variant"],
                achieved=bool(extended.get("success", native.get("success"))),
                release_count=len(opened), milestone_count=len(items), linked=linked,
                other_milestones=[m for m in items if m["mark"] not in {p["mark"] for p in linked}],
                other_releases=[r for r in opened if r["seq"] not in {p["seq"] for p in linked}])


with closing(sqlite3.connect(snapshot.resolve().as_uri() + "?mode=ro", uri=True)) as db:
    db.execute("pragma query_only=on")
    rows = []
    for e in json.loads(raw)["included"]:
        if e["robot"] == "fr3" and e["task"] in tasks:
            record = join(db, e)
            if record:
                rows.append(record)
for task in tasks:
    subset = [r for r in rows if r["task"] == task]
    pairs = [p for r in subset for p in r["linked"]]
    seeds = sorted({r["seed"] for r in subset if r["linked"]})
    print(task, len(subset), sum(r["release_count"] for r in subset), sum(r["milestone_count"] for r in subset),
          len(pairs), seeds, Counter(p["phase"] for p in pairs),
          sum(p.get("dz_mm", 0) <= -20 and p["xy_mm"] < 5 for p in pairs),
          sum(len(r["linked"]) for r in subset if not r["achieved"]))
output.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
