"""Metrics from measured events, with separate native, exploration and self reports."""
import json
import time

from .controller import BUDGET_FIELDS, EVALUATION_HZ, read, write

ACTIONS = ("goto", "both", "gripper", "home", "wait")


def budget_status(row, clock, elapsed_s):
    """Elapsed wall time and consumed budget diverge while the agent is thinking."""
    sim_s = clock.get("sim_s", 0.)
    used = sim_s if row["budget_clock"] == "simulation" else elapsed_s
    native_used = elapsed_s if row["mode"] == "realtime" else sim_s
    return dict(budget_used_s=round(min(row["budget_s"], used), 6),
                remaining_s=round(max(0., row["budget_s"] - used), 6),
                native_remaining_s=round(max(0., row["native_budget_s"] - native_used), 6),
                budget_phase=clock.get("budget_phase", "native"))


def score_fields(native, extended):
    ended = native.get("ended")
    valid = ended and not native.get("invalid")
    applicable = bool(extended and extended.get("applicable") and extended.get("ended"))
    scored = valid and applicable and not extended.get("invalid")
    return dict(native_steps=native.get("steps"), native_score=native.get("score") if valid else None,
                native_success=native.get("success") if valid else None,
                native_invalid=native.get("invalid") if ended else None,
                exploration_applicable=applicable,
                exploration_score=extended.get("score") if scored else None,
                exploration_success=extended.get("success") if scored else None)


def planning_failure(action):
    if action["name"] not in ACTIONS or action.get("read_only"):
        return False
    result = action.get("result") or {}
    if not isinstance(result, dict):
        return False
    return bool(result.get("refused") or result.get("path") == "refused" or
                (action["name"] == "goto" and result.get("reached") is False and not result.get("moved"))
                or action.get("error_kind") in ("NotPlanned", "NotExecuted")
                or "NOT executed" in str(action.get("error")))


def observation_switches(actions, robot):
    previous = None
    switches = 0
    for action in actions:
        if not action["ok"] or action["name"] not in ("frame", "image", "look"):
            continue
        args, kwargs = action["args"], action["kwargs"]
        camera = args[0] if args else kwargs.get("cam") or kwargs.get("cams")
        if action["name"] == "frame":
            camera = action["result"]["camera"]
        if isinstance(camera, list) or camera == "all":
            continue  # a simultaneous multi-camera view has no switching order
        camera = camera or ("external" if robot == "fr3" else "head")
        camera = {"left": "left_wrist", "right": "right_wrist"}.get(camera, camera)
        if previous and previous != camera:
            switches += 1
        previous = camera
    return switches


def feedback(store, eid, reply):
    with store.connection() as db:
        latest = db.execute("""SELECT data FROM events WHERE episode=? AND kind='actions'
            AND json_extract(data,'$.cell')=? AND json_extract(data,'$.parent') IS NULL
            ORDER BY seq DESC""", (eid, reply.get("cell", 0) - 1))
        actions = [json.loads(r[0]) for r in latest]
    action = next((a for a in actions if a["name"] in ACTIONS + ("skills.run", "skills.check")
                   or not a["ok"]), {})
    result = action.get("result")
    if not isinstance(result, dict):
        result = {}
    ok = bool(reply.get("ok") and action.get("ok", True))
    rejected = bool(action and planning_failure(action))
    message = result.get("reason") or action.get("error") or reply.get("error") or ""
    recommendation = ["核对执行结果和相机，确认末端与夹爪状态后再规划"]
    if rejected:
        recommendation = ["先用 dry_run=True 调整目标和接近方向，检查可达性"]
    elif action.get("name") in ("frame", "image", "look"):
        recommendation = ["确认相机名称并重新获取有效帧，再用另一视角复核"]
    stopped = bool(result.get("halt") or str(reply.get("error")).startswith("Stopped:"))
    return dict(ok=ok and not rejected, reason=str(message)[:650], reached=result.get("reached"), at=result.get("at"),
                err_mm=result.get("err_mm"), refused=rejected, interrupted=stopped,
                blocked=result.get("blocked"), stage=result.get("stage"), notes=result.get("notes"),
                completed=result.get("completed", []), retryable=result.get("retryable", rejected),
                recovery=result.get("recovery", [] if ok else recommendation))


def save_attempt(store, folder, row, stats):
    eid = row["episode_id"]
    ep = store.episode(eid)
    clock = read(folder / "clock.json", {})
    native = read(folder / "result.json", {})
    extended = read(folder / "exploration.json")
    report = read(folder / "report.json")
    actions = ep["actions"]
    memory = ep.get("memory_events", [])
    skills = [a for a in actions if a["name"] == "skills.run" and a["parent"] is None and not a.get("read_only")]
    primitives = [a for a in actions if a["name"] in ACTIONS and not a["kwargs"].get("dry_run")
                  and not a.get("read_only")]
    timing = {}
    if "budget_clock" in ep:
        timing = budget_status(ep, clock, stats["elapsed_s"])
        timing.update({k: ep[k] for k in BUDGET_FIELDS})
    trajectory = folder / "trajectory.jsonl"
    if trajectory.is_file():
        timing.update(trajectory_path=str(trajectory), trajectory_samples=clock.get("trajectory_samples"),
                      trajectory_hz=EVALUATION_HZ)
    metrics = dict(**stats, python_submissions=len(ep["cells"]), basic_calls=len(primitives),
                   memory_calls=sum(a["name"].startswith("memory.") for a in actions),
                   memory_events=len(memory),
                   memory_reviews=sum(len(event["review"]) for event in memory),
                   skill_calls=len(skills), skill_successes=sum(a["ok"] for a in skills),
                   skill_success_rate=sum(a["ok"] for a in skills) / len(skills) if skills else None,
                   planning_failures=sum(planning_failure(a) for a in actions),
                   observation_switches=observation_switches(actions, ep["robot"]),
                   sim_s=clock.get("sim_s"), motion_s=clock.get("motion_s"), steps=clock.get("steps"),
                   **timing, **score_fields(native, extended),
                   native_reason=clock.get("native_reason"), inference_s=None,
                   success=stats["outcome"] == "SUCCESS")
    if report:
        summary = dict(done=report["self_success"], note="\n".join(v for v in report.values() if isinstance(v, str)))
    else:
        summary = None
    store.finish(eid, summary, native, fields=dict(metrics=metrics, agent_report=report, exploration=extended,
                                                  outcome=stats["outcome"], termination=stats["termination"]))
    return snapshot(folder, ep, metrics, report, extended)


def snapshot(folder, ep, metrics, report, extended):
    fields = ("batch_id", "agent_name", "agent_model", "skills_enabled", "version", "task",
              "robot", "seed", "variant", "eval_seed", "mode", "experiment_id", "episode_id", "attempt", "repeat")
    record = {name: ep[name] for name in fields}
    record.update(metrics, batch_name=ep.get("batch_name", ""), agent_report=report,
                  exploration=extended, saved_at=time.time())
    write(folder / "record.json", record)
    return record
