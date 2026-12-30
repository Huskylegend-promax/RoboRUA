"""Read the file references of one episode without probing other sessions."""

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class LocationGroup:
    description: str
    paths: list[tuple[str, Path]]


def _absolute(value):
    if isinstance(value, str) and value and "\x00" not in value:
        path = Path(value)
        if path.is_absolute():
            return path
    return None


def _sky_record(session):
    if not session:
        return None
    try:
        worker = json.loads((session / "worker.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(worker, dict):
        return _absolute(worker.get("record"))
    return None


def _frames(episode):
    def cameras(label, observation):
        for name, frame in ((observation or {}).get("cameras") or {}).items():
            yield f"{label} · {name}", frame

    yield from cameras("开始", episode.get("initial_observation"))
    for number, action in enumerate(episode.get("actions", []), 1):
        yield from cameras(f"动作 {number} 前", action.get("before"))
        yield f"动作 {number} 取帧", action.get("frame")
        yield from cameras(f"动作 {number} 后", action.get("after"))
    for number, event in enumerate(episode.get("memory_events", []), 1):
        yield f"空间记忆 {number}", event.get("source")
    yield from cameras("结束", episode.get("final_observation"))


def location_groups(episode, database):
    """Resolve references in a Studio worker. Keep missing explicit paths visible."""
    def events(kind, fields):
        count = len(episode.get(kind, []))
        description = f"events 表 · kind = '{kind}' · {count} 条。{fields}"
        return LocationGroup(description, [("SQLite · events", database)])

    actions = events("actions", "data 包含动作参数、前后观测和执行结果。")
    code = events("cells", "data.code 是提交的 Python 源码，data.result 是执行输出。")
    memory = events("memory_events", "data 包含空间记忆变更、复核记录与来源帧。")
    images = LocationGroup(
        "相机标定及帧路径见 events.data 的 before、after、frame、source 和 episodes.meta 的初末观测。",
        [],
    )
    scores = LocationGroup(
        "原生判定见 episodes.native 或原生评分文件。扩展评分和实验统计见 episodes.meta 的 exploration 和 metrics。",
        [("SQLite · episodes", database)],
    )
    if episode.get("shared_result"):
        scores.description += " 本轮与其他会话共用原生评分，仅供参考。"

    result = _absolute(episode.get("result_path"))
    trajectory = _absolute(episode.get("trajectory_path") or (episode.get("metrics") or {}).get("trajectory_path"))
    if result:
        scores.paths.append(("原生评分", result))
        if episode.get("batch_id"):
            # A manual session may share its results folder with other experiments.
            for name, title in (("exploration.json", "扩展评分"), ("record.json", "实验统计"),
                                ("verdict.json", "终止判定"), ("clock.json", "实验时钟"),
                                ("report.json", "Agent 自评")):
                path = result.parent / name
                if path.is_file():
                    scores.paths.append((title, path))
            if not trajectory and (result.parent / "trajectory.jsonl").is_file():
                trajectory = result.parent / "trajectory.jsonl"
    if trajectory:
        actions.paths.append(("连续轨迹", trajectory))
    else:
        actions.description += " 暂无独立的连续轨迹文件。"

    record = _sky_record(_absolute(episode.get("session")))
    if record:
        for group, title, name in ((code, "SkyRUA 代码与输出", "cells.jsonl"), (code, "Python 源码目录", "cells"),
                                   (actions, "SkyRUA 事件", "events.jsonl"), (actions, "机械臂状态", "states.jsonl")):
            path = record / name
            if path.exists():
                group.paths.append((title, path))

    for label, frame in _frames(episode):
        if isinstance(frame, dict):
            for key, title in (("rgb", "RGB"), ("depth", "深度")):
                path = _absolute(frame.get(key))
                if path:
                    images.paths.append((f"{label} · {title}", path))
    if images.paths:
        images.paths.insert(0, ("首帧所在目录", images.paths[0][1].parent))
    else:
        images.description += " 本轮未记录 RGB-D 文件路径。"
    images.paths.append(("SQLite · 标定和帧索引", database))
    return {"动作轨迹": actions, "执行代码": code, "RGB-D 观测": images, "空间记忆": memory, "评分记录": scores}
