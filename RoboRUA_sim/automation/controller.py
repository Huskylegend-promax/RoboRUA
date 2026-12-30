"""Desktop-facing control plane. Imports neither Isaac nor the SkyRUA runtime."""
import csv
import fcntl
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from uuid import uuid4

from evolution.store import Store, batch_title, clean_batch_name, encode
from evolution.skill_plans import plan_choices
from . import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from seed_layout import available_seeds, native_step_limit, variants

SCENES = {s["id"]: s for s in json.loads((ROOT / "scene_manifest.json").read_text())["scenes"]}
PHYSICS_HZ = 250
EVALUATION_HZ = 25
BUDGET_FIELDS = ("budget_clock", "budget_s", "step_budget", "native_step_limit", "native_budget_s")
DEFAULTS = dict(mode="training", variant="standard", eval_seed=2, seeds="0", random_count=1,
                repeats=1, skills_enabled=True, timeout_s=300, retries=0,
                agent_timeout_s=600, report_timeout_s=120, agent_name="Skydive",
                agent_model="", host="127.0.0.1", batch_name="")


def task_budget(task, variant, mode, timeout_s):
    limit = native_step_limit(task, variant)
    native_s = limit / EVALUATION_HZ
    seconds = timeout_s if mode in ("training", "explore") else native_s
    ticks = None if mode == "explore" else round(seconds * PHYSICS_HZ)
    if mode == "training":
        seconds = ticks / PHYSICS_HZ
    clock = "simulation" if mode in ("training", "steps") else "wall"
    return dict(native_step_limit=limit, native_budget_s=native_s, budget_clock=clock,
                budget_s=seconds, step_budget=ticks)


def state_dir():
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "roborua-sim"


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def write(path, value):
    temp = path.with_name("." + path.name + uuid4().hex)
    try:
        with temp.open("x", encoding="utf-8") as file:
            file.write(encode(value))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def process_id(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] != "Z":
            return [pid, fields[19], Path("/proc/sys/kernel/random/boot_id").read_text().strip()]
    except (OSError, IndexError):
        pass
    return None


def selected_seeds(text, choices, count):
    if text == "random":
        if count > len(choices):
            raise ValueError(f"本组只有 {len(choices)} 个不同布局")
        return random.SystemRandom().sample(choices, count)
    selected = {}
    for part in text.replace("，", ",").split(","):
        match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", part)
        if not match:
            raise ValueError("种子格式示例 0,2-4 或 random")
        start, end = int(match[1]), int(match[2] or match[1])
        if not 0 <= start <= end < len(choices):
            raise ValueError(f"布局编号应为 0–{len(choices)-1} 的升序区间或单个编号")
        selected.update(dict.fromkeys(range(start, end + 1)))
    return list(selected)


def prepare(config, store):
    if not isinstance(config, dict):
        raise ValueError("请选择实验配置 JSON")
    c = {**DEFAULTS, **config}
    # Legacy presets used a single physics cap across unrelated tasks.
    c.pop("step_budget", None)
    if c.keys() - DEFAULTS.keys() - {"tasks", "robots", "version"}:
        raise ValueError("实验配置包含未知字段")
    c["batch_name"] = clean_batch_name(c["batch_name"])
    for key, valid in (("tasks", SCENES), ("robots", ("fr3", "piper_x"))):
        values = c.get(key)
        if not isinstance(values, list) or not values or not all(isinstance(x, str) and x in valid for x in values):
            raise ValueError("请选择有效的任务及机械臂")
        c[key] = list(dict.fromkeys(values))
    if c["mode"] not in ("training", "steps", "realtime", "explore") or c["variant"] not in ("standard", "random"):
        raise ValueError("未知实验模式或任务变体")
    if type(c["skills_enabled"]) is not bool:
        raise ValueError("技能开关必须是布尔值")
    for key in ("agent_name", "agent_model", "host", "seeds"):
        if not isinstance(c[key], str) or len(c[key]) > (4096 if key == "seeds" else 160):
            raise ValueError(f"无效的 {key}")
        c[key] = c[key].strip()
    c["host"] = str(ipaddress.IPv4Address(c["host"]))
    versions = store.versions()
    c.setdefault("version", versions[0])
    if type(c["version"]) is not int or c["version"] not in versions:
        raise ValueError("所选技能库版本不可用")
    for key, lower, upper in (("repeats", 1, 1000), ("random_count", 1, 1000),
                              ("eval_seed", 0, 2), ("retries", 0, 100), ("timeout_s", 1, 86400),
                              ("agent_timeout_s", 1, 86400), ("report_timeout_s", 0, 86400)):
        types = (int, float) if key.endswith("_s") else (int,)
        if type(c[key]) not in types or not lower <= c[key] <= upper or not math.isfinite(c[key]):
            raise ValueError(f"{key} 应在 {lower}–{upper} 之间")
    rows = []
    for task in c["tasks"]:
        variant = c["variant"] if c["variant"] in variants(task) else "standard"
        budget = task_budget(task, variant, c["mode"], c["timeout_s"])
        choices = available_seeds(task, variant, c["eval_seed"])
        try:
            seeds = selected_seeds(c["seeds"], choices, c["random_count"])
        except ValueError as exc:
            raise ValueError(f"{SCENES[task]['title_zh']} · {exc}") from exc
        for seed in seeds:
            for robot in c["robots"]:
                for repeat in range(c["repeats"]):
                    if len(rows) >= 10000:
                        raise ValueError("单批最多 10000 轮，请拆分批次")
                    rows.append(dict(task=task, robot=robot, variant=variant, eval_seed=c["eval_seed"],
                                     mode=c["mode"], seed=seed, repeat=repeat + 1, state="PENDING",
                                     outcome="", elapsed_s=0., attempt=1, retries_used=0,
                                     experiment_id=uuid4().hex, episode_id=uuid4().hex, **budget))
    return c, rows


class Controller:
    def __init__(self):
        self.store = Store()
        self.root = self.store.root / "automation"
        self.root.mkdir(mode=0o700, exist_ok=True)
        self.latest = self.root / "current.json"

    def path(self, batch_id):
        if not isinstance(batch_id, str) or not re.fullmatch("[0-9a-f]{32}", batch_id):
            raise ValueError("批次编号无效")
        return self.root / batch_id

    def preview(self, config):
        return prepare(config, self.store)[1]

    def save_config(self, config, path):
        write(Path(path), prepare(config, self.store)[0])

    def load_config(self, path):
        return prepare(read(Path(path)), self.store)[0]

    def history(self):
        records = []
        names = self.store.batch_names()
        for path in self.root.glob("*/batch.json"):
            data = read(path)
            state = self._status(path.parent)
            bid = data["batch_id"]
            name = batch_title(bid, names.get(bid) or data["config"].get("batch_name"))
            records.append(dict(batch_id=bid, batch_name=name, created=data["created"],
                                config=dict(data["config"], batch_name=name), state=state["state"]))
        return sorted(records, key=lambda item: item["created"], reverse=True)

    def _status(self, folder):
        status = read(folder / "status.json", {"state": "INTERRUPTED", "active": False})
        pid = status.get("process")
        live = bool(pid and process_id(pid[0]) == pid)
        if not live:
            if status.get("active"):
                status.update(state="INTERRUPTED", reason="调度器中断，可从队列恢复")
            status.update(active=False, connected=False)
        status["online"] = live
        return status

    def status(self, batch_id=None):
        batch_id = batch_id or read(self.latest)
        if not batch_id:
            return dict(state="IDLE", active=False, rows=[])
        folder = self.path(batch_id)
        data = read(folder / "batch.json")
        if not data:
            raise ValueError("找不到实验批次")
        state = self._status(folder)
        rows = read(folder / "queue.json")
        if state.get("online") and state.get("web"):
            key = (state_dir() / "board.key").read_text().strip()
            state["url"] = f"http://{data['config']['host']}:{state['port']}/go?key={key}"
        if rows and state.get("experiment_id"):
            row = rows[state["index"]]
            if state["experiment_id"] == row["experiment_id"] and state["active"]:
                row.update(state=state["state"], elapsed_s=state["elapsed_s"], outcome=state["outcome"])
        name = self.store.batch_name(batch_id, data["config"].get("batch_name"))
        data["config"]["batch_name"] = name
        return {**data, "rows": rows, **state, "batch_name": name}

    def _send(self, folder, action, eid):
        write(folder / "commands" / f"{time.time_ns()}-{uuid4().hex}.json",
              dict(action=action, experiment_id=eid))

    def command(self, action, *, batch_id=None, experiment_id=None):
        if action not in ("pause", "resume", "skip", "stop"):
            raise ValueError("未知实验操作")
        state = self.status()
        if not state["active"]:
            raise ValueError("当前没有运行中的队列")
        if batch_id and batch_id != state["batch_id"]:
            raise ValueError("批次已切换，请核对当前队列")
        if action != "stop" and experiment_id is not None and experiment_id != state.get("experiment_id"):
            raise ValueError("实验已切换，请核对当前轮次")
        self._send(self.path(state["batch_id"]), action, state.get("experiment_id"))

    def close_web(self):
        state = self.status()
        if state["active"]:
            raise RuntimeError("请先停止自动实验")
        if state["state"] == "INTERRUPTED" and state.get("experiment_id"):
            folder = self.path(state["batch_id"]) / state["experiment_id"]
            children = read(folder / "processes.json", {})
            # Both subprocesses exit on pipe EOF. Allow Kit to release the GPU
            # before starting another scene after an unexpected worker exit.
            deadline = time.monotonic() + 40
            while any(p and process_id(p[0]) == p for p in children.values()):
                if time.monotonic() >= deadline:
                    raise RuntimeError("上一轮仿真仍在退出，请稍后恢复")
                time.sleep(.2)
        if not state.get("online"):
            return
        folder = self.path(state["batch_id"])
        self._send(folder, "close", None)
        deadline = time.monotonic() + 6
        while self._status(folder)["online"]:
            if time.monotonic() > deadline:
                raise RuntimeError("固定网页仍在释放端口，请稍后重试")
            time.sleep(.05)

    def start(self, config):
        config, rows = prepare(config, self.store)
        if config["skills_enabled"] and config["version"] not in plan_choices(self.store):
            raise ValueError("原技能方案已归档，请重新选择")
        if not config["batch_name"]:
            config["batch_name"] = time.strftime("自动实验 %Y-%m-%d %H:%M:%S")
        return self._launch(uuid4().hex, config, rows)

    def resume(self, batch_id):
        return self._launch(batch_id)

    def _launch(self, batch_id, config=None, rows=None):
        folder = self.path(batch_id)
        with (self.root / "launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.close_web()
            if config is None:
                previous = self.status(batch_id)
                if previous["state"] not in ("INTERRUPTED", "STOPPED", "ERROR"):
                    raise ValueError("只能恢复已中断或已停止的队列")
                if all(r.get("final") for r in previous["rows"]):
                    raise ValueError("此批次已经全部完成")
                if previous["config"]["version"] not in self.store.versions():
                    raise ValueError("原始技能库版本不可用")
                for file in (folder / "commands").glob("*.json"):
                    file.unlink()
            else:
                folder.mkdir(mode=0o700)
                (folder / "commands").mkdir()
                write(folder / "queue.json", rows)
                write(folder / "batch.json", dict(config=config, created=time.time(), batch_id=batch_id))
            ready = folder / "ready.json"
            ready.unlink(missing_ok=True)
            python = os.environ.get("SKYRUA_PY") or str(Path.home() / "miniforge3/envs/skyrua/bin/python")
            with (folder / "worker.log").open("ab") as log:
                proc = subprocess.Popen([python, "-u", "-m", "automation.worker", batch_id],
                                        cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 30
            while not ready.exists():
                if proc.poll() is not None:
                    raise RuntimeError(f"调度器启动失败，查看 {folder / 'worker.log'}")
                if time.monotonic() > deadline:
                    proc.terminate()
                    raise RuntimeError("调度器启动超时")
                time.sleep(.05)
            info = read(ready)
            if info.get("error"):
                raise RuntimeError(info["error"])
            write(self.latest, batch_id)
            return batch_id

    def export(self, batch_id, folder):
        status = self.status(batch_id)
        records = [read(p) for p in self.path(batch_id).glob("*/record.json")]
        records.sort(key=lambda r: (r["index"], r["attempt"]))
        for record in records:
            record["batch_name"] = status["batch_name"]
        prefix = Path(folder) / f"roborua-{batch_id}"
        prefix.parent.mkdir(parents=True, exist_ok=True)
        write(prefix.with_suffix(".json"), dict(batch_id=batch_id, batch_name=status["batch_name"],
                                                config=status["config"], queue=status["rows"], attempts=records))
        with prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as file:
            columns = list(dict.fromkeys(k for r in records for k in r)) or ["experiment_id", "episode_id"]
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for r in records:
                writer.writerow({k: encode(v) if isinstance(v, (dict, list)) else v for k, v in r.items()})
        return [str(prefix.with_suffix(ext)) for ext in (".csv", ".json")]
