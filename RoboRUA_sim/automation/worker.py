"""A single writer owns the queue. Browser threads can act on the current attempt only."""
from contextlib import ExitStack
import json
import os
import signal
import sys
import threading
import time
import traceback
from uuid import uuid4

from evolution.store import occupancy
from .controller import BUDGET_FIELDS, Controller, SCENES, process_id, state_dir, read, task_budget, write
from .metrics import budget_status, feedback, save_attempt, score_fields, snapshot
from .runtime import Cancelled, Runtime
from .web import AutoHandler, Conflict
from sky_board import BOARD_PORT, Server, board_key, check_sandbox
from skyrua.real.session import CELL_S

INTERACTIVE = ("WAITING_AGENT", "RUNNING")
REPORT = ("strategy", "completed", "skills", "reason", "reusable", "improvement")
TERMINALS = ("native_success", "native_failure", "native_timeout", "native_invalid", "step_budget",
             "explore_success", "explore_failure", "explore_invalid", "training_timeout", "wall_timeout")


def outcome(reason, folder):
    native = read(folder / "result.json", {})
    extended = read(folder / "exploration.json", {})
    if reason == "skipped":
        return "SKIPPED"
    if reason in ("native_invalid", "explore_invalid", "error", "interrupted"):
        return "ERROR"
    if native.get("invalid") or (extended.get("applicable") and extended.get("invalid")):
        return "ERROR"
    scores = score_fields(native, extended)
    if scores["native_success"] or scores["exploration_success"]:
        return "SUCCESS"
    if reason in ("native_timeout", "training_timeout", "step_budget", "wall_timeout", "agent_timeout"):
        return "TIMEOUT"
    return "FAILED"


class Trial:
    def __init__(self, folder, meta, store):
        self.rt = Runtime(folder, meta, store)
        self.id = meta["experiment_id"]
        self.episode = meta["episode_id"]
        self.born = self.interaction = time.monotonic()
        self.ready = self.started = self.paused = self.finished = self.deadline = None
        self.inflight = False
        self.requests = set()
        self.ending = self.reason = self.outcome = ""
        self.reported = False
        self.feedback = None
        self.clock = {}
        self.scores = {}
        self.camera = None
        self.switches = self.recoveries = 0
        self.pause_s = self.wait_pause_s = 0.

    def times(self):
        now = self.finished or self.paused or time.monotonic()
        load = (self.ready or now) - self.born
        wait = (self.started or now) - (self.ready or now) - self.wait_pause_s
        active = (now - self.started - self.pause_s) if self.started else 0.
        return dict(load_s=round(load, 3), agent_wait_s=round(max(0., wait), 3),
                    elapsed_s=round(max(0., active), 3), paused_s=round(self.pause_s + self.wait_pause_s, 3))

    def stats(self, index):
        return dict(index=index, **self.times(), camera_switches=self.switches, recoveries=self.recoveries,
                    termination=self.reason, outcome=self.outcome)

    def end(self, reason):
        if not self.ending:
            self.ending = reason
            self.rt.control("end")

    def wall_expired(self, now):
        return (self.started is not None and self.rt.meta["budget_clock"] == "wall"
                and now - self.rt.active_since >= self.rt.meta["budget_s"])

    def resume(self):
        duration = time.monotonic() - self.paused
        self.interaction += duration
        if self.started:
            self.pause_s += duration
            self.rt.active_since = self.started + self.pause_s
        else:
            self.wait_pause_s += duration
        self.paused = None
        self.rt.control("run" if self.started else "wait")


class Batch:
    def __init__(self, batch_id):
        controller = Controller()
        self.store = controller.store
        self.folder = controller.path(batch_id)
        self.batch_id = batch_id
        self.config = read(self.folder / "batch.json")["config"]
        self.rows = read(self.folder / "queue.json")
        # Resume the saved draw and attempt IDs, even for pre-training queues.
        self.config.pop("step_budget", None)
        for row in self.rows:
            if not row.get("final"):
                row.update(task_budget(row["task"], row["variant"], row["mode"], self.config["timeout_s"]))
        self.port = int(os.environ.get("ROBORUA_AUTOMATION_PORT", BOARD_PORT))
        self.process = process_id(os.getpid())
        self.lock = threading.RLock()
        self.state = "IDLE"
        self.active = True
        self.web = self.stop = self.exit = False
        self.seen = self.last_save = 0.
        self.index = next((i for i, row in enumerate(self.rows) if not row.get("final")), 0)
        self.trial = None
        self.logs = []
        self.key = board_key(state_dir())
        self.counts()

    def counts(self):
        done = [r for r in self.rows if r.get("final")]
        successes = sum(r["outcome"] == "SUCCESS" for r in done)
        evaluated = [r for r in done if r["outcome"] in ("SUCCESS", "FAILED", "TIMEOUT")]
        self.scores = dict(total=len(self.rows), completed=len(done), successes=successes,
                           failures=len(evaluated) - successes, progress=len(done) / len(self.rows),
                           skipped=sum(r["outcome"] == "SKIPPED" for r in done),
                           errors=sum(r["outcome"] == "ERROR" for r in done),
                           average_s=sum(r["elapsed_s"] for r in evaluated) / len(evaluated) if evaluated else None)

    def log(self, text):
        line = time.strftime("%H:%M:%S  ") + text
        print(line, flush=True)
        self.logs = self.logs[-59:] + [line]

    def transition(self, state):
        with self.lock:
            self.state = state
            t = self.trial
            self.log(f"{self.index + 1}/{len(self.rows)}  {state}  " + (t.reason if t else ""))
            with (self.folder / "transitions.jsonl").open("a") as file:
                event = dict(at=time.time(), state=state, experiment_id=t.id if t else None)
                file.write(json.dumps(event) + "\n")
            self.checkpoint(force=True)

    def summary(self):
        t = self.trial
        row = self.rows[self.index]
        clock = t.clock if t else {}
        times = t.times() if t else dict(elapsed_s=0., load_s=0., agent_wait_s=0.)
        budget = {key: row[key] for key in BUDGET_FIELDS if key in row}
        if budget.get("budget_clock"):
            budget.update(budget_status(row, clock, times["elapsed_s"]))
        return dict(batch_id=self.batch_id, state=self.state, active=self.active, index=self.index,
                    experiment_id=t.id if t else "", episode_id=t.episode if t else "",
                    **times, **budget, **(t.scores if t else {}),
                    steps=clock.get("steps", 0), physics_steps=clock.get("steps", 0),
                    sim_s=clock.get("sim_s", 0.), connected=time.monotonic() - self.seen < 20,
                    outcome=t.outcome if t else "", reason=t.reason if t else "",
                    loading=t.rt.loading if t and self.state == "LOADING" else "",
                    **{k: row[k] for k in ("task", "robot", "variant", "mode", "seed", "eval_seed", "attempt")},
                    **self.scores)

    def checkpoint(self, force=False):
        with self.lock:
            now = time.monotonic()
            if not force and (not self.active or now - self.last_save < .35):
                return
            self.last_save = now
            write(self.folder / "status.json", dict(**self.summary(), logs=self.logs, process=self.process,
                                                   web=self.web, port=self.port))

    def public_state(self):
        with self.lock:
            self.seen = time.monotonic()
            state = self.summary()
            c, t = self.config, self.trial
            nxt = self.index + 1
            state.update(title=SCENES[state["task"]]["title_zh"], version=c["version"],
                         skills_enabled=c["skills_enabled"], timeout_s=state.get("budget_s"),
                         agent_timeout_s=c["agent_timeout_s"],
                         next_title=SCENES[self.rows[nxt]["task"]]["title_zh"] if nxt < len(self.rows) else "")
            if not t or self.state in ("LOADING", "SAVING", "TRANSITIONING", "COMPLETED", "STOPPED"):
                return state
            rt = t.rt
            state.update(rt.public, cameras=rt.cameras, feedback=t.feedback, busy=t.inflight,
                         images=[f"/api/{t.id}/reference/0.jpg"] if rt.photo else [],
                         report_remaining_s=max(0., t.deadline - self.seen) if t.deadline else None)
        board = rt.run.state(-1, 0) if rt.run and rt.run.process else None
        if board:
            panel = board.get("evolution", {})
            state.update(arms=board.get("arms", {}), held=bool(board.get("held")),
                         busy=bool(board.get("busy") or state["busy"]), moving=bool(board.get("moving")),
                         cells_rev=board.get("cells_rev"), skills=panel.get("skills", []),
                         prompt=panel.get("prompt", ""))
        return state

    def current(self, eid):
        if not self.active or not self.trial or self.trial.id != eid:
            raise Conflict("实验已切换，请重新读取本轮任务")
        return self.trial

    def resource(self, eid):
        with self.lock:
            rt = self.current(eid).rt
            if not rt.run or self.state in ("LOADING", "TRANSITIONING", "SAVING"):
                raise Conflict("本轮观测暂不可用")
            return rt

    def action(self, eid, action, body):
        with self.lock:
            t = self.current(eid)
            self.seen = time.monotonic()
            if action == "heartbeat":
                return dict(ok=True)
            if action == "report":
                if self.state != "REPORTING" or t.reported or self.seen >= t.deadline:
                    raise Conflict("当前不接受总结")
                if type(body.get("self_success")) is not bool or any(
                        not isinstance(body.get(k), str) or not 0 < len(body[k].strip()) <= 4000 for k in REPORT):
                    raise Conflict("请填写六项总结（每项最多 4000 字）和自评")
                write(t.rt.folder / "report.json", {k: body[k] for k in (*REPORT, "self_success")})
                t.reported = True
                return dict(ok=True)
            if self.state not in INTERACTIVE or t.ending:
                raise Conflict("当前阶段不接受此操作")
            if t.wall_expired(self.seen):
                raise Conflict("时间预算已用尽，正在完成终判")
            if action == "camera":
                camera = body.get("camera")
                if camera not in t.rt.cameras:
                    raise Conflict("未知相机")
                if camera != t.camera:
                    t.switches += 1
                    t.camera = camera
                    t.interaction = self.seen
                return dict(ok=True)
            if action in ("end", "give_up"):
                t.end("agent_end" if action == "end" else "give_up")
                return dict(ok=True)
            run = t.rt.run
            if action == "start":
                if self.state != "WAITING_AGENT" or t.inflight or (run.state(-1, 0) or {}).get("busy", True):
                    raise Conflict("请等待试算完成并确认本轮就绪")
                t.started = t.interaction = time.monotonic()
                t.rt.active_since = t.started
                t.rt.control("run")
                while (clock := t.rt.clock()).get("phase") == "waiting":
                    if time.monotonic() - t.started > 5 or t.rt.sim.poll() is not None:
                        t.end("error")
                        raise Conflict("场景未能启动，请等待本轮结算")
                    time.sleep(.01)
                t.clock = clock
                if clock.get("phase") == "ended":
                    t.ending = clock["reason"]
                    return dict(ok=True, ended=True)
                if clock.get("phase") != "running":
                    t.end("error")
                    raise Conflict("仿真启动异常，正在保存本轮记录")
                self.transition("RUNNING")
                return dict(ok=True)
            if action == "code":
                rid = body.get("request_id")
                if not isinstance(rid, str) or not 1 <= len(rid) <= 160 or rid in t.requests:
                    raise Conflict("重复或缺少请求编号，请核对本轮执行记录")
                if body.get("phase") != self.state or t.inflight:
                    raise Conflict("阶段已切换或上一段代码尚未完成")
                if self.state == "RUNNING" and t.rt.clock().get("phase") != "running":
                    raise Conflict("正在同步物理时钟，请先核对实验状态")
                code = body.get("code")
                if not isinstance(code, str) or not code.strip():
                    raise Conflict("代码不能为空")
                t.requests.add(rid)
                t.inflight = True
                # The board wait must cover an entire long training cell plus
                # its final observation. It never triggers a second submission.
                payload = dict(code=code, timeout_s=CELL_S + 30)
            else:
                payload = {"hold": True} if action == "halt" else {}
            t.interaction = self.seen

        # Capture this exact private session before releasing the lock. A late
        # response can update only its own Trial, even when a new one is live.
        try:
            _, data, _ = run.ask("POST", "/" + action, json.dumps(payload).encode(),
                                 timeout=CELL_S + 45 if action == "code" else 30)
            answer = json.loads(data)
            if action == "code":
                t.feedback = feedback(self.store, t.episode, answer)
                for picture in answer.get("pictures", []):
                    picture["url"] = f"/api/{eid}/picture/{picture['n']}.jpg"
            elif action == "go_on" and answer.get("ok"):
                t.recoveries += 1
            return answer
        finally:
            with self.lock:
                if action == "code":
                    t.inflight = False
                t.interaction = t.paused or time.monotonic()

    def commands(self):
        with self.lock:
            t = self.trial
            for path in sorted((self.folder / "commands").glob("*.json")):
                command = read(path)
                path.unlink()
                action = command["action"]
                if action == "close" and not self.active:
                    self.exit = True
                if action == "stop":
                    self.stop = True
                if not t or command["experiment_id"] != t.id:
                    continue
                if action == "skip" and self.state not in ("SAVING", "TRANSITIONING"):
                    t.end("skipped")
                    t.reported = True
                elif (action == "pause" and self.state in INTERACTIVE and not t.ending
                      and not t.wall_expired(time.monotonic())):
                    t.paused = time.monotonic()
                    t.rt.control("pause")
                    self.transition("PAUSED")
                elif action == "resume" and self.state == "PAUSED" and not t.ending:
                    t.resume()
                    self.transition("RUNNING" if t.started else "WAITING_AGENT")
            if self.stop and t and self.active and self.state not in ("SAVING", "TRANSITIONING"):
                t.end("stopped")
            self.checkpoint()

    def loading(self):
        progress = self.trial.rt.folder / "progress.log"
        if not self.trial.rt.run and progress.exists() and progress.stat().st_size:
            with progress.open("rb") as file:
                file.seek(max(0, progress.stat().st_size - 4096))
                lines = file.readlines()
            if lines and lines[-1].endswith(b"\n"):
                self.trial.rt.loading = json.loads(lines[-1])["message"]
        self.commands()
        if self.trial.ending:
            raise Cancelled

    def operate(self, t):
        t.rt.start(self.loading)
        self.transition("READY")
        t.ready = t.interaction = time.monotonic()
        t.camera = t.rt.cameras[0]
        self.transition("WAITING_AGENT")
        last_progress = time.monotonic()
        while True:
            self.commands()
            with self.lock:
                now = time.monotonic()
                previous = t.clock
                t.clock = t.rt.clock()
                if not t.wall_expired(now) or t.clock.get("steps") != previous.get("steps"):
                    last_progress = now
                if t.clock.get("phase") == "error":
                    raise RuntimeError("仿真时钟异常")
                if t.ending:
                    return t.ending
                if t.clock.get("ended"):
                    if t.clock.get("reason") == "end":
                        raise RuntimeError("仿真在收到终止命令前退出")
                    return t.clock["reason"]
                if t.rt.sim.poll() is not None or t.rt.run.process.poll() is not None:
                    raise RuntimeError("本轮仿真或控制进程中断")
                if not t.paused:
                    # Continuous deadlines are enforced on the Kit thread. Allow
                    # the native evaluator to finish its final physical interval.
                    if t.wall_expired(now):
                        if now - last_progress > 30:
                            raise TimeoutError("仿真未完成时间预算终判")
                    elif not t.inflight and now - t.interaction >= self.config["agent_timeout_s"]:
                        return "agent_timeout"
            time.sleep(.05)

    def execute(self, row):
        folder = self.folder / row["experiment_id"]
        folder.mkdir(mode=0o700, exist_ok=True)
        meta = {k: self.config[k] for k in ("agent_name", "agent_model", "version", "skills_enabled",
                                            "agent_timeout_s", "report_timeout_s")}
        meta.update({k: row[k] for k in BUDGET_FIELDS}, timeout_s=row["budget_s"])
        meta.update({k: row[k] for k in ("task", "robot", "seed", "variant", "eval_seed", "mode", "repeat",
                                        "experiment_id", "episode_id", "attempt")})
        meta.update(batch_id=self.batch_id, index=self.index,
                    batch_name=self.store.batch_name(self.batch_id, self.config.get("batch_name")),
                    category=SCENES[row["task"]]["category"],
                    result_path=str(folder / "result.json"), source="SkyRUA Automatic", description="")
        self.store.start(meta)
        t = Trial(folder, meta, self.store)
        with self.lock:
            self.trial = t
            self.log(f"{row['task']} · {row['robot']} · s{row['seed']} · 第 {row['attempt']} 次")
            self.transition("LOADING")
        try:
            try:
                reason = self.operate(t)
            except Cancelled:
                reason = t.ending
            except Exception as exc:
                traceback.print_exc()
                self.log(f"本轮异常 · {exc} · 详见 {self.folder / 'worker.log'}")
                reason = "error"
            with self.lock:
                t.ending = reason
                if t.paused:
                    duration = time.monotonic() - t.paused
                    if t.started:
                        t.pause_s += duration
                    else:
                        t.wait_pause_s += duration
                    t.paused = None
                t.finished = time.monotonic()
            try:
                t.rt.freeze()
                t.clock = t.rt.clock()
                if t.ready is not None and t.clock.get("phase") != "ended":
                    raise RuntimeError(t.clock.get("reason") or "仿真未确认终局冻结")
                if t.clock.get("reason") in TERMINALS:
                    reason = t.clock["reason"]
            except Exception as exc:
                traceback.print_exc()
                self.log(f"终局冻结异常 · {exc}")
                reason = "error"
            t.reason = reason
            t.outcome = outcome(reason, folder)
            t.scores = score_fields(read(folder / "result.json", {}), read(folder / "exploration.json"))
            write(folder / "verdict.json", t.stats(self.index))
            self.transition(t.outcome)
            if reason not in ("stopped", "skipped") and not self.stop and self.config["report_timeout_s"]:
                t.deadline = time.monotonic() + self.config["report_timeout_s"]
                self.transition("REPORTING")
                while not self.stop and not t.reported and time.monotonic() < t.deadline:
                    self.commands()
                    time.sleep(.08)
            self.transition("SAVING")
        finally:
            t.rt.close()
        return save_attempt(self.store, folder, row, t.stats(self.index))

    def recover(self, row):
        folder = self.folder / row["experiment_id"]
        if not folder.exists():
            return None
        record = read(folder / "record.json")
        if record:
            return record
        try:
            ep = self.store.episode(row["episode_id"])
        except KeyError:
            if any(folder.iterdir()):
                row.update(experiment_id=uuid4().hex, episode_id=uuid4().hex)
                write(self.folder / "queue.json", self.rows)
            return None
        if ep.get("metrics") and ep.get("ended"):
            return snapshot(folder, ep, ep["metrics"], ep.get("agent_report"), ep.get("exploration"))
        verdict = read(folder / "verdict.json")
        if verdict:
            return save_attempt(self.store, folder, row, verdict)
        old = read(self.folder / "previous.json", {})
        elapsed = old.get("elapsed_s", 0.) if old.get("experiment_id") == row["experiment_id"] else 0.
        clock = read(folder / "clock.json", {})
        reason = "interrupted"
        if clock.get("phase") == "ended" and clock.get("reason") not in ("", "end"):
            reason = clock["reason"]
        return save_attempt(self.store, folder, row, dict(index=self.index, load_s=None, agent_wait_s=None,
                            paused_s=None, elapsed_s=elapsed, camera_switches=None, recoveries=None,
                            termination=reason, outcome=outcome(reason, folder)))

    def advance(self, row, record):
        interrupted = record["termination"] in ("interrupted", "stopped")
        retry = (record["outcome"] != "SUCCESS" and record["termination"] != "skipped"
                 and row["retries_used"] < self.config["retries"])
        if interrupted or retry:
            row.update(experiment_id=uuid4().hex, episode_id=uuid4().hex, attempt=row["attempt"] + 1,
                       retries_used=row["retries_used"] + int(not interrupted), state="PENDING", elapsed_s=0.,
                       outcome="", final=False)
        else:
            row.update(state=record["outcome"], outcome=record["outcome"], termination=record["termination"],
                       elapsed_s=record["elapsed_s"], final=True)
        write(self.folder / "queue.json", self.rows)
        self.counts()

    def run(self):
        for i, row in enumerate(self.rows):
            if row.get("final"):
                continue
            with self.lock:
                self.trial = None
                self.index = i
            while not row.get("final") and not self.stop:
                record = self.recover(row)
                if not record:
                    record = self.execute(row)
                with self.lock:
                    self.advance(row, record)
                    self.transition("TRANSITIONING")
                self.commands()
            if self.stop:
                break

    def serve(self):
        handler = type("ExperimentHandler", (AutoHandler,), {"manager": self})
        check_sandbox()
        with Server((self.config["host"], self.port), handler) as server:
            self.port = server.server_port
            with ExitStack() as locks:
                locks.enter_context(occupancy(True))
                locks.enter_context(self.store.library_lock(automatic=True))
                self.store.library(self.config["version"])
                write(self.folder / "previous.json", read(self.folder / "status.json", {}))
                write(self.folder / "queue.json", self.rows)
                self.web = True
                self.transition("IDLE")
                threading.Thread(target=server.serve_forever, daemon=True).start()
                write(self.folder / "ready.json", {"ok": True})
                self.run()
            self.active = False
            self.transition("STOPPED" if self.stop else "COMPLETED")
            while not self.exit:
                self.commands()
                time.sleep(.25)
            server.shutdown()
            self.web = False
            self.checkpoint(force=True)


def main():
    os.umask(0o077)
    batch = Batch(sys.argv[1])
    def shutdown(*_):
        batch.stop = batch.exit = True
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    try:
        batch.serve()
    except Exception as exc:
        traceback.print_exc()
        batch.active = batch.web = False
        batch.log(str(exc))
        batch.transition("ERROR")
        write(batch.folder / "ready.json", dict(error=str(exc)))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
