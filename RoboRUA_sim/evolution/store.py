"""Transactional episode journal and immutable, review-gated library snapshots."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time
from uuid import uuid4


def clean_batch_name(name):
    if not isinstance(name, str):
        raise ValueError("批次名称应为文本")
    name = name.strip()
    if len(name) > 80 or not name.isprintable():
        raise ValueError("批次名称最多 80 个字符，不能包含换行或控制字符")
    return name


def batch_title(batch_id, name=None):
    if not batch_id:
        return "手动实验"
    return name or f"批次 {batch_id[:8]}"


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def program_hash(skill, *, legacy=False):
    fields = ("program", "parameters", "preconditions", "limits", "perception", "dependencies",
              "effects", "start_width_mm", "requires", "robots")
    if skill.get("transfer_from") and not legacy:
        # Transfers additionally require an empty gripper during execution.
        fields += ("transfer_from",)
    return fingerprint({name: skill.get(name) for name in fields})


def directory():
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    return Path(os.environ.get("ROBORUA_DATA") or state / "roborua-sim/evolution").resolve()


@contextmanager
def occupancy(exclusive, *, root=None):
    """Shared for recording sessions, exclusive for skill validation and automated batches."""
    path = root or directory()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (path / "activity.lock").open("a") as file:
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        try:
            fcntl.flock(file, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("仿真或技能验证占用中，请等当前任务结束") from None
        yield


class Store:
    def __init__(self, root=None):
        self.root = Path(root or directory()).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = self.root / "experience.sqlite3"
        with self.connection() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS episodes(
                    id TEXT PRIMARY KEY, meta TEXT NOT NULL, started REAL, ended REAL,
                    marked INTEGER DEFAULT 0, note TEXT DEFAULT '', summary TEXT, native TEXT);
                CREATE TABLE IF NOT EXISTS events(
                    episode TEXT REFERENCES episodes(id), kind TEXT, seq INTEGER, data TEXT,
                    PRIMARY KEY(episode,kind,seq));
                CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS versions(version INTEGER PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS skill_plans(
                    id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, members TEXT NOT NULL,
                    version INTEGER REFERENCES versions(version));
                CREATE TABLE IF NOT EXISTS retired_skills(member TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS batch_names(batch_id TEXT PRIMARY KEY, name TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS by_batch ON episodes(
                    COALESCE(json_extract(meta,'$.batch_id'),''), started DESC, ended);
                CREATE INDEX IF NOT EXISTS by_result ON episodes(json_extract(meta,'$.result_path'));
                CREATE INDEX IF NOT EXISTS skill_calls ON events(episode)
                    WHERE kind='actions' AND json_extract(data,'$.name')='skills.run';
            """)
            db.execute("INSERT OR IGNORE INTO versions VALUES (0,?)",
                       (encode(dict(version=0, operation="初始空库", skills=[])),))

    @contextmanager
    def connection(self, write=False):
        db = sqlite3.connect(self.path, timeout=15)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            with db:
                yield db
        finally:
            db.close()

    def start(self, meta):
        eid = meta.get("episode_id") or uuid4().hex
        started = time.time()
        with self.connection(True) as db:
            path = meta.get("result_path")
            if path:
                matches = db.execute("UPDATE episodes SET meta=json_set(meta,'$.shared_result',json('true')) "
                                     "WHERE json_extract(meta,'$.result_path')=?", (path,))
                if matches.rowcount:
                    meta = dict(meta, shared_result=True)
            db.execute("INSERT INTO episodes(id,meta,started) VALUES(?,?,?)", (eid, encode(meta), started))
            if meta.get("batch_id") and meta.get("batch_name"):
                # The worker may still be running with the launch-time name after a rename.
                db.execute("INSERT OR IGNORE INTO batch_names VALUES (?,?)",
                           (meta["batch_id"], clean_batch_name(meta["batch_name"])))
        return eid

    def update_meta(self, eid, **fields):
        with self.connection(True) as db:
            self._update_meta(db, eid, fields)

    @staticmethod
    def _update_meta(db, eid, fields):
        row = db.execute("SELECT meta FROM episodes WHERE id=?", (eid,)).fetchone()
        if not row:
            raise KeyError(eid)
        meta = json.loads(row["meta"])
        if fields.get("experiment_id", meta.get("experiment_id")) != meta.get("experiment_id"):
            raise ValueError("实验与 Episode 不匹配")
        if fields.get("batch_id", meta.get("batch_id")) != meta.get("batch_id"):
            raise ValueError("不能将实验移到另一批次")
        db.execute("UPDATE episodes SET meta=? WHERE id=?", (encode({**meta, **fields}), eid))

    def library_lock(self, *, automatic=False):
        return self.library_lock_for(self.root, exclusive=automatic)

    @staticmethod
    @contextmanager
    def library_lock_for(root, *, exclusive):
        with (root / "library.lock").open("a") as file:
            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            try:
                fcntl.flock(file, mode | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("自动实验、技能验证或版本更新进行中，请稍后重试") from None
            yield

    def event(self, eid, kind, seq, data):
        with self.connection(True) as db:
            db.execute("INSERT INTO events VALUES(?,?,?,?) ON CONFLICT(episode,kind,seq) "
                       "DO UPDATE SET data=excluded.data", (eid, kind, seq, encode(data)))

    def finish(self, eid, report=None, native=None, *, fields=None, mark_ended=True):
        with self.connection(True) as db:
            if fields is not None:
                self._update_meta(db, eid, fields)
            db.execute("UPDATE episodes SET ended=COALESCE(ended,?),summary=COALESCE(?,summary),"
                       "native=COALESCE(?,native) WHERE id=?",
                       (time.time() if mark_ended else None, encode(report) if report is not None else None,
                        encode(native) if native is not None else None, eid))

    def annotate(self, eid, marked, note):
        with self.connection(True) as db:
            if not db.execute("UPDATE episodes SET marked=?, note=? WHERE id=?", (bool(marked), note, eid)).rowcount:
                raise KeyError(eid)

    def delete_episodes(self, ids):
        """Delete a checked batch and its private replay frames, preserving shared outputs."""
        ids = tuple(set(ids))
        if not ids:
            return 0
        frames = self.root / "frames"
        if frames.is_symlink() or any(not eid or Path(eid).name != eid or eid == ".." for eid in ids):
            raise ValueError("实验回放目录无效")
        # The same shared lock used by recording prevents removing data in use
        # by skill validation or by an automatic batch being finalized.
        with occupancy(False, root=self.root):
            with self.connection(True) as db:
                selected = (encode(ids),)
                rows = db.execute("SELECT id, ended FROM episodes WHERE id IN "
                                  "(SELECT value FROM json_each(?))", selected).fetchall()
                if any(row["ended"] is None for row in rows):
                    raise ValueError("所选实验仍在记录中，请结束实验后重试")
                db.execute("DELETE FROM events WHERE episode IN (SELECT value FROM json_each(?))", selected)
                db.execute("DELETE FROM episodes WHERE id IN (SELECT value FROM json_each(?))", selected)

            # Only remove files after the journal transaction has committed.
            # A result JSON or batch directory can be shared by other sessions.
            failures = 0
            for row in rows:
                try:
                    shutil.rmtree(frames / row["id"])
                except FileNotFoundError:
                    pass
                except OSError:
                    failures += 1
            return failures

    def sync_result(self, path):
        """Keep the simulator's verdict even when the Web session closes first."""
        native = json.loads(path.read_text()) if path.is_file() else None
        with self.connection(True) as db:
            db.execute("UPDATE episodes SET ended=COALESCE(ended,?),native=COALESCE(?,native) "
                       "WHERE json_extract(meta,'$.result_path')=?",
                       (time.time(), encode(native) if native else None, str(path)))

    def _read_episode(self, row, full):
        meta = json.loads(row["meta"])
        report = json.loads(row["summary"] or "{}")
        native = json.loads(row["native"] or "{}")
        if not native.get("ended") and meta.get("result_path"):
            try:
                native = json.loads(Path(meta["result_path"]).read_text())
            except (OSError, ValueError):
                pass
        valid = native.get("ended") and not native.get("invalid") and not meta.get("shared_result")
        success = native.get("success") if valid else None
        extended = meta.get("exploration") or {}
        scored = (valid and extended.get("applicable") and extended.get("ended")
                  and not extended.get("invalid"))
        extended_success = extended.get("success") if scored else None
        extended_score = extended.get("score") if scored else None
        learning_success = extended_success if extended_success is not None else success
        entry = {**meta, "id": row["id"], "started": row["started"], "ended": row["ended"],
                 "marked": bool(row["marked"]), "note": row["note"], "summary": report.get("note", ""),
                 "success": success, "native_score": native.get("score") if valid else None,
                 "extended_success": extended_success, "extended_score": extended_score,
                 "learning_success": learning_success}
        metrics = meta.get("metrics") or {}
        if meta.get("batch_id"):
            entry["batch_name"] = batch_title(meta["batch_id"], row["display_name"] or meta.get("batch_name"))
            entry.setdefault("index", metrics.get("index"))
        if metrics.get("trajectory_path"):
            entry.update(trajectory_path=metrics["trajectory_path"], trajectory_samples=metrics.get("trajectory_samples"))
        if full:
            entry.update(native=native, report=report, cells=[], actions=[], memory_events=[])
        else:
            entry.pop("layout", None)
        return entry

    def batch_names(self):
        with self.connection() as db:
            return dict(db.execute("SELECT batch_id, name FROM batch_names"))

    def batch_name(self, batch_id, default=None):
        with self.connection() as db:
            row = db.execute("SELECT name FROM batch_names WHERE batch_id=?", (batch_id,)).fetchone()
        return batch_title(batch_id, row[0] if row else default)

    def rename_batch(self, batch_id, name):
        name = clean_batch_name(name)
        if not batch_id or not name:
            raise ValueError("请选择自动实验批次并输入名称")
        with self.connection(True) as db:
            exists = db.execute("SELECT 1 FROM episodes WHERE COALESCE(json_extract(meta,'$.batch_id'),'')=? LIMIT 1",
                                (batch_id,)).fetchone()
            if not exists:
                raise ValueError("找不到此批次的实验记录")
            db.execute("INSERT INTO batch_names VALUES (?,?) ON CONFLICT(batch_id) DO UPDATE SET name=excluded.name",
                       (batch_id, name))
        return name

    def batches(self):
        """One group per batch ID. A retried round has a separate episode for each attempt."""
        with self.connection() as db:
            rows = db.execute("""
                SELECT grouped.*, names.name FROM (
                    SELECT COALESCE(json_extract(meta,'$.batch_id'),'') AS batch_id,
                           MIN(started) AS started, MAX(started) AS latest, COUNT(*) AS count, COUNT(ended) AS ended
                    FROM episodes GROUP BY 1
                ) grouped LEFT JOIN batch_names names USING(batch_id)
                ORDER BY latest DESC, batch_id
            """)
            return [dict(batch_id=r["batch_id"], batch_name=batch_title(r["batch_id"], r["name"]),
                         started=r["started"], latest=r["latest"], count=r["count"], ended=r["ended"]) for r in rows]

    def batch_for_episode(self, eid):
        with self.connection() as db:
            row = db.execute("SELECT json_extract(meta,'$.batch_id') FROM episodes WHERE id=?", (eid,)).fetchone()
        if not row:
            raise KeyError(eid)
        return row[0] or ""

    @staticmethod
    def _episode_rows(db, batch_id, episode_ids, *, ended_only=False):
        conditions, args = [], []
        if batch_id is not None:
            conditions.append("COALESCE(json_extract(e.meta,'$.batch_id'),'')=?")
            args.append(batch_id)
        if episode_ids is not None:
            conditions.append("e.id IN (SELECT value FROM json_each(?))")
            args.append(encode(list(episode_ids)))
        if ended_only:
            conditions.append("e.ended IS NOT NULL")
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        return db.execute("""
            SELECT e.*, b.name AS display_name FROM episodes e
            LEFT JOIN batch_names b ON b.batch_id=json_extract(e.meta,'$.batch_id')
        """ + where + " ORDER BY e.started DESC, e.rowid DESC", args)

    def episodes(self, batch_id=None, *, episode_ids=None):
        """None reads all records, '' reads manual sessions, and an ID selects only that batch."""
        with self.connection() as db:
            return [self._read_episode(row, False) for row in self._episode_rows(db, batch_id, episode_ids)]

    def analysis_manifest(self, batch_id, episode_ids=None):
        """Freeze membership in one SQL snapshot. No action data, credentials or private scene state is copied."""
        if not isinstance(batch_id, str):
            raise ValueError("请选择一个批次")
        selected = None if episode_ids is None else set(episode_ids)
        if selected == set():
            raise ValueError("请先选择已结束的实验记录")
        fields = ("experiment_id", "task", "robot", "mode", "seed", "eval_seed", "variant", "repeat",
                  "attempt", "version", "outcome", "result_path")
        records = []
        with self.connection() as db:
            rows = self._episode_rows(db, batch_id, selected, ended_only=True)
            for row in rows:
                meta = json.loads(row["meta"])
                metrics = meta.get("metrics") or {}
                folder = self.root / "frames" / row["id"]
                entry = {name: meta.get(name) for name in fields}
                entry.update(episode_id=row["id"], started=row["started"], ended=row["ended"],
                             index=meta.get("index", metrics.get("index")),
                             trajectory_path=metrics.get("trajectory_path") or meta.get("trajectory_path"),
                             frames_path=str(folder) if folder.is_dir() else None)
                records.append(entry)
                name = batch_title(batch_id, row["display_name"] or meta.get("batch_name"))
        if selected is not None and len(records) != len(selected):
            raise ValueError("锁定的记录存在缺失、跨批次或未结束的实验，请重新核对范围")
        if not records:
            raise ValueError("该批次暂无已结束的实验")
        records.reverse()
        report = dict(schema_version=1, created=time.time(), database=str(self.path), batch_id=batch_id,
                      batch_name=name, count=len(records), episode_ids=[item["episode_id"] for item in records],
                      episodes=records)
        folder = self.root / "analysis"
        folder.mkdir(mode=0o700, exist_ok=True)
        path = folder / (time.strftime("%Y%m%d-%H%M%S-") + uuid4().hex + ".json")
        temporary = path.with_name("." + path.name)
        try:
            with temporary.open("x", encoding="utf-8") as output:
                output.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            temporary.chmod(0o400)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def session_version(self, result_path):
        with self.connection() as db:
            row = db.execute("SELECT json_extract(meta,'$.version') FROM episodes "
                             "WHERE json_extract(meta,'$.result_path')=? ORDER BY started DESC LIMIT 1",
                             (str(result_path),)).fetchone()
            return row[0] if row else None

    def episode(self, eid):
        with self.connection() as db:
            row = self._episode_rows(db, None, [eid]).fetchone()
            if not row:
                raise KeyError(eid)
            entry = self._read_episode(row, True)
            for event in db.execute("SELECT kind,data FROM events WHERE episode=? ORDER BY seq", (eid,)):
                entry[event["kind"]].append(json.loads(event["data"]))
            return entry

    def update_run(self, run, **fields):
        run.update(fields)
        with self.connection(True) as db:
            db.execute("UPDATE runs SET data=? WHERE id=?", (encode(run), run["id"]))

    def runs(self):
        with self.connection() as db:
            return [json.loads(row[0]) for row in db.execute("SELECT data FROM runs ORDER BY rowid DESC")]

    def run(self, rid):
        with self.connection() as db:
            return self._lookup(db, "runs", "id", rid)

    @staticmethod
    def _lookup(db, table, field, key):
        row = db.execute(f"SELECT data FROM {table} WHERE {field}=?", (key,)).fetchone()
        if not row:
            raise KeyError(key)
        return json.loads(row[0])

    def versions(self):
        with self.connection() as db:
            return [row[0] for row in db.execute("SELECT version FROM versions ORDER BY version DESC")]

    def library(self, version=None, *, usage=False):
        with self.connection() as db:
            snapshot = self._current(db) if version is None else self._lookup(db, "versions", "version", version)
            if usage and snapshot["skills"]:
                counts = self._usage(db, snapshot["version"])
                for skill in snapshot["skills"]:
                    skill["usage"] = counts.get(skill["id"], {"attempts": 0})
            return snapshot

    @staticmethod
    def _usage(db, version):
        # Runtime history is a view over the journal, never a mutation
        # of the frozen, paired validation evidence.
        rows = db.execute("""
            SELECT json_extract(data,'$.args[0]') AS skill, COUNT(*) AS attempts,
                   AVG(json_extract(data,'$.ok')) AS success_rate,
                   AVG(json_extract(data,'$.ended') - json_extract(data,'$.started')) AS wall_s
            FROM events JOIN episodes ON episodes.id=events.episode
            WHERE kind='actions' AND json_extract(data,'$.name')='skills.run'
              AND json_extract(meta,'$.version')=? AND json_extract(data,'$.ended') IS NOT NULL
              AND json_extract(data,'$.parent') IS NULL
            GROUP BY skill
        """, (version,))
        return {
            row["skill"]: dict(attempts=row["attempts"], success_rate=row["success_rate"],
                               wall_s=round(row["wall_s"], 4))
            for row in rows
        }

    @staticmethod
    def _current(db):
        return json.loads(db.execute("SELECT data FROM versions ORDER BY version DESC LIMIT 1").fetchone()[0])

    @staticmethod
    def next_skill_version(db, skill):
        """An ID keeps its robot and revision sequence across retirement and rollbacks."""
        version = skill.get("version", 1)
        rows = db.execute("""
            SELECT json_extract(item.value,'$.robots[0]'), MAX(json_extract(item.value,'$.version'))
            FROM versions v, json_each(v.data,'$.skills') item
            WHERE json_extract(item.value,'$.id')=? GROUP BY 1
        """, (skill["id"],))
        for robot, latest in rows:
            if [robot] != skill["robots"]:
                raise ValueError("该 ID 已用于另一机型，请使用独立技能 ID")
            version = max(version, latest + 1)
        return version

    @staticmethod
    def check_library(skills):
        by_id = {s["id"]: s for s in skills}
        if len(by_id) != len(skills) or len(skills) > 64:
            raise ValueError("技能 ID 重复或超出 64 项容量，请先合并或淘汰冗余技能")
        def check(sid, chain):
            if sid not in by_id or sid in chain or len(chain) >= 4:
                raise ValueError("技能依赖缺失、循环或调用超过四层")
            for dep in by_id[sid]["dependencies"]:
                check(dep, chain + (sid,))
                if not set(by_id[sid]["robots"]) <= set(by_id[dep]["robots"]):
                    raise ValueError("依赖技能尚未在当前机械臂上验证")
                expected = by_id[sid].get("requires", {}).get(dep)
                child = by_id[dep]
                legacy = child.get("validation", {}).get("hash") == program_hash(child, legacy=True)
                if expected != program_hash(child) and not (legacy and expected == program_hash(child, legacy=True)):
                    raise ValueError("依赖版本变更，请重新验证组合技能")
        for sid in by_id:
            check(sid, ())

    def _save(self, db, skills, operation, *, plan=None):
        self.check_library(skills)
        version = self._current(db)["version"] + 1
        item = dict(version=version, skills=skills, operation=operation, published_at=time.time())
        if plan is not None:
            item.update(plan_id=plan["id"], plan_name=plan["name"])
        db.execute("INSERT INTO versions VALUES (?,?)", (version, encode(item)))
        return version

    @contextmanager
    def _revision(self, expected_version=None):
        from .catalog import activate, archive, library_root

        with self.library_lock(automatic=True):
            with self.connection(True) as db:
                previous = self._current(db)["version"]
                if expected_version is not None and expected_version != previous:
                    raise ValueError("技能库已更新，请刷新并核对新版内容")
                yield db
                snapshot = self._current(db)
                if snapshot["version"] == previous:
                    return
                root = library_root(self.root)
                # File generation failure rolls back the SQL review as well.
                archive(root, snapshot)
            try:
                activate(root, snapshot["version"])
            except (ValueError, OSError) as exc:
                raise RuntimeError(f"库版本已保存，目录切换失败。请运行 python3 -m evolution.catalog sync。{exc}") from exc

    def rollback(self, version, *, expected_version=None):
        with self._revision(expected_version) as db:
            source = self._lookup(db, "versions", "version", version)
            return self._save(db, source["skills"], f"Rollback v{version}")

    def deprecate(self, skill_id, *, expected_version=None):
        with self._revision(expected_version) as db:
            skills = self._current(db)["skills"]
            keep = [s for s in skills if s["id"] != skill_id]
            if len(keep) == len(skills):
                raise KeyError(skill_id)
            return self._save(db, keep, f"Deprecate {skill_id}")

    def reject(self, rid, ids):
        return self._review(rid, ids, False)

    def publish(self, rid, ids):
        return self._review(rid, ids, True)

    @staticmethod
    def check_evidence(candidate, base):
        evidence = candidate.get("validation") or {}
        robots = evidence.get("robots") or {}
        if (not evidence.get("passed") or evidence.get("hash") != program_hash(candidate)
                or evidence.get("library_version", base) != base
                or set(robots) != set(candidate["robots"])
                or not all(result.get("passed") for result in robots.values())):
            raise ValueError(f"{candidate['id']} 未通过该版本的仿真验证")

    def _review(self, rid, ids, publish):
        with self._revision() as db:
            run = self._lookup(db, "runs", "id", rid)
            selected = [c for c in run["candidates"] if c["id"] in ids]
            allowed = {"review"} if publish else {"draft", "failed", "review", "empty"}
            if run["status"] not in allowed or not ids or len(selected) != len(set(ids)):
                raise ValueError("请重新加载待审核候选")
            current = self._current(db)
            skills = {s["id"]: s for s in current["skills"]}
            version = current["version"]
            operations = []
            for candidate in selected:
                if candidate.get("rejected") or candidate.get("published"):
                    raise ValueError("该技能已经审核")
                if not publish:
                    candidate["rejected"] = True
                    continue
                if run["base"] != version:
                    raise ValueError("技能库已更新，请基于新版本重新验证")
                evidence = candidate["validation"]
                self.check_evidence(candidate, version)
                sid = candidate["id"]
                same = next((s for s in skills.values() if program_hash(s) == evidence["hash"]), None)
                prior = skills.get(sid)
                if same and same["id"] != sid:
                    raise ValueError(f"已有等价程序 {same['id']}，请合并来源后复验")
                item = dict(candidate)
                op = "Compose" if item["dependencies"] else "Create"
                if prior:
                    op = "Refine"
                    if program_hash(prior) != evidence["hash"] and any(
                            sid in parent["dependencies"] for parent in skills.values()):
                        raise ValueError("依赖版本变更，请先处理引用此技能的组合技能")
                    if same:
                        op = "Merge"
                        item["sources"] = sorted(set(prior["sources"] + item["sources"]))
                        examples = item.get("examples", []) + prior.get("examples", [])
                        item["examples"] = list({fingerprint(ex): ex for ex in examples}.values())
                        item["validation"] = dict(evidence, robots={**prior["validation"]["robots"], **evidence["robots"]})
                        item["stats"] = {**prior["stats"], **item["stats"]}
                item.update(version=self.next_skill_version(db, item),
                            origin=run.get("source", "learned"), run_id=rid,
                            history=(prior or {}).get("history", []) + [rid])
                skills[sid] = item
                operations.append(f"{op} {sid}")
                candidate["published"] = version + 1
            if publish:
                version = self._save(db, list(skills.values()), ", ".join(operations))
            if all(c.get("published") or c.get("rejected") or not c["validation"].get("passed")
                   for c in run["candidates"]):
                run["status"] = "published" if any(c.get("published") for c in run["candidates"]) else "rejected"
            db.execute("UPDATE runs SET data=? WHERE id=?", (encode(run), rid))
            return version
