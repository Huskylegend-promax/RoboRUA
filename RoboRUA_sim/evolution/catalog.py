"""Import reviewed programs and materialize immutable library snapshots for external tools."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from . import ROOT
from .program import validate
from .skill_bundle import load_bundle, write_bundle
from .store import Store, directory, encode, fingerprint, program_hash


def library_root(data_root=None):
    if os.environ.get("ROBORUA_SKILLS"):
        return Path(os.environ["ROBORUA_SKILLS"]).expanduser().resolve()
    data = Path(data_root or directory()).resolve()
    if data == (Path.home() / ".local/state/roborua-sim/evolution").resolve():
        return ROOT.parent / "RoboRUA_Skills"
    # Sandboxed tests and separate installs must never replace the desktop index.
    return data / "RoboRUA_Skills"


def _prepare(db, skill, snapshot):
    """Bind an untrusted program to the current dependencies, with no prior verdict."""
    validate(skill)
    existing = {entry["id"]: entry for entry in snapshot["skills"]}
    sid = skill["id"]
    missing = set(skill["dependencies"]) - existing.keys()
    if missing:
        raise ValueError("缺少已发布的依赖技能 " + ", ".join(sorted(missing)))
    skill["requires"] = {dep: program_hash(existing[dep]) for dep in skill["dependencies"]}
    skill["version"] = Store.next_skill_version(db, skill)
    skill.update(validation={"passed": False, "reasons": ["等待本机仿真验证"]}, stats={})
    for field in ("usage", "published", "rejected", "history", "run_id"):
        skill.pop(field, None)
    existing[sid] = skill
    Store.check_library(list(existing.values()))
    return skill


def _stage(store, skill, source, **fields):
    with store.library_lock(), store.connection(True) as db:
        snapshot = store._current(db)
        candidate = _prepare(db, deepcopy(skill), snapshot)
        key = fingerprint(candidate)
        row = db.execute("""
            SELECT data FROM runs WHERE json_extract(data, '$.base') = ?
              AND json_extract(data, '$.digest') = ?
              AND json_extract(data, '$.status') IN ('draft','running','review')
            ORDER BY rowid DESC LIMIT 1
        """, (snapshot["version"], key)).fetchone()
        if row:
            return json.loads(row[0])
        run = dict(id=uuid4().hex, started=time.time(), status="draft", progress="格式检查通过，等待仿真验证",
                   source=source, base=snapshot["version"], digest=key, candidates=[candidate],
                   episodes=candidate.get("sources", []), error="", **fields)
        db.execute("INSERT INTO runs VALUES (?,?)", (run["id"], encode(run)))
        return run


def import_bundle(store, path):
    return _stage(store, load_bundle(path), "bundle", bundle_path=str(Path(path).absolute()))


def revalidate(store, skill):
    return _stage(store, skill, "revalidation", previous_run=skill.get("run_id"))


def candidate_list(store):
    """Fetch just metadata for the browser, never the full validation history."""
    with store.connection() as db:
        rows = db.execute("""
            SELECT r.id AS run_id, json_extract(r.data,'$.started') AS started,
                   json_extract(r.data,'$.status') AS status, json_extract(r.data,'$.base') AS base,
                   json_extract(c.value,'$.id') AS id, json_extract(c.value,'$.name') AS name,
                   json_extract(c.value,'$.description') AS description,
                   json_extract(c.value,'$.robots[0]') AS robot, json_extract(c.value,'$.version') AS version,
                   json_extract(c.value,'$.published') AS published, json_extract(c.value,'$.rejected') AS rejected
            FROM runs r, json_each(r.data,'$.candidates') c ORDER BY r.rowid DESC, c.key
        """)
        return [dict(row) for row in rows]


def _index(snapshot):
    items = []
    for skill in snapshot["skills"]:
        item = {key: skill[key] for key in ("id", "name", "version", "description", "robots")}
        item["path"] = "skills/" + skill["id"]
        items.append(item)
    index = dict(version=snapshot["version"], operation=snapshot["operation"], skills=items)
    if "plan_id" in snapshot:
        index.update(plan_id=snapshot["plan_id"], plan_name=snapshot["plan_name"])
    return index


def _link(path, target):
    if path.is_symlink() and os.readlink(path) == target:
        return
    if path.exists() and not path.is_symlink():
        raise ValueError(f"{path} 已有独立文件，请将其移至 drafts 后重试")
    temporary = path.with_name("." + path.name + "-" + uuid4().hex)
    temporary.symlink_to(target)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _same_tree(source, destination):
    if destination.is_symlink() or not destination.is_dir():
        return False
    if {p.name for p in source.iterdir()} != {p.name for p in destination.iterdir()}:
        return False
    for item in source.iterdir():
        other = destination / item.name
        if item.is_dir():
            if not _same_tree(item, other):
                return False
        elif (other.is_symlink() or not other.is_file() or item.stat().st_size != other.stat().st_size
              or item.read_bytes() != other.read_bytes()):
            return False
    return True


def archive(root, snapshot):
    """Stage a full revision on one filesystem. Preserve any manually edited copy."""
    versions, drafts = root / "versions", root / "drafts"
    for path in (versions, drafts):
        if path.is_symlink():
            raise ValueError(f"请使用独立本地目录 {path}")
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in ("current", "skills", "index.json"):
        path = root / name
        if path.exists() and not path.is_symlink():
            raise ValueError(f"{path} 已存在，请先将手动编辑内容移到 drafts")
    destination = versions / f"v{snapshot['version']}"
    with TemporaryDirectory(dir=versions, prefix=".publish-") as tmp:
        staged = Path(tmp) / "snapshot"
        (staged / "skills").mkdir(parents=True)
        for skill in snapshot["skills"]:
            validate(skill)
            write_bundle(skill, staged / "skills" / skill["id"])
        content = json.dumps(_index(snapshot), indent=2, ensure_ascii=False, allow_nan=False)
        (staged / "index.json").write_text(content + "\n", encoding="utf-8")
        if _same_tree(staged, destination):
            return
        if destination.exists() or destination.is_symlink():
            destination.rename(drafts / f"recovered-{destination.name}-{uuid4().hex}")
        staged.rename(destination)


def activate(root, version):
    """Only 'current' changes between releases, so the index and code switch together."""
    _link(root / "skills", "current/skills")
    _link(root / "index.json", "current/index.json")
    _link(root / "current", f"versions/v{version}")


def sync_catalog(data=None):
    """Materialize every historical revision through a read-only SQLite connection."""
    data = Path(data or directory()).resolve()
    root = library_root(data)
    path = data / "experience.sqlite3"
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        db.execute("PRAGMA query_only=ON")
        # Use the same cross-process lock as the batch runner and library editor.
        with Store.library_lock_for(data, exclusive=True):
            latest = None
            for (record,) in db.execute("SELECT data FROM versions ORDER BY version"):
                snapshot = json.loads(record)
                archive(root, snapshot)
                latest = snapshot["version"]
            if latest is None:
                raise ValueError("数据库中缺少版本记录")
            activate(root, latest)
    finally:
        db.close()
    return root


def main():
    parser = argparse.ArgumentParser(description="RoboRUA 技能包检查与版本目录恢复")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="仅检查技能包，不执行代码").add_argument("path", type=Path)
    commands.add_parser("sync", help="从只读数据库重建所有版本目录与当前索引")
    options = parser.parse_args()
    try:
        if options.command == "check":
            skill = load_bundle(options.path)
            print(f"格式检查通过  {skill['id']}  v{skill['version']}  {skill['robots'][0]}")
        else:
            print(sync_catalog() / "index.json")
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
