"""Named selections of independently callable skills. Plans pin their member revisions."""
import json
from uuid import uuid4

from .store import Store, encode, occupancy, program_hash


def plan_choices(store, *, include_archived=False):
    """Only the current snapshot and the last release of each saved plan are launch choices."""
    with store.connection() as db:
        rows = db.execute("""
            SELECT v.version, json_extract(v.data,'$.plan_name') AS name,
                   json_array_length(v.data,'$.skills') AS count, p.id AS saved
            FROM versions v LEFT JOIN skill_plans p ON p.version=v.version
            ORDER BY v.version DESC
        """)
        choices = {}
        for row in rows:
            version = row["version"]
            archived = bool(choices) and not row["saved"]
            if archived and not include_archived:
                continue
            name = row["name"] or ("技能库" if row["count"] else "未启用方案")
            prefix = "已归档 · " if archived else ""
            choices[version] = f"{prefix}{name} · v{version}"
        return choices


def _plans(db):
    return {r["id"]: dict(r, members=json.loads(r["members"])) for r in
            db.execute("SELECT * FROM skill_plans ORDER BY rowid DESC")}


def _member_key(skill, version):
    origin = skill.get("run_id") or f"v{version}"
    return origin + "/" + skill["id"]


def _items(db):
    # Start at the last conventional release. In particular, do not put retired
    # skills from old experiment versions back in the selectable list.
    base = db.execute("""
        SELECT MAX(version) FROM versions WHERE json_extract(data,'$.plan_id') IS NULL
    """).fetchone()[0]
    items = {}
    snapshots = db.execute("""
        SELECT version, data FROM versions WHERE version=? OR version IN (
            SELECT MIN(version) FROM versions WHERE version>? GROUP BY json_extract(data,'$.plan_id')
        ) OR version IN (SELECT version FROM skill_plans WHERE version IS NOT NULL)
        ORDER BY version DESC
    """, (base, base))
    for version, data in snapshots:
        for skill in json.loads(data)["skills"]:
            key = _member_key(skill, version)
            items.setdefault(key, dict(skill=skill, run=None))
    for (key,) in db.execute("SELECT member FROM retired_skills"):
        items.pop(key, None)
    approved = {item["skill"]["id"] for item in items.values()}
    latest = db.execute("SELECT MAX(version) FROM versions").fetchone()[0]
    candidates = db.execute("""
        SELECT data FROM runs WHERE json_extract(data,'$.status') IN ('draft','running','review','failed')
        ORDER BY rowid DESC
    """)
    for (data,) in candidates:
        run = json.loads(data)
        for skill in run["candidates"]:
            if skill.get("published") or skill.get("rejected"):
                continue
            # Direct trials bind their complete dependency graph by hash. Merely
            # switching between plans does not change an independent trial.
            # Paired trials also depend on the demonstration baseline.
            proof = skill.get("validation", {})
            same_base = run["base"] == latest
            reusable = (base <= run["base"] < latest and skill["id"] not in approved
                        and proof.get("mode") == "direct" and proof.get("library_version") == run["base"])
            key = run["id"] + "/" + skill["id"]
            items[key] = dict(skill=skill, run=run, stale=not (same_base or reusable))
    return items


def workspace(store):
    with store.connection() as db:
        db.execute("BEGIN")
        current = Store._current(db)
        items = _items(db)
        if current["skills"]:
            counts = store._usage(db, current["version"])
            for skill in current["skills"]:
                key = _member_key(skill, current["version"])
                if key in items:
                    items[key]["skill"]["usage"] = counts.get(skill["id"], {"attempts": 0})
        return dict(latest=current["version"], active=current.get("plan_id", ""),
                    plans=_plans(db), items=items)


def _selection(items, members):
    if not members or len(set(members)) != len(members):
        raise ValueError("请勾选方案所需的技能，每项只选一次")
    if set(members) - items.keys():
        raise ValueError("方案中的技能已移除，请重新选择")
    chosen = [items[key] for key in members]
    skills = [item["skill"] for item in chosen]
    ids = {s["id"] for s in skills}
    if len(ids) != len(skills):
        raise ValueError("同一技能只能选择一个版本")
    missing = {dep for s in skills for dep in s["dependencies"]} - ids
    if missing:
        raise ValueError("请同时勾选依赖技能 " + "、".join(sorted(missing)))
    Store.check_library(skills)
    return chosen


def save_plan(store, name, members):
    """Save a draft without changing runtime capabilities or accepting any candidate."""
    name = name.strip()
    if not name or len(name) > 60 or not name.isprintable():
        raise ValueError("请输入 1–60 个字符的方案名称")
    members = list(members)
    with store.connection(True) as db:
        _selection(_items(db), members)
        if db.execute("SELECT 1 FROM skill_plans WHERE name=?", (name,)).fetchone():
            raise ValueError("已有同名方案，请为新方案改名")
        key = uuid4().hex
        db.execute("INSERT INTO skill_plans(id,name,members) VALUES (?,?,?)", (key, name, encode(members)))
    return key


def _review_members(db, plan, next_version):
    items = _items(db)
    chosen = _selection(items, plan["members"])
    skills = []
    reviewed = {}
    for item in chosen:
        candidate, run = item["skill"], item["run"]
        if not run:
            skills.append(candidate)
            continue
        if item["stale"] or run["status"] != "review":
            raise ValueError(f"{candidate['name']} 需要先完成本机仿真验证")
        Store.check_evidence(candidate, run["base"])
        rid = run["id"]
        skill = dict(candidate, run_id=rid, origin=run.get("source", "bundle"),
                     version=Store.next_skill_version(db, candidate), history=[rid])
        skills.append(skill)
        candidate["published"] = next_version
        reviewed[rid] = run
    if len({program_hash(s) for s in skills}) != len(skills):
        raise ValueError("方案包含等价程序，请只选其中一项")
    for run in reviewed.values():
        if all(c.get("published") or c.get("rejected") for c in run["candidates"]):
            run["status"] = "published"
        db.execute("UPDATE runs SET data=? WHERE id=?", (encode(run), run["id"]))
    return skills


def activate_plan(store, key, *, expected_version):
    """Review all new members atomically or reactivate the exact prior release."""
    with occupancy(True, root=store.root), store._revision(expected_version) as db:
        plan = _plans(db).get(key)
        if plan is None:
            raise ValueError("方案已移除，请刷新")
        if plan["version"] == expected_version:
            return expected_version
        if plan["version"] is None:
            skills = _review_members(db, plan, expected_version + 1)
        else:
            snapshot = store._lookup(db, "versions", "version", plan["version"])
            if snapshot.get("plan_id") != key:
                raise ValueError("方案与归档版本不一致")
            skills = snapshot["skills"]
        version = store._save(db, skills, "启用方案 " + plan["name"], plan=plan)
        db.execute("UPDATE skill_plans SET version=? WHERE id=?", (version, key))
        return version


def disable_plan(store, *, expected_version):
    with occupancy(True, root=store.root), store._revision(expected_version) as db:
        if not store._current(db).get("plan_id"):
            raise ValueError("当前没有启用的方案")
        return store._save(db, [], "停用方案", plan={"id": "", "name": ""})


def remove_plan(store, key):
    with store.connection(True) as db:
        if store._current(db).get("plan_id") == key:
            raise ValueError("请先停用当前方案")
        if not db.execute("DELETE FROM skill_plans WHERE id=?", (key,)).rowcount:
            raise ValueError("方案已移除，请刷新")


def delete_skill(store, member, *, expected_version, affected_plans):
    """Remove one exact revision and retire its plans without rewriting experiment history."""
    with occupancy(True, root=store.root), store._revision(expected_version) as db:
        item = _items(db).get(member)
        if item is None:
            raise ValueError("技能已删除，请刷新")
        affected = {key for key, plan in _plans(db).items() if member in plan["members"]}
        if affected != set(affected_plans):
            raise ValueError("引用此技能的方案已变化，请刷新后重新确认")
        current = store._current(db)
        if current.get("plan_id") in affected:
            store._save(db, [], "删除技能并停用方案", plan={"id": "", "name": ""})
        elif "plan_id" not in current and not item["run"]:
            keep = [s for s in current["skills"] if _member_key(s, current["version"]) != member]
            if len(keep) != len(current["skills"]):
                store._save(db, keep, "删除技能 " + item["skill"]["id"])
        db.executemany("DELETE FROM skill_plans WHERE id=?", [(key,) for key in affected])
        if item["run"]:
            run = item["run"]
            item["skill"]["rejected"] = True
            if all(c.get("rejected") or c.get("published") for c in run["candidates"]):
                run["status"] = "published" if any(c.get("published") for c in run["candidates"]) else "rejected"
            db.execute("UPDATE runs SET data=? WHERE id=?", (encode(run), run["id"]))
        db.execute("INSERT INTO retired_skills VALUES (?)", (member,))
