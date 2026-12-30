"""Exercise the actual GTK queue and batch browser with a temporary SQLite journal."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "launcher"), str(ROOT)]


def verify_plan_picker(studio, store, old, wait):
    from evolution.catalog import import_bundle
    from evolution.skill_plans import activate_plan, remove_plan, save_plan
    from evolution.store import program_hash

    auto = studio.automation
    studio.open("automation")
    wait(lambda: "auto-refresh" not in studio.pending and "auto-history" not in studio.pending)
    auto.history.set_active_id("")
    wait(lambda: auto.valid and not auto.batch)
    assert auto.config()["version"] == 0
    run = import_bundle(store, ROOT.parent / "RoboRUA_Skills" / "_template")
    skill, = run["candidates"]
    skill["validation"] = dict(passed=True, hash=program_hash(skill), library_version=0,
                               robots={"fr3": {"passed": True}})
    store.update_run(run, status="review")
    members = [run["id"] + "/" + skill["id"]]
    keys = []
    for version, name in enumerate(("移位基准", "归位", "组合"), 1):
        keys.append(save_plan(store, name, members))
        activate_plan(store, keys[-1], expected_version=version - 1)
        auto.refresh()
        studio.refresh_version()
        wait(lambda: "auto-refresh" not in studio.pending and "version" not in studio.pending and auto.valid)
        assert name in studio.version.get_text()
        assert "0" not in [row[1] for row in auto.version.get_model()]
        if version == 2:
            assert auto.config()["version"] == version
            auto.version.set_active_id("1")
    assert auto.config()["version"] == 1 and "移位基准" in auto.version.get_active_text()
    remove_plan(store, keys[0])
    auto.refresh()
    wait(lambda: "已归档" in auto.queue_note.get_text())
    assert not auto.start.get_sensitive() and auto.config()["version"] is None
    auto.history.set_active_id(old)
    wait(lambda: auto.duplicate.get_sensitive())
    assert auto.config()["version"] == 0 and "已归档" in auto.version.get_active_text()
    auto.duplicate.clicked()
    wait(lambda: not auto.batch and "已归档" in auto.queue_note.get_text())
    assert not auto.start.get_sensitive()
    auto.version.set_active_id("3")
    wait(lambda: auto.valid)
    assert auto.config()["version"] == 3
    eid = store.start(dict(task="general_pickup", robot="fr3", version=1, batch_id=uuid4().hex))
    store.finish(eid)
    records = studio.records
    records.open_source(eid)
    wait(lambda: records.loaded == eid and not records.batches.loading)
    records.search.set_text("移位基准")
    assert records.version.set_active_id("1") and "移位基准" in records.version.get_active_text()
    assert records.loaded == eid and "移位基准" in records.info.get_text()
    print("PASS GTK plan selection, default changes, pinned versions, archived queue and record filters")


def verify():
    import launcher as ui
    from automation.controller import Controller, prepare, write
    from evolution.store import occupancy

    controller = Controller()
    store = controller.store
    manual = store.start({"task": "insert_key", "robot": "piper_x"})
    store.finish(manual)
    old, new = uuid4().hex, uuid4().hex
    name = "测试泛化性"
    config, rows = prepare(dict(tasks=["general_pickup"], robots=["fr3"], repeats=100, batch_name=name), store)
    folder = controller.path(old)
    folder.mkdir()
    write(folder / "batch.json", dict(config=config, batch_id=old, created=time.time()))
    ids = []
    for index, row in enumerate(rows):
        row.update(state="SUCCESS", final=True)
        eid = store.start(dict(row, batch_id=old, batch_name=name, metrics={"index": index}))
        store.finish(eid, native=dict(ended=True, score=20, success=False), fields={
            "exploration": dict(applicable=True, ended=True, score=100, success=True)
        })
        ids.append(eid)
    write(folder / "queue.json", rows)
    write(folder / "status.json", dict(active=False, state="COMPLETED", completed=100))
    current = store.start(dict(batch_id=new, batch_name=name, task="general_pickup", robot="fr3"))

    app = ui.Gtk.Application(application_id="org.roborua.BatchTest", flags=ui.Gio.ApplicationFlags.NON_UNIQUE)
    app.register(None)
    window = ui.Launcher(app)
    studio = window.studio
    errors = []
    studio.error = errors.append
    auto = studio.automation
    records = studio.records
    bar = records.batches

    def wait(predicate):
        deadline = time.monotonic() + 10
        while not predicate():
            ui.GLib.MainContext.default().iteration(False)
            if errors:
                raise AssertionError(errors)
            if time.monotonic() >= deadline:
                raise TimeoutError((list(studio.pending), bar.current, auto.queue_note.get_text()))
            time.sleep(.002)

    def viewing(bid):
        wait(lambda: bar.current == bid and not bar.loading and "episode" not in studio.pending)

    try:
        studio.show_all()
        studio.open("automation")
        wait(lambda: auto.valid)
        auto.fields["repeats"].set_value(100)
        auto.fields["batch_name"].set_text(name)
        wait(lambda: auto.valid and len(auto.rows) == 100)
        assert auto.config()["batch_name"] == name
        preset = store.root / "preset.json"
        with patch.object(auto, "choose_file", return_value=preset):
            auto.save.clicked()
            wait(lambda: "auto-save" not in studio.pending)
        assert controller.load_config(preset)["batch_name"] == name
        auto.history.set_active_id(old)
        wait(lambda: auto.duplicate.get_sensitive())
        assert name in auto.history.get_active_text() and not auto.fields["batch_name"].get_sensitive()
        auto.duplicate.clicked()
        wait(lambda: auto.valid and not auto.batch)
        assert auto.config()["batch_name"] == "" and auto.config()["repeats"] == 100

        studio.open("records")
        viewing(new)
        assert set(bar.groups) == {"", old, new} and not bar.lock.get_sensitive()
        assert list(records.episodes) == [current]
        assert "记录中" in records.list.rows[0][3] and not records.list.rows[0][2]
        records.search.set_text(current)
        bar.selector.set_active_id(old)
        viewing(old)
        assert not records.search.get_text() and len(records.list.rows) == 100
        heading, scores, metadata = records.list.rows[0][3].splitlines()
        assert "#100" in heading and "综合成功" in heading
        assert "原生失败 · 20" in scores and "扩展成功 · 100" in scores
        assert "FR3" in metadata and name in bar.selector.get_active_text()
        assert records.list.get_column(1).get_cells()[0].props.ellipsize == ui.Pango.EllipsizeMode.NONE
        records.check(ids[0])
        records.search.set_text(ids[0])
        records.note.set_text("草稿")
        store.finish(current)
        with occupancy(True, root=store.root):
            bar.on_progress(new)
            assert not bar.loading and records.note.get_text() == "草稿" and records.loaded == ids[0]
            bar.lock.clicked()
            viewing(old)
            assert bar.locked and not records.delete_button.get_sensitive()
            assert len(bar.finished) == 100 and len(records.list.rows) == 1
            appended = store.start(dict(batch_id=old, batch_name=name, index=100))
            store.finish(appended)
            running = store.start(dict(batch_id=old, batch_name=name, index=101))
            bar.on_progress(old)
            assert not bar.loading
            studio.open("automation")
            studio.open("records")
            viewing(old)
            assert set(records.episodes) == set(ids) and records.note.get_text() == "草稿"
            assert records.search.get_text() == ids[0] and records.selected == {ids[0]}
            with patch.object(bar, "show_manifest") as saved:
                bar.export.clicked()
                wait(lambda: saved.called)
                path, title, count = saved.call_args.args
                data = json.loads(path.read_text())
                assert title == name and count == data["count"] == 100 and data["episode_ids"] == ids

        bar.selector.set_active_id("")
        viewing("")
        assert list(records.episodes) == [manual] and not records.selected and not bar.rename.get_sensitive()
        studio.open("automation")
        wait(lambda: "auto-refresh" not in studio.pending)
        auto.history.set_active_id(old)
        wait(lambda: auto.duplicate.get_sensitive())
        auto.queue.row_activated(ui.Gtk.TreePath.new_from_indices([0]), auto.queue.get_column(0))
        viewing(old)
        assert records.loaded == ids[0] and bar.locked and len(records.episodes) == 100
        assert records.note.get_text() == "草稿"
        with patch.object(studio, "error") as outside:
            records.open_source(appended)
            wait(lambda: outside.called)
            assert "已锁定" in outside.call_args.args[0]
            assert records.loaded == ids[0] and bar.locked and appended not in records.episodes
        bar.lock.clicked()
        viewing(old)
        assert not bar.locked and len(records.episodes) == 102 and len(bar.finished) == 101
        assert running not in bar.finished
        store.finish(running)
        assert json.loads(path.read_text())["episode_ids"] == ids

        def rename(dialog):
            box = dialog.get_content_area().get_children()[0]
            entry = next(w for w in box.get_children() if isinstance(w, ui.Gtk.Entry))
            entry.set_text("泛化性首批")
            return ui.Gtk.ResponseType.OK

        with patch.object(ui.Gtk.Dialog, "show_all"), patch.object(ui.Gtk.Dialog, "run", rename):
            bar.rename.clicked()
        wait(lambda: "泛化性首批" in bar.selector.get_active_text())
        assert controller.history()[0]["batch_name"] == "泛化性首批"
        assert store.batch_name(new) == name
        records.open_source(manual)
        viewing("")
        assert records.loaded == manual and not errors
        bar.lock.clicked()
        viewing("")
        store.delete_episodes([manual])
        records.refresh()
        viewing("")
        assert "缺失 1 条" in bar.summary.get_text() and not bar.export.get_sensitive()
        assert not records.episodes and bar.lock.get_sensitive()
        print("PASS GTK queue preview, reuse, 100 frozen records, concurrent writes, export, rename and source navigation")
        verify_plan_picker(studio, store, old, wait)
    finally:
        window.destroy()
        studio.worker.shutdown(wait=True)


if __name__ == "__main__":
    with TemporaryDirectory() as temporary:
        os.environ.update(XDG_STATE_HOME=temporary, ROBORUA_DATA=temporary,
                          ROBORUA_SKILLS=str(Path(temporary) / "skills"))
        verify()
