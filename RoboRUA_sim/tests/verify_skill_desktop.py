"""Exercise the GTK skill workflow in a temporary library, optionally using real trial evidence."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "launcher"))


def verify(app, source, robot, live):
    import launcher as ui
    from evolution.catalog import library_root
    from evolution.skill_desktop import TrialDialog
    from evolution.store import Store

    errors = []
    def wait(predicate, timeout=12):
        deadline = time.monotonic() + timeout
        while not predicate():
            ui.GLib.MainContext.default().iteration(False)
            if errors:
                raise AssertionError(errors)
            if time.monotonic() > deadline:
                raise TimeoutError(f"GTK operation timed out: {list(studio.pending)}")
            time.sleep(.002)

    data = Path(os.environ["ROBORUA_DATA"])
    if source:
        with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as original:
            original.execute("PRAGMA query_only=ON")
            with sqlite3.connect(data / "experience.sqlite3") as copy:
                original.backup(copy)
    store = Store()
    window = ui.Launcher(app)
    studio = window.studio
    studio.error = errors.append
    library = studio.library
    try:
        studio.show_all()
        assert len(studio.stack.get_children()) == 4
        assert studio.stack.get_child_by_name("learning") is None
        assert len(ui.TASKS) == 42 and len(ui.ROBOTS) == 2
        for task, toggle in window.task_buttons.items():
            toggle.clicked()
            for model, select in window.robot_buttons.items():
                select.clicked()
                assert window.stage == ROOT / task / (model + ".usda") and window.stage.is_file()
        assert set(ui.desktop.MODES) == {"training", "steps", "explore", "realtime"}
        studio.open("library")
        wait(lambda: library.latest == 0 and "skill-workspace" not in studio.pending)
        template = ROOT.parent / "RoboRUA_Skills" / "_template"
        if source:
            library.status.set_active_id("pending")
            library.robot.set_active_id(robot)
        else:
            library.load_folder(template, True)
        wait(lambda: library.skill and library.skill["robots"] == [robot] and library.run)
        assert "def run(ctx)" in library.detail.program.get_buffer().props.text
        assert library.validate.get_sensitive()
        tested = dict(library.skill, tasks=list(ui.TASKS))
        dialog = TrialDialog(studio, tested)
        try:
            for task in ui.TASKS:
                dialog.task.set_active_id(task)
                assert dialog.start.get_sensitive(), task
                assert task in dialog.arguments()
            dialog.params.set_text("[]")
            assert not dialog.start.get_sensitive()
        finally:
            dialog.destroy()
        if source is None:
            assert not library.publish.get_sensitive()
            assert library.run["status"] == "draft"
            assert not store.library()["skills"]
            # The test window is unmapped. Supply the text-cell hit and send
            # GTK's actual press signal, including the filtered removal case.
            tree = library.list
            hit = (ui.Gtk.TreePath.new_from_indices([0]), tree.get_column(1), 110, 20)
            event = ui.Gdk.Event.new(ui.Gdk.EventType.BUTTON_PRESS)
            event.button = 1
            with patch.object(tree, "get_path_at_pos", return_value=hit):
                assert tree.emit("button-press-event", event)
                assert library.selected == [tree.current()] and tree.rows[0][1]
                library.only_selected.set_active(True)
                assert tree.emit("button-press-event", event)
                assert not library.selected and not len(tree.rows)
                library.only_selected.set_active(False)
            window.process = object()
            library.update_controls()
            assert not library.validate.get_sensitive()
            assert not library.add_skill.get_sensitive()
            window.process = None
            library.update_controls()
        if live:
            with patch.object(TrialDialog, "run", return_value=ui.Gtk.ResponseType.OK):
                library.validate.clicked()
            assert library.busy and not library.publish.get_sensitive()
            wait(lambda: not library.busy and library.run and library.run["status"] == "review", 420)
            assert library.run["status"] == "review"
        elif source is None:
            with patch.object(ui.Gtk.MessageDialog, "run", return_value=ui.Gtk.ResponseType.OK):
                library.delete_skill.clicked()
                wait(lambda: library.run is None and not library.items)
            assert store.runs()[0]["status"] == "rejected"
            print("PASS 84 GTK selections, 42 validation tasks, import, source, running lock and deletion")
            return

        assert library.skill["validation"]["passed"]
        sid = library.skill["id"]
        library.toggle_member(library.list.current())
        library.name.set_text("验证方案 " + robot)
        library.save_plan.clicked()
        wait(lambda: library.publish.get_sensitive())
        library.robot.set_active_id(robot)
        with patch.object(ui.Gtk.MessageDialog, "run", return_value=ui.Gtk.ResponseType.OK):
            library.publish.clicked()
            wait(lambda: library.latest == 1 and library.skill and not library.run)
            assert library.skill["id"] == sid
            root = library_root()
            assert json.loads((root / "index.json").read_text())["version"] == 1
            assert json.loads((root / "skills" / sid / "validation.json").read_text())["passed"]
            assert library.publish.get_label() == "停用方案"
            library.publish.clicked()
            wait(lambda: library.latest == 2 and "skill-workspace" not in studio.pending)
        assert not store.library()["skills"] and store.library(1)["skills"][0]["id"] == sid
        assert json.loads((root / "index.json").read_text())["version"] == 2
        print("PASS", robot, "real simulated evidence, plan review, archive and deactivation")
    finally:
        window.destroy()


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from evolution.store import directory, occupancy
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("source", nargs="?", type=Path, help="Temporary two-robot trial database")
    group.add_argument("--live", action="store_true", help="Start one headless Isaac Sim via the GUI")
    options = parser.parse_args()
    source = options.source.resolve() if options.source else None
    lock = occupancy(True, root=directory()) if options.live else nullcontext()
    with lock, TemporaryDirectory() as state:
        os.environ["XDG_STATE_HOME"] = state
        os.environ.pop("ROBORUA_SKILLS", None)
        import launcher as ui
        app = ui.Gtk.Application(application_id="org.roborua.SkillTest", flags=ui.Gio.ApplicationFlags.NON_UNIQUE)
        app.register(None)
        for robot in (("fr3", "piper_x") if source else ("fr3",)):
            with TemporaryDirectory(dir=state) as data:
                os.environ["ROBORUA_DATA"] = data
                verify(app, source, robot, options.live)
