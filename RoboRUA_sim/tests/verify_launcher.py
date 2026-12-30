"""GTK → Isaac → SkyRUA integration. Requires a display, a GPU and a free loopback port 28961."""
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import shlex
import socket
import stat
import sys
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError
from urllib.request import build_opener, HTTPCookieProcessor, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[1]
LOCAL = "http://127.0.0.1:28961/"
sys.path.insert(0, str(ROOT / "launcher"))


def wait_for(predicate, timeout=150):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for GTK/Isaac")
        ui.GLib.MainContext.default().iteration(False)
        time.sleep(.005)


def running(window):
    wait_for(lambda: window.phase == "error" or
             (window.phase == "running" and window.results.data is not None))
    assert window.phase == "running", window.message.get_text()
    assert window.results.data["layout_stable"] and not window.results.data["invalid"]


def stop(window):
    if window.process:
        window.action.clicked()
        wait_for(lambda: window.process is None, 35)
    window.destroy()


def check_reset(window):
    window.remote.set_active(False)
    window.task_buttons["insert_key"].clicked()
    window.seeds.group.set_active_id("1")
    window.seeds.seed.set_active_id("random")
    window.action.clicked()
    running(window)
    for widget in (window.seeds.replay, window.seeds.shuffle):
        previous = window.result_file
        widget.clicked()
        wait_for(lambda: previous != window.result_file or window.phase == "error")
        running(window)
        old = json.loads(previous.read_text())
        new = window.results.data
        assert old["ended"] and old["history"] and not new["ended"]
        assert not new["history"] and not new["completed"]
        assert old["robot"] == new["robot"] == "fr3"
        assert old["eval_seed"] == new["eval_seed"] == 1
        same = widget == window.seeds.replay
        assert (old["seed"] == new["seed"]) == same
        assert (old["layout_sha256"] == new["layout_sha256"]) == same
        print("PASS", widget.get_label(), old["seed"], new["seed"], flush=True)
    window.action.clicked()
    wait_for(lambda: window.process is None, 35)
    assert window.results.data["ended"] and window.caption.get_text() == "最终结果"
    assert len(list((ui.STATE / "results").glob("*.json"))) == 3
    print("PASS independent history and final JSON", flush=True)


def browser():
    return build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()))


def opened(client, url):
    with client.open(url, timeout=12) as response:
        assert b"board.js" in response.read()
        return response.geturl()


def rejected(client, url, expected):
    try:
        client.open(url, timeout=5)
    except HTTPError as error:
        assert error.code == expected
    else:
        raise AssertionError("Unexpected access to a protected or stale endpoint")


def check_motion(client, session, model):
    def api(route, body=None):
        data = json.dumps(body).encode() if body else None
        request = Request(session + "api/" + route, data, {"Content-Type": "application/json"})
        with client.open(request, timeout=60) as response:
            return json.load(response)

    before = api("state")["board"]
    assert before["robot"]["simulated"] and before["robot"]["name"] == model
    assert not {"reward", "score", "layout", "history", "seed"}.intersection(before)
    camera = "external" if model == "fr3" else "head"
    cameras = ("external", "wrist") if model == "fr3" else ("head", "left_wrist", "right_wrist")
    assert [(c["name"], c["width"], c["height"]) for c in before["cams"]] == [(cam, 640, 480) for cam in cameras]
    code = [
        f"for name in {cameras!r}:",
        "    f = robot.frame(name)",
        "    w, h = f['width'], f['height']",
        "    assert (w, h) == (640, 480)",
        "    assert robot.image(name).shape == f['rgb'].shape == (h, w, 3)",
        "    assert f['depth'].shape == (h, w)",
        "    assert tuple(f['k'][:2, 2]) == ((w-1)/2, (h-1)/2)",
        "robot.look('all', tile=True, grid=True)",
        f"model = robot.camera('{camera}')",
        "center = (model.width // 2, model.height // 2)",
        f"point = robot.to_world('{camera}', center).xyz",
        "assert point is not None and len(point) == 3",
        f"pixel = robot.to_pixel(point, '{camera}')",
        "assert abs(pixel[0]-center[0]) < 2 and abs(pixel[1]-center[1]) < 2",
    ]
    if model == "fr3":
        code.append("print(robot.goto(by=(.02, 0, 0)))")
    else:
        code.append("print(robot.both(left={'by': (0, 0, .015)}, right={'by': (0, 0, -.015)}))")
    result = api("code", {"code": "\n".join(code)})
    assert not result["error"], result["error"]
    after = api("state")["board"]
    expected = {"arm": .02} if model == "fr3" else {"left": .015, "right": -.015}
    assert set(before["arms"]) == set(expected)
    for side, distance in expected.items():
        axis = 0 if model == "fr3" else 2
        delta = after["arms"][side]["at"][axis] - before["arms"][side]["at"][axis]
        assert abs(delta - distance) < .003, (side, delta)
    print("PASS", model, "RGB-D, projection and measured motion", flush=True)


def verify():
    app = ui.Gtk.Application(application_id="org.roborua.Integration",
                             flags=ui.Gio.ApplicationFlags.NON_UNIQUE)
    app.register(None)

    def launch():
        ui.activate(app)
        window = app.get_windows()[0]
        window.hide()
        return window

    window = launch()
    try:
        assert [len(group.keys) for group in window.groups.values()] == [12, 6, 8, 8, 8]
        for task, button in window.task_buttons.items():
            button.clicked()
            for model, toggle in window.robot_buttons.items():
                toggle.clicked()
                assert window.stage == ROOT / task / (model + ".usda")
                assert window.stage.exists() and window.preview.path.exists()
        window.robot_buttons["fr3"].clicked()
        window.network.set_active_id("127.0.0.1")
        with socket.socket() as busy:
            busy.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            busy.bind(("127.0.0.1", 28961))
            busy.listen()
            window.action.clicked()
            wait_for(lambda: window.phase == "error", 15)
            assert "28961" in window.message.get_text() and not window.link.get_text()
        print("PASS 84 GUI selections and fixed port conflict", flush=True)
        check_reset(window)
    finally:
        stop(window)

    client = browser()
    bookmark = previous = None
    for task, model in (("insert_key", "fr3"), ("stack_bowls", "piper_x")):
        window = launch()
        try:
            window.search.set_text(task)
            window.search.emit("activate")
            window.robot_buttons[model].clicked()
            window.seeds.group.set_active_id("2")
            window.seeds.seed.set_active_id("0")
            assert window.network.get_active_id() == "127.0.0.1"
            assert window.task == task and window.robot == model
            window.action.clicked()
            running(window)
            url = window.link.get_text()
            bookmark = bookmark or url
            assert url == bookmark and url.startswith(LOCAL + "go?key=")
            key = ui.STATE / "board.key"
            assert stat.S_IMODE(key.stat().st_mode) == 0o600
            for file in (ui.LOG, ui.LAST, window.result_file):
                assert key.read_text().strip() not in file.read_text(errors="replace")
            rejected(browser(), LOCAL + "go", 403)
            rejected(browser(), LOCAL + "go?key=wrong", 403)
            session = opened(client, bookmark)
            assert session != previous and "/s/RoboRUA_" in session and "key=" not in session
            assert opened(browser(), bookmark) == opened(client, LOCAL + "go") == session
            if previous:
                assert opened(client, previous) == session
                rejected(client, previous + "api/state", 404)
            check_motion(client, session, model)
            previous = session
        finally:
            stop(window)
        with socket.socket() as test:
            assert test.connect_ex(("127.0.0.1", 28961)) != 0
    print("PASS persistent link, authentication, session isolation and port release", flush=True)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="roborua-launcher-") as scratch:
        os.environ["XDG_STATE_HOME"] = scratch
        python = os.environ.get("ISAAC_PY") or str(ROOT.parent / "IsaacSim63/bin/python")
        wrapper = Path(scratch) / "isaac-headless"
        wrapper.write_text(f'#!/bin/sh\nexec {shlex.quote(python)} -B "$@" --headless --steps 100000\n')
        wrapper.chmod(0o700)
        os.environ["ISAAC_PY"] = str(wrapper)
        import launcher as ui
        verify()
