"""CPU-only checks for the simulation proxy and its two read-only HTTP layers."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from skyrua.board import prompt
from skyrua.board.episode import _Handler
from skyrua.board.manager import Handler
from skyrua.kernel.wire import pack, unpack
from skyrua.real.proxy import OneArm, SimOneArm, SimTwoArms, TwoArms


IMAGE = "a0" * 16


@pytest.mark.parametrize("sim,real,arm", [(SimOneArm, OneArm, None), (SimTwoArms, TwoArms, "left")])
def test_memory_calls_through_kernel_wire(sim, real, arm):
    def call(op, args, kwargs):
        return unpack(json.loads(json.dumps(pack((op, args, kwargs)))))

    assert not hasattr(real(call), "memory")
    memory = sim(call).memory
    assert memory.save("pin", np.array([1., 2., 3.]), keypoints={"tip": np.zeros(3)}) == (
        "memory.save", ("pin",), {"xyz": [1., 2., 3.], "keypoints": {"tip": [0., 0., 0.]}})
    assert memory.update(name="pin", camera="wrist", pixel=(np.int64(5), 8), image_id=IMAGE) == (
        "memory.update", ("pin",), {"camera": "wrist", "pixel": (5, 8), "image_id": IMAGE})
    assert memory.relative("pin", "slot", keypoint_a="tip") == (
        "memory.relative", ("pin", "slot"), {"keypoint_a": "tip"})
    assert memory.attach("pin", arm=arm) == ("memory.attach", ("pin",), {} if arm is None else {"arm": arm})
    assert memory.list() == ("memory.list", (), {})
    for method in ("get", "detach", "delete"):
        assert getattr(memory, method)("pin") == ("memory." + method, ("pin",), {})


def request(handler, path):
    handler.path = path
    handler._send = Mock()
    handler.do_GET()
    handler._send.assert_called_once()
    return handler._send.call_args.args


def test_worker_token_simulation_scope_and_lookup():
    handler = _Handler.__new__(_Handler)
    handler.board = SimpleNamespace(token="sim", evolution=None)
    handler.headers = {}
    assert request(handler, "/views")[0] == 403
    handler.headers["X-Board-Token"] = "sim"
    for path in ("/views", "/locate", f"/memory/{IMAGE}.jpg"):
        assert request(handler, path)[0] == 404
    bridge = handler.board.evolution = Mock()
    bridge.views.return_value = {"views": [], "id": "frame1"}
    bridge.locate.return_value = {"ok": True, "image_id": IMAGE}
    bridge.memory_image.return_value = b"jpeg"
    assert json.loads(request(handler, "/views")[1]) == bridge.views.return_value
    query = "/locate?camera=wrist&frame=frame1&x=2&y="
    for path in ("/locate", query, query + "1.2"):
        assert request(handler, path)[0] == 400
    bridge.locate.assert_not_called()
    assert json.loads(request(handler, query + "10")[1]) == bridge.locate.return_value
    bridge.locate.assert_called_once_with("frame1", "wrist", 2, 10)
    for name in (IMAGE.upper(), IMAGE[:-1], IMAGE + "1", "../frame/head", "%2fetc", "secret"):
        assert request(handler, f"/memory/{name}.jpg")[0] == 404
    bridge.memory_image.assert_not_called()
    assert request(handler, f"/memory/{IMAGE}.jpg") == (200, b"jpeg", "image/jpeg")
    bridge.memory_image.assert_called_once_with(IMAGE)
    bridge.memory_image.return_value = None
    assert request(handler, f"/memory/{IMAGE}.jpg")[0] == 404
    bridge.views.side_effect = OSError("sensitive server path")
    status, body = request(handler, "/views")
    assert status == 503 and b"sensitive" not in body


def test_manager_forwards_only_simulation_read_operations():
    handler = Handler.__new__(Handler)
    run = SimpleNamespace(note={"kind": "franka"}, ask=Mock(return_value=(200, b"{}", "application/json")))
    handler.manager = SimpleNamespace(key=None, hosts=("localhost",), owner=lambda name: run, evolution=lambda owner: None)
    handler.headers = {"Host": "localhost"}
    path = "/s/here_sim/api/"
    assert request(handler, path + "views")[0] == 404
    handler.manager.evolution = lambda owner: {"version": 1}
    for rest in ("memory/../frame/wrist.jpg", "memory/" + IMAGE.upper() + ".jpg", "memory/save", "views/more"):
        assert request(handler, path + rest)[0] == 404
    run.ask.assert_not_called()
    for rest in ("views", f"memory/{IMAGE}.jpg", "locate?frame=f&camera=wrist&x=1&y=2"):
        suffix = "&extra=discard" if "?" in rest else "?extra=discard"
        assert request(handler, path + rest + suffix) == run.ask.return_value
        run.ask.assert_called_with("GET", "/" + rest, timeout=10.0)


@pytest.mark.parametrize("kind", ["franka", "urai"])
@pytest.mark.parametrize("lang", ["zh", "en"])
def test_scoped_simulation_reference(kind, lang):
    guide = prompt.simulation(kind, {"prompt": "task"}, lang, quick=True)
    for method in ("save", "update", "delete", "get", "list", "attach", "detach", "relative"):
        assert f"robot.memory.{method}(" in guide
    assert "image_id" in guide and "distance_m" in guide
    assert "locate?frame=" in prompt.simulation_manual(lang)
    assert "robot.memory" not in prompt.quick(lang, kind)
