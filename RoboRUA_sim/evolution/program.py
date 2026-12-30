"""Validation and interpretation of bounded, data-only SkyRUA skill programs."""

import json
import math
import re

ARMS = {"fr3": ("arm",), "piper_x": ("left", "right")}
CAMERAS = {"fr3": ("external", "wrist"), "piper_x": ("head", "left_wrist", "right_wrist")}
IDENTIFIER = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{0,95}")
TYPES = {"number", "vector3", "point", "choice"}
OPTIONS = {"pitch", "yaw", "roll", "path", "gentle", "contact", "grip"}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _number(value, low, high):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def _vector(value, low, high):
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(_number(v, low, high) for v in value)


def _identifier(value):
    return isinstance(value, str) and IDENTIFIER.fullmatch(value) is not None


def _feature_ok(feature):
    if not isinstance(feature, dict):
        return False
    if set(feature) == {"chroma", "radius", "size_m"}:
        return (_vector(feature["chroma"], 0, 1) and _number(feature["radius"], .005, .20)
                and _number(feature["size_m"], .002, .30))
    if "center" in feature and feature["center"] != "boundary":
        return False
    if set(feature) - {"center"} != {"top_z_m", "short_m", "long_m"}:
        return False
    for key in ("top_z_m", "short_m", "long_m"):
        limits = feature[key]
        if not isinstance(limits, list) or len(limits) != 2:
            return False
        low, high = limits
        if key == "top_z_m":
            if not (_number(low, -2, 2) and _number(high, low, low + .009)):
                return False
        elif not (_number(low, .002, .35) and _number(high, low, min(.35, 2 * low))):
            return False
    return all(a <= b for a, b in zip(feature["short_m"], feature["long_m"]))


def _value_ok(value, schema):
    kind = schema["type"]
    if kind == "choice":
        return value in schema["choices"]
    if kind == "number":
        return _number(value, schema["min"], schema["max"])
    return _vector(value, -2, 2) and all(_number(x, low, high)
                                        for x, low, high in zip(value, schema["min"], schema["max"]))


def _schema(spec):
    kind = spec["type"]
    _require(kind in TYPES, "Unknown parameter type")
    if kind == "choice":
        choices = spec["choices"]
        _require(isinstance(choices, list) and 1 <= len(choices) <= 32 and all(
            type(c) in (str, bool) and len(str(c)) <= 80 for c in choices), "Invalid allowed values")
    elif kind == "number":
        _require(_number(spec["min"], -360, 360) and _number(spec["max"], spec["min"], 360),
                 "Invalid scalar limits")
    else:
        limit = 2 if kind == "point" else .75
        _require(all(_vector(spec[key], -limit, limit) for key in ("min", "max"))
                 and all(a <= b for a, b in zip(spec["min"], spec["max"])), "Invalid vector limits")
        if kind == "point":
            _require("default" not in spec and math.dist(spec["min"], spec["max"]) >= .002,
                     "A world target must be supplied at runtime")


def _validate(skill):
    _require(_identifier(skill["id"]), "Invalid skill id")
    robots = skill["robots"]
    _require(isinstance(robots, list) and len(robots) == 1 and robots[0] in ARMS,
             "A program requires exactly one evidenced robot model")
    robot = robots[0]
    params = skill["parameters"]
    _require(isinstance(params, dict) and len(params) <= 96, "Invalid parameter set")
    for name, schema in params.items():
        _require(_identifier(name), "Invalid parameter name")
        _schema(schema)
    commands = skill["program"]
    _require(isinstance(commands, list) and 1 <= len(commands) <= 48, "Invalid program length")
    anchors, dependencies, used = set(), set(), set()

    def ref(value, types):
        _require(isinstance(value, dict) and set(value) == {"param"}, "Expected bounded input")
        name = value["param"]
        _require(name in params and params[name]["type"] in types, "Unbound or incompatible input")
        used.add(name)
        return params[name]

    def numeric(value, low, high, *, vector=False):
        bounds = [value]
        if isinstance(value, dict):
            spec = ref(value, {"vector3"} if vector else {"number"})
            bounds = [spec["min"], spec["max"]]
        test = _vector if vector else _number
        _require(all(test(v, low, high) for v in bounds), "Unsafe motion range")

    def motion(step):
        _require(step["arm"] in ARMS[robot], "Unknown arm")
        if step["op"] == "gripper":
            _require(set(step) <= {"op", "arm", "opening", "expected_mm"}, "Invalid gripper arguments")
            if step["opening"] not in ("open", "close"):
                numeric(step["opening"], 0, 1)
            if "expected_mm" in step:
                lo, hi = step["expected_mm"]
                _require(_number(lo, 0, 105) and _number(hi, lo, 105), "Invalid grip effect")
            return
        _require(step["op"] == "goto" and set(step) <= {"op", "arm", "base", "offset", "options"},
                 "Only relative motion is permitted")
        base = step["base"]
        if base not in ("tcp", "origin") and base not in anchors:
            ref({"param": base}, {"point"})
        numeric(step["offset"], -.75, .75, vector=True)
        opts = step.get("options", {})
        _require(isinstance(opts, dict) and set(opts) <= OPTIONS, "Unsupported goto options")
        for key, value in opts.items():
            if key == "path":
                _require(value in ("line", "auto", "swing"), "Invalid path")
            elif key in ("contact", "gentle"):
                _require(type(value) is bool, "Invalid motion flag")
            elif key == "grip":
                if value not in ("open", "close"):
                    numeric(value, 0, 1)
            else:
                numeric(value, -360, 360)

    for step in commands:
        op = step["op"]
        if op in ("goto", "gripper"):
            motion(step)
        elif op == "both":
            _require(robot == "piper_x" and set(step) == {"op", "parts", "together"}
                     and type(step["together"]) is bool and len(step["parts"]) == 2
                     and {sub["arm"] for sub in step["parts"]} == {"left", "right"}, "Invalid dual-arm action")
            for sub in step["parts"]:
                motion(sub)
        elif op == "sense":
            _require(set(step) <= {"op", "camera", "save", "feature", "prior", "attempts"}
                     and step["camera"] in CAMERAS[robot]
                     and type(step.get("attempts", 1)) is int and step.get("attempts", 1) in (1, 2),
                     "Invalid camera or retry limit")
            if "save" in step:
                _require(_identifier(step["save"]) and step["save"] not in params
                         and step["save"] not in ("origin", "tcp"), "Invalid landmark name")
                _require(_feature_ok(step["feature"]), "Unsupported visual landmark")
                if "prior" in step:
                    _require(step["prior"] in anchors, "Unknown landmark prior")
                anchors.add(step["save"])
            else:
                _require("feature" not in step and "prior" not in step, "Missing landmark name")
        elif op == "wait":
            _require(set(step) == {"op", "n"} and type(step["n"]) is int and 1 <= step["n"] <= 40,
                     "Invalid bounded wait")
        elif op == "skill":
            _require(set(step) == {"op", "id", "kwargs"} and _identifier(step["id"])
                     and step["id"] != skill["id"] and isinstance(step["kwargs"], dict),
                     "Invalid dependency call")
            for key, value in step["kwargs"].items():
                _require(_identifier(key), "Invalid dependency argument")
                ref(value, TYPES)
            dependencies.add(step["id"])
        else:
            raise ValueError(f"Unknown DSL operation: {op}")
    _require(set(skill["dependencies"]) == dependencies, "Unlisted or unused dependency")
    _require(set(params) == used, "Unused input parameter")
    for arm, limits in skill.get("start_width_mm", {}).items():
        low, high = limits
        _require(arm in ARMS[robot] and _number(low, 0, 105) and _number(high, low, 105), "Invalid initial gap")


def validate(skill):
    """Accept only JSON data and the explicitly implemented instruction set."""
    try:
        _require(len(json.dumps(skill["program"], allow_nan=False)) <= 65536, "Program exceeds size bound")
        _validate(skill)
    except (KeyError, TypeError, IndexError, OverflowError, AttributeError, RecursionError) as exc:
        raise ValueError(f"Invalid skill program: {exc}") from None


def _get(item, name, default=None):
    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)


def _state(call, robot):
    raw = call("state", (), {})
    arms = _get(raw, "arms", raw)
    report = {}
    for name in ARMS[robot]:
        arm = arms[name]
        point = list(_get(arm, "xyz", _get(arm, "at")))
        _require(_vector(point, -3, 3), "Invalid TCP observation")
        width = _get(arm, "gripper_mm")
        if width is None and _get(arm, "gripper") is not None:
            width = _get(arm, "gripper") * (80 if robot == "fr3" else 100)
        report[name] = {"xyz": point, "gripper_mm": width, "holding": _get(arm, "holding")}
    return {"arms": report}


def _succeeded(result):
    if result is None:
        return False
    return (_get(result, "ok", _get(result, "reached", True))
            and not any(_get(result, field) for field in ("blocked", "dropped", "refused", "halt")))


def execute(skill, kwargs, call, robot, *, check=False):
    """Interpret one immutable program. A check can plan but never dispatches motion."""
    # The GTK desktop also validates programs, without loading the vision runtime.
    import numpy as np
    from .mining_vision import describe, frame_data, locate

    validate(skill)
    completed, views, deferred = [], [], []
    state = {}
    phase = "preconditions"
    moved = False

    def resolved(value):
        return kwargs[value["param"]] if isinstance(value, dict) else value

    def report(reason=None):
        return {"ok": reason is None, "check": check, "completed": list(completed), "stage": phase,
                "reason": reason, "retryable": bool(reason and not moved),
                "recovery": skill.get("recovery", []) if reason else [], "state": state,
                "observations": views, "deferred": deferred}

    try:
        _require(robot in skill["robots"], "This model has no compatible skill program")
        state = _state(call, robot)
        _require(isinstance(kwargs, dict) and set(kwargs) == set(skill["parameters"]),
                 f"Expected keyword arguments: {', '.join(skill['parameters']) or '(none)'}")
        for key, spec in skill["parameters"].items():
            _require(_value_ok(kwargs[key], spec), f"Input {key} is outside the declared bounds")
        for name, (low, high) in skill.get("start_width_mm", {}).items():
            _require(_number(state["arms"][name]["gripper_mm"], low, high),
                     f"{name} gripper outside the demonstrated starting range {low}–{high} mm")
        if skill.get("transfer_from"):
            for step in skill["program"]:
                if "arm" in step:
                    _require(not state["arms"][step["arm"]]["holding"], "Transfer requires an empty gripper")
        origin = {name: np.asarray(arm["xyz"], float) for name, arm in state["arms"].items()}
        current = origin.copy()
        anchors = {}

        def motion(step):
            arm = step["arm"]
            if step["op"] == "gripper":
                return {"grip": resolved(step["opening"])}
            base = step["base"]
            if base in ("tcp", "origin"):
                point = current[arm] if base == "tcp" else origin[arm]
            else:
                point = np.asarray(anchors[base] if base in anchors else kwargs[base])
            target = point + np.asarray(resolved(step["offset"]))
            _require(np.isfinite(target).all() and np.linalg.norm(target - current[arm]) <= .85,
                     "Motion exceeds segment bound")
            current[arm] = target
            return {"xyz": target.tolist(), **{k: resolved(v) for k, v in step.get("options", {}).items()}}

        for index, step in enumerate(skill["program"]):
            op = step["op"]
            phase = f"{index + 1}.{op}"
            if op == "sense":
                if check and completed and "prior" in step:
                    # The wrist has not moved yet. Plan using the earlier measurement,
                    # then replace it with the live observation during execution.
                    anchors[step["save"]] = anchors[step["prior"]]
                    deferred.append(phase)
                    continue
                for attempt in range(step.get("attempts", 1)):
                    packet = call("frame", (step["camera"],), {})
                    try:
                        frame = frame_data(packet)
                        info = dict(camera=step["camera"], **describe(frame))
                        if "save" in step:
                            point, _, resolution = locate(frame, step["feature"], anchors.get(step.get("prior")))
                            anchors[step["save"]] = point
                            info.update(xyz=point.tolist(), mm_per_pixel=resolution)
                        views.append(info)
                        break
                    except ValueError:
                        if attempt + 1 == step.get("attempts", 1):
                            raise
                completed.append(phase)
                continue
            if op == "skill":
                args = {key: resolved(value) for key, value in step["kwargs"].items()}
                moved |= not check
                result = call("skills.check" if check else "skills.run", (step["id"],), args)
                _require(_succeeded(result), _get(result, "reason") or "Dependency refused")
            elif op == "wait":
                if not check:
                    call("wait", (step["n"],), {})
            else:
                parts = step["parts"] if op == "both" else [step]
                specs = {part["arm"]: motion(part) for part in parts}
                if op == "both" and not check:
                    moved = True
                    result = call("both", (), {**specs, "together": step["together"]})
                    _require(_succeeded(result) and all(_succeeded(_get(result, a)) for a in specs),
                             "Dual-arm motion failed")
                else:
                    for arm, spec in specs.items():
                        if "xyz" in spec:
                            moved |= not check
                            result = call("goto", (arm, spec.pop("xyz")), dict(spec, dry_run=check))
                            _require(_succeeded(result), _get(result, "reason") or str(_get(result, "notes", "Unreachable pose")))
                        elif not check:
                            moved = True
                            result = call("gripper", (arm, spec["grip"]), {})
                            _require(_succeeded(result), "Gripper refused")
            if not check:
                state = _state(call, robot)
                current = {name: np.asarray(arm["xyz"], float) for name, arm in state["arms"].items()}
                if op in ("goto", "gripper", "both"):
                    for part in parts:
                        if "expected_mm" in part:
                            width = state["arms"][part["arm"]]["gripper_mm"]
                            _require(_number(width, *part["expected_mm"]), "Measured finger gap outside expected range")
            completed.append(phase)
        phase = "checked" if check else "complete"
        return report()
    except Exception as exc:
        # Kit/board Stop must unwind the entire code cell. Preserve unexpected
        # host failures rather than reclassifying them as recoverable actions.
        if not isinstance(exc, (ValueError, KeyError, TypeError, OSError)) and type(exc).__name__ not in {
                "CallFailed", "NotExecuted", "RobotError", "Refused", "NotPlanned", "ServiceError"}:
            raise
        if moved:
            state = _state(call, robot)
        return report(str(exc))
