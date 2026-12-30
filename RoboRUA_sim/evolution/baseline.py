"""Select self-contained visual demonstrations for replay in a fresh SkyRUA sandbox.

This module only parses source. A rejected segment can still use the JSON action
baseline. Never run returned cells in the training process or a live robot session.
"""
import ast
import builtins
import math


_RESERVED = set(vars(builtins)) | {"robot", "np", "math", "help"}
_STRINGS = {
    "head", "left_wrist", "right_wrist", "external", "wrist", "left", "right", "arm",
    "rgb", "depth", "k", "t_world_camera", "timestamp", "sim_time", "camera", "xyz",
    "open", "close", "auto", "line", "swing",
}
_SENSORS = {"frame", "image", "state", "to_world", "to_pixel"}
_ROBOT_KEYS = {
    "frame": {"cam"}, "image": {"cam"}, "state": set(),
    "to_world": {"cam", "xy", "z", "pair"}, "to_pixel": {"xyz", "cam"},
    "goto": {"arm", "xyz", "by", "pitch", "yaw", "roll", "hand_by", "hand_turn",
             "grip", "path", "dry_run", "contact", "gentle"},
    "gripper": {"arm", "opening"},
}
_ARRAY_OPS = {"array", "asarray", "isfinite", "nonzero", "column_stack", "bincount", "rint",
              "ones", "argmax", "mean", "median", "percentile"}
_AXIS_OPS = {"mean", "median", "argmax", "percentile", "norm"}


def _require(condition):
    if not condition:
        raise ValueError("unsupported visual baseline")


class _Audit:
    """Track definitions and the exact, unconditional primitive call order."""

    def __init__(self, helper=False):
        self.helper = helper
        self.names = set()
        self.functions = {}
        self.calls = []

    def check_name(self, name):
        _require(name.isascii() and not name.startswith("_"))
        _require(name not in _RESERVED and name not in self.functions)

    def function(self, node):
        args = node.args
        _require(not (node.decorator_list or node.returns or getattr(node, "type_params", [])))
        _require(not (args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs))
        _require(node.name not in self.names and isinstance(node.body[-1], ast.Return))
        self.check_name(node.name)
        local = _Audit(helper=True)
        for arg in args.args:
            _require(not arg.annotation and arg.arg not in local.names and arg.arg != node.name)
            local.check_name(arg.arg)
            local.names.add(arg.arg)
        for default in args.defaults:
            _require(isinstance(default, ast.Constant))
            local.expression(default)
        local.block(node.body[:-1])
        local.expression(node.body[-1].value)
        self.functions[node.name] = (len(args.args) - len(args.defaults), len(args.args), local.calls)

    def block(self, statements, conditional=False):
        for stmt in statements:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                self.expression(stmt.value)
                target = stmt.targets[0]
                targets = target.elts if isinstance(target, ast.Tuple) else [target]
                for item in targets:
                    _require(isinstance(item, ast.Name))
                    self.check_name(item.id)
                    self.names.add(item.id)
            elif isinstance(stmt, ast.Expr):
                self.expression(stmt.value)
            elif isinstance(stmt, ast.Assert) and stmt.msg is None:
                self.expression(stmt.test)
            elif isinstance(stmt, ast.If):
                before, calls = self.names.copy(), len(self.calls)
                self.expression(stmt.test)
                self.block(stmt.body, conditional=True)
                body, self.names = self.names, before
                self.block(stmt.orelse, conditional=True)
                self.names.intersection_update(body)
                _require(len(self.calls) == calls)
            elif isinstance(stmt, ast.FunctionDef) and not self.helper and not conditional:
                self.function(stmt)
            elif isinstance(stmt, ast.Import) and not self.helper and not conditional:
                _require(len(stmt.names) == 1 and stmt.names[0].name == "numpy" and stmt.names[0].asname == "np")
            else:
                raise ValueError("unsupported statement")

    def expression(self, node):
        if isinstance(node, ast.Constant):
            value = node.value
            _require(value is None or value in _STRINGS or
                     (isinstance(value, (int, float)) and math.isfinite(value) and abs(value) <= 1_000_000))
        elif isinstance(node, ast.Name):
            _require(node.id in self.names)
        elif isinstance(node, (ast.List, ast.Tuple)):
            for child in node.elts:
                self.expression(child)
        elif isinstance(node, ast.Subscript):
            self.expression(node.value)
            self.expression(node.slice)
        elif isinstance(node, ast.Slice):
            for item in (node.lower, node.upper, node.step):
                if item is not None:
                    self.expression(item)
        elif isinstance(node, ast.Attribute) and node.attr in {"T", "ok", "xyz", "holding"}:
            self.expression(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Invert, ast.Not)):
            self.expression(node.operand)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (
                ast.Add, ast.Sub, ast.Mult, ast.Div, ast.MatMult, ast.BitAnd, ast.BitOr)):
            self.expression(node.left)
            self.expression(node.right)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1:
            _require(isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq, ast.Is, ast.IsNot)))
            self.expression(node.left)
            self.expression(node.comparators[0])
        elif isinstance(node, ast.Call):
            self.call(node)
        else:
            raise ValueError("unsupported expression")

    def call(self, node):
        func, args = node.func, node.args
        keys = {kw.arg for kw in node.keywords}
        _require(len(keys) == len(node.keywords) and None not in keys)
        pending = []
        if isinstance(func, ast.Name):
            _require(not keys)
            if func.id in self.functions:
                minimum, maximum, pending = self.functions[func.id]
                _require(minimum <= len(args) <= maximum)
            else:
                _require(func.id == "print" or (func.id in {"abs", "len"} and len(args) == 1))
        elif isinstance(func, ast.Attribute):
            obj, name = func.value, func.attr
            if isinstance(obj, ast.Name) and obj.id == "robot":
                _require(name in _ROBOT_KEYS and keys <= _ROBOT_KEYS[name])
                _require(not self.helper or name in _SENSORS)
                pending = [name]
            elif isinstance(obj, ast.Name) and obj.id == "np":
                _require(name in _ARRAY_OPS and len(args) == (2 if name == "percentile" else 1))
                _require(not keys or (name in _AXIS_OPS and keys == {"axis"}))
                if name == "ones":
                    shape = args[0]
                    _require((isinstance(shape, ast.Constant) and type(shape.value) is int and 0 <= shape.value <= 4096)
                             or (isinstance(shape, ast.Call) and isinstance(shape.func, ast.Name) and shape.func.id == "len"))
            elif (isinstance(obj, ast.Attribute) and obj.attr == "linalg"
                  and isinstance(obj.value, ast.Name) and obj.value.id == "np"):
                _require(name in {"inv", "norm"} and len(args) == 1)
                _require(not keys or (name == "norm" and keys == {"axis"}))
            else:
                self.expression(obj)
                if name == "astype":
                    _require(not keys and len(args) == 1 and isinstance(args[0], ast.Name) and args[0].id == "int")
                    return
                _require(not args and ((name == "mean" and keys <= {"axis"}) or (name == "tolist" and not keys)))
        else:
            raise ValueError("indirect call")
        for arg in args:
            self.expression(arg)
        for kw in node.keywords:
            self.expression(kw.value)
        # Python evaluates the receiver and arguments before invoking the function.
        self.calls.extend(pending)


def audited_cells(source, example) -> list[str] | None:
    """Return original cells covering the half-open action interval, or decline."""
    try:
        actions, cells = source["actions"], source["cells"]
        start, end = example["start"], example["end"]
        _require(type(start) is int and type(end) is int and 0 <= start < end <= len(actions))
        first, last = actions[start]["cell"], actions[end - 1]["cell"]
        _require(0 <= first <= last < len(cells) and last - first < 64)
        expected = {index: [] for index in range(first, last + 1)}
        previous = 0
        for index, action in enumerate(actions):
            cell = action["cell"]
            _require(type(cell) is int and previous <= cell < len(cells))
            _require(type(action["id"]) is int and action["id"] == index)
            previous = cell
            _require((cell in expected) == (start <= index < end))
            if cell in expected:
                _require(action["parent"] is None and action["ok"] is True and action["error"] is None)
                expected[cell].append(action["name"])
        _require(any(name in {"frame", "image"} for names in expected.values() for name in names))

        audit, output = _Audit(), []
        for index, names in expected.items():
            cell = cells[index]
            code, result = cell["code"], cell["result"]
            _require(isinstance(code, str) and len(code) <= 8192 and result["code"] == code)
            _require(result["error"] is None and result["stopped"] is False and result["restarted"] is False)
            _require([call["name"] for call in result["calls"]] == names)
            tree = ast.parse(code)
            _require(sum(1 for _ in ast.walk(tree)) <= 1024)
            audit.calls = []
            audit.block(tree.body)
            _require(audit.calls == names)
            output.append(code)
        return output
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, SyntaxError, RecursionError):
        return None


def visual_offset(source, index, camera):
    """Read a demonstrated point + literal XYZ offset without running the source.

    Require the immediately preceding observation to define that exact variable.
    More complex expressions fall back to fitting the offset from measurements.
    """
    if index < 1:
        return None
    observation, action = source["actions"][index - 1:index + 1]
    if (observation["name"] != "frame" or observation.get("args") != [camera]
            or action["name"] != "goto" or action.get("kwargs", {}).get("by") is not None):
        return None
    first, last = observation["cell"], action["cell"]
    if first + 1 != last:
        return None
    try:
        prior = ast.parse(source["cells"][first]["code"]).body[-1]
        if not (isinstance(prior, ast.Assign) and len(prior.targets) == 1
                and isinstance(prior.targets[0], ast.Name) and isinstance(prior.value, ast.Call)
                and prior.value.args and isinstance(prior.value.args[0], ast.Constant)
                and prior.value.args[0].value == camera):
            return None
        tree = ast.parse(source["cells"][last]["code"])
        if len(tree.body) != 1:
            return None
        call, = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "goto" and isinstance(n.func.value, ast.Name) and n.func.value.id == "robot"]
        expr = call.args[-1]
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == "tolist":
            expr = expr.func.value
        if not (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add)
                and isinstance(expr.left, ast.Name) and expr.left.id == prior.targets[0].id):
            return None
        offset = ast.literal_eval(expr.right)
        if isinstance(offset, (list, tuple)) and len(offset) == 3 and all(
                type(v) in (float, int) and abs(v) <= .25 for v in offset):
            return list(offset)
    except (SyntaxError, IndexError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
        return None
    return None
