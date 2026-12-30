"""Object-relative SkyRUA programs. Only the Lab simulation host exposes this API."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .kernel.host import Stop
from .robot.proxy import RobotError
from .skill_vision import VisionError, locate_cube, locate_zone

LIBRARY = Path(__file__).resolve().parents[3] / "skills"
# Source demonstrations use these primitive programs. The learner can change
# the observation strategy and consolidate adjacent actions within a check.
PICK = ("survey", "approach", "descend", "close", "check_grip", "lift", "check_lift")
PLACE = ("transport", "lower", "check_grip", "open", "retreat", "check_place")
EFFECTS = {"check_lift": "pick", "check_place": "place"}
MOVES = {"approach", "descend", "close", "lift", "transport", "lower", "open", "retreat"}


def valid_program(effect, ops):
    """Reject unsafe edits, while allowing extra observations and checks."""
    state = {"pick": "empty", "place": "raised"}.get(effect)
    transitions = {
        "survey": ({"empty", "seen"}, "seen"), "approach": ({"seen", "above"}, "above"),
        "refine": ({"above"}, "above"), "descend": ({"above"}, "down"),
        "close": ({"down"}, "closed"), "lift": ({"held"}, "lifting"),
        "check_lift": ({"lifting"}, "raised"), "transport": ({"raised", "moving"}, "moving"),
        "lower": ({"moving"}, "lowered"), "open": ({"ready"}, "released"),
        "retreat": ({"released"}, "clear"), "check_place": ({"clear"}, "placed"),
    }
    if not 1 <= len(ops) <= 24:
        return False
    for op in ops:
        if op == "check_grip":
            state = {"closed": "held", "held": "held", "lowered": "ready", "ready": "ready",
                     "raised": "raised", "moving": "moving"}.get(state)
        else:
            allowed, after = transitions.get(op, ((), None))
            if state not in allowed:
                return False
            state = after
        if state is None:
            return False
    return state == {"pick": "raised", "place": "placed"}[effect] and EFFECTS.get(ops[-1]) == effect


@dataclass(frozen=True)
class Policy:
    speed: float = 0.12
    near_speed: float = 0.12
    view_m: float = 0.12
    grasp_m: float = 0.020
    wrist: bool = False
    retries: int = 0
    inspect_fallback: bool = False
    held_width_m: float = .040
    grip_tolerance_m: float = .010
    wrist_correction_m: tuple[float, float] = (0., 0.)

    def __post_init__(self):
        for key, low, high in (("speed", .06, .35), ("near_speed", .04, .14),
                               ("view_m", .065, .16), ("grasp_m", .009, .025),
                               ("held_width_m", .033, .047), ("grip_tolerance_m", .002, .010)):
            if not low <= getattr(self, key) <= high:
                raise ValueError(f"Invalid {key} in skill library")
        if (type(self.wrist) is not bool or type(self.inspect_fallback) is not bool
                or type(self.retries) is not int or not 0 <= self.retries <= 1):
            raise ValueError("Invalid camera or retry policy")
        bias = np.asarray(self.wrist_correction_m, float)
        if bias.shape != (2,) or not np.linalg.norm(bias) <= .0005:
            raise ValueError("Invalid wrist calibration")

    @classmethod
    def baseline(cls, model):
        return cls() if model == "fr3" else cls(view_m=.085, grasp_m=.012)

    def program(self, effect):
        if effect == "place":
            return PLACE
        if self.wrist:
            return PICK[:2] + ("refine",) + PICK[2:]
        return PICK


def read_library(model):
    path = LIBRARY / f"{model}.json"
    if not path.exists():
        return {"model": model, "skills": {}}
    data = json.loads(path.read_text())
    if data["model"] != model or data["format"] != 1:
        raise ValueError("Incompatible skill library")
    return data


def measure(frame, color, prior=None):
    args = tuple(frame[k] for k in ("rgb", "depth_m", "K", "T_world_camera"))
    if color == "green":
        return locate_zone(*args)
    return locate_cube(*args, color=color, prior_xy=prior)


class Failed(Exception):
    """An expected, locally diagnosable postcondition failure."""


class Episode:
    def __init__(self, robot, model, policy, library=None, *, color="orange"):
        self.robot, self.model, self.policy = robot, model, policy
        self.dual = model == "piper_x"
        self.color = color
        self.library = library or {}
        self.trace, self.calls = [], 0
        self.stage, self.moved = "start", False
        self.source = self.goal = None
        self.arm = "left" if self.dual else "arm"
        self.carrying_to = None
        self.last = None

    def record(self, op, **fields):
        self.trace.append(dict(op=op, arm=self.arm, **fields))

    def result(self, reason=None):
        return {"ok": reason is None, "status": "ok" if reason is None else ("failed" if self.moved else "refused"),
                "stage": self.stage, "reason": reason, "motion_calls": self.calls, "trace": self.trace}

    def observe(self, op, color, *, wrist=False, prior=None):
        self.stage = op
        cam = "head" if self.dual else "external"
        if wrist:
            cam = self.arm + "_wrist" if self.dual else "wrist"
        for attempt in range(self.policy.retries + 1):
            if op == "inspect" and attempt and self.policy.inspect_fallback:
                cam = "head" if self.dual else "external"
            frame = self.robot.frame(cam)
            try:
                seen = measure(frame, color, prior)
            except VisionError as exc:
                self.record(op, camera=cam, error=str(exc), attempt=attempt)
                if attempt == self.policy.retries:
                    raise
            else:
                if op == "refine" and self.arm != "right" and any(self.policy.wrist_correction_m):
                    seen["raw_xyz"] = seen["xyz"].copy()
                    seen["xyz"][:2] = np.add(seen["xyz"][:2], self.policy.wrist_correction_m).tolist()
                self.record(op, camera=cam, **seen)
                return seen["xyz"]

    def locate_target(self, target):
        if target == "green":
            x, y, z = self.observe("goal", target)
            return [x, y, z + .020]
        if target == "blue":
            x, y, z = self.observe("goal", target)
            return [x, y, z + .040]
        if isinstance(target, (list, tuple)) and len(target) == 3:
            point = np.asarray(target, float)
            if np.isfinite(point).all() and .019 <= point[2] <= .065:
                return point.tolist()
        raise ValueError("target must be 'green', 'blue' or the desired cube centre (x, y, z) in metres")

    def command(self, op):
        p = self.policy
        if op in {"close", "open"}:
            return {"grip": op}
        speed = p.near_speed if op in ("descend", "lower") else p.speed
        cmd = {"speed_m_s": speed, "path": "line"}
        if op in ("approach", "descend", "lift"):
            x, y = self.source[:2]
            z = {"approach": p.view_m, "descend": p.grasp_m, "lift": .085 if self.dual else .12}[op]
            if op == "approach":
                cmd.update(pitch=90, yaw=-90, roll=180, grip="open")
            if op == "lift" and self.carrying_to is None:
                z = .155
                if self.dual:
                    base_y = 0 if self.arm == "left" else -.60
                    x, y = .32, base_y + .80 * (y - base_y)
        else:
            x, y, h = self.carrying_to
            stack = h > .045
            z = .12
            if self.dual:
                z = .065 if stack else .070
                if stack:
                    # A slight tilt extends the usable PiPER-X workspace.
                    cmd.update(pitch=88, yaw=-90, roll=180)
                    if op == "retreat":
                        x, z = x - .065, .095
            if op == "lower":
                z = h + p.grasp_m - .020 + .003
        cmd["xyz"] = [x, y, z]
        return cmd

    def preview(self, ops):
        steps = [self.command(op) for op in ops if op in MOVES]
        self.stage = "preflight"
        result = self.robot.sequence(steps, arm=self.arm, dry_run=True)
        if not result["ok"]:
            raise Failed(result["error"])

    def move(self, ops):
        self.stage = "+".join(ops)
        steps = [self.command(op) for op in ops]
        self.calls += 1
        result = self.robot.sequence(steps, arm=self.arm)
        self.moved |= result["executed"]
        if not result["ok"]:
            raise Failed(result["error"])
        self.last = result
        for index, (op, cmd) in enumerate(zip(ops, steps)):
            report = {}
            if index == len(steps) - 1:
                report = {k: result[k] for k in ("at", "err_mm", "duration_s", "width_m")}
            self.record(op, command=cmd, call=self.calls, **report)

    def check(self, op):
        self.stage = op
        if op == "survey":
            self.source = self.observe(op, self.color)
            if abs(self.source[2] - .02) > .005:
                raise Failed("Expected a cube resting on the table")
        elif op == "refine":
            seen = self.observe(op, self.color, wrist=True, prior=self.source[:2])
            if np.linalg.norm(np.subtract(seen, self.source)) > .012:
                raise Failed("External and wrist measurements disagree by over 12 mm")
            self.source = seen
        elif op in ("check_grip", "check_lift"):
            state = self.last
            if not state["holding"] or abs(state["width_m"] - self.policy.held_width_m) > self.policy.grip_tolerance_m:
                raise Failed("Finger gap inconsistent with a held 40 mm cube")
            self.record(op, width_m=state["width_m"], verified=True)
        elif op == "check_place":
            if self.last["width_m"] < .055:
                raise Failed("Fingers did not open")
            # The retracted hand may hide the cube in the fixed camera.
            seen = self.observe("inspect", self.color, wrist=True, prior=self.carrying_to[:2])
            delta = np.subtract(seen, self.carrying_to)
            if np.linalg.norm(delta[:2]) > .012 or abs(delta[2]) > .004:
                raise Failed("Released cube outside placement tolerance")
            self.stage = op
            self.record(op, delta_mm=(1000 * delta).tolist(), verified=True)
        else:
            raise ValueError(f"Unknown observation or check {op}")

    def run_block(self, effect, suffix=()):
        skill = self.library.get(effect)
        if skill:
            ops = tuple(skill["ops"])
            batches = [tuple(group) for group in skill["batches"]]
            if not valid_program(effect, ops):
                raise ValueError("Skill violates primitive preconditions")
        else:
            ops = self.policy.program(effect)
            batches = []
        while ops:
            op = ops[0]
            if op in MOVES:
                group = next((b for b in batches if len(b) > 1 and ops[:len(b)] == b and set(b) <= MOVES), (op,))
                self.move(group)
                ops = ops[len(group):]
            else:
                self.check(op)
                ops = ops[1:]
                if op in ("survey", "refine"):
                    self.preview(ops + suffix)

    def carry(self, target=None, arm=None):
        try:
            self.arm = arm or self.arm
            status = self.robot.state()
            state = status[self.arm] if self.dual else status
            if state.holding:
                raise Failed("Gripper already occupied")
            if target is not None:
                self.goal = self.locate_target(target)
            self.carrying_to = self.goal
            relay = (self.dual and self.arm == "left" and self.goal is not None and self.goal[1] < -.32)
            if relay:
                # Use a clear tabletop handoff rather than a simultaneous hand-to-hand grasp.
                if status["right"].holding:
                    raise Failed("Receiving gripper already occupied")
                self.carrying_to = [.30, -.30, .020]
                self.arm, self.source = "right", self.carrying_to
                self.carrying_to = self.goal
                self.preview(PICK + PLACE)
                self.arm, self.carrying_to = "left", self.source
            self.run_block("pick", PLACE if self.goal else ())
            if self.goal:
                self.run_block("place")
            if relay:
                self.stage = "clear_handoff"
                release = self.robot.sequence([dict(xyz=[.30, -.12, .11], speed_m_s=self.policy.speed)], arm="left")
                self.calls += 1
                if not release["ok"]:
                    raise Failed(release["error"])
                self.record("clear_handoff", duration_s=release["duration_s"])
                self.arm, self.carrying_to = "right", self.goal
                self.run_block("pick", PLACE)
                self.run_block("place")
            return self.result()
        except (VisionError, Failed) as exc:
            return self.result(str(exc))
        except (Stop, RobotError) as exc:
            # Preserve the interrupted prefix for diagnosis without suppressing Stop.
            exc.skill_result = self.result(str(exc))
            raise


def replay(robot, model, data, name, *, target=None, color="orange", arm=None):
    """Training, independent evaluation and board calls share the same interpreter."""
    skills = data["skills"]
    if name == "list":
        public = data.get("public", [])
        examples = {"pick": ["robot.skill('pick')"],
                    "carry": ["robot.skill('carry', target='green')", "robot.skill('carry', target='blue')"]}
        return {"model": model, "version": data.get("version"), "skills": public,
                "examples": {key: examples[key] for key in public}}
    if not isinstance(name, str) or name not in data.get("public", []):
        raise ValueError("Skill unavailable for this robot. See robot.skill('list')")
    if "pick" not in skills or (name == "carry" and "place" not in skills):
        raise ValueError("Missing executable subprogram")
    if (name == "pick") != (target is None):
        raise ValueError("pick takes no target. For placement supply target='green', 'blue' or (x,y,z)")
    if arm is not None and arm not in robot.task.start:
        raise ValueError("Arm unavailable")
    if color not in ("orange", "blue"):
        raise ValueError("Expected orange or blue")
    policy = Policy(**data["policy"])
    run = Episode(robot, model, policy, skills, color=color)
    return run.carry(target, arm)


def execute(robot, name, **kwargs):
    """Public Lab host entry. Registry entries contain data only, never Python source."""
    model = "fr3" if "arm" in robot.task.start else "piper_x"
    return replay(robot, model, read_library(model), name, **kwargs)
