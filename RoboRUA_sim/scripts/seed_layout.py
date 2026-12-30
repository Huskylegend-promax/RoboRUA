"""Replay RoboDojo's released evaluation draws without importing Kit in the GUI.

The evaluation seed selects a directory; the layout ID selects a numeric entry
in that directory. Keeping these dimensions separate is important, as is
keeping the Generalization task variant separate from random ID selection.
"""
import ast
import json
import re
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from seed_assets import EXTRA, ensure_assets

ROOT = Path(__file__).resolve().parents[1]
DOJO = ROOT.parent / "RoboDojo"
ASSETS = DOJO / "Assets"
TASK_DIR = DOJO / "task/RoboDojo"
LAYOUTS = ASSETS / "Eval_Layout/RoboDojo/arx_x5"
OBJECT_KINDS = ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid")
TASKS = frozenset(item["id"] for item in json.loads((ROOT / "scene_manifest.json").read_text())["scenes"])


def variants(task):
    if task not in TASKS:
        raise ValueError(f"Unknown RoboDojo task: {task}")
    if (TASK_DIR / "config" / f"{task}_random.yml").is_file():
        return ("standard", "random")
    return ("standard",)


def native_name(task, variant="standard"):
    if variant not in variants(task):
        raise ValueError(f"Unknown configuration for {task}: {variant}")
    return task + "_random" if variant == "random" else task


def config_path(task, variant="standard"):
    return TASK_DIR / "config" / (native_name(task, variant) + ".yml")


@lru_cache(maxsize=None)
def native_step_limit(task, variant="standard"):
    """Read the released 25 Hz limit without loading Isaac or executing task code."""
    path = TASK_DIR / "tasks" / (native_name(task, variant) + ".py")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    values = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Attribute) and target.attr == "step_lim"
                      and isinstance(target.value, ast.Name) and target.value.id == "self"
                      for target in node.targets)]
    if len(values) == 1 and isinstance(values[0], ast.Constant):
        limit = values[0].value
        if type(limit) is int and limit > 0:
            return limit
    raise ValueError(f"无法确定 {path.name} 的原生评测步数上限")


@lru_cache(maxsize=None)
def _layout_files(task, variant, eval_seed):
    name = native_name(task, variant)
    if eval_seed not in (0, 1, 2):
        raise ValueError(f"Invalid RoboDojo evaluation seed: {eval_seed}")
    folder = LAYOUTS / str(eval_seed)
    # As in SeedManager.init_eval, _random files must never enter the
    # standard task's numbering, and suffixes sort numerically.
    pattern = re.compile(rf"{re.escape(name)}_(\d+)\.json")
    matches = [(int(m[1]), path) for path in folder.iterdir() if (m := pattern.fullmatch(path.name))]
    if not matches:
        raise FileNotFoundError(f"No layouts for {name} in {folder}")
    return tuple(path for number, path in sorted(matches))


def available_seeds(task, variant="standard", eval_seed=2):
    return tuple(range(len(_layout_files(task, variant, eval_seed))))


def load_layout(task, seed=0, variant="standard", eval_seed=2):
    paths = _layout_files(task, variant, eval_seed)
    if not isinstance(seed, int) or seed < 0 or seed >= len(paths):
        raise ValueError(f"{task} ({variant}, eval_seed={eval_seed}) requires layout ID 0..{len(paths)-1}")
    # Native evaluation replays the saved layout as-is. Never add jitter or
    # resample clutter here. A fresh copy is essential after resetting a task.
    return json.loads(paths[seed].read_text(encoding="utf-8"))


def object_dir(kind, category, idx):
    """Location of the original metadata for a particular model."""
    relative = Path("Object/RoboDojo") / kind / category / f"{idx:05d}"
    if (EXTRA / relative / "metadata.json").is_file():
        return EXTRA / relative
    return ASSETS / relative


def object_path(kind, category, idx):
    folder = object_dir(kind, category, idx)
    for suffix in ("usdz", "usd"):
        file = folder / f"object.{suffix}"
        if file.is_file():
            return file
    raise FileNotFoundError(f"Missing original USD in {folder}")


@lru_cache(maxsize=None)
def material_path(name):
    """Resolve the MDL and its relative texture folder as a single unit."""
    for root in (EXTRA, ASSETS):
        file = next((root / "Material" / name).glob("*.mdl"), None)
        if file:
            return file
    raise FileNotFoundError(f"Missing RoboDojo material {name}")


class _InstructionLabels:
    """The three read-only FuncParser queries used by gen_instruction()."""

    def __init__(self, layout):
        self.records = {
            obj["label"]: (category, obj["category_idx"], kind)
            for kind in OBJECT_KINDS
            for category, items in layout.get(kind, {}).items()
            for obj in items if obj.get("label")
        }

    def get_label_by_prefix(self, prefix):
        return [[label for label in self.records if label.startswith(prefix)]]

    def get_category_by_label(self, label, env_idx):
        return self.records[label][0]

    def get_label_cat_index(self, labels):
        return [[self.records[label][1]] for label in labels]

    def description(self, match):
        category, idx, kind = self.records[match[1]]
        file = object_dir(kind, category, idx) / "description.json"
        description = json.loads(file.read_text(encoding="utf-8"))["description"]
        # Each released general_pickup target has one description.
        if isinstance(description, list):
            description, = description
        return description


@lru_cache(maxsize=None)
def _instruction_method(name):
    # Importing an entire native task would start the dependency chain through
    # TaskEnv, Torch and Isaac. Compile only its original, self-contained method.
    path = TASK_DIR / "tasks" / f"{name}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    method, = [node for node in ast.walk(tree)
               if isinstance(node, ast.FunctionDef) and node.name == "gen_instruction"]
    namespace = {"__builtins__": {"str": str, "len": len}}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["gen_instruction"]


def instruction(task, layout, variant="standard"):
    """Return only the native public instruction, never state or reward data."""
    labels = _InstructionLabels(layout)
    context = SimpleNamespace(reward_manager=SimpleNamespace(func_parser=labels))
    method = _instruction_method(native_name(task, variant))
    template, = method(context, 0)
    return re.sub(r"<([^<>]+)>", labels.description, template)


@lru_cache(maxsize=None)
def _public_text(name):
    path = TASK_DIR / "tasks" / f"{name}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    method, = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
               and node.name == "gen_detailed_instruction"]
    return ast.literal_eval(method.body[-1].value)


def public_task(task, layout, variant="standard"):
    """Only the released instruction and public scoring rubric are published."""
    text = _public_text(native_name(task, variant))
    text = re.sub(r"<([^<>]+)>", _InstructionLabels(layout).description, text)
    description, scoring = text.removeprefix("## Description").split("## Scoring", 1)
    return dict(instruction=instruction(task, layout, variant), description=description.strip(),
                success_condition=scoring.strip())


def reference_photo(task, layout):
    if task == "pick_from_conveyor_by_image":
        photo, = layout["Geometry"]["photo"]
        return object_dir("Geometry", "photo", photo["category_idx"]) / "resource/img/photo.png"


def build_stage(task, robot, layout, output):
    """Build a single isolated stage after the caller has started SimulationApp."""
    if task not in TASKS or robot not in ("fr3", "piper_x"):
        raise ValueError(f"Unknown task/robot combination: {task}, {robot}")
    ensure_assets(task, layout)
    from build_scenes import build

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "assets").symlink_to(ROOT / task / "assets", target_is_directory=True)
    build(ROOT / task, output, layout=layout, models=(robot,))
    return output / (robot + ".usda")
