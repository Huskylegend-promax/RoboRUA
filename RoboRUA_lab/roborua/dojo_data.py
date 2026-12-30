"""Derive small-workcell block placements from the local RoboDojo layout JSON.

RoboDojo's eval seeds 0/1/2 are used here as our own train/validation/test
partitions. These are projected initial positions, not original task episodes.
Object shapes, colours, physics, targets and success criteria belong to Lab.
"""
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
import json
import math
from pathlib import Path
import random


LAB = Path(__file__).resolve().parents[1]
ASSETS = LAB.parent / "RoboDojo" / "Assets"
LAYOUTS = ASSETS / "Eval_Layout" / "RoboDojo" / "arx_x5"
PARTITIONS = {"train": 0, "validation": 1, "test": 2}
# The keys and labels refer to Rigid groups in the original layout files.
# Select by identity rather than by initial position or any task outcome.
SOURCES = {
    "stack_blocks": ("block", "block_0", "block_1"),
    "stack_blocks_random": ("block", "block_0", "block_1"),
    "stack_blocks_by_language": ("cube", "block_0", "block_1"),
    "align_blocks": ("cube", "cube0", "cube1"),
    "swap_blocks": ("cube", "target0", "target1"),
    "cover_blocks": ("cube", "red", "green"),
}

# In the source, +y is forward and +x is right. Lab uses +x forward and
# -y right. Scale offsets about the centre of the source block sampling area
# [-.45, .45] x [-.25, 0] into separate reachable pick and stack regions.
SOURCE_CENTER = (0.0, -0.125)
SCALES = {"Cube": (0.20, 0.08), "BaseCube": (0.08, 0.04)}


def _project(path, source_task, anchors):
    group, first, second = SOURCES[source_task]
    objects = json.loads(path.read_text())["Rigid"][group]
    points = {obj["label"]: obj["default_pos"] for obj in objects}
    source, xy, mapping = {}, {}, {}
    for name, label in (("Cube", first), ("BaseCube", second)):
        if name not in anchors:
            continue
        xyz = source[name] = points[label]
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            raise ValueError(f"Invalid position for {label} in {path}")
        forward, right = SCALES[name]
        x, y = anchors[name]
        xy[name] = [round(x + forward * (xyz[1] - SOURCE_CENTER[1]), 6),
                    round(y - right * (xyz[0] - SOURCE_CENTER[0]), 6)]
        mapping[name] = {"group": group, "label": label, "source_center_xy_m": list(SOURCE_CENTER),
                         "lab_center_xy_m": [x, y], "matrix": [[0, forward], [-right, 0]]}
    return source, xy, mapping


@lru_cache(maxsize=3)
def _catalog(task):
    if task not in ("lift_cube", "pick_and_place", "stack_cube"):
        raise ValueError(f"No RoboDojo block projection for {task!r}")
    cfg = json.loads((LAB / "experiments" / task / "task.json").read_text())
    anchors = {"Cube": cfg["cube"][:2]}
    if task == "stack_cube":
        anchors["BaseCube"] = cfg["base"][:2]
    version = json.loads((ASSETS / "ASSET_VERSION.json").read_text())["version"]
    catalog = {}
    seen = {}
    for split, seed in PARTITIONS.items():
        folder = LAYOUTS / str(seed)
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing RoboDojo layouts: {folder}")
        catalog[split] = defaultdict(list)
        for source_task in SOURCES:
            # Match only <task>_<integer>.json, e.g. stack_blocks must not
            # also include stack_blocks_by_language or stack_blocks_random.
            files = sorted(folder.glob(f"{source_task}_[0-9]*.json"),
                           key=lambda path: int(path.stem.rsplit("_", 1)[1]))
            if not files:
                raise FileNotFoundError(f"Missing {source_task} layouts in {folder}")
            for path in files:
                source, xy, mapping = _project(path, source_task, anchors)
                # Keep a grasp point in only one partition, even when other
                # objects change or a static template recurs across seeds.
                key = tuple(round(v, 4) for v in xy["Cube"])
                if key in seen:
                    seen[key]["duplicates"] += 1
                    continue
                layout = {
                    "id": f"arx_x5/{seed}/{path.stem}", "split": split, "task": task,
                    "source_task": source_task, "source_seed": seed,
                    "source_layout": int(path.stem.rsplit("_", 1)[1]),
                    "source_file": str(path), "asset_version": version,
                    "source_xyz_m": source, "mapping": mapping, "xy_m": xy, "duplicates": 0,
                }
                seen[key] = layout
                catalog[split][source_task].append(layout)
    return catalog


def sample_layouts(task, split, count, seed=7):
    """Draw without replacement, rotating through shuffled source tasks.

    Changing the sampling seed changes only the order within the fixed split.
    Returned records can be saved as JSON and replayed via Rollouts.run(layout=...).
    """
    if split not in PARTITIONS:
        raise ValueError(f"Unknown split {split!r}, expected one of {tuple(PARTITIONS)}")
    groups = _catalog(task)[split]
    available = sum(map(len, groups.values()))
    if not 0 <= count <= available:
        raise ValueError(f"Requested {count} layouts, {split} has {available} distinct grasp positions")
    rng = random.Random(f"{task}/{split}/{seed}")
    pools = [list(group) for group in groups.values()]
    for pool in pools:
        rng.shuffle(pool)
    chosen = []
    while len(chosen) < count:
        rng.shuffle(pools)
        for pool in pools:
            if pool:
                chosen.append(deepcopy(pool.pop()))
                if len(chosen) == count:
                    break
    return chosen


def training_layouts(task):
    """Canonical train-only records, indexed independently of any saved trace."""
    return {layout["id"]: deepcopy(layout) for group in _catalog(task)["train"].values() for layout in group}
