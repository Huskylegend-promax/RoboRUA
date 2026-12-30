"""Summarize the frozen audit and collect failure evidence from the same episode paths."""
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from audit import INVENTORY_HASH, data_root, fetch, out_dir, scope

helpers = {"cloud", "proj", "rect", "pose", "mv", "path", "grip", "held", "test"}
asset_error = re.compile(r"^OSError: RoboDojo 资源下载或 SHA-256 校验失败：Object/RoboDojo/Rigid/([a-z_]+/[0-9]+)/object.usdz$", re.M)


def loss_event(action):
    if (action["name"] != "goto" or not action["ok"] or action.get("parent") is not None
            or action.get("read_only") or action["kwargs"].get("dry_run")):
        return None
    before, after = (action[k]["arms"]["arm"] for k in ("before", "after"))
    if before.get("holding") is not True or after.get("holding") is not False:
        return None
    return dict(seq=action["seq"], grip_command=action["kwargs"].get("grip"),
                opening_mm=[before["gripper_mm"], after["gripper_mm"]],
                xy_mm=1000*math.dist(before["xyz"][:2], after["xyz"][:2]),
                dz_mm=1000*(after["xyz"][2]-before["xyz"][2]))


def helper_hash(code):
    definitions = {f.name: ast.dump(f) for f in ast.parse(code).body
                   if isinstance(f, ast.FunctionDef) and f.name in helpers}
    if definitions.keys() == helpers:
        return sha256(json.dumps(definitions, sort_keys=True).encode()).hexdigest()
    return None


def diagnose():
    raw = (out_dir / "inventory.json").read_bytes()
    if sha256(raw).hexdigest() != INVENTORY_HASH:
        raise ValueError("Initial inventory mismatch")
    rows = json.loads(raw)
    if [r["id"] for r in rows] != scope["episode_ids"]:
        raise ValueError("Wrong membership")
    layouts = defaultdict(list)
    errors = defaultdict(list)
    helper_groups = defaultdict(list)
    losses = []
    for entry, row in zip(scope["episodes"], rows, strict=True):
        if row["termination"] == "error":
            path = data_root / "automation" / scope["batch_id"] / entry["experiment_id"] / "isaac.log"
            if path.resolve() != Path(entry["result_path"]).with_name("isaac.log"):
                raise ValueError("Unexpected log path")
            match = asset_error.search(path.read_text(errors="replace"))
            errors[match[1] if match else "unclassified"].append(entry["id"])
            continue
        source = fetch(entry)
        if source is None:
            raise ValueError(f"Source unavailable for scored record {entry['id']}")
        _, _, events = source
        for cell in events["cells"]:
            key = helper_hash(cell["code"])
            if key:
                helper_groups[key].append({"id": row["id"], "cell": cell["seq"]})
        for action in events["actions"]:
            loss = loss_event(action)
            if loss:
                losses.append(dict(id=row["id"], task=row["task"], seed=row["seed"],
                                   result=row["combined"], **loss))
        layouts[row["layout_sha256"]].append(dict(id=row["id"], task=row["task"], seed=row["seed"],
                                                 index=row["index"], result=row["combined"],
                                                 submitted=row["submitted"], flags=row["flags"],
                                                 obstruction=row["motion_errors"].get("obstructed", 0)))
    runs = Counter("/".join(sorted(r["result"] for r in group)) for group in layouts.values())
    result = dict(sha256=INVENTORY_HASH, asset_failures=errors, loss_events=losses,
                  helper_names=sorted(helpers), helper_definitions=helper_groups,
                  layout_results=runs, repeats=layouts)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    diagnose()
