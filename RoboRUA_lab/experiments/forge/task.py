import numpy as np


def build(cell, cfg):
    socket = np.array(cfg["socket"])
    socket[:2] += cell.rng.uniform(-cfg["offset_m"], cfg["offset_m"], size=2)
    cell.assembly(cfg["peg"], socket)
    cell.limit = float(cell.rng.uniform(*cfg["force_range_n"]))
    cell.filtered = {}


def measure(cell, cfg, arms):
    alpha = cfg["filter_alpha"]
    for name, (_, state, _) in arms.items():
        raw = np.array(state["wrench"][:3])
        cell.filtered[name] = (1 - alpha) * cell.filtered.get(name, np.zeros(3)) + alpha * raw
    force = max(float(np.linalg.norm(f)) for f in cell.filtered.values())
    violation = max(0.0, force - cell.limit)
    result = cell.insertion(cfg["insertion_m"])
    result.update(filtered_force_n=force, limit_n=cell.limit, force_penalty=0.2 * violation)
    result["success"] = result["success"] and violation == 0.0
    return result
