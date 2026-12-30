import numpy as np

from roborua.workcell import GREEN


def build(cell, cfg):
    cell.cube(cfg["cube"])
    x, y, _ = cfg["target"]
    cell.box("PlaceZone", (x, y, 0.0005), (0.115, 0.115, 0.001), GREEN)


def measure(cell, cfg, arms):
    xyz = cell.position("Cube")
    error = float(np.linalg.norm(xyz[:2] - cfg["target"][:2]))
    released = all(state["gripper_mm"] > 45 or np.linalg.norm(cell.offset + state["xyz"] - xyz) > 0.06
                   for _, state, _ in arms.values())
    return {"cube_xyz": xyz.tolist(), "xy_error_m": error,
            "success": bool(released and error < cfg["tolerance_m"] and abs(xyz[2] - cfg["target"][2]) < 0.002)}
