import numpy as np

from roborua.workcell import BLUE


def build(cell, cfg):
    cell.cube(cfg["cube"])
    cell.cube(cfg["base"], "BaseCube", BLUE)


def measure(cell, cfg, arms):
    top, base = cell.position("Cube"), cell.position("BaseCube")
    delta = top - base
    released = all(state["gripper_mm"] > 45 or np.linalg.norm(cell.offset + state["xyz"] - top) > 0.06
                   for _, state, _ in arms.values())
    stacked = np.linalg.norm(delta[:2]) < cfg["tolerance_m"] and abs(delta[2] - 0.04) < 0.002
    return {"top_xyz": top.tolist(), "base_xyz": base.tolist(),
            "success": bool(released and stacked and abs(base[2] - 0.02) < 0.002)}
