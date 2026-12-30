import numpy as np


def build(cell, cfg):
    cell.marker(cfg["target"])


def measure(cell, cfg, arms):
    errors = {name: float(np.linalg.norm(cell.offset + state["xyz"] - cfg["target"]))
              for name, (_, state, _) in arms.items()}
    return {"tcp_error_m": errors, "success": min(errors.values()) <= cfg["tolerance_m"]}
