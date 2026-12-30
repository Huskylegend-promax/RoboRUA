def build(cell, cfg):
    cell.cube(cfg["cube"])


def measure(cell, cfg, arms):
    xyz = cell.position("Cube")
    return {"cube_xyz": xyz.tolist(), "success": bool(xyz[2] > cfg["height_m"])}
