def build(cell, cfg):
    cell.assembly(cfg["peg"], cfg["socket"])


def measure(cell, cfg, arms):
    return cell.insertion(cfg["insertion_m"])
