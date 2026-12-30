import numpy as np
from pxr import UsdPhysics


def build(cell, cfg):
    origin = np.array(cfg["board_origin"])
    board = cell.reference("NistBoard", "Factory/NIST/Taskboard/nistboard.usd", origin)
    UsdPhysics.RigidBodyAPI(board).CreateRigidBodyEnabledAttr(False)
    # Lab 3.1 NIST_BOARD_CFG.hole_16mm centre, mounted on the 8.992 mm board.
    socket = origin + (0.1221, -0.2665, 0.008992)
    cell.assembly(cfg["peg"], socket, nist=True)


def measure(cell, cfg, arms):
    return cell.insertion(cfg["insertion_m"])
