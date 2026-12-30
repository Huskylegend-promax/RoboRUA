"""Measure external occlusion in the eight move trials. This is an evaluation only.

Run with IsaacSim63/bin/python -B visibility.py. Read saved, synchronized RGB-D and
the arm feedback recorded immediately after the final real motion. Reuse the
original placement estimator. Reject missing trials and unpaired calibration.
"""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[3] / "RoboRUA_sim"
REFERENCE = HERE.parents[1] / "20261229-231152" / "validation"
sys.path[:0] = [str(SIM), str(REFERENCE)]
from evolution.mining_vision import _heights, _points, frame_data
from vision import tops

cv2.setNumThreads(1)
SESSIONS = Path.home() / ".local/state/roborua-skills-validation" / HERE.parent.name


def motions(trial):
    folder = Path(trial["folder"]).resolve(strict=True)
    if folder.parent != SESSIONS or not folder.name.startswith("move-"):
        raise ValueError("Unexpected trial folder")
    uri = (folder / "experience.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        row = db.execute(
            "SELECT ended, json_extract(meta,'$.task'), json_extract(meta,'$.seed') "
            "FROM episodes WHERE id=?", (trial["episode"],)
        ).fetchone()
        if not row or not row[0] or row[1:] != (trial["case"]["task"], trial["case"]["seed"]):
            raise ValueError("Missing or mismatched episode")
        rows = db.execute(
            "SELECT seq, data FROM events WHERE episode=? AND kind='actions' ORDER BY seq",
            (trial["episode"],)
        )
        actions = [dict(json.loads(raw), seq=seq) for seq, raw in rows]
    moves = [a for a in actions if a["name"] in ("goto", "gripper") and not a["kwargs"].get("dry_run")]
    if len(moves) != trial["motion_calls"] or len(moves) not in (0, 8):
        raise ValueError("Unexpected motion count")
    if moves:
        if not all(a["ok"] for a in moves) or [a["name"] for a in moves[-2:]] != ["gripper", "goto"]:
            raise ValueError("Expected completed release and retraction")
        root = folder / "frames" / trial["episode"]
        for packet in moves[-1]["after"]["cameras"].values():
            for key in ("rgb", "depth"):
                if Path(packet[key]).resolve(strict=True).parent != root:
                    raise ValueError("Frame outside trial")
    return moves


def center(name, frame, trial):
    detail = trial["detail"]
    place = trial["params"]["place"][:2]
    candidates = [
        pt for pt, size, _ in tops(frame, detail["table_z"], close=name == "wrist")
        if abs(size - detail["size"]) < .008 and abs(pt[2] - detail["centre"][2]) < .002
    ]
    return min(candidates, key=lambda p: np.linalg.norm(p[:2] - place))


def mm(vector):
    return float(1000 * np.linalg.norm(vector))


def visibility(trial, moves):
    final = moves[-1]["after"]
    arm = final["arms"]["arm"]
    tcp = np.asarray(arm["xyz"])
    place = np.asarray(trial["params"]["place"][:2])
    external = frame_data(final["cameras"]["external"])
    wrist = frame_data(final["cameras"]["wrist"])
    ext_top = center("external", external, trial)
    wrist_top = center("wrist", wrist, trial)
    offsets = {name: mm(p[:2] - place) for name, p in (("external", ext_top), ("wrist", wrist_top))}
    for name, value in offsets.items():
        if abs(value - trial[name]) > 1e-4:
            raise ValueError("Stored placement measurement not reproduced")

    # Project actual visible wrist samples instead of filling the hole in the ring.
    points = _points(wrist, wrist[-1] & (abs(_heights(wrist) - wrist_top[2]) < .0004))
    radii = np.linalg.norm(points[:, :2] - wrist_top[:2], axis=1)
    points = points[radii < .71 * trial["detail"]["size"]]
    _, depth, k, pose, valid = external
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    pixels = local @ k.T
    u, v = np.rint(pixels[:, :2] / pixels[:, 2:]).astype(int).T
    if (len(points) == 0 or (pixels[:, 2] <= 0).any() or (u < 0).any() or (v < 0).any()
            or (u >= depth.shape[1]).any() or (v >= depth.shape[0]).any() or not valid[v, u].all()):
        raise ValueError("Incomplete reprojection")
    depth_lead = local[:, 2] - depth[v, u]
    blocked = depth_lead > .010
    mask = np.zeros_like(valid)
    mask[v[blocked], u[blocked]] = True
    radii = np.linalg.norm(points[:, :2] - wrist_top[:2], axis=1)
    edge = radii > np.quantile(radii, .8)
    result = {
        "action_seq": moves[-1]["seq"],
        "frames": {name: Path(p["rgb"]).name for name, p in final["cameras"].items()},
        "tcp_z_mm": float(tcp[2] * 1000),
        "retraction_mm": float((tcp[2] - moves[-2]["after"]["arms"]["arm"]["xyz"][2]) * 1000),
        "gap_mm": arm["gripper_mm"], "holding": arm["holding"],
        "offset_mm": offsets,
        "external_xy_minus_place_mm": ((ext_top[:2] - place) * 1000).tolist(),
        "wrist_xy_minus_place_mm": ((wrist_top[:2] - place) * 1000).tolist(),
        "wrist_top_samples": len(points), "blocked_samples": int(blocked.sum()),
        "blocked_pct": float(100 * blocked.mean()),
        "outer_fifth_blocked_pct": float(100 * blocked[edge].mean()),
        "blocked_external_pixels": int(mask.sum()),
        "blocked_uv": np.argwhere(mask)[:, ::-1].tolist(),
    }
    if mask.any():
        # Place the external foreground returns in the measured end-effector frame.
        # Closing-axis sign is arbitrary; a finger should lie near either jaw.
        theta = np.deg2rad(arm["rpy_deg"][2])
        closing_axis = np.array([np.cos(theta), np.sin(theta)])
        lateral = np.array([-closing_axis[1], closing_axis[0]])
        foreground = (_points(external, mask) - tcp) * 1000
        jaw = np.column_stack((foreground[:, :2] @ closing_axis,
                               foreground[:, :2] @ lateral, foreground[:, 2]))
        result.update(
            nearer_depth_min_median_max_mm=np.percentile(1000 * depth_lead[blocked], [0, 50, 100]).tolist(),
            jaw_axis_lateral_z_min_median_max_mm=np.percentile(jaw, [0, 50, 100], axis=0).tolist(),
            blocked_mean_xy_from_wrist_center_mm=((points[blocked, :2].mean(axis=0) - wrist_top[:2]) * 1000).tolist(),
        )
    return result, external, mask, ext_top, wrist_top


def pair(index, plan):
    row = {"case": plan["case"]}
    measured = {}
    for mode in ("basic", "skill"):
        trial = json.loads((HERE / "move" / f"{index}-{mode}.json").read_text())
        if trial["mode"] != mode or trial["kind"] != "move" or trial["case"] != plan["case"]:
            raise ValueError("Expected matching pair")
        moves = motions(trial)
        row[mode] = {"episode": trial["episode"], "real_actions": len(moves)}
        if not moves:
            row[mode]["reason"] = "preflight_rejected"
            continue
        metrics, external, mask, ext, wrist = visibility(trial, moves)
        row[mode].update(metrics)
        measured[mode] = (trial, external, mask, ext, wrist)

    if len(measured) == 2:
        basic, frame, _, original, wrist0 = measured["basic"]
        skill, other, missing, observed, wrist1 = measured["skill"]
        if not all(np.array_equal(frame[i], other[i]) for i in (2, 3)):
            raise ValueError("Cannot transfer a pixel mask between different camera calibrations")
        goal = np.asarray(basic["params"]["place"][:2])
        if mm(goal - skill["params"]["place"][:2]) > .01:
            raise ValueError("Different placement goals")
        # Change only visibility. No depth or color from the skill frame is copied.
        masked = (*frame[:-1], frame[-1] & ~missing)
        recomputed = center("external", masked, basic)
        row["paired_check"] = {
            "same_external_calibration": True,
            "wrist_center_difference_mm": mm(wrist0[:2] - wrist1[:2]),
            "external_center_difference_mm": mm(original[:2] - observed[:2]),
            "masked_basic_offset_mm": mm(recomputed[:2] - goal),
            "masked_basic_to_skill_center_mm": mm(recomputed[:2] - observed[:2]),
        }
    return row


if __name__ == "__main__":
    plan = json.loads((HERE / "move" / "plan.json").read_text())
    if len(plan) != 4:
        raise ValueError("Expected four move pairs")
    report = {
        "method": "松爪上撤后，从腕部实测顶面中心高度 ±0.4 mm、半径小于初测长边 0.71 倍的可见点反投影至同帧外部相机。若外部实测光轴深度比投影深度近 10 mm 以上，记为前景遮挡。百分比按腕部可见点计算，外圈取半径最大的 20% 样本。",
        "paired_check": "确认外部内外参相同，在基础动作帧的有效掩码中去掉技能侧检测的遮挡像素，复用原有顶面中心估计器。只比较图像测量，物体绝对位置未知。",
        "pairs": [pair(i, entry) for i, entry in enumerate(plan)]
    }
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    (HERE / "visibility.json").write_text(output, encoding="utf8")
