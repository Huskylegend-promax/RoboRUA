"""Estimate the two directed T axes from calibrated external RGB-D only."""

import cv2
import numpy as np

from evolution.mining_vision import _heights, _points, frame_data, locate


FEATURE = {
    "top_z_m": [.0139, .0158],
    "short_m": [.054, .064],
    "long_m": [.064, .084],
    "center": "boundary",
}


def _wrap(angle):
    return (angle + 180) % 360 - 180


def _unit(degrees):
    angle = np.deg2rad(degrees)
    return np.array([np.cos(angle), np.sin(angle)])


def _outline(frame, goal):
    rgb, _, _, _, valid = frame
    z = _heights(frame)
    if goal:
        return valid & (abs(z) < .003) & (np.ptp(rgb, axis=2) < 21) & (rgb.mean(axis=2) > 55)
    red = (rgb[:, :, 0] > 1.15 * rgb[:, :, 1]) & (rgb[:, :, 0] > 1.1 * rgb[:, :, 2])
    return valid & red & (z > FEATURE["top_z_m"][0]) & (z < FEATURE["top_z_m"][1])


def _component(frame, mask, tcp, goal):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    candidates = []
    for i in range(1, count):
        if not 40 <= stats[i, cv2.CC_STAT_AREA] <= 2500:
            continue
        points = _points(frame, labels == i)[:, :2]
        center = np.mean(points, axis=0)
        if np.linalg.norm(center - tcp[:2]) > .82:
            continue
        short, long = sorted(cv2.minAreaRect(points.astype("float32"))[1])
        if .040 <= short < .085 and .055 <= long < .102:
            candidates.append(center)
    if len(candidates) == 1:
        return candidates[0]
    if not goal:
        # A gripper can hide the middle of the stem, splitting the visible top.
        points = _points(frame, mask)[:, :2]
        points = points[np.linalg.norm(points - tcp[:2], axis=1) < .82]
        if len(points) >= 40 and np.linalg.norm(np.ptp(points, axis=0)) < .135:
            return np.mean(points, axis=0)
    raise ValueError("灰色目标或红色工件的可见轮廓不唯一")


def _directed_t(frame, mask, center, goal):
    # Warp the local plane to a 1 mm grid. Occluded pixels contribute no vote.
    _, _, k, pose, valid = frame
    height = .00005 if goal else .015
    y, x = np.mgrid[-90:91, -90:91]
    world = np.stack((center[0] + .001 * x, center[1] + .001 * y, np.full(x.shape, height)), axis=2)
    rays = (world - pose[:3, 3]) @ pose[:3, :3] @ k.T
    uv = (rays[:, :, :2] / rays[:, :, 2:]).astype("float32")
    observed = valid & (_heights(frame) < height + .002)
    votes = np.where(mask, 1., np.where(observed, -1., 0.)).astype("float32")
    metric = cv2.remap(votes, uv, None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    # The observed tiles span about 60 x 80 mm, with a 20 mm stem.
    # The gray printed target exhibits a slightly wider head and narrower stem.
    y, x = np.mgrid[-51:52, -51:52]
    half_width, stem = (32, 9) if goal else (30, 10)

    def score(angle):
        u, v = _unit(angle)
        along, across = u * x + v * y, np.abs(v * x - u * y)
        model = (np.abs(along) <= 40) & (across <= np.where(along < -20, half_width, stem))
        response = cv2.matchTemplate(metric, model.astype("float32"), cv2.TM_CCORR)
        _, best, _, corner = cv2.minMaxLoc(response)
        return best, angle, corner

    _, coarse, _ = max(score(a) for a in range(-180, 180, 5))
    best, angle, corner = max(score(a) for a in np.arange(coarse - 5, coarse + 5.01, .25))
    if best < 400 or best < .45 * (metric > 0).sum():
        raise ValueError("可见 T 形轮廓与观测不符")
    return center + .001 * (np.array(corner) - 39), float(_wrap(angle))


def select_slide(observation):
    """Use the directed stem to rotate both the grip offset and closing axis."""
    frame = frame_data(observation["cameras"]["external"])
    tcp = np.array(observation["arms"]["arm"]["xyz"])
    landmark, _, _ = locate(frame, FEATURE)
    top, angle = _directed_t(frame, _outline(frame, False), landmark[:2], False)
    mask = _outline(frame, True)
    center = _component(frame, mask, tcp, True)
    target, final_angle = _directed_t(frame, mask, center, True)
    delta = _wrap(final_angle - angle)
    yaw = (angle - 90) % 180
    # Flipping both ends by 180 degrees preserves the directed rotation.
    shifts = (-180, 0, 180)
    yaw = min((yaw + s for s in shifts if abs(yaw + s + delta) <= 360),
              key=lambda a: max(abs(a - 90), abs(a + delta - 90)))
    params = {
        "grasp_offset": [*(.012 * _unit(angle)).tolist(), .0015],
        "yaw": yaw,
        "goal": [*(target + .012 * _unit(final_angle)).tolist(), .0165],
        "goal_yaw": yaw + delta,
    }
    detail = {
        "coarse": landmark.tolist(),
        "source": top.tolist(), "source_angle": angle,
        "target": target.tolist(), "target_angle": final_angle,
    }
    return params, detail


def slide_error(observation, detail):
    """Fit the visible red tile independently of the stored gray target."""
    frame = frame_data(observation["cameras"]["external"])
    tcp = np.array(observation["arms"]["arm"]["xyz"])
    mask = _outline(frame, False)
    center = _component(frame, mask, tcp, False)
    point, angle = _directed_t(frame, mask, center, False)
    return {"xy_mm": float(np.linalg.norm(point - detail["target"]) * 1000),
            "yaw_deg": abs(_wrap(angle - detail["target_angle"]))}
