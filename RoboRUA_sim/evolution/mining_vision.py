"""Small, class-agnostic RGB-D landmarks for recorded and live SkyRUA frames."""

from pathlib import Path

import cv2
import numpy as np

from .capture import frame_size


def frame_data(packet):
    """Use optical-axis depth and the pose paired with *this* camera capture."""
    rgb = packet["rgb"]
    depth = packet.get("depth_m", packet.get("depth"))
    if isinstance(rgb, (str, Path)):
        image = cv2.imread(str(rgb))
        if image is None:
            raise ValueError("RGB image unavailable")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if isinstance(depth, (str, Path)):
        depth = np.load(depth, allow_pickle=False)
    rgb = np.asarray(rgb)
    depth = np.asarray(depth, dtype=float)
    k = np.asarray(packet.get("K", packet.get("k")), dtype=float)
    pose = np.asarray(packet.get("T_world_camera", packet.get("t_world_camera")), dtype=float)
    frame_size(packet, depth, rgb)
    if k.shape != (3, 3) or pose.shape != (4, 4):
        raise ValueError("Expected a calibrated RGB-D frame")
    if (not np.isfinite(k).all() or not np.isfinite(pose).all() or min(k[0, 0], k[1, 1]) <= 0
            or abs(np.linalg.det(k)) < 1e-9):
        raise ValueError("Invalid camera calibration")
    valid = np.isfinite(depth) & (depth > 0.005) & (depth < 10)
    if valid.sum() < 9 or not rgb.any():
        raise ValueError("Empty or black RGB-D frame")
    return rgb, depth, k, pose, valid


def _points(frame, mask):
    _, depth, k, pose, _ = frame
    v, u = np.nonzero(mask)
    rays = np.column_stack((u, v, np.ones(len(v)))) @ np.linalg.inv(k).T
    return (rays * depth[v, u, None]) @ pose[:3, :3].T + pose[:3, 3]


def _chromaticity(rgb):
    values = rgb.astype(np.float32)
    return values / np.maximum(values.sum(axis=-1, keepdims=True), 1)


def describe(frame):
    rgb, depth, k, _, valid = frame
    return {"size": [rgb.shape[1], rgb.shape[0]], "valid_fraction": round(float(valid.mean()), 4),
            "mm_per_pixel": round(float(np.median(depth[valid]) * 1000 / k[0, 0]), 4)}


def _colour_matches(frame, feature):
    rgb, depth, k, _, valid = frame
    error = np.linalg.norm(_chromaticity(rgb) - feature["chroma"], axis=2)
    mask = valid & (rgb.max(axis=2) >= 30) & (error <= feature["radius"])
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for i in range(1, count):
        if not 9 <= stats[i, cv2.CC_STAT_AREA] <= mask.size * .35:
            continue
        pixels = labels == i
        xyz = _points(frame, pixels)
        centre = np.median(xyz, axis=0)
        # Trim outliers at silhouettes and apply a learned physical-size gate.
        size = float(np.linalg.norm(np.ptp(np.percentile(xyz, [10, 90], axis=0), axis=0)))
        if "size_m" in feature and not .40 * feature["size_m"] <= size <= 2.5 * feature["size_m"]:
            continue
        yield centre, size, float(np.median(depth[pixels]) * 1000 / k[0, 0])


def _heights(frame):
    """Evaluate only the world z row of the back-projection for all pixels."""
    _, depth, k, pose, _ = frame
    v, u = np.ogrid[:depth.shape[0], :depth.shape[1]]
    a, b, c = pose[2, :3] @ np.linalg.inv(k)
    return depth * (a * u + b * v + c) + pose[2, 3]


def _surfaces(frame, heights, limits, has_prior, geometric=False):
    """Connected horizontal patches and their visible in-plane dimensions."""
    _, depth, k, _, valid = frame
    low, high = limits
    mask = valid & (heights >= low) & (heights <= high)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        # A close-up may crop one side. It must still pass the prior and size
        # gates learned from close-ups. A global search needs the full boundary.
        clipped = (x == 0, y == 0, x + w == mask.shape[1], y + h == mask.shape[0])
        if area < 16 or min(w, h) < 3 or sum(clipped) > int(has_prior):
            continue
        pixels = labels == i
        values = heights[pixels]
        z = np.median(values)
        # A slice through a sloping surface or vertical wall is not a top.
        if np.percentile(abs(values - z), 80) > .0008:
            continue
        xy = _points(frame, pixels)[:, :2]
        points = xy.astype(np.float32)
        rect = cv2.minAreaRect(points)
        short, long = sorted(rect[1])
        if not .004 <= short <= long <= .30:
            continue
        if geometric:
            # Perspective concentrates samples along the near edge. Estimate
            # the centre from the metric boundary, independent of pixel density.
            center_xy = rect[0]
            if short > .9 * long:
                circle, radius = cv2.minEnclosingCircle(points)
                area = cv2.contourArea(cv2.convexHull(points))
                if area > .92 * np.pi * radius ** 2:
                    center_xy = circle
        else:
            center_xy = np.percentile(xy, [5, 95], axis=0).mean(axis=0)
        centre = np.r_[center_xy, z]
        yield centre, (short, long), float(np.median(depth[pixels]) * 1000 / k[0, 0])


def _surface_matches(frame, feature, has_prior):
    geometric = feature.get("center") == "boundary"
    for centre, sides, resolution in _surfaces(frame, _heights(frame), feature["top_z_m"], has_prior, geometric):
        if all(feature[key][0] <= side <= feature[key][1] for key, side in zip(("short_m", "long_m"), sides)):
            yield centre, float(np.linalg.norm(sides)), resolution


def locate(frame, feature, prior=None):
    """Fail on multiple plausible matches instead of picking an arbitrary object."""
    if "top_z_m" in feature:
        candidates = _surface_matches(frame, feature, prior is not None)
    else:
        candidates = _colour_matches(frame, feature)
    matches = [match for match in candidates if prior is None or np.linalg.norm(match[0] - prior) <= .025]
    if len(matches) != 1:
        raise ValueError(f"RGB-D landmark needs one unambiguous component, found {len(matches)}")
    return matches[0]
