"""Locate upright cubes and the square place zone in a calibrated Lab RGB-D frame.

All coordinates are in metres in the camera pose's SkyRUA frame. The only
scene priors are the workcell colours, physical sizes and horizontal tabletop.
"""

import cv2
import numpy as np


class VisionError(ValueError):
    """A frame did not provide a sufficiently constrained, unique pose."""


# OpenCV hue in [0, 179]. A saturation floor excludes grey table and fingers.
_HUE = {"orange": (3, 28), "blue": (94, 130), "green": (55, 91)}
_MIN_PIXELS = 24


def _square(points, k, pose, side, height):
    # A face parallel to the table produces a dense height mode. Discard
    # vertical sides (which bias the RGB centroid) and background edge pixels.
    z = points[:, 2]
    levels, counts = np.unique(np.round(z, 3), return_counts=True)
    peak = levels[counts.argmax()]
    top_z = np.median(z[np.abs(z - peak) <= 0.0006])
    top = points[np.abs(z - top_z) <= 0.0004]
    if len(top) < _MIN_PIXELS or len(top) < 0.2 * len(points):
        return None
    if top_z < height - 0.003 or (height == 0 and abs(top_z) > 0.004):
        return None
    center, edges, _ = cv2.minAreaRect(top[:, :2].astype(np.float32))
    if min(edges) < 0.86 * side or max(edges) > 1.10 * side:
        return None

    # The local area on a horizontal plane per pixel is Z³/(fx*fy*H),
    # where Z is optical depth and H is camera height over the plane.
    face = np.array([*center, top_z])
    delta = face - pose[:3, 3]
    depth = delta @ pose[:3, 2]
    if depth <= 0 or delta[2] >= 0:
        return None
    pixel_area = depth**3 / (k[0, 0] * k[1, 1] * -delta[2])
    coverage = len(top) * pixel_area / side**2
    if not 0.67 <= coverage <= 1.25:
        return None
    # Geometric support score, not a calibrated probability or accuracy bound.
    confidence = min(coverage, 1 / coverage, min(edges) / side, side / max(edges))
    face[2] -= height / 2
    return {"xyz": face.tolist(), "pixels": len(top), "confidence": float(confidence),
            "mm_per_px": float(1000 * np.sqrt(pixel_area))}


def _locate(rgb, depth, k, pose, color, side, height, prior_xy):
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    k, pose = np.asarray(k, float), np.asarray(pose, float)
    if depth.ndim != 2 or not depth.size or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
        raise VisionError("Expected aligned uint8 RGB and optical depth images")
    if (k.shape != (3, 3) or pose.shape != (4, 4) or not np.isfinite(k).all()
            or not np.isfinite(pose).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], (0, 0, 1)) or not np.allclose(pose[3], (0, 0, 0, 1))
            or not np.allclose((k[0, 1], k[1, 0]), 0) or np.linalg.det(pose[:3, :3]) <= 0
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)):
        raise VisionError("Invalid camera calibration")
    if prior_xy is not None:
        prior_xy = np.asarray(prior_xy, float)
        if prior_xy.shape != (2,) or not np.isfinite(prior_xy).all():
            raise VisionError("Expected a finite prior XY pair in metres")

    low, high = _HUE[color]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (low, 55, 65), (high, 255, 255))
    mask[~np.isfinite(depth) | (depth <= 0)] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    matches = []
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < _MIN_PIXELS:
            continue
        v, u = np.nonzero(labels == label)
        d = depth[v, u]
        local = np.column_stack(((u - k[0, 2]) * d / k[0, 0],
                                 (v - k[1, 2]) * d / k[1, 1], d))
        points = local @ pose[:3, :3].T + pose[:3, 3]
        match = _square(points, k, pose, side, height)
        if match is None:
            continue
        if prior_xy is not None and np.linalg.norm(prior_xy - match["xyz"][:2]) > side:
            continue
        matches.append(match)
    if len(matches) != 1:
        raise VisionError(f"Expected one visible {color} square with valid depth, found {len(matches)}")
    return matches[0]


def locate_cube(rgb, depth_m, K, T_world_camera, *, color="orange", prior_xy=None, size_m=0.04):
    """Measure the cube centre. An optional external prior gates wrist matches."""
    if color not in ("orange", "blue") or not np.isfinite(size_m) or size_m <= 0:
        raise VisionError("Expected orange or blue and a positive cube size")
    return _locate(rgb, depth_m, K, T_world_camera, color, size_m, size_m, prior_xy)


def locate_zone(rgb, depth_m, K, T_world_camera):
    """Measure the centre of the visible green placement surface."""
    return _locate(rgb, depth_m, K, T_world_camera, "green", 0.115, 0.0, None)
