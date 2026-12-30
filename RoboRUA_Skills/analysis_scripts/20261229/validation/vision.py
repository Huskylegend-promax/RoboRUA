"""Geometry for both arms of the paired study. Inputs are SkyRUA RGB-D packets."""
import math

import cv2
import numpy as np

from evolution.mining_vision import _heights, _points, _surfaces, frame_data


def table_height(frame):
    z = _heights(frame)
    # The table is the dominant nearly horizontal surface near the calibrated work plane.
    near = z[frame[-1] & (abs(z) < .006)]
    if len(near) < 400:
        raise ValueError("可见桌面不足")
    return float(np.median(near))


def tops(frame, table, *, close=False):
    heights = _heights(frame)
    for low, high in ((.016, .023), (.0105, .016)):
        band = [table + low, table + high]
        for center, sides, scale in _surfaces(frame, heights, band, close, True):
            short, long = sides
            if (.014 <= short <= long <= .024 or .048 <= short <= long <= .063) and short > .83 * long:
                yield center, long, scale


def tabletop(packet, arm, wrist, *, require_place=True):
    """An isolated small, flat, near-square or round part on a clear table."""
    frame = frame_data(packet)
    table = table_height(frame)
    heights = _heights(frame) - table
    cloud = _points(frame, frame[-1] & (heights > .006) & (heights < .20))
    root = np.asarray(arm['xyz'])
    candidates = []
    for pt, side, sampling in tops(frame, table):
        if not (.24 < pt[0] < .55 and -.45 < pt[1] < .38):
            continue
        radii = np.linalg.norm(cloud[:, :2] - pt[:2], axis=1)
        clear = np.min(radii[radii > .8 * side], initial=1.)
        near = cloud[(radii < .76 * side) & (abs(cloud[:, 2] - pt[2]) < .001)]
        if len(near) < 12 or clear < .045:
            continue
        xy = near[:, :2].astype('float32')
        rect = cv2.minAreaRect(xy)
        area = cv2.contourArea(cv2.convexHull(xy))
        if min(rect[1]) < .004:
            continue
        yaw = 90.
        if area > .84 * np.prod(rect[1]):
            yaw = round((rect[2] + 45) % 90 + 45, 2)
        if not require_place:
            value = min(clear, .095) - .12 * np.linalg.norm(pt[:2] - root[:2])
            candidates.append((value, pt, side, sampling, yaw, pt[:2]))
            continue
        # The pair tests the same displacement length in a locally empty direction.
        for delta in ([0, .115], [0, -.115], [-.115, 0], [.115, 0]):
            end = pt[:2] + delta
            if not (.23 < end[0] < .54 and abs(end[1]) < .40):
                continue
            space = np.min(np.linalg.norm(cloud[:, :2] - end, axis=1), initial=1.)
            if space < .062:
                continue
            value = min(clear, .095) + min(space, .1) - .12 * np.linalg.norm(end - root[:2])
            candidates.append((value, pt, side, sampling, yaw, end))
    if not candidates:
        raise ValueError('缺少分离的小件或所需空落区')
    _, pt, side, sampling, yaw, end = max(candidates, key=lambda c: c[0])
    detail = dict(coarse=pt.tolist(), size=side, mm_per_px=sampling, table_z=table, refined=False)
    matches = [(q, s) for q, length, s in tops(frame_data(wrist), table, close=True)
               if abs(length - side) < .006 and np.linalg.norm(q - pt) < .005]
    if len(matches) == 1:
        pt, scale = matches[0]
        detail.update(refined=True, wrist_mm_per_px=scale,
                      disagreement_mm=1000 * math.dist(pt, detail['coarse']))
    detail['centre'] = pt.tolist()
    pick = pt[:2].tolist() + [table + .0145]
    place = end.tolist() + [table + .017]
    return dict(pick=pick, place=place, yaw=float(yaw)), detail


def closeup(packet, arm):
    """Choose an observed compact component in the right arm's accessible sector."""
    frame = frame_data(packet)
    table = table_height(frame)
    heights = _heights(frame) - table
    mask = frame[-1] & (heights > .009) & (heights < .19)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    root = np.asarray(arm['xyz'])
    candidates = []
    for index in range(1, count):
        if stats[index, 4] < 32:
            continue
        pts = _points(frame, labels == index)
        low, high = np.percentile(pts, [2, 98], axis=0)
        center = (high + low) / 2
        if not (.20 < center[0] < .44 and -.57 < center[1] < -.225 and .012 < high[2] - table < .12):
            continue
        if np.max(high[:2] - low[:2]) > .16 or np.min(high[:2] - low[:2]) < .012:
            continue
        stop = center[:2].tolist() + [float(max(table + .115, high[2] + .08))]
        # Use actual visible points for cross-view tests, including hollow vessels.
        surface = pts[pts[:, 2] >= np.percentile(pts[:, 2], 70)]
        sample = surface[np.linspace(0, len(surface) - 1, min(80, len(surface)), dtype=int)]
        depth = float(np.median(frame[1][labels == index]))
        detail = dict(centre=center[:2].tolist() + [float(high[2])], surface=sample.tolist(),
                      table_z=table, mm_per_px=float(depth * 1000 / frame[2][0, 0]))
        candidates.append((np.linalg.norm(root[:2] - center[:2]), stop, detail))
    if not candidates:
        raise ValueError('头部未观测到合适的右侧独立目标')
    _, stop, detail = min(candidates, key=lambda item: item[0])
    return dict(stop=stop), detail


def select(kind, observation):
    arms = observation['arms']
    cameras = observation['cameras']
    if kind == 'view':
        return closeup(cameras['head'], arms['right'])
    params, detail = tabletop(cameras['external'], arms['arm'], cameras['wrist'], require_place=kind == 'move')
    if kind == 'lift':
        params.pop('place')
        params['rise'] = [0., 0., .1]
    return params, detail


def wrist_evidence(detail, packet):
    rgb, depth, k, pose, valid = frame_data(packet)
    points = np.asarray(detail['surface'])
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    pixels = local @ k.T
    visible = pixels[:, 2] > .005
    uv = np.rint(pixels[:, :2] / np.maximum(pixels[:, 2:], .005)).astype(int)
    u, v = uv.T
    inside = visible & (u >= 0) & (u < rgb.shape[1]) & (v >= 0) & (v < rgb.shape[0])
    ids = np.where(inside)[0]
    ids = ids[valid[v[ids], u[ids]]]
    if not len(ids):
        return dict(coverage=0., matches=0)
    observed = depth[v[ids], u[ids]]
    rays = np.column_stack((uv[ids], np.ones(len(ids)))) @ np.linalg.inv(k).T
    error = np.linalg.norm(rays * observed[:, None] - local[ids], axis=1) * 1000
    return dict(coverage=float(np.sum(error <= 5) / len(points)), matches=int(np.sum(error <= 5)),
                consistency_mm=float(np.median(error)), wrist_mm_per_px=float(np.median(observed) * 1000 / k[0, 0]))


def placed_at(detail, params, cameras):
    """Require visual evidence of the part at the drop site, independent of final TCP."""
    result = {}
    for name in ['external', 'wrist']:
        frame = frame_data(cameras[name])
        matches = [pt for pt, side, _ in tops(frame, detail['table_z'], close=name == 'wrist')
                   if abs(side - detail['size']) < .008 and abs(pt[2] - detail['centre'][2]) < .002]
        errors = [math.dist(pt[:2], params['place'][:2]) * 1000 for pt in matches]
        result[name] = min(errors, default=None)
        if name == 'external':
            result['still_at_source'] = any(math.dist(pt[:2], params['pick'][:2]) < .012 for pt in matches)
    values = [result[k] for k in ('external', 'wrist') if result[k] is not None]
    result['placement_mm'] = min(values, default=None)
    return result


def carried_surface(detail, params, observation):
    """Count RGB-D returns on the raised surface, inside the measured finger gap."""
    state = observation['arms']['arm']
    xyz = np.asarray(state['xyz'])
    z = xyz[2] + detail['centre'][2] - params['pick'][2]
    radius = min(.40 * detail['size'], .00042 * state['gripper_mm'])
    counts = {}
    for cam, packet in observation['cameras'].items():
        frame = frame_data(packet)
        near = _points(frame, frame[-1] & (np.abs(_heights(frame) - z) <= .0025))
        counts[cam] = int(np.sum(np.linalg.norm(near[:, :2] - xyz[:2], axis=1) < radius))
    return counts
