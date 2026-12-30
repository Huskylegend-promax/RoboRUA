"""Recheck object rotations from paired, completed tabletop trials without a simulator.

Run with IsaacSim63/bin/python -B rotation.py. Uses only RGB-D, calibration and TCP
observations from the trial IDs already recorded in move/. Full turns of a square
are ambiguous modulo 90 degrees. A round top has no measurable edge direction.
"""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / 'RoboRUA_sim'))
from evolution.mining_vision import _heights, _points, frame_data

SESSIONS = Path.home() / '.local/state/roborua-skills-validation' / HERE.parent.name


def wrap(degrees, period=90):
    return (degrees + period / 2) % period - period / 2


def observations(result):
    folder = Path(result['folder']).resolve()
    eid = result['episode']
    if folder.parent != SESSIONS or not folder.name.startswith('move-'):
        raise ValueError('Unexpected validation folder')
    uri = (folder / 'experience.sqlite3').as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        db.execute('BEGIN')
        record = db.execute("""
            SELECT ended, json_extract(meta, '$.layout_sha256')
            FROM episodes WHERE id=?
        """, (eid,)).fetchone()
        if not record or not record[0] or record[1] != result['layout']:
            raise ValueError('Session incomplete or inconsistent')
        events = db.execute("""
            SELECT seq, json_extract(data, '$.name'), json_extract(data, '$.after.cameras'),
                   json_extract(data, '$.after.arms.arm.rpy_deg')
            FROM events WHERE episode=? AND kind='actions'
                AND (seq=0 OR (json_extract(data, '$.name') IN ('goto','gripper')
                    AND NOT coalesce(json_extract(data, '$.kwargs.dry_run'),0)))
            ORDER BY seq
        """, (eid,))
        rows = [dict(seq=seq, name=name, cameras=json.loads(cameras or '{}'), rpy=json.loads(rpy or 'null'))
                for seq, name, cameras, rpy in events]
    for row in rows:
        for packet in row['cameras'].values():
            if any(Path(packet[k]).resolve().parent != folder / 'frames' / eid for k in ('rgb', 'depth')):
                raise ValueError('Frame outside this episode')
    return rows


def top_face(row, camera, centre, height, size):
    packet = row['cameras'][camera]
    frame = frame_data(packet)
    # Work in metric XY, never in perspective-distorted pixel coordinates.
    mask = frame[-1] & (abs(_heights(frame) - height) <= .0005)
    xyz = _points(frame, mask)
    nearby = np.linalg.norm(xyz[:, :2] - centre[:2], axis=1) <= .95 * size
    xy = (1000 * xyz[nearby, :2]).astype(np.float32)
    data = dict(seq=row['seq'], image_id=packet['image_id'], pixels=len(xy), orientation_deg=None)
    if len(xy) < 16:
        return dict(data, shape='insufficient_points')
    origin, sides, angle = cv2.minAreaRect(xy)
    small, large = sorted(sides)
    if small < 1:
        return dict(data, shape='degenerate')
    area = cv2.contourArea(cv2.convexHull(xy))
    radius = cv2.minEnclosingCircle(xy)[1]
    fill = area / (small * large)
    roundness = area / (np.pi * radius ** 2)
    offset = float(np.linalg.norm(np.asarray(origin) - 1000 * np.asarray(centre[:2])))
    data.update(sides_mm=sides, rectangularity=fill, disc_fill=roundness, centre_offset_mm=offset,
                median_rgb=np.median(frame[0][mask][nearby], axis=0).tolist())
    if abs(large - size * 1000) > 8 or small < .83 * large or offset > 10:
        return dict(data, shape='incomplete_or_unmatched')
    if roundness > .86 and fill < .84:
        return dict(data, shape='round')
    if fill >= .86 and roundness < .83:
        return dict(data, shape='square', orientation_deg=angle % 90)
    return dict(data, shape='uncertain')


def evaluate(result):
    rows = observations(result)
    record = dict(case=result['case'], episode=result['episode'], mode=result['mode'], passed_move=result['ok'],
                  motion_calls=sum(row['name'] in ('goto', 'gripper') for row in rows))
    expected = ['frame', 'goto', 'goto', 'gripper', 'goto', 'goto', 'goto', 'gripper', 'goto']
    if [row['name'] for row in rows] != expected:
        return dict(record, status='incomplete_motion', object_turn_deg=None)
    params, detail = result['params'], result['detail']
    target = wrap(params['place_yaw'] - params['yaw'], 360)
    actual = wrap(rows[6]['rpy'][2] - rows[3]['rpy'][2], 360)
    record.update(command_deg=target, tcp_turn_deg=actual, tcp_error_deg=abs(wrap(actual - target, 360)))
    cameras = {}
    for camera, start in [('external', rows[0]), ('wrist', rows[1])]:
        # External is unobstructed at the first frame. Wrist gets its finest pre-grasp view at hover.
        args = (detail['centre'][2], detail['size'])
        before = top_face(start, camera, params['pick'], *args)
        after = top_face(rows[-1], camera, params['place'], *args)
        view = dict(before=before, after=after, turn_deg=None, error_deg=None)
        if before['shape'] == after['shape'] == 'square':
            turn = wrap(after['orientation_deg'] - before['orientation_deg'])
            view.update(turn_deg=turn, error_deg=abs(wrap(turn - target)))
        cameras[camera] = view
    record['cameras'] = cameras
    wrist, external = cameras['wrist'], cameras['external']
    if wrist['before']['shape'] == wrist['after']['shape'] == 'round':
        return dict(record, status='axisymmetric_unobservable', object_turn_deg=None)
    if wrist['turn_deg'] is None or external['turn_deg'] is None:
        return dict(record, status='insufficient_two_view_evidence', object_turn_deg=None)
    disagreement = abs(wrap(wrist['turn_deg'] - external['turn_deg']))
    return dict(record, status='measured', object_turn_deg=wrist['turn_deg'],
                two_view_difference_deg=disagreement)


def main():
    plan = json.loads((HERE / 'move/plan.json').read_text())
    results = []
    for number, entry in enumerate(plan):
        for mode in ('basic', 'skill'):
            path = HERE / 'move' / f'{number}-{mode}.json'
            if not path.exists():
                continue
            result = json.loads(path.read_text())
            if result['mode'] != mode or any(result[k] != v for k, v in entry.items()):
                raise ValueError(f'Mismatched plan entry {path}')
            results.append(evaluate(result))
    data = dict(method='顶面深度带 ±0.5 mm，按同帧 K 和相机位姿投至世界平面。方形最小外接矩形方向模 90°，圆形不估计物体偏航。',
                observations='外部取初始帧与撤回帧，腕部取抓前悬停帧与撤回帧。TCP 仅作独立对照。',
                planned=2*len(plan), completed=len(results), trials=results)
    with NamedTemporaryFile(mode='w', dir=HERE, encoding='utf8', delete=False) as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    Path(f.name).replace(HERE / 'rotation.json')


if __name__ == '__main__':
    main()
