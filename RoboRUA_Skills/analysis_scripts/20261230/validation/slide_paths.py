"""Post-hoc CPU kinematics audit, not a simulator or a replacement for the paired results.

Run with IsaacSim63/bin/python -B validation/slide_paths.py.
Only this study's frozen history and the eight completed slide sessions are read.
"""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from statistics import median
import sys

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
SCOPE_HASH = '08d16bd0edf45de35d7b3aa7b3afe69fd63c655c4d371f9b8eb047739bfce466'
SESSIONS = Path.home() / '.local/state/roborua-skills-validation' / REPORT.name
sys.path.insert(0, str(HERE.parents[3] / 'SkyRUA'))

import numpy as np
from skyrua.real.franka import planner
from skyrua.real.franka.arm import Fr3
from skyrua.real.frames import tcp_pose, to_rpy
from skyrua.real.host import SWING_DIP_M, SWING_OFF_M, swing_curve


def read(path):
    return json.loads(path.read_text())


def connect(path):
    db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    db.execute('PRAGMA query_only=ON')
    db.execute('BEGIN')
    return db


def historical_midpoints():
    raw = (REPORT / 'scope.json').read_bytes()
    if sha256(raw).hexdigest() != SCOPE_HASH:
        raise ValueError('Frozen scope mismatch')
    scope = json.loads(raw)
    by_id = {e['id']: e for e in scope['episodes'] if e['task'] == 'push_T'}
    history = read(HERE / 'historical_slide.json')
    if Counter(row['episode'] for row in history['rows']) != Counter(by_id.keys()):
        raise ValueError('Historical references do not match the frozen Push T records')
    routes = []
    with closing(connect(Path(scope['database']))) as db:
        for row in history['rows']:
            e = by_id[row['episode']]
            record = db.execute("""
                SELECT started, ended, json_extract(meta,'$.batch_id'), json_extract(meta,'$.layout_sha256')
                FROM episodes WHERE id=?
            """, (e['id'],)).fetchone()
            if record != (e['started'], e['ended'], scope['batch_id'], row['layout']):
                raise ValueError('Historical identity mismatch')
            moves = db.execute("""
                SELECT seq, json_extract(data,'$.args[1]'), json_extract(data,'$.kwargs.yaw')
                FROM events WHERE episode=? AND kind='actions' AND seq>=? AND seq<?
                  AND json_extract(data,'$.name')='goto' AND json_extract(data,'$.parent') IS NULL
                  AND NOT coalesce(json_extract(data,'$.kwargs.dry_run'),0)
                ORDER BY seq
            """, (e['id'], *row['span'])).fetchall()
            if len(moves) != (4 if row['direct'] else 5):
                raise ValueError('Unexpected historical action sequence')
            data = dict(episode=e['id'], seed=e['seed'], span=row['span'], direct=row['direct'],
                        yaw_deg=[m[2] for m in moves[1:-1]])
            if not row['direct']:
                start, mid, goal = (np.asarray(json.loads(m[1])) for m in moves[1:-1])
                data['midpoint_offset_mm'] = np.round((mid - (start + goal) / 2) * 1000, 3).tolist()
            routes.append(data)
    midpoints = [r for r in routes if not r['direct']]
    return dict(episodes=len(routes), layouts=len({r['layout'] for r in history['rows']}),
                via_episodes=len(midpoints), via_seeds=sorted({r['seed'] for r in midpoints}),
                median_x_offset_mm=median(r['midpoint_offset_mm'][0] for r in midpoints), routes=routes)


def model(result):
    folder = Path(result['folder']).resolve()
    if folder.parent != SESSIONS or not folder.name.startswith('slide-'):
        raise ValueError('Validation folder mismatch')
    eid = result['episode']
    with closing(connect(folder / 'experience.sqlite3')) as db:
        base, speed, layout, ended = db.execute("""
            SELECT json_extract(meta,'$.model.arms.arm.t_world_base'), json_extract(meta,'$.speed_m_s'),
                   json_extract(meta,'$.layout_sha256'), ended FROM episodes WHERE id=?
        """, (eid,)).fetchone()
        state = json.loads(db.execute("""
            SELECT json_extract(data,'$.after.arms.arm')
            FROM events WHERE episode=? AND kind='actions' AND seq=0
        """, (eid,)).fetchone()[0])
    if not ended or layout != result['layout']:
        raise ValueError('Invalid or mismatched validation episode')
    arm = Fr3(json.loads(base))
    joints = np.radians(state['joints_deg'])
    if np.linalg.norm(arm.tcp(joints)[:3, 3] - state['xyz']) > .00001:
        raise ValueError('Initial TCP inconsistent with recorded model')
    return arm, joints, speed


def route(result, flip=False, adjustment=0, via_mm=None, long_arc=False):
    params = result['params']
    coarse = np.asarray(result['detail']['coarse'])
    start = coarse + params['grasp_offset']
    goal = np.asarray(params['goal'])
    offset = (180 if flip else 0) + adjustment
    a, b = params['yaw'] + offset, params['goal_yaw'] + offset
    steps = [('approach', coarse + [0, 0, .043], a), ('grasp', start, a)]
    if via_mm is not None:
        mid = (start + goal) / 2 + [via_mm / 1000, 0, 0]
        turn = b - a
        if long_arc:
            turn -= 360 if turn > 0 else -360
        steps.append(('via', mid, a + turn / 2))
    return steps + [('slide', goal, b), ('retreat', goal + [0, 0, .040], b)]


def leg(arm, joints, speed, xyz, yaw, allow_auto):
    target = tcp_pose(dict(xyz=xyz, rpy_deg=to_rpy(90, yaw, 0)))
    try:
        path = planner.plan_line(arm, joints, target, speed)
    except planner.Refusal as exc:
        if not allow_auto:
            raise
        # Same automatic fallback limits as SkyRUA RealHost._route.
        goal = planner.goal_of(arm, target, joints)
        path = planner.plan_joints(arm, joints, goal, speed)
        off, dip = swing_curve([arm.tcp(q)[:3, 3].tolist() for q in path.q])
        if off > SWING_OFF_M or dip > SWING_DIP_M:
            raise planner.Refusal(f'{exc}, swing off {1000*off:.2f} mm, dip {1000*dip:.2f} mm') from exc
    return path


def check(state, steps, sequential):
    arm, initial, speed = state
    q = initial
    durations = []
    for label, xyz, yaw in steps:
        try:
            path = leg(arm, q if sequential else initial, speed, xyz, yaw, label == 'approach')
        except planner.Refusal as exc:
            return dict(ok=False, failed_at=label, reason=str(exc), planned_s=durations)
        durations.append(round(path.duration_s, 4))
        q = path.q[-1]
    return dict(ok=True, planned_s=durations)


def inspect(result, state, **options):
    steps = route(result, **options)
    independent = check(state, steps, False)
    continuous = check(state, steps, True)
    return dict(**options, yaw_deg=[float(yaw) for _, _, yaw in steps[1:-1]],
                independent=independent, continuous=continuous, both=independent['ok'] and continuous['ok'])


def review(result):
    state = model(result)
    base = inspect(result, state, flip=False)
    flipped = inspect(result, state, flip=True)
    row = dict(seed=result['case']['seed'], mode=result['mode'], episode=result['episode'],
               simulation_ok=result['ok'], motion_calls=result['motion_calls'], original=base, flipped=flipped)
    if result['mode'] == 'skill' and not result['ok']:
        # Additional diagnostics on the three failures only. No parameter enters a candidate.
        tweaks = []
        for flip in (False, True):
            for adjustment in (-6, -3, 3, 6):
                steps = route(result, flip=flip, adjustment=adjustment)
                preflight = check(state, steps, False)
                sequential = check(state, steps, True) if preflight['ok'] else None
                tweaks.append(dict(flip=flip, adjustment=adjustment, independent=preflight,
                                   continuous=sequential, both=bool(sequential and sequential['ok'])))
        row['angle_probes'] = tweaks
        if flipped['independent']['ok'] and not flipped['continuous']['ok']:
            row['midpoint_probes'] = [
                inspect(result, state, flip=True, via_mm=dx, long_arc=long_arc)
                for dx in (0, 60, 90) for long_arc in (False, True)
            ]
    return row


def main():
    history = historical_midpoints()
    plan = read(HERE / 'slide/plan.json')
    rows = []
    for i, entry in enumerate(plan):
        if entry['scope_sha256'] != SCOPE_HASH or entry['kind'] != 'slide':
            raise ValueError('Unexpected study')
        for mode in ('basic', 'skill'):
            result = read(HERE / 'slide' / f'{i}-{mode}.json')
            if result['mode'] != mode or any(result[k] != v for k, v in entry.items()):
                raise ValueError('Unexpected result')
            rows.append(review(result))
    if len({r['episode'] for r in rows}) != 8:
        raise ValueError('Expected four complete pairs')
    scores = {}
    for mode in ('basic', 'skill'):
        subset = [row for row in rows if row['mode'] == mode]
        scores[mode] = dict(trials=len(subset), measured_successes=sum(r['simulation_ok'] for r in subset),
                            original_both=sum(r['original']['both'] for r in subset),
                            either_direction_both=sum(r['original']['both'] or r['flipped']['both'] for r in subset))
    output = dict(scope_sha256=SCOPE_HASH, summary=scores,
                  note='失败后离线运动学诊断。真实配对结果保留为基础动作和技能各 1/4。中继和偏航试算未验证接触或任务效果。',
                  method='独立预检每段从初态开始，连续规划沿用前段关节终态。两者均采用原外部观测的粗测点，未模拟腕部更新、碰撞、夹持、渲染与时延。',
                  limits=dict(swing_off_mm=1000*SWING_OFF_M, swing_dip_mm=1000*SWING_DIP_M),
                  history=history, trials=rows)
    (HERE / 'slide_paths.json').write_text(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    print(scores)


if __name__ == '__main__':
    main()
