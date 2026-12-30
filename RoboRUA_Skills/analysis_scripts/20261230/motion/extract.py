"""Recompute motion evidence from the 165 explicitly selected FR3 records."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from math import dist
from pathlib import Path
import sqlite3
from statistics import median


ROOT = Path(__file__).resolve().parent
EXPECTED = '08d16bd0edf45de35d7b3aa7b3afe69fd63c655c4d371f9b8eb047739bfce466'
MOTIONS = {'home', 'goto', 'gripper', 'wait'}


def scope():
    raw = (ROOT.parent / 'scope.json').read_bytes()
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError('清单变更')
    return json.loads(raw)


def actions(database, entry):
    uri = Path(database).as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        db.execute('BEGIN')
        row = db.execute('SELECT started, ended, meta FROM episodes WHERE id=?', (entry['id'],)).fetchone()
        if not row or row[:2] != (entry['started'], entry['ended']):
            raise ValueError(entry['id'])
        meta = json.loads(row[2])
        for key in ('batch_id', 'experiment_id', 'task', 'seed', 'robot', 'index', 'variant',
                    'eval_seed', 'layout_sha256', 'mode', 'attempt'):
            if meta.get(key) != entry[key]:
                raise ValueError((key, entry['id']))
        result = []
        for seq, payload in db.execute("SELECT seq, data FROM events WHERE episode=? AND kind='actions' ORDER BY seq",
                                       (entry['id'],)):
            a = json.loads(payload)
            if (a['name'] in MOTIONS and a.get('parent') is None and not a.get('read_only')
                    and not a['kwargs'].get('dry_run')):
                result.append(dict(a, seq=seq))
    return result


def arm(action, when='after'):
    return ((action.get(when) or {}).get('arms') or {}).get('arm') or {}


def point(action, when='after'):
    return [v * 1000 for v in arm(action, when)['xyz']]


def held(action, when='after'):
    return arm(action, when).get('holding')


def width(action, when='after'):
    return arm(action, when)['gripper_mm']


def height_change(action):
    return point(action)[2] - point(action, 'before')[2]


def horizontal(action):
    return dist(point(action)[:2], point(action, 'before')[:2])


def clean(actions):
    return all(a['ok'] and arm(a, 'before') and arm(a) for a in actions)


def vertical(action, direction, mm):
    return (action['name'] == 'goto' and horizontal(action) <= 5
            and mm <= direction * height_change(action) <= 260)


def span(entry, subset, role, **metrics):
    start, end = subset[0], subset[-1]
    return dict(episode=entry['id'], task=entry['task'], seed=entry['seed'], layout=entry['layout_sha256'],
                role=role, span=[start['seq'], end['seq'] + 1], indices=[a['seq'] for a in subset],
                cells=list(dict.fromkeys(a['cell'] for a in subset)),
                start_s=start['before']['sim_time'], end_s=end['after']['sim_time'],
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})


def extract(entry, moves):
    for i, grip in enumerate(moves):
        if grip['name'] != 'gripper' or grip['args'][-1] != 'close' or not clean([grip]):
            continue
        if i < 2 or held(grip, 'before') is not False:
            continue
        first = i - 2
        if first and moves[first]['name'] == 'gripper':
            first -= 1
        approach = moves[first:i + 1]
        hover, down = approach[0], approach[-2]
        if not (clean(approach) and hover['name'] == 'goto' and vertical(down, -1, 20)
                and held(hover) is False and held(down, 'before') is False):
            continue
        info = dict(hover_mm=-height_change(down), z_mm=point(grip)[2],
                    start_mm=width(hover, 'before'), preclose_mm=width(grip, 'before'),
                    closed_mm=width(grip), pitch=down['kwargs'].get('pitch'),
                    yaw=down['kwargs'].get('yaw'), roll=down['kwargs'].get('roll'))
        if held(grip) is False:
            yield span(entry, approach, 'unheld_close', **info)
            continue
        if i + 1 == len(moves) or held(grip) is not True:
            continue
        lift = moves[i + 1]
        if not clean([lift]):
            yield span(entry, approach, 'next_motion_failed', next_seq=lift['seq'], **info)
            continue
        if not vertical(lift, 1, 20):
            continue
        pick = moves[first:i + 2]
        info.update(lift_mm=height_change(lift), drift_mm=abs(width(grip) - width(lift)),
                    lifted_mm=width(lift), lift_xy_mm=horizontal(lift))
        if held(lift) is not True or held(lift, 'before') is not True:
            yield span(entry, pick, 'lost_holding', **info)
            continue
        if info['drift_mm'] > 3:
            yield span(entry, pick, 'gap_change', **info)
            continue
        yield span(entry, pick, 'pick', **info)
        tail = moves[i+2:i+6]
        if len(tail) != 4 or not clean(tail):
            continue
        travel, lower, release, retreat = tail
        if not (travel['name'] == 'goto' and horizontal(travel) >= 60
                and vertical(lower, -1, 15) and release['name'] == 'gripper'
                and width(release) - width(release, 'before') >= 8 and vertical(retreat, 1, 15)):
            continue
        carrying = [(a, t) for a in (travel, lower) for t in ('before', 'after')] + [(release, 'before')]
        if not all(held(a, t) is True and abs(width(a, t) - width(grip)) <= 3 for a, t in carrying):
            continue
        if not all(h is False for h in (held(release), held(retreat, 'before'), held(retreat))):
            continue
        place_yaw = lower['kwargs'].get('yaw')
        turn = None
        if info['yaw'] is not None and place_yaw is not None:
            turn = abs((place_yaw - info['yaw'] + 180) % 360 - 180)
        info.update(move_mm=horizontal(travel), drop_mm=-height_change(lower),
                    retreat_mm=height_change(retreat), release_mm=width(release),
                    dz_mm=point(lower)[2] - point(grip)[2], place_yaw=place_yaw,
                    place_pitch=lower['kwargs'].get('pitch'), place_roll=lower['kwargs'].get('roll'),
                    turn_deg=turn, transport_dz_mm=height_change(travel),
                    vertical_sum_mm=sum(info[key] for key in ('hover_mm', 'lift_mm'))
                    - height_change(lower) + height_change(retreat),
                    motion_s=sum(a['after']['sim_time'] - a['before']['sim_time'] for a in pick + tail))
        yield span(entry, pick + tail, 'relocate', **info)


def describe(rows):
    counts = dict(segments=len(rows), episodes=len({r['episode'] for r in rows}),
                  layouts=len({r['layout'] for r in rows}), tasks=Counter(r['task'] for r in rows))
    counts['median'] = {}
    for k in ('hover_mm', 'lift_mm', 'drop_mm', 'retreat_mm', 'closed_mm', 'drift_mm', 'turn_deg',
              'move_mm', 'dz_mm', 'vertical_sum_mm', 'motion_s'):
        values = [r[k] for r in rows if r.get(k) is not None]
        if values:
            counts['median'][k] = round(median(values), 3)
    return counts


def main():
    manifest = scope()
    segments = []
    attempts = []
    for entry in manifest['episodes']:
        # The initial inventory recorded zero actions for all 34 pre-launch errors.
        # A later cleanup removed some of those rows. Never substitute other IDs.
        moves = actions(manifest['database'], entry) if entry['layout_sha256'] else []
        groups = list(extract(entry, moves))
        segments.extend(groups)
        attempts.append(dict(episode=entry['id'], task=entry['task'], seed=entry['seed'],
                             layout=entry['layout_sha256'], actions=len(moves),
                             closes=sum(a['name']=='gripper' and a['args'][-1]=='close' for a in moves),
                             roles=Counter(r['role'] for r in groups)))
    by_role = {k: describe([s for s in segments if s['role'] == k]) for k in sorted({r['role'] for r in segments})}
    by_task = {}
    for name in dict.fromkeys(e['task'] for e in manifest['episodes']):
        rows = [s for s in segments if s['task'] == name]
        by_task[name] = {k: describe([s for s in rows if s['role'] == k]) for k in by_role}
    for filename, data in [('segments', segments), ('episodes', attempts), ('summary', dict(scope_sha256=EXPECTED,
                           by_role=by_role, by_task=by_task))]:
        (ROOT / f'{filename}.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
