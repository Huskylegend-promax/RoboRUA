"""Reconstruct approach, lift, placement and recovery evidence from the pinned events.

Only observed actions are read. Historical Python cells are never executed.
Usage: python learn.py <database> <result-directory>
"""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

SCOPE = Path(__file__).resolve().parents[1] / "scope.json"
EXPECTED = 'd89f847aea0de63c5d714b5d60ef863a55536173c16d4a9cd258ad6399b21daa'


def episodes(database):
    raw = SCOPE.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("样本清单变更")
    uri = database.resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        for entry in json.loads(raw)['included']:
            if entry['robot'] != 'fr3':
                continue
            eid = entry['id']
            row = db.execute("SELECT meta, ended FROM episodes WHERE id=?", (eid,)).fetchone()
            if not row or row[1] != entry['ended']:
                raise ValueError(f"记录缺失或变更 {eid}")
            meta = json.loads(row[0])
            for key in ['robot', 'task', 'batch_id', 'seed', 'variant', 'eval_seed', 'experiment_id']:
                if meta.get(key) != entry[key]:
                    raise ValueError(f"记录归属不一致 {eid}")
            events = db.execute("SELECT seq, data FROM events WHERE episode=? AND kind='actions' ORDER BY seq", (eid,))
            actions = []
            for seq, payload in events:
                action = json.loads(payload)
                if action['name'] not in ('goto', 'gripper', 'home', 'wait'):
                    continue
                if action.get('parent') is not None or action.get('read_only') or action['kwargs'].get('dry_run'):
                    continue
                if arm(action) and arm(action, 'before'):
                    actions.append(dict(action, seq=seq))
            yield entry, actions


def arm(action, when='after'):
    return ((action.get(when) or {}).get('arms') or {}).get('arm', {})


def position(action, when='after'):
    return np.asarray(arm(action, when)['xyz'])


def delta(action):
    return (position(action) - position(action, 'before')) * 1000


def width(action, when='after'):
    return arm(action, when)['gripper_mm']


def held(action, when='after'):
    return arm(action, when).get('holding') is True


def vertical(action, low, high):
    change = delta(action)
    return (action['name'] == 'goto' and np.linalg.norm(change[:2]) <= 5
            and low <= change[2] <= high)


def extract(entry, actions):
    def fragment(kind, subset, **data):
        start, end = subset[0], subset[-1]
        return dict(id=entry['id'], task=entry['task'], seed=entry['seed'], variant=entry['variant'],
                    eval_seed=entry['eval_seed'], kind=kind, start=start['seq'], end=end['seq']+1,
                    indices=[a['seq'] for a in subset], cells=list(dict.fromkeys(a['cell'] for a in subset)),
                    before_mm=round(width(start, 'before'), 2), after_mm=round(width(end), 2), **data)

    for i, action in enumerate(actions):
        following = actions[i+1] if i+1 < len(actions) else None
        if not action['ok']:
            if ('Joint tracking' in str(action.get('error')) and following and following['ok']
                    and not held(following, 'before') and not held(following) and vertical(following,20,250)):
                yield fragment('blocked_retract', [action, following], lift_mm=round(delta(following)[2], 1))
            continue
        if action['name'] == 'goto' and not held(action) and not held(action,'before'):
            if (np.linalg.norm(delta(action)) >= 80 and position(action)[2] >= .065 and following
                    and following['ok'] and vertical(following, -270,-30)):
                yield fragment('approach',[action, following], hover_mm=round(-delta(following)[2], 1))
        if action['name'] != 'gripper':
            continue
        if action['args'][-1] == 'close' and width(action,'before') >= 15 and not held(action,'before'):
            if not held(action):
                yield fragment('empty', [action])
                continue
            if not following or not following['ok'] or not vertical(following,35,240):
                continue
            info = dict(closed_width_mm=round(width(action),2), lift_mm=round(delta(following)[2],1))
            if not held(following) or abs(width(following)-width(action)) > 3:
                yield fragment('slip',[action, following], **info)
                continue
            if not 7 <= width(action) <= 75:
                continue
            yield fragment('grip_lift',[action, following], **info)
            if i < 2 or not vertical(actions[i-1],-240,-25):
                continue
            first = i-2
            if first and actions[first]['name']=='gripper' and not held(actions[first]):
                first -= 1
            subset = actions[first:i+2]
            if subset[0]['name'] == 'goto' and not held(subset[0]) and all(a['ok'] for a in subset):
                yield fragment('pick',subset,**info, pitch=actions[i-1]['kwargs'].get('pitch'),
                               yaw=actions[i-1]['kwargs'].get('yaw'), z=round(position(action)[2], 5),
                               hover_mm=round(1000*(position(actions[i-1],'before')[2]-position(action)[2]),1))
        if not (held(action,'before') and not held(action) and width(action)-width(action,'before') >= 8):
            continue
        if i < 1 or not following or not following['ok'] or held(following) or not vertical(following,25,250):
            continue
        down = actions[i-1]
        if not (down['ok'] and held(down,'before') and held(down) and vertical(down,-250,-20)):
            continue
        info = dict(drop_mm=round(-delta(down)[2],1), retreat_mm=round(delta(following)[2],1),
                    pitch=down['kwargs'].get('pitch'))
        yield fragment('lower_release', actions[i-1:i+2], **info)
        if i >= 2:
            across = actions[i-2]
            if (across['ok'] and across['name']=='goto' and held(across,'before') and held(across)
                    and np.linalg.norm(delta(across)[:2]) > 60):
                yield fragment('transport', actions[i-2:i+2], **info)


def cross_layout(rows, fields):
    def key(r):
        return r['task'], r['variant'], r['eval_seed'], r['seed']
    folds = []
    for layout in sorted({key(r) for r in rows}):
        train = [r for r in rows if key(r) != layout]
        test = [r for r in rows if key(r) == layout]
        estimates = {f: float(np.median([r[f] for r in train])) for f in fields}
        folds.append(dict(layout=layout, excluded=len(test), train_medians_mm=estimates))
    return dict(layouts=len(folds), folds=folds,
                median_range_mm={f: [min(r['train_medians_mm'][f] for r in folds),
                                     max(r['train_medians_mm'][f] for r in folds)] for f in fields})


def main(database, out):
    segments = [s for e, acts in episodes(database) for s in extract(e, acts)]
    picks = [s for s in segments if s['kind']=='pick' and s['pitch']==90 and s['before_mm']>=70
             and 12<=s['closed_width_mm']<=75 and .014<=s['z']<=.20 and -10<=s['yaw']<=190]
    moves = [s for s in segments if s['kind']=='transport' and s['pitch']==90 and s['after_mm']>=76]
    stats = dict(counts=Counter(s['kind'] for s in segments), selected_pick=len(picks), selected_place=len(moves),
                 pick=cross_layout(picks,['hover_mm','lift_mm']), place=cross_layout(moves,['drop_mm','retreat_mm']))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'sensitivity.json').write_text(json.dumps(stats,indent=2)+'\n')
    reference = json.loads(Path(__file__).with_name('segments.json').read_text())
    kinds = set(stats['counts'])
    def spans(values):
        return Counter((s['id'], s['kind'], s['start'], s['end']) for s in values if s['kind'] in kinds)
    if spans(segments) != spans(reference):
        raise ValueError("复算动作区间与冻结证据不一致")
    print(stats['counts'], stats['selected_pick'], stats['selected_place'])
    print(stats['pick']['median_range_mm'], stats['place']['median_range_mm'])


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
