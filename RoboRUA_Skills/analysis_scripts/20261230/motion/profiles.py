"""Fit task-independent FR3 tabletop profiles and check the original 25 Hz trajectories."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
from math import dist
from pathlib import Path
from statistics import median

from extract import EXPECTED, ROOT, actions, arm, describe, point, scope


def tabletop(row):
    return (row['pitch'] == 90 and row['roll'] == 0 and -10 <= row['yaw'] <= 190
            and 12 <= row['closed_mm'] <= 75 and 14 <= row['z_mm'] <= 65
            and row['start_mm'] >= 70)


def profiles(rows):
    top = [r for r in rows if r['role'] == 'pick' and tabletop(r)]
    short = [r for r in top if r['hover_mm'] <= 70]
    move = [r for r in rows if r['role'] == 'relocate' and tabletop(r)
            and r['place_pitch'] == 90 and r['place_roll'] == 0 and r['closed_mm'] <= 66
            and r['release_mm'] >= 76 and abs(r['dz_mm']) <= 15]
    return dict(top=top, short=short, mid=[r for r in short if 45 <= r['hover_mm']],
                move=move, turn=[r for r in move if r['turn_deg'] >= 3],
                risk=[r for r in rows if r['role'] not in ('pick', 'relocate')])


def summarize(rows):
    data = describe(rows)
    data['references'] = [{k: r[k] for k in ('episode', 'span', 'role')} for r in rows]
    layouts = sorted(set(r['layout'] for r in rows))
    data['layout_balanced_medians'] = {}
    if len(layouts) > 1:
        for key in data['median']:
            if any(r.get(key) is None for r in rows):
                continue
            values = [median(r[key] for r in rows if r['layout'] == layout) for layout in layouts]
            folds = [median(values[:i] + values[i + 1:]) for i in range(len(layouts))]
            data['layout_balanced_medians'][key] = dict(median=round(median(values), 3),
                leave_one_layout_out_range=[round(min(folds), 3), round(max(folds), 3)])
    return data


def evidence(entry, rows, database):
    trace = Path(entry['result_path']).with_name('trajectory.jsonl')
    expected = Path(database).parent / 'automation' / entry['batch_id'] / entry['experiment_id']
    if trace.resolve().parent != expected:
        raise ValueError('记录与轨迹路径不匹配')
    moves = {a['seq']: a for a in actions(database, entry)}
    with trace.open() as f:
        samples = [json.loads(line) for line in f]
    times = [sample['sim_s'] for sample in samples]
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('轨迹时间异常')
    for row in rows:
        steps = [moves[i] for i in row['indices']]
        lift = steps[-1] if row['role'] == 'pick' else steps[-5]
        last = lift if row['role'] == 'pick' else steps[-3]
        start = bisect_left(times, lift['before']['sim_time'])
        stop = bisect_right(times, last['after']['sim_time'])
        up = bisect_right(times, lift['after']['sim_time'])
        if up <= start or stop <= start:
            raise ValueError('轨迹未覆盖试提')
        arms = [sample['arms']['arm'] for sample in samples[start:stop]]
        origin = point(lift, 'before')[:2]
        lateral = max(dist(origin, [v * 1000 for v in arm['xyz'][:2]]) for arm in arms[:up-start])
        drift = max(abs(arm['gripper_mm'] - row['closed_mm']) for arm in arms)
        evidence = dict(episode=entry['id'], role=row['role'], span=row['span'], samples=stop-start,
                        lift_xy_max_mm=round(lateral, 4), in_motion_gap_drift_max_mm=round(drift, 4))
        if row['role'] == 'relocate':
            # For a vertical, roll-zero grip the two wrist yaw measurements share a constant frame offset.
            actual = arm(last)['rpy_deg'][2] - arm(steps[-6])['rpy_deg'][2]
            target = row['place_yaw'] - row['yaw']
            evidence['tcp_yaw_error_deg'] = round(abs((actual - target + 180) % 360 - 180), 4)
        yield evidence


def main():
    manifest = scope()
    rows = json.loads((ROOT / 'segments.json').read_text())
    ids = set(manifest['episode_ids'])
    if any(row['episode'] not in ids for row in rows):
        raise ValueError('片段超出范围')
    groups = profiles(rows)
    grouped = defaultdict(list)
    for row in groups['short'] + groups['move']:
        grouped[row['episode']].append(row)
    traces = []
    for entry in manifest['episodes']:
        if entry['id'] in grouped:
            traces.extend(evidence(entry, grouped[entry['id']], manifest['database']))
    report = {key: summarize(group) for key, group in groups.items()}
    report['traces'] = traces
    report['scope_sha256'] = EXPECTED
    path = ROOT / 'profiles.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
