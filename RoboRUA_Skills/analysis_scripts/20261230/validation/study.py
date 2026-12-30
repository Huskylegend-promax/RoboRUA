"""Paired, resumable FR3 tests. Use the platform lock, loopback board and separate trials."""
from contextlib import contextmanager
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
ROOT = REPORT.parents[1]
SIM = ROOT.parent / 'RoboRUA_sim'
PREVIOUS = REPORT.parent / '20261229-231152' / 'validation'
sys.path[:0] = [str(SIM), str(PREVIOUS)]
from evolution.replay import board_session
from evolution.store import Store, fingerprint, occupancy, program_hash
from evolution.validation import _read_trial
from evolution.skill_bundle import load_bundle
from seed_layout import load_layout
from vision import tabletop, carried_surface, placed_at

SCOPE = REPORT / 'scope.json'
EXPECTED = '08d16bd0edf45de35d7b3aa7b3afe69fd63c655c4d371f9b8eb047739bfce466'
if hashlib.sha256(SCOPE.read_bytes()).hexdigest() != EXPECTED:
    raise ValueError("学习清单有变更")
SAMPLE = json.loads(SCOPE.read_text())
DATA = Path(SAMPLE['database']).parent
TRIALS = DATA.parent.parent / 'roborua-skills-validation' / REPORT.name
BUNDLES = {'lift': 'fr3_guarded_lift', 'move': 'fr3_tabletop_relocate', 'slide': 'fr3_visual_slide'}
MODES = ('basic', 'skill')


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + uuid.uuid4().hex)
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temp.replace(path)


def bundle(kind):
    path = REPORT / 'candidates' / BUNDLES[kind]
    skill = load_bundle(path)
    source = json.loads((path / 'sources.json').read_text())
    allowed = {r['id'] for r in SAMPLE['episodes'] if r['layout_sha256']}
    if (not skill['sources'] or not set(skill['sources']) <= allowed
            or source['scope_sha256'] != EXPECTED
            or set(skill['sources']) != {r['episode'] for r in source['segments']}):
        raise ValueError('技能引用越界')
    return skill


def layout(case):
    return fingerprint(load_layout(case['task'], case['seed'], case['variant'], case['eval_seed']))


def plan(kind):
    # Use only fingerprints for exclusion, never pass a layout to selection or evaluation.
    used = {r['layout_sha256'] for r in SAMPLE['episodes'] if r['layout_sha256']}
    old = json.loads((PREVIOUS / 'plan.json').read_text())
    used.update(old['training_layouts'])
    used.update(row['layout'] for row in old['cases'])
    choices = {'lift': [('sweep_blocks', 4), ('play_stacking_toy', 4),
                        ('sweep_blocks', 5), ('play_stacking_toy', 5)],
               'move': [('sweep_blocks', 6), ('play_stacking_toy', 6),
                        ('sweep_blocks', 7), ('play_stacking_toy', 7)],
               'slide': [('push_T', i) for i in (4, 5, 6, 7)]}
    skill = bundle(kind)
    result = []
    for task, seed in choices[kind]:
        case = dict(task=task, seed=seed, robot='fr3', variant='standard', eval_seed=1)
        digest = layout(case)
        if digest in used or task not in skill['tasks']:
            raise ValueError(f'重复布局或任务不符 {case}')
        used.add(digest)
        result.append(dict(case=case, layout=digest, kind=kind, hash=program_hash(skill),
                           bundle=fingerprint(skill), scope_sha256=EXPECTED))
    return result


@contextmanager
def available():
    while True:
        guard = occupancy(True, root=DATA)
        try:
            guard.__enter__()
            break
        except RuntimeError as exc:
            if '占用中' not in str(exc):
                raise
            print('等待平台空闲', flush=True)
            time.sleep(15)
    try:
        yield
    finally:
        guard.__exit__(None, None, None)


def target(kind, observation):
    if kind == 'slide':
        from slide_vision import select_slide
        return select_slide(observation)
    cameras = observation['cameras']
    params, detail = tabletop(cameras['external'], observation['arms']['arm'],
                              cameras['wrist'], require_place=kind == 'move')
    if kind == 'lift':
        params.pop('place')
        params['rise'] = [0., 0., .048]
    else:
        yaw = params['yaw']
        params.update(place_yaw=yaw + (21 if yaw < 90 else -21), clearance=[0., 0., .048])
    return params, detail


def cell(kind, mode, params, detail):
    if mode == 'skill':
        return (f"kw = {params!r}\n"
                f"sid = {BUNDLES[kind]!r}\n"
                "check = robot.skills.check(sid, **kw)\n"
                "assert check['ok'], check['reason']\n"
                "result = robot.skills.run(sid, **kw)\n"
                "assert result['ok'], result['reason']")
    if kind == 'slide':
        start = [a + b for a, b in zip(detail['coarse'], params['grasp_offset'])]
        hover = list(detail['coarse'])
        hover[2] += .043
        end = params['goal']
        return f"""start, above, end = {start!r}, {hover!r}, {end!r}
a, b = {params['yaw']!r}, {params['goal_yaw']!r}
def go(xyz, angle, path, dry):
    assert robot.goto(xyz, yaw=angle, pitch=90, roll=0, path=path, dry_run=dry).ok
for dry in (True, False):
    robot.frame('external')
    go(above, a, 'auto', dry)
    robot.frame('wrist')
    go(start, a, 'line', dry)
    if not dry:
        g = robot.gripper('close')
        assert 16 <= g.width_m * 1000 <= 24 and g.holding
    go(end, b, 'line', dry)
    if not dry:
        assert robot.gripper('open').width_m >= .076
    go([end[0],end[1],end[2]+.040], b, 'line', dry)
    robot.frame('wrist')"""
    # High-clearance primitive reference uses the same target, yaw and success goal.
    upper = 75 if kind == 'lift' else 66
    rise = .048 if kind == 'lift' else .100
    hover = .095 if kind == 'lift' else .090
    code = f"""pick = {params['pick']!r}
a = {params['yaw']!r}
def go(xyz, z, angle, path, dry):
    target = [xyz[0], xyz[1], xyz[2]+z]
    assert robot.goto(target, pitch=90, yaw=angle, roll=0, path=path, dry_run=dry).ok
for dry in (True, False):
    robot.frame('external')
    go(pick, {hover}, a, 'auto', dry)
    robot.frame('wrist')
    go(pick, 0, a, 'line', dry)
    if not dry:
        g = robot.gripper('close')
        assert 12 <= g.width_m * 1000 <= {upper} and g.holding
    go(pick, {rise}, a, 'line', dry)
    if not dry:
        assert robot.state().holding
"""
    if kind == 'move':
        code += f"""    place, b = {params['place']!r}, {params['place_yaw']!r}
    go(place, .09, b, 'line', dry)
    go(place, 0, b, 'line', dry)
    if not dry:
        assert robot.gripper('open').width_m >= .076
    go(place, .08, b, 'line', dry)
"""
    return code + "    robot.frame('wrist')"


def effects(kind, actions, params, detail):
    real = [a for a in actions if a['name'] in ('goto', 'gripper') and not a['kwargs'].get('dry_run')]
    result = dict(motion_calls=len(real), effect=False)
    if len(real) != {'move':8, 'lift':4, 'slide':6}[kind] or not all(a['ok'] for a in real):
        return result
    state = [a['after']['arms']['arm'] for a in real]
    errors = [1000 * math.dist(a['args'][-1], b['xyz']) for a,b in zip(real,state) if a['name']=='goto']
    final = real[-1]['after']
    gap = state[2]['gripper_mm']
    ok = max(errors) <= 5 and state[2]['holding'] is True
    result.update(tcp_mm=errors[-1], max_tcp_mm=max(errors), grip_mm=gap, pick_mm=errors[1])
    if kind == 'slide':
        from slide_vision import slide_error
        result.update(slide_error(final, detail))
        result['effect'] = bool(ok and state[3]['holding'] and state[4]['holding'] is False
                                and result['xy_mm'] <= 7 and result['yaw_deg'] <= 7)
        return result
    dz = (state[3]['xyz'][2] - state[2]['xyz'][2]) * 1000
    drift = abs(state[3]['gripper_mm'] - gap)
    raised = carried_surface(detail, params, real[3]['after'])
    ok = ok and state[3]['holding'] and drift <= 3 and dz >= 45 and max(raised.values(), default=0) >= 12
    result.update(lift_mm=dz, drift_mm=drift, raised_points=raised)
    if kind == 'move':
        drop = placed_at(detail, params, final['cameras'])
        offsets = [v for v in (drop['external'], drop['wrist']) if v is not None]
        drop['placement_mm'] = max(offsets, default=None)
        ok = (ok and state[4]['holding'] and state[5]['holding'] and not state[6]['holding']
              and state[6]['gripper_mm'] >= 76 and not state[-1]['holding'] and not drop['still_at_source']
              and bool(offsets) and max(offsets) <= 10)
        result.update(drop)
    result['effect'] = bool(ok)
    return result


def trial(entry, mode):
    kind = entry['kind']
    skill = bundle(kind)
    folder = TRIALS / f"{kind}-{entry['case']['seed']}-{mode}-{uuid.uuid4().hex}"
    library = dict(version=5, skills=[skill] if mode == 'skill' else [])
    data = dict(entry, mode=mode, folder=str(folder), ok=False, submissions=1)
    with board_session(folder, entry['case'], library=library, source='offline-validation',
                       measure_objects=False) as board:
        start = time.monotonic()
        response = board.submit("packet = robot.frame('external')")
        if not response['ok']:
            raise RuntimeError('首帧未完成')
        first = _read_trial(folder)['actions'][0]['after']
        try:
            params, detail = target(kind, first)
        except ValueError as exc:
            data['error'] = str(exc)
        else:
            code = cell(kind, mode, params, detail)
            response = board.submit(code)
            data.update(params=params, detail=detail, submissions=2, chars=len(code), call_ok=bool(response['ok']))
            if not response['ok']:
                data['error'] = str(response.get('error') or '动作未完成')[:450]
        data['wall_s'] = time.monotonic() - start
        if kind == 'slide' and data.get('call_ok'):
            # Task-level reset is outside the reusable slide, on both sides.
            board.submit("robot.home()")
            data['home_submissions'] = 1
    ep = _read_trial(folder)
    native = ep['native']
    if (not ep['ended'] or not native.get('ended') or native.get('invalid') or ep['native_score'] is None
            or native.get('layout_sha256') != entry['layout'] or ep['layout_sha256'] != entry['layout']
            or any(ep[k] != v or native.get(k) != v for k,v in entry['case'].items())):
        raise RuntimeError('验证记录不完整或布局改变')
    actions = ep['actions']
    root = [a for a in actions if a.get('parent') is None and a['name'] != 'home']
    data.update(episode=ep['id'], native_success=ep['success'], native_score=ep['native_score'],
                sim_s=root[-1]['after']['sim_time'] - root[0]['before']['sim_time'])
    if data.get('call_ok') and mode == 'skill':
        expected = [f"{i}.{p['op']}" for i,p in enumerate(skill['program'],1)]
        if ([a['name'] for a in root] != ['frame','skills.check','skills.run']
                or root[-1]['result']['completed'] != expected
                or any(a['kwargs'] != params or not a['ok'] for a in root[1:])):
            raise RuntimeError('实动序列不符')
        data['observations'] = root[-1]['result']['observations']
    if data.get('params'):
        try:
            data.update(effects(kind, actions, params, detail))
        except ValueError as exc:
            data.update(effect=False, error=str(exc))
        data['ok'] = bool(data['call_ok'] and data['effect'])
    return data


def run(kind):
    planned = plan(kind)
    path = HERE / kind / 'plan.json'
    if path.exists() and json.loads(path.read_text()) != planned:
        raise ValueError('计划已冻结，请将新版验证作为独立研究')
    save(path, planned)
    for i, entry in enumerate(planned):
        for mode in MODES if i%2 == 0 else MODES[::-1]:
            dest = path.parent / f'{i}-{mode}.json'
            if dest.exists():
                prior = json.loads(dest.read_text())
                if prior['mode'] != mode or any(prior[k] != v for k,v in entry.items()):
                    raise ValueError('已有验证不匹配')
                continue
            with available():
                print('开始', entry['case'], mode, flush=True)
                data = trial(entry, mode)
                save(dest, data)
                print('结束', data['episode'], data['ok'], data.get('error'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=BUNDLES, nargs='+')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    if args.run:
        TRIALS.mkdir(parents=True, exist_ok=True)
        with (TRIALS / 'validate.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for name in args.kind:
                run(name)
    else:
        for name in args.kind:
            print(name, len(plan(name)), '组布局和来源检查通过')
