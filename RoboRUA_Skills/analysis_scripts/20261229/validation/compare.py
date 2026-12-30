"""One-shot, resumable Isaac Sim paired study. Only use the frozen validation plan."""
import argparse
from contextlib import contextmanager, ExitStack
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time
from uuid import uuid4

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
SKILLS = REPORT.parents[1]
SIM = SKILLS.parent / "RoboRUA_sim"
DATA = Path.home() / ".local/state/roborua-sim/evolution"
PRIVATE = DATA.parent.parent / "roborua-skills-validation" / REPORT.name
sys.path.insert(0, str(SIM))
from evolution.catalog import import_bundle
from evolution.replay import board_session
from evolution.skill_bundle import load_bundle
from evolution.store import Store, fingerprint, occupancy, program_hash
from evolution.validate_skill import validate_run
from evolution.validation import _read_trial
from seed_layout import load_layout
from vision import select, placed_at, wrist_evidence, carried_surface

PLAN = json.loads((HERE / 'plan.json').read_text())
TRIALS = HERE / 'results'
MODES = ['baseline', 'skill']


def save(path, obj):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temp = path.with_name('.' + uuid4().hex)
    text = obj if isinstance(obj, str) else json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + '\n'
    temp.write_text(text, encoding='utf8')
    temp.replace(path)


def status(state, **detail):
    now = datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    save(HERE / 'status.json', dict(time=now, state=state, **detail))
    print(now, state, detail, flush=True)


def candidate(kind):
    spec = PLAN['bundles'][kind]
    bundle = REPORT / 'bundles' / spec['id']
    if not bundle.exists():
        bundle = SKILLS / 'drafts' / spec['id']
    skill = load_bundle(bundle)
    if fingerprint(skill) != spec['fingerprint'] or program_hash(skill) != spec['hash']:
        raise ValueError("候选已修改，终止旧计划")
    return skill, bundle


def check_plan():
    raw = (REPORT / 'scope.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN['scope_sha256']:
        raise ValueError('冻结清单有变更')
    allowed = {r['id'] for r in json.loads(raw)['included']}
    used = set(PLAN['training_layouts'])
    for entry in PLAN['cases']:
        case = entry['case']
        skill, _ = candidate(entry['kind'])
        if not set(skill['sources']) <= allowed or case['task'] not in skill['tasks'] or skill['robots'] != [case['robot']]:
            raise ValueError('来源或机型不一致')
        digest = fingerprint(load_layout(case['task'], case['seed'], case['variant'], case['eval_seed']))
        if digest != entry['layout'] or digest in used:
            raise ValueError('留出布局已变更或存在重复')
        used.add(digest)


@contextmanager
def idle():
    # Never pause an experiment. Each new session must reacquire the platform's lock.
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(occupancy(True, root=DATA))
                break
            except RuntimeError as exc:
                if "占用中" not in str(exc):
                    raise
                time.sleep(30)
        yield


def cell(kind, mode, sid, params):
    if mode == 'skill':
        return (f"kw = {params!r}\n"
                f"check = robot.skills.check({sid!r}, **kw)\n"
                "assert check['ok'], check['reason']\n"
                f"r = robot.skills.run({sid!r}, **kw)\n"
                "assert r['ok'], r['reason']")
    # A compact single submission. Plan all segments, then replay them from live state.
    if kind == 'view':
        return f"""stop = {params['stop']!r}
above = [stop[0], stop[1], stop[2] + .05]
def go(xyz, path, dry):
    assert robot.goto('right', xyz, pitch=80, yaw=-90, roll=180, path=path, dry_run=dry).ok
for dry in [True, False]:
    robot.frame('head')
    go(above, 'auto', dry)
    robot.frame('right_wrist')
    go(stop, 'line', dry)
    robot.frame('right_wrist')"""
    upper = 75 if kind == 'lift' else 66
    hover = .095 if kind == 'lift' else .09
    rise = params.get('rise', [0, 0, .10])[2]
    source = f"""pick = {params['pick']!r}
def go(point, dz, path, dry):
    target = [point[0], point[1], point[2] + dz]
    assert robot.goto(target, pitch=90, yaw={params['yaw']!r}, roll=0, path=path, dry_run=dry).ok
for dry in [True, False]:
    robot.frame('external')
    go(pick, {hover}, 'auto', dry)
    robot.frame('wrist')
    go(pick, 0, 'line', dry)
    if not dry:
        g = robot.gripper('close')
        assert 12 <= 1000 * g.width_m <= {upper} and g.holding
    go(pick, {rise}, 'line', dry)
    if not dry:
        assert robot.state().holding
"""
    if kind == 'move':
        source += f"""    place = {params['place']!r}
    go(place, .09, 'line', dry)
    go(place, 0, 'line', dry)
    if not dry:
        assert robot.gripper('open').width_m >= .076
    go(place, .08, 'line', dry)
"""
    return source + "    robot.frame('wrist')"


def assess(kind, rows, params, detail):
    moves = [a for a in rows if a['name'] in ('goto', 'gripper') and not a['kwargs'].get('dry_run')]
    effect = dict(motion_calls=len(moves), effect_ok=False)
    if len(moves) != {'lift':4, 'move':8, 'view':2}[kind] or not all(a['ok'] for a in moves):
        return effect
    arm = 'right' if kind == 'view' else 'arm'
    states = [a['after']['arms'][arm] for a in moves]
    errors = [1000 * math.dist(a['args'][1], s['xyz']) for a, s in zip(moves, states) if a['name'] == 'goto']
    effect.update(tcp_mm=errors[-1], worst_tcp_mm=max(errors))
    last = [a for a in rows if a.get('parent') is None][-1]['after']
    if kind == 'view':
        evidence = wrist_evidence(detail, last['cameras']['right_wrist'])
        static = math.dist(moves[0]['before']['arms']['left']['xyz'], last['arms']['left']['xyz']) * 1000
        gain = detail['mm_per_px'] / evidence.get('wrist_mm_per_px', math.inf)
        ok = evidence['coverage'] >= .50 and gain >= 1.5 and static <= 2
        effect.update(evidence, left_shift_mm=static, scale_gain=gain, effect_ok=ok and max(errors) <= 5)
        return effect
    grab, lift = states[2:4]
    delta = abs(lift['gripper_mm'] - grab['gripper_mm'])
    dz = (lift['xyz'][2] - grab['xyz'][2]) * 1000
    ok = bool(grab['holding'] and lift['holding'] and delta <= 3 and dz >= 90 and max(errors) <= 5)
    effect.update(lift_mm=dz, width_change_mm=delta, gap_mm=grab['gripper_mm'],
                  lifted=ok, pick_tcp_mm=errors[1])
    test_frame = last if kind == 'lift' else moves[3]['after']
    raised = carried_surface(detail, params, test_frame)
    effect['raised_points'] = raised
    ok = ok and max(raised.values(), default=0) >= 12
    if kind == 'lift':
        final = last['arms']['arm']
        ok = ok and final['holding'] is True and abs(final['gripper_mm'] - grab['gripper_mm']) <= 3
    if kind == 'move':
        dropped = placed_at(detail, params, last['cameras'])
        released = states[6]['gripper_mm'] >= 76 and states[6]['holding'] is False and last['arms']['arm']['holding'] is False
        ok = bool(ok and states[4]['holding'] and states[5]['holding'] and released
                  and not dropped['still_at_source'] and dropped['placement_mm'] is not None
                  and dropped['placement_mm'] <= 10)
        effect.update(dropped, released=released)
    effect['effect_ok'] = ok
    return effect


def session(entry, mode, folder):
    kind, case = entry['kind'], entry['case']
    skill, _ = candidate(kind)
    library = dict(version=5, skills=[skill] if mode == 'skill' else [])
    result = dict(**entry, mode=mode, hash=program_hash(skill), ok=False, folder=str(folder), submissions=0)
    with board_session(folder, case, library=library, source='offline-validation', measure_objects=False) as board:
        start = time.monotonic()
        camera = 'head' if kind == 'view' else 'external'
        initial = board.submit(f"packet = robot.frame({camera!r})")
        if not initial['ok']:
            raise RuntimeError('初次观测未完成')
        result['submissions'] = 1
        first = _read_trial(folder)['actions'][0]
        observation = first['after']
        try:
            params, detail = select(kind, observation)
        except ValueError as exc:
            result['error'] = str(exc)
        else:
            code = cell(kind, mode, skill['id'], params)
            response = board.submit(code)
            result.update(params=params, target={k:v for k,v in detail.items() if k != 'surface'},
                          code_chars=len(code), submissions=2, call_ok=bool(response['ok']))
            if not response['ok']:
                result['error'] = str(response.get('error') or '代码执行中止')[:500]
        result['wall_s'] = time.monotonic() - start
    ep = _read_trial(folder)
    if ep['layout_sha256'] != entry['layout'] or any(ep[key] != value for key,value in case.items()):
        raise RuntimeError('独立会话的机型或布局不匹配')
    if ep['native'].get('layout_sha256') != entry['layout'] or any(ep['native'].get(k) != v for k, v in case.items()):
        raise RuntimeError('原生评分与留出布局不匹配')
    if not ep['ended'] or not ep['native'].get('ended') or ep['native_score'] is None:
        raise RuntimeError('原生评分或会话不完整')
    result.update(episode=ep['id'], native_score=ep['native_score'], native_success=ep['success'])
    actions = ep['actions']
    top = [a for a in actions if a.get('parent') is None]
    result['sim_s'] = top[-1]['after']['sim_time'] - top[0]['before']['sim_time']
    if mode == 'skill' and result.get('call_ok'):
        completed = [str(i) + '.' + step['op'] for i, step in enumerate(skill['program'], 1)]
        if ([a['name'] for a in top] != ['frame', 'skills.check', 'skills.run']
                or any(a['args'] != [skill['id']] or a['kwargs'] != params or not a['ok'] for a in top[1:])
                or top[1]['result']['stage'] != 'checked' or top[2]['result']['completed'] != completed):
            raise RuntimeError('技能参数或实际完成步骤不一致')
    if 'params' in result:
        effect = assess(kind, actions[1:], params, detail)
        result.update(effect)
        result['ok'] = result['call_ok'] and result['effect_ok']
        if not result['ok']:
            result.setdefault('error', '未达到局部效果判据')
    return result


def paired(a, b):
    if a.get('infrastructure_error') or b.get('infrastructure_error'):
        return False
    if 'params' not in a or 'params' not in b or a['layout'] != b['layout']:
        return False
    for key in a['params']:
        left, right = a['params'][key], b['params'][key]
        if key == 'yaw':
            if abs(left - right) > 2:
                return False
        elif math.dist(left, right) > .002:
            return False
    return True


def aggregate(entries):
    pairs = [row for row in entries if all(k in row for k in MODES)]
    compared = [row for row in pairs if paired(row['baseline'], row['skill'])]
    both = [row for row in compared if all(row[k]['ok'] for k in MODES)]
    groups = {}
    for mode in MODES:
        values = [row[mode] for row in compared]
        measured = [row[mode] for row in both]
        metrics = {}
        for key in ('wall_s','sim_s','submissions','code_chars','tcp_mm','pick_tcp_mm',
                    'placement_mm','consistency_mm','scale_gain'):
            available = [item[key] for item in measured if item.get(key) is not None]
            if available:
                metrics[key] = round(median(available), 4)
        groups[mode] = dict(success=sum(r['ok'] for r in values), n=len(values), joint_success_median=metrics,
                            all_success=sum(row[mode]['ok'] for row in pairs))
    # Only consider review after a complete plan, two tasks, reproducible effect and bounded costs.
    ok = False
    complete = len(pairs) == len(entries) and not any(row[k].get('infrastructure_error') for row in pairs for k in MODES)
    if complete and len(compared) >= 3 and len(both) >= 3 and len({r['skill']['case']['task'] for r in both}) >= 2:
        base = groups['baseline']['joint_success_median']
        test = groups['skill']['joint_success_median']
        ok = (groups['skill']['success'] >= groups['baseline']['success']
              and test['wall_s'] <= 1.50 * base['wall_s'] and test['tcp_mm'] <= base['tcp_mm'] + 1
              and test['code_chars'] < base['code_chars'] and test['submissions'] <= base['submissions'])
    return dict(total_pairs=len(pairs), matched=len(compared), both_success=len(both), eligible=ok, **groups)


def summary(rows, reviews):
    output = ['# Isaac Sim 留出对照', '', '每格先列基础动作，再列技能。计时和精度取双方都达到目标的配对中位数。', '',
              '| 候选 | 已跑/计划 | 可比 | 局部成功 | 实际秒 | 仿真秒 | 提交 | 代码字符 | TCP 末差 mm | 审核状态 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    groups = {}
    for kind, spec in PLAN['bundles'].items():
        subset = [r for r,e in zip(rows, PLAN['cases']) if e['kind'] == kind]
        group = aggregate(subset)
        groups[kind] = group
        n = group['matched']
        def compare(key):
            return ' / '.join(str(group[m]['joint_success_median'].get(key, '—')) for m in MODES)
        ratios = ' / '.join(f"{group[m]['success']}÷{n}" for m in MODES) if n else '—'
        review = reviews.get(kind, {}).get('status')
        decision = review or ('待验证' if group['total_pairs'] < len(subset) else ('待复验' if group['eligible'] else '搁置'))
        output.append(f"| {spec['id']} | {group['total_pairs']}/{len(subset)} | {n} | {ratios} | "
                      f"{compare('wall_s')} | {compare('sim_s')} | {compare('submissions')} | "
                      f"{compare('code_chars')} | {compare('tcp_mm')} | {decision} |")
    output += ['', '## 局部效果与失败', '']
    for i,row in enumerate(rows):
        for mode,item in row.items():
            info = [f"{key}={item[key]:.3f}" for key in ('pick_tcp_mm','placement_mm','consistency_mm','scale_gain')
                    if item.get(key) is not None]
            text = '通过' if item['ok'] else str(item.get('error','未通过')).replace('\n', ' ')[:160]
            output.append(f"- {i+1:02} {item['case']['task']} · seed {item['case']['seed']} · {mode} · {text} "
                          + ' '.join(info))
    if not any(rows):
        output.append('等待平台空闲。尚无物理配对结果。')
    output += ['', '详见 [配对结果和审核记录](summary.json) 与 [实验设计](../README.md)。']
    save(HERE/'summary.json', dict(groups=groups, reviews=reviews, rows=rows))
    save(HERE/'结果.md', '\n'.join(output)+'\n')
    return groups


def run():
    rows = [{} for e in PLAN['cases']]
    reviews = {}
    for i, row in enumerate(rows):
        for mode in MODES:
            path = TRIALS / f"{i:02}-{mode}.json"
            if path.exists():
                row[mode] = json.loads(path.read_text())
                entry = PLAN['cases'][i]
                if (any(row[mode][key] != entry[key] for key in ('layout', 'kind', 'case'))
                        or row[mode]['mode'] != mode or row[mode]['hash'] != PLAN['bundles'][entry['kind']]['hash']):
                    raise ValueError('已有结果与冻结验证配置冲突')
                if row[mode].get('infrastructure_error'):
                    path.rename(TRIALS / f"infra-{i:02}-{mode}-{uuid4().hex}.json")
                    del row[mode]
    review_file = HERE / 'review.json'
    if review_file.exists():
        reviews = json.loads(review_file.read_text())
    summary(rows, reviews)
    for i, entry in enumerate(PLAN['cases']):
        for mode in (MODES if i % 2 == 0 else MODES[::-1]):
            if mode in rows[i]:
                continue
            status('等待平台空闲', pair=i+1, mode=mode)
            for attempt in range(2):
                with idle():
                    status('隔离仿真', pair=i+1, mode=mode, attempt=attempt+1)
                    folder = PRIVATE / f"{i:02}-{mode}-{uuid4().hex}"
                    try:
                        result = session(entry, mode, folder)
                        break
                    except Exception as exc:
                        error = f"{type(exc).__name__} {exc}"[:400]
                        print(error, flush=True)
                        result = dict(**entry, mode=mode, hash=PLAN['bundles'][entry['kind']]['hash'],
                                      ok=False, infrastructure_error=True, error=error, folder=str(folder))
                        save(TRIALS / f"attempt-{i:02}-{mode}-{uuid4().hex}.json", result)
            rows[i][mode] = result
            save(TRIALS/f"{i:02}-{mode}.json", result)
            summary(rows, reviews)
    groups = summary(rows, reviews)
    for kind, group in groups.items():
        if not group['eligible'] or kind in reviews:
            continue
        winner = next(row['skill'] for row in rows if row['skill']['kind'] == kind and
                      paired(row['baseline'],row['skill']) and row['skill']['ok'] and row['baseline']['ok'])
        status('等待本机审核复验', kind=kind)
        while True:
            try:
                with idle():
                    skill, bundle = candidate(kind)
                    store = Store(DATA)
                    if store.library()['version'] != 5:
                        raise ValueError("正式库已变更，需重新核对候选版本")
                    staged = import_bundle(store,bundle)
                # The platform acquires the same exclusive lock itself, including for retries.
                r = validate_run(store, staged['id'], skill['id'], **winner['case'], params=winner['params'])
                break
            except RuntimeError as exc:
                if '占用中' not in str(exc) and '进行中' not in str(exc):
                    raise
                time.sleep(30)
        reviews[kind] = dict(id=r['id'], status=r['status'], evidence=r['candidates'][0]['validation']['evidence_path'])
        save(review_file,reviews)
        summary(rows,reviews)
    status('对照结束', reviews=reviews)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-once',action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    check_plan()
    if args.run_once:
        PRIVATE.mkdir(mode=0o700,parents=True,exist_ok=True)
        with (PRIVATE/'compare.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                run()
            except Exception as exc:
                status('执行中断', error=str(exc)[:400])
                raise
    else:
        print('冻结清单、候选指纹与留出布局已核对。')

