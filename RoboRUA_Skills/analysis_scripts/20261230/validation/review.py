"""Recheck pair membership, evaluate candidates, and submit qualifying packages for human review."""
from contextlib import closing
from statistics import median
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sqlite3
import time

from study import (BUNDLES, DATA, HERE, MODES, REPORT, SAMPLE, TRIALS, available, bundle, effects,
                   plan, save, target)
from evolution.catalog import import_bundle
from evolution.skill_plans import save_plan, workspace
from evolution.store import Store, program_hash
from evolution.validate_skill import validate_run
from evolution.validation import _read_trial

PLAN_NAME = '泛化性 · FR3 抓取与移位 · b791d419'


def verify_sources():
    ids = {r['id']:r for r in SAMPLE['episodes']}
    with closing(sqlite3.connect(Path(SAMPLE['database']).as_uri()+'?mode=ro',uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        db.execute('BEGIN')
        present = set()
        for eid, e in ids.items():
            row = db.execute("SELECT started,ended,json_extract(meta,'$.experiment_id'),"
                             "json_extract(meta,'$.layout_sha256') FROM episodes WHERE id=? AND "
                             "json_extract(meta,'$.batch_id')=?", (eid, SAMPLE['batch_id'])).fetchone()
            if not row and not e['layout_sha256']:
                continue
            if row != (e['started'], e['ended'], e['experiment_id'], e['layout_sha256']):
                raise ValueError(f'原始记录缺失或发生变更 {eid}')
            present.add(eid)
        counts = {}
        for kind, sid in BUNDLES.items():
            src = json.loads((REPORT/'candidates'/sid/'sources.json').read_text())
            if not set(src['sources']) <= present or src['batch_id'] != SAMPLE['batch_id']:
                raise ValueError('缺少来源或批次不匹配')
            for ref in src['segments']:
                lo,hi = ref['span']
                n, = db.execute("SELECT count(*) FROM events WHERE episode=? AND kind='actions' AND seq>=? AND seq<?",
                                (ref['episode'],lo,hi)).fetchone()
                if not 0 <= lo < hi or n != hi-lo:
                    raise ValueError(f'缺失动作证据 {ref}')
            counts[kind] = dict(records=len(src['sources']),references=len(src['segments']))
    return dict(locked=len(ids), matched=len(present), missing_load_errors=sorted(
        e['index'] for e in ids.values() if e['id'] not in present), sources=counts)


def validate_pair(entry, path, mode):
    result = json.loads(path.read_text())
    if any(result[k]!=v for k,v in entry.items()) or result['mode'] != mode:
        raise ValueError(f'对照计划不符 {path}')
    folder = Path(result['folder']).resolve()
    if folder.parent != TRIALS or not (folder/'experience.sqlite3').is_file():
        raise ValueError('会话路径不符')
    ep = _read_trial(folder)
    if (ep['id'] != result['episode'] or ep['id'] in SAMPLE['episode_ids']
            or ep['layout_sha256'] != entry['layout'] or ep['native_score'] != result['native_score']
            or ep['success'] != result['native_success'] or not ep['ended']):
        raise ValueError('独立仿真记录不符')
    if len(ep['cells']) != result['submissions'] + result.get('home_submissions', 0):
        raise ValueError('提交次数不符')
    if result.get('call_ok'):
        measured = effects(entry['kind'], ep['actions'], result['params'], result['detail'])
        if result['ok'] != measured['effect']:
            raise ValueError('视觉或动作效果无法复现')
    return result


def same_target(left,right):
    if not left.get('params') or not right.get('params'):
        return False
    for name, a in left['params'].items():
        b = right['params'][name]
        if isinstance(a,list):
            if math.dist(a,b) > .002:
                return False
        elif abs(a-b)>2:
            return False
    return True


def evaluate(kind):
    pairs = []
    entries = plan(kind)
    if json.loads((HERE/kind/'plan.json').read_text()) != entries:
        raise ValueError('计划指纹不符')
    for i,entry in enumerate(entries):
        pair = [validate_pair(entry,HERE/kind/f'{i}-{mode}.json',mode) for mode in MODES]
        pairs.append(pair)
    matched = [p for p in pairs if same_target(*p)]
    joint = [p for p in matched if all(a['ok'] for a in p)]
    report = dict(planned=len(entries),matched=len(matched),both_success=len(joint))
    for i,mode in enumerate(MODES):
        result = dict(success=sum(p[i]['ok'] for p in pairs),
                      native=sum(bool(p[i]['native_success']) for p in pairs))
        for key in ('wall_s','sim_s','chars','submissions','tcp_mm','pick_mm','lift_mm',
                    'external','wrist','placement_mm','xy_mm','yaw_deg'):
            values = [p[i][key] for p in joint if p[i].get(key) is not None]
            if values:
                result[key] = round(median(values),5)
        report[mode] = result
    basic,skill = report['basic'],report['skill']
    passed = (len(joint)>=3 and skill['success']>=basic['success'] and skill['chars']<basic['chars']
              and skill['submissions']<=basic['submissions'] and skill['wall_s']<=1.5*basic['wall_s']
              and skill['tcp_mm']<=basic['tcp_mm']+1)
    if kind=='slide':
        passed = passed and skill['native']>=max(3,basic['native'])
    else:
        passed = passed and len({p[1]['case']['task'] for p in joint})>=2
    report['eligible'] = passed
    report['cases'] = [{'task':p[0]['case']['task'], 'seed':p[0]['case']['seed'], 'matched':same_target(*p),
                        'episodes':[d['episode'] for d in p], 'success':[d['ok'] for d in p]} for p in pairs]
    selected = next((b for a,b in joint if kind!='slide' or b['native_success']), None)
    return report,selected


def submit(kind, winner):
    skill = bundle(kind)
    with available():
        store = Store(DATA)
        if store.library()['version'] != 5:
            raise ValueError('库版本已变化，请重新检查')
        run = import_bundle(store,REPORT/'candidates'/skill['id'])
    if run['status'] != 'review':
        if run['status']!='draft':
            raise ValueError('候选已在验证中')
        while True:
            try:
                run = validate_run(store,run['id'],skill['id'],**winner['case'],params=winner['params'])
                break
            except RuntimeError as error:
                if '占用中' not in str(error) and '进行中' not in str(error):
                    raise
                time.sleep(15)
    candidate = run['candidates'][0]
    store.check_evidence(candidate,run['base'])
    evidence = candidate['validation']
    trial = evidence['robots']['fr3']['trial']
    if run['status']!='review' or evidence['hash']!=program_hash(skill) or trial['layout']!=winner['layout']:
        raise ValueError('本机审核证据不一致')
    ep = _read_trial(Path(trial['folder']))
    params,detail = target(kind,ep['actions'][0]['before'])
    if not same_target(winner,dict(params=params)):
        raise ValueError('复验初态与视觉输入不符')
    repeated = effects(kind,ep['actions'],winner['params'],detail)
    if not repeated['effect']:
        raise ValueError(f'复验未复现效果 {repeated}')
    return dict(run=run['id'],id=skill['id'],version=skill['version'],base=run['base'],status=run['status'],
                hash=evidence['hash'],episode=trial['episode'],evidence=evidence['evidence_path'],effect=repeated)


def stage_plan(reviews):
    with available():
        store = Store(DATA)
        info = workspace(store)
        keys = [r['run']+'/'+r['id'] for r in reviews.values()]
        for key in keys:
            item = info['items'][key]
            if item['stale'] or item['run']['status']!='review':
                raise ValueError('审核记录过期')
            store.check_evidence(item['skill'],item['run']['base'])
        existing = [r for r in info['plans'].values() if r['name']==PLAN_NAME]
        if not existing:
            plan_id = save_plan(store,PLAN_NAME,keys)
        elif set(existing[0]['members']) == set(keys):
            plan_id = existing[0]['id']
        else:
            raise ValueError('已有同名方案')
        saved = workspace(store)['plans'][plan_id]
        if saved['version'] is not None or set(saved['members'])!=set(keys):
            raise ValueError('方案成员或状态不符')
        return saved


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=BUNDLES,nargs='+')
    parser.add_argument('--submit',action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    with (TRIALS/'review.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        summary = dict(sample=verify_sources(),groups={},reviews={})
        for kind in args.kind:
            report,winner = evaluate(kind)
            print(kind, report, flush=True)
            summary['groups'][kind] = report
            if args.submit and report['eligible']:
                summary['reviews'][kind] = submit(kind,winner)
                save(HERE/kind/'review.json',summary['reviews'][kind])
        if set(args.kind)==set(BUNDLES):
            if args.submit and summary['reviews']:
                summary['plan'] = stage_plan(summary['reviews'])
            save(HERE/('summary.json' if args.submit else 'comparison.json'),summary)
