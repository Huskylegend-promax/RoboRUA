"""Reconstruct PiPER-X evidence from the frozen allow-list. Never run recorded code."""
import ast
import hashlib
from collections import Counter
from contextlib import closing
from pathlib import Path
import json
import sqlite3
import sys

import numpy as np

sys.path.insert(0, '/home/robo/hsq/RoboRUA_sim')
from evolution.mining_vision import frame_data, _colour_matches, _chromaticity, _points

ROOT = Path(__file__).resolve().parent.parent
manifest = (ROOT / 'scope.json').read_bytes()
if hashlib.sha256(manifest).hexdigest() != 'd89f847aea0de63c5d714b5d60ef863a55536173c16d4a9cd258ad6399b21daa':
    raise ValueError("样本清单已变更")
SCOPE = json.loads(manifest)['included']
DATABASE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(json.loads(manifest)['database'])
DATA = Path('/home/robo/.local/state/roborua-sim/evolution')
HANG = 'LOCAL_EPISODE_ID'


def collect():
    records = {}
    with closing(sqlite3.connect(DATABASE.resolve().as_uri()+'?mode=ro', uri=True)) as con:
        con.row_factory = sqlite3.Row
        con.execute('pragma query_only=ON')
        for s in SCOPE:
            if s['robot'] != 'piper_x':
                continue
            row = con.execute('select * from episodes where id=?', (s['id'],)).fetchone()
            meta = json.loads(row['meta'])
            assert row['ended'] and all(s[k] == meta[k] for k in ['batch_id','robot','task','seed','experiment_id'])
            ep = {**s, 'meta': meta,'native':json.loads(row['native'] or '{}'),
                  'cells': {}, 'actions': {}, 'memory_events': {}}
            for e in con.execute('select * from events where episode=? order by kind,seq', (s['id'],)):
                ep.setdefault(e['kind'],{})[e['seq']] = json.loads(e['data'])
            records[s['id']] = ep
    return records


def read_frame(ep, packet):
    folder = DATA/'frames'/ep['id']
    assert all(Path(packet[k]).resolve().parent == folder for k in ['rgb','depth'])
    return frame_data(packet)


def view_evidence(ep):
    feature = {'chroma':[.77,.205,.025], 'radius':.115, 'size_m':.075}
    head = []
    for seq, m in ep['memory_events'].items():
        if m['op'] != 'save':
            continue
        info = m['after'][0]
        f = read_frame(ep, m['source'])
        rgb, depth, k, pose, valid = f
        u, v = map(int,info['pixel'])
        assert valid[v,u]
        point = pose[:3,:3] @ (depth[v,u]*np.linalg.solve(k,[u,v,1]))+pose[:3,3]
        head.append(dict(event=seq, action=m['action_id'], landmark=info['name'],
                         mm_per_px=round(depth[v,u]*1000/k[0,0],3),
                         backproject_vs_memory_mm=round(float(np.linalg.norm(point-info['xyz'])*1000),5)))
        if seq == 10:
            head[-1]['color_components'] = len(list(_colour_matches(f,feature)))
    wrist = []
    for seq in [25,27,28,29,32,34,36,41,42,43,45,46,48,49,59]:
        f = read_frame(ep, ep['actions'][seq]['after']['cameras']['right_wrist'])
        rgb, depth, k, pose, valid = f
        mask = valid & (rgb.max(axis=2)>=30) & (np.linalg.norm(_chromaticity(rgb)-feature['chroma'],axis=2)<=feature['radius'])
        pts = _points(f,mask)
        wrist.append(dict(action=seq, pixels=int(mask.sum()), component_count=len(list(_colour_matches(f,feature))),
                          median_visible_height_mm=round(float(np.median(pts[:,2]))*1000,2),
                          mm_per_px=round(float(np.median(depth[mask]))*1000/k[0,0],3)))
    review = [{'event': seq, 'action': m['action_id'], 'name': item['name'], 'reason': item['reason']}
              for seq,m in ep['memory_events'].items() for item in m['after'] if item['status']=='needs_review']
    return dict(head=head, right_wrist=wrist, review=review,
                note='Back-projection checks calibration consistency only. Color is a retrospective visible-surface cross-check, not instance identification.',
                retrospective_chroma_gate=feature)


def score(d, valid=True):
    if not valid or not d.get('ended') or d.get('invalid'):
        return None
    return {k:d[k] for k in ['score','success']}


def summary(ep):
    meta = ep['meta']
    ext = meta.get('exploration') or {}
    base = {k:ep[k] for k in ('id','batch_id','task','seed','eval_seed','mode')}
    calls = Counter()
    for cell in ep['cells'].values():
        try:
            tree = ast.parse(cell['code'])
        except SyntaxError:
            calls['syntax_error'] += 1
            continue
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
                calls[ast.unparse(node.func)] += 1
    frames = {}
    for a in ep['actions'].values():
        for phase in ('before','after'):
            for cam, packet in a[phase]['cameras'].items():
                frames.setdefault(cam, packet)
    sizes = {cam: list(read_frame(ep, packet)[0].shape[1::-1]) for cam, packet in frames.items()}
    return dict(**base, termination=meta['termination'], native=score(ep['native'],not meta.get('shared_result')),
                extended=score(ext,ext.get('applicable')), cells=len(ep['cells']), calls=dict(calls),
                actions=len(ep['actions']), memory_events=len(ep['memory_events']), first_rgbd_size=sizes,
                evidence='no_actions_unknown' if not ep['actions'] else 'action_trace')


def trajectory(ep):
    path = Path(ep['meta']['metrics']['trajectory_path'])
    assert path.resolve() == DATA/'automation'/ep['batch_id']/ep['experiment_id']/'trajectory.jsonl'
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    t = np.array([r['sim_s'] for r in rows])
    assert np.all(np.diff(t)>0)
    return t, rows


def segment(ep, start, end, category, effect, arm=None, trace=None):
    actions = [ep['actions'][i] for i in range(start,end)]
    first, last = actions[0]['before'], actions[-1]['after']
    t0,t1 = first['sim_time'],last['sim_time']
    record = dict(id=ep['id'], task=ep['task'], seed=ep['seed'], category=category, span=[start,end],
                  cells=sorted({a['cell'] for a in actions}), outcome=effect, simulation_s=round(t1-t0,4),
                  failed_actions=[a['id'] for a in actions if not a['ok']],
                  dry_runs=[a['id'] for a in actions if a['kwargs'].get('dry_run')])
    if arm is None:
        return record
    p0,p1 = first['arms'][arm],last['arms'][arm]
    delta = np.array(p1['xyz'])-p0['xyz']
    record.update(arm=arm, measured_delta_mm=np.round(1000*delta,2).tolist(),
                  holding_before_after=[p0.get('holding'),p1.get('holding')],
                  opening_before_after_mm=[round(p['gripper_mm'],2) for p in (p0,p1)])
    if trace is not None:
        t, rows = trace
        ix = np.flatnonzero((t>=t0-1e-6)&(t<=t1+1e-6))
        points = np.array([rows[k]['arms'][arm]['xyz'] for k in ix])
        widths = np.array([rows[k]['arms'][arm]['gripper_mm'] for k in ix])
        record.update(trajectory_samples=len(ix), trajectory_path_mm=round(1000*float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()),2),
                      trajectory_opening_range_mm=np.round([widths.min(), widths.max()],2).tolist())
    return record


def run():
    records = collect()
    result = {'robot':'piper_x','span_convention':'events.actions.seq, zero-based [start,end). Child events only for nested skill bodies. Segment outcomes are local.',
              'episodes':[summary(ep) for ep in records.values()]}
    sections = []
    for ep in records.values():
        if not ep['actions']:
            continue
        if ep['task']=='pick_from_conveyor_by_image':
            sections.append(segment(ep,3,len(ep['actions']),'timing_only',
                'wait_140_stopped_then_wait_1' if len(ep['actions'])==5 else 'wait_4_only'))
        if ep['task']=='general_pickup':
            if ep['seed']==1:
                sections.append(segment(ep,13,21,'approach','head_descend_preshape_descend_wrist_no_grasp','left'))
            elif ep['seed']==0:
                sections.append(segment(ep,1,4,'approach','head_descend_only_no_grasp','right'))
    mug = records[HANG]
    trace = trajectory(mug)
    result['trajectory'] = dict(id=HANG, samples=len(trace[0]), duration_s=trace[0][-1]-trace[0][0])
    for start,end,category,effect in [
        (0,4,'approach','head_save_preflight_above_rim'),
        (5,8,'grasp_counterexample','closed_empty_then_lifted'),
        (10,14,'grasp','tracking_stop_then_thin_contact_and_held_lift'),
        (16,19,'carry','ik_reject_then_feasible_pitch_and_held_move'),
        (20,22,'recovery','tracking_stop_grip_lost_review_then_retract'),
        (22,26,'approach','head_save_preflight_above_rim'),
        (26,29,'alignment','open_shift_then_vertical_descent'),
        (29,33,'grasp','closed_held_attached_ik_reject_then_shorter_held_lift'),
        (33,38,'carry','held_transfer_with_orientation_change'),
        (40,42,'carry','preflight_and_held_move'),
        (42,45,'recovery','tracking_stop_review_then_retract_and_raise_still_held'),
        (45,48,'recovery','tracking_stop_retract_then_shift_still_held'),
        (48,50,'recovery','tracking_stop_retract_still_held'),
        (57,60,'insertion_counterexample','reapproach_and_tracking_stop_no_hook_score')]:
        sections.append(segment(mug,start,end,category,effect,'left' if start<22 else 'right',trace))
    result['segments'] = sections
    result['vision'] = view_evidence(mug)
    result['limitations'] = ['Only one episode exhibits held lifts. No cross-seed PiPER-X grasp evidence.',
                             'Four conveyor traces contain no grasp. No successful placement, insertion or hang.',
                             'No-action terminations are unknown. Several retreats in one run are correlated.',
                             'Wrist resolutions are local optical sampling scales and cannot establish localization error.']
    (ROOT/'piper'/'segments.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')

if __name__ == '__main__':
    run()
