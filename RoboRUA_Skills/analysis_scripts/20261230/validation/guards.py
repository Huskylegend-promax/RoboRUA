"""Exercise the real interpreter on public historical frames with injected failures."""
from copy import deepcopy

from study import BUNDLES, HERE, SAMPLE, bundle, save
from replay_vision import observed
from slide_vision import select_slide
from evolution.program import execute


def probe(kind, problem, initial, hover):
    skill = bundle(kind)
    params = deepcopy(skill['example_kwargs'])
    if kind == 'slide':
        params, _ = select_slide(initial)
    if problem == 'range':
        field = {'move':'clearance','lift':'rise','slide':'grasp_offset'}[kind]
        params[field][0] = .05
    if problem == 'missing':
        params.pop('yaw')
    state = deepcopy(initial['arms']['arm'])
    if problem == 'start':
        state['gripper_mm'] = 25
    motions = []

    def invoke(name,args,options):
        if name == 'state':
            return dict(arms={'arm':state})
        if name == 'frame':
            camera, = args
            if problem == 'wrist' and camera == 'wrist':
                raise ValueError('wrist unavailable')
            obs = hover if motions else initial
            return obs['cameras'][camera]
        if name == 'goto':
            if problem == 'blocked':
                return dict(ok=False,blocked=True,reason='path blocked')
            if not options['dry_run']:
                state['xyz'] = args[1]
                motions.append(name)
            return dict(ok=True)
        if name == 'gripper':
            motions.append(args[-1])
            state.update(holding=False, gripper_mm=0.04)
            return dict(ok=True)
        raise AssertionError(name)

    result = execute(skill,params,invoke,'fr3',check=problem=='check')
    stages = dict(start='preconditions',range='preconditions',missing='preconditions',
                  blocked='2.goto',wrist='3.sense',empty='5.gripper',check='checked')
    expected = {'empty':['goto','goto','close'],'wrist':['goto']}.get(problem,[])
    if (result['ok']!=(problem=='check') or result['stage']!=stages[problem] or motions!=expected):
        raise AssertionError((kind,problem,result['stage'],result['reason'],motions))
    if kind=='slide' and problem=='check' and result['deferred']!=['3.sense']:
        raise AssertionError('预检时腕部定位应延后')
    return dict(skill=skill['id'],test=problem,stage=result['stage'],reason=result['reason'],
                deferred=result['deferred'],motions=motions)


if __name__=='__main__':
    entry = next(e for e in SAMPLE['episodes'] if e['task']=='push_T' and e['index']==24)
    first,moves = observed(entry)
    rows = [probe(kind,case,first,moves[0]['after']) for kind in BUNDLES
            for case in ('range','missing','start','wrist','blocked','empty','check')]
    save(HERE/'guards.json',dict(source=entry['id'],checks=rows))
    print(len(rows),'interpreter checks passed')
