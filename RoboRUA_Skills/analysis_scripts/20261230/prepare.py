"""Build the three review candidates from the pinned action spans, without replaying historical code."""
from contextlib import closing
from pathlib import Path
import hashlib
import json
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2] / 'RoboRUA_sim'))
from evolution.skill_bundle import write_bundle, parse_program

DIGEST = '08d16bd0edf45de35d7b3aa7b3afe69fd63c655c4d371f9b8eb047739bfce466'
raw = (ROOT / 'scope.json').read_bytes()
if hashlib.sha256(raw).hexdigest() != DIGEST:
    raise ValueError('学习清单不符')
scope = json.loads(raw)
profiles = json.loads((ROOT / 'motion/profiles.json').read_text())
valid = {e['id']:e for e in scope['episodes'] if e['layout_sha256']}


def slides():
    refs = []
    with closing(sqlite3.connect(Path(scope['database']).as_uri()+'?mode=ro', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        for eid,e in valid.items():
            if e['task'] != 'push_T':
                continue
            moves = []
            for seq, payload in db.execute("SELECT seq,data FROM events WHERE episode=? AND kind='actions' ORDER BY seq", (eid,)):
                a = json.loads(payload)
                if a.get('parent') is None and not a['kwargs'].get('dry_run') and a['name'] in ('goto','gripper'):
                    moves.append(dict(a, seq=seq))
            if (not all(a['ok'] for a in moves) or len(moves) not in (6,7)
                    or moves[2]['args'][-1] != 'close' or moves[-2]['args'][-1] != 'open'
                    or not all(a['after']['arms']['arm']['holding'] for a in moves[2:-2])
                    or moves[-1]['after']['arms']['arm']['holding']):
                raise ValueError('滑移实动与初筛不符')
            refs.append(dict(episode=eid, span=[moves[0]['seq'],moves[-1]['seq']+1],
                             role='direct' if len(moves)==6 else 'via_required'))
    return refs


def point(desc, low, high):
    return dict(type='point', min=[-.8,-.8,low], max=[.8,.8,high], description=desc)


def angle(desc, low=-10, high=190):
    return dict(type='number', min=low, max=high, description=desc)


def vertical(desc, high):
    return dict(type='vector3', min=[0,0,.045], max=[0,0,high], description=desc)


def package(sid, name, version, tasks, params, code, example, description, limits, effect,
            recovery, experience, how, change, segments):
    path = ROOT / 'candidates' / sid
    sources = sorted({s['episode'] for s in segments})
    if not set(sources) <= valid.keys():
        raise ValueError('来源不在已核实的样本中')
    pre = ['FR3 空爪，实测夹距 70–82 mm。确认目标静止、可见，接近通道及手指扫掠区无干涉。']
    doc = f"""---
name: {sid}
description: {description}
---

# {name} · v{version}

{description}

{pre[0]} {' '.join(limits)}

## 取参

{how}

```python
sid = "{sid}"
check = robot.skills.check(sid, **params)
if check["ok"]:
    result = robot.skills.run(sid, **params)
    print(result["stage"], result["reason"], result["state"])
    robot.look("all")
else:
    print(check["reason"], check["recovery"])
```

{effect}

## 失败恢复

{' '.join(recovery)}
"""
    changelog = f'# 迭代记录\n\n## v{version} · 2026-12-30\n\n{change}\n\n来源批次「泛化性」b791d419，重新进行独立仿真验证。\n'
    skill = dict(id=sid,name=name,version=version,description=description,robots=['fr3'],tasks=tasks,
                 parameters=params,dependencies=[],requires={},preconditions=pre,limits=limits,
                 effects=[effect],recovery=recovery,perception=['external','wrist'],start_width_mm={'arm':[70,82]},
                 outputs=['state.arms.arm','observations','completed','stage','reason'],
                 program=parse_program(code),source_code=code,example_kwargs=example,
                 example=f'# 参数仅示范格式，运行前按当轮 RGB-D 观测重算。\nresult = robot.skills.run("{sid}", **{example!r})',
                 sources=sources,skill_md=doc,experience=experience+'\n\n动作编号按 actions 的 0 基半开区间。详见 sources.json。\n',
                 changelog=changelog)
    write_bundle(skill,path)
    provenance = dict(sources=sources, examples=[], segments=segments, scope_sha256=DIGEST,
                      batch_id=scope['batch_id'],batch_name=scope['batch_name'])
    (path/'sources.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    print(sid, len(sources), '轮', len(segments), '段')


def tabletop(kind):
    lift = kind == 'lift'
    sid = 'fr3_guarded_lift' if lift else 'fr3_tabletop_relocate'
    params = dict(pick=point('本轮实测的指尖夹持中心，世界 XYZ，米。', .014,.20 if lift else .065),
                  yaw=angle('俯视抓取时闭指轴方向，世界坐标系，度。'))
    dz = 'rise' if lift else 'clearance'
    params[dz] = vertical('目标上方的垂直偏移 [0,0,dz]，米。先量通道余量。', .16 if lift else .15)
    upper = 75 if lift else 66
    code = """def run(ctx):
    ctx.sense(camera="external", attempts=2)
    ctx.goto(arm="arm", base="pick", offset={"param": "DZ"},
             options={"pitch": 90, "yaw": {"param": "yaw"}, "roll": 0, "path": "auto"})
    ctx.sense(camera="wrist", attempts=2)
    ctx.goto(arm="arm", base="pick", offset=[0, 0, 0],
             options={"pitch": 90, "yaw": {"param": "yaw"}, "roll": 0, "path": "line"})
    ctx.gripper(arm="arm", opening="close", expected_mm=[12, UPPER])
    ctx.goto(arm="arm", base="pick", offset={"param": "DZ"},
             options={"pitch": 90, "yaw": {"param": "yaw"}, "roll": 0, "path": "line"})
""".replace('DZ',dz).replace('UPPER',str(upper))
    if not lift:
        params.update(place=point('实测释放 TCP，世界 XYZ，米。', .014,.075),
                      place_yaw=angle('落点闭指方向，度。同向搬运传入 yaw。'))
        code += """    ctx.goto(arm="arm", base="place", offset={"param": "clearance"},
             options={"pitch": 90, "yaw": {"param": "place_yaw"}, "roll": 0, "path": "line"})
    ctx.goto(arm="arm", base="place", offset=[0, 0, 0],
             options={"pitch": 90, "yaw": {"param": "place_yaw"}, "roll": 0, "path": "line"})
    ctx.gripper(arm="arm", opening="open", expected_mm=[76, 82])
    ctx.goto(arm="arm", base="place", offset={"param": "clearance"},
             options={"pitch": 90, "yaw": {"param": "place_yaw"}, "roll": 0, "path": "line"})
"""
    code += '    ctx.sense(camera="wrist", attempts=2)\n'
    tasks = ['sweep_blocks','arrange_largest_number','sort_nesting_dolls_by_size','play_stacking_toy',
             'classify_objects','organize_table','pack_objects_into_box']
    if lift:
        tasks += ['fill_pen_holder','hang_mugs','make_kong','put_bottles_into_dustbin','store_laptop_and_headphones']
    limits = [f'仅适用刚性小件俯抓，预期夹距 12–{upper} mm。以全局和腕部同帧标定分别反投影，目标对应不唯一或偏差超过 5 mm 时重测。',
              '技能内取帧检查相机有效性。抓点由调用方提供，接近期间不重新识别。仅在周围空间足够时采用短行程。']
    recovery = ['按 completed 和实测 TCP 确定停止位置。空抓时确认可安全张爪再垂直退出，持物时先确认支撑与退路。',
                '夹宽变化超过 3 mm、碰撞或 holding 异常时，复查双视角并更新相关记忆。']
    risks = [r for r in profiles['risk']['references'] if valid[r['episode']]['task']=='sweep_blocks']
    if lift:
        package(sid, 'FR3 自适应行程顶抓试提', 2, tasks, params, code,
                dict(pick=[.401775,-.148152,.0153],yaw=90,rise=[0,0,.048]),
                '按可见净空选择同一接近与试提高度，夹距合格才上提，停在抓点上方复观。', limits,
                '检查 holding、闭合至试提的夹距变化及物体随动，三者符合再继续搬运。',recovery,
                """# 抓提证据

本批 137 段正向俯抓来自 22 个布局。接近不超过 70 mm 的 83 段覆盖扫块和数字排序的 14 个布局，等权布局中位接近及上提分别为 47.745 和 47.548 mm。对无遮挡低矮件采用约 48 mm。

扫块 LOCAL_EPISODE_ID [52,57) 在夹取前半开。此技能保留空爪全开条件，要求两侧无邻件。LOCAL_EPISODE_ID [41,46) 试提时仍报告持物但夹宽明显改变。单次宽度检查不足以确认稳定。""",
                '用 `params = dict(pick=measured_tcp, yaw=closing_deg, rise=[0,0,dz])`。dz 允许 45–160 mm，同时决定接近点和终点。无遮挡低矮件可取 48 mm，路径有高障碍时提高净空或分段处理。',
                '沿用 v1 的 pick、yaw、rise 参数。原 95 mm 固定接近点改由 rise 同时控制，最小上提量从 60 降至 45 mm。',profiles['top']['references']+risks)
    else:
        limits += ['起止支撑面近等高，抓放高度差建议不超过 15 mm，转角建议不超过 43°。仅限持物稳定、已核实横移通道的连续搬运。易滑物先用分段试提。']
        package(sid, 'FR3 可转向桌面小件移位', 2, tasks, params, code,
                dict(pick=[.343,.271,.0147],yaw=95,place=[.396,.126,.0217],place_yaw=90,clearance=[0,0,.07]),
                '从视觉抓点俯抓，在横移中调整闭指方向，按所选净空直降释放并上撤。',limits,
                '完成后核对夹爪已空、源位腾空、落点及物体朝向。夹宽和运动返回值无法单独确认落物效果。',recovery,
                """# 搬运证据

数字排序与套娃的 16 段近等高搬运来自 5 个布局。11 段转角至少 3°，其中位转角 21°，均来自数字排序。LOCAL_EPISODE_ID [19,28) 闭指角 95° 转 90°，释放点高 6.85 mm。LOCAL_EPISODE_ID [37,48) 保持 90° 搬过较高障碍，上提约 147 mm。

扫块的短程抓提支持低净空接近。其高放轨迹不用于估计低放高度。LOCAL_EPISODE_ID [41,46) 试提夹宽突变，遇到松动物体应先分段确认。""",
                '用 `params = dict(pick=measured_tcp, place=release_tcp, yaw=closing_deg, place_yaw=release_deg, clearance=[0,0,dz])`。按物体底面和扫掠包络计算净空，dz 允许 45–150 mm。空旷低矮件可从 48 mm 起，目标点按支撑面高差和松爪余量换算。两端同向时两角填相同值。',
                'v2 新增必填 place_yaw 和 clearance。v1 调用迁移时同向传 place_yaw=yaw，并按实测通路填写 clearance。四段垂直行程共用该偏移。',profiles['move']['references']+profiles['short']['references']+risks)


if __name__ == '__main__':
    for kind in sys.argv[1:]:
        if kind in ('lift','move'):
            tabletop(kind)
        elif kind == 'slide':
            from validation.build_slide import build
            build(package, slides(), angle, point)
        else:
            raise ValueError(kind)
