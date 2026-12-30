"""CPU-only FR3 kinematics for explicitly scoped historical observations.

Pass the frozen database as the only argument. The fixed IDs are mandatory.
No simulator, driver, network, live database, object poses or historical code.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
ROOT = Path(__file__).resolve().parent.parent
BASE = Path("/home/robo/hsq")
sys.path[:0] = [str(ROOT), str(BASE / "SkyRUA"), str(BASE / "RoboRUA_sim")]

sys.path.insert(0, str(ROOT / "validation"))
from compare import candidate, check_plan, cell
from vision import select
from evolution.program import execute
from skyrua.real.host import NotPlanned, RealHost, swing_curve
from skyrua.real.frames import from_rpy, tcp_pose
from skyrua.real.franka import planner
from skyrua.real.franka.arm import Fr3, READY_Q
from skyrua.geometry import angle_between

TASKS = {'sweep_blocks', 'play_stacking_toy'}


def frozen():
    uri = Path(sys.argv[1]).resolve().as_uri() + "?mode=ro"
    check_plan()
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        for e in json.loads((ROOT / "scope.json").read_text())["included"]:
            if e['robot'] != 'fr3' or e['task'] not in TASKS:
                continue
            state, base, speed, ended = db.execute("""
                SELECT json_extract(meta,'$.initial_observation'),
                       json_extract(meta,'$.model.arms.arm.t_world_base'),
                       json_extract(meta,'$.speed_m_s'), ended FROM episodes WHERE id=?
            """, (e['id'],)).fetchone()
            if ended != e['ended']:
                raise ValueError('记录结束时间变化')
            yield e, json.loads(state), json.loads(base), speed


class LocalPlanner:
    """Same host routing and FR3 planner as sky_motion.plan, no service/driver."""
    check_arm = RealHost.check_arm
    arm_names = ('arm',)

    def __init__(self, state, base, speed):
        self.arm = Fr3(base)
        self.initial = state
        self.arms = state["arms"]
        self.speed_m_s = speed
        self.asked = {"arm": from_rpy(self.arms["arm"]["rpy_deg"])}
        self.home = np.radians(self.arms["arm"]["joints_deg"])
        assert np.max(np.abs(self.home - READY_Q)) < 1.e-4
        assert np.linalg.norm(self.arm.tcp(self.home)[:3, 3] - self.arms["arm"]["xyz"]) < 1.e-5
        self.cache = {}

    def _plan(self, specs, dry_run):
        assert dry_run
        command = specs["arm"]
        target = tcp_pose(command)
        key = (self.q.tobytes(), target.tobytes(), command["motion"])
        if key not in self.cache:
            try:
                if command["motion"] == "line":
                    path = planner.plan_line(self.arm, self.q, target, self.speed_m_s)
                else:
                    goal = planner.goal_of(self.arm, target, self.q)
                    path = planner.plan_joints(self.arm, self.q, goal, self.speed_m_s)
                route = [self.arm.tcp(j)[:3, 3].tolist() for j in path.q]
                self.cache[key] = {"arms": {"arm": {"xyz": route}}, "path": path}
            except planner.Refusal as exc:
                self.cache[key] = str(exc)
        answer = self.cache[key]
        if isinstance(answer, str):
            raise NotPlanned(answer)
        return answer

    def reach(self, start, xyz, opts):
        self.q = start
        move = RealHost._asked(self, "arm", xyz, **opts)
        info = {"target": xyz, "path": opts["path"], "yaw": opts["yaw"]}
        try:
            result = RealHost._route(self, move, dry_run=True)
        except NotPlanned as exc:
            return dict(info, ok=False, reason=str(exc)), None
        planned = result["path"]
        end = planned.q[-1]
        actual = self.arm.tcp(end)
        desired = tcp_pose(move.spec)
        off, dip = swing_curve(result["arms"]["arm"]["xyz"])
        info.update(ok=True, route=planned.kind, waypoints=len(planned.q),
                    seconds=round(planned.duration_s, 4),
                    position_mm=round(float(np.linalg.norm(actual[:3,3]-desired[:3,3])*1000), 5),
                    orientation_deg=round(float(np.degrees(angle_between(actual[:3,:3], desired[:3,:3]))), 5),
                    off_mm=round(off*1000,4), dip_mm=round(dip*1000,4),
                    end_joints_deg=np.degrees(end).round(5).tolist())
        return info, end

    def check(self, skill, params):
        def call(name, args, options):
            if name == "state":
                return self.initial
            if name == "frame":
                return self.initial["cameras"][args[0]]
            assert name == "goto" and options.pop("dry_run")
            return self.reach(self.home, args[1], options)[0]
        checked = execute(skill, params, call, "fr3", check=True)
        return {k: checked[k] for k in ("ok", "stage", "reason", "deferred")}

    def sequential(self, skill, params):
        q = self.home
        records = []
        for step in skill['program']:
            if step['op'] != 'goto':
                continue
            offset = step['offset']
            if isinstance(offset, dict):
                offset = params[offset['param']]
            target = (np.asarray(params[step['base']]) + offset).tolist()
            options = {key: params[value['param']] if isinstance(value, dict) else value
                       for key, value in step['options'].items()}
            leg, q = self.reach(q, target, options)
            records.append(leg)
            if q is None:
                break
        return records


def evaluate():
    rows = []
    for e, obs, base, speed in frozen():
        planner_model = LocalPlanner(obs, base, speed)
        for kind in ['lift', 'move']:
            skill, _ = candidate(kind)
            params, detail = select(kind, obs)
            for mode in ('baseline', 'skill'):
                compile(cell(kind, mode, skill['id'], params), '<skyrua>', 'exec')
            check = planner_model.check(skill, params)
            steps = planner_model.sequential(skill, params)
            rows.append(dict(episode=e['id'], task=e['task'], seed=e['seed'], kind=kind,
                             params=params, perception=detail, check=check, steps=steps,
                             planned_s=sum(r.get('seconds', 0) for r in steps),
                             passed=check['ok'] and all(r['ok'] for r in steps)))
    print(len(rows), 'plans,', sum(r['passed'] for r in rows), 'feasible')
    print('max TCP IK residual (mm)', max(r['position_mm'] for row in rows for r in row['steps'] if r['ok']))
    (ROOT / 'fr3/preflight.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    evaluate()
