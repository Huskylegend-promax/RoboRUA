"""Build the direct, tabletop-only translation and rotation program."""
from .slide_vision import FEATURE


def build(package, references, angle, point):
    code = """def run(ctx):
    ctx.sense(camera="external", save="tile", attempts=2,
              feature=FEATURE)
    ctx.goto(arm="arm", base="tile", offset=[0, 0, 0.043],
             options={"pitch": 90, "yaw": {"param": "yaw"}, "roll": 0, "path": "auto"})
    ctx.sense(camera="wrist", save="fine", prior="tile", attempts=2,
              feature=FEATURE)
    ctx.goto(arm="arm", base="fine", offset={"param": "grasp_offset"},
             options={"pitch": 90, "yaw": {"param": "yaw"}, "roll": 0, "path": "line"})
    ctx.gripper(arm="arm", opening="close", expected_mm=[16, 24])
    ctx.goto(arm="arm", base="goal", offset=[0, 0, 0],
             options={"pitch": 90, "yaw": {"param": "goal_yaw"}, "roll": 0, "path": "line"})
    ctx.gripper(arm="arm", opening="open", expected_mm=[76, 82])
    ctx.goto(arm="arm", base="goal", offset=[0, 0, 0.04],
             options={"pitch": 90, "yaw": {"param": "goal_yaw"}, "roll": 0, "path": "line"})
    ctx.sense(camera="wrist", attempts=2)
""".replace('FEATURE', repr(FEATURE))
    params = dict(grasp_offset=dict(type='vector3',min=[-.014,-.014,.0005],max=[.014,.014,.003],
                                   description='相对腕部顶面中心的世界系偏移，XY 沿柄轴 7–12 mm，Z 推荐 1.5 mm。'),
                  yaw=angle('初始闭指角，垂直于柄轴，度。',-180,360),
                  goal=point('按可见轮廓推算的释放 TCP，米。与闭指时等高。',.015,.018),
                  goal_yaw=angle('按有向轴角差推算的最终闭指角，度。',-180,360))
    package('fr3_visual_slide','FR3 双视角平面滑移对准',1,['push_T'],params,code,
            dict(grasp_offset=[.010121,-.006448,.0015],yaw=57.5,goal=[.33068,.022025,.0165],goal_yaw=135.25),
            '全局识别单个 T 形平件，悬停后用腕部修正中心，夹住细柄贴桌转向滑移，到位松爪并上撤。',
            ['仅适用于水平桌面、约 15 mm 高、60 × 80 mm 的刚性 T 形件，细柄宽约 20 mm。先核对轮廓、方向和落区。',
             '全局与腕部均要求唯一顶面，腕部搜索限于粗测点 25 mm 内。大角度、障碍物或需中继的路径单独规划。'],
            '腕部复测在执行阶段完成。检查已松爪、工件与目标的中心及有向轴重合，再按任务要求单独回零。',
            ['外部或腕部匹配失败时停止，重看占用与边缘，勿复用失效目标。',
             '若滑移中止，查 completed、夹距及实际姿态。保持桌面支撑，确认可以松爪后再撤回。'],
            """# 平面滑移证据

泛化性批次 20 轮、10 个独立布局。12 段沿直线路径转向，8 段曾使用中继。直达与中继分开记录。LOCAL_EPISODE_ID [30,36) 约 20 mm 夹距等高滑移，起止偏航 58.25° 和 133.25°。示例为同轮视觉重算参数。LOCAL_EPISODE_ID [22,29) 旋转幅度较大，历史使用中继点，独立直达路径需要预检。

同帧标定反投影可见顶面，中心沿柄轴偏移约 12 mm。相对历史闭爪前实测 TCP，外部与腕部的平面偏差中位数约 1.24 和 0.50 mm。视角遮挡、轮廓相似或相邻件会造成歧义，仅在确认身份后调用。""",
            """从外部 RGB-D 测出有向柄轴单位向量 u（从横翼向柄端）、灰色目标轮廓中心 c 及目标柄轴 v。传入
`params = dict(grasp_offset=[.012*u[0],.012*u[1],.0015], yaw=a, goal=[c[0]+.012*v[0],c[1]+.012*v[1],.0165], goal_yaw=a+turn)`。
a 为垂直于 u 的可达闭指角，turn 为从 u 到 v 的有向角差。核对沿途无干涉、夹持高度与释放高度一致。预检中的腕部定位会出现在 deferred。""",
            '加入外部顶面唯一性检查、悬停后腕部重定位、夹距门槛和等高转向。',references)
