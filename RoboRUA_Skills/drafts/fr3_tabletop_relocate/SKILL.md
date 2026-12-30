---
name: fr3_tabletop_relocate
description: 从视觉抓点俯抓，在横移中调整闭指方向，按所选净空直降释放并上撤。
---

# FR3 可转向桌面小件移位 · v2

从视觉抓点俯抓，在横移中调整闭指方向，按所选净空直降释放并上撤。

FR3 空爪，实测夹距 70–82 mm。确认目标静止、可见，接近通道及手指扫掠区无干涉。 仅适用刚性小件俯抓，预期夹距 12–66 mm。以全局和腕部同帧标定分别反投影，目标对应不唯一或偏差超过 5 mm 时重测。 技能内取帧检查相机有效性。抓点由调用方提供，接近期间不重新识别。仅在周围空间足够时采用短行程。 起止支撑面近等高，抓放高度差建议不超过 15 mm，转角建议不超过 43°。仅限持物稳定、已核实横移通道的连续搬运。易滑物先用分段试提。

## 取参

用 `params = dict(pick=measured_tcp, place=release_tcp, yaw=closing_deg, place_yaw=release_deg, clearance=[0,0,dz])`。按物体底面和扫掠包络计算净空，dz 允许 45–150 mm。空旷低矮件可从 48 mm 起，目标点按支撑面高差和松爪余量换算。两端同向时两角填相同值。

```python
sid = "fr3_tabletop_relocate"
check = robot.skills.check(sid, **params)
if check["ok"]:
    result = robot.skills.run(sid, **params)
    print(result["stage"], result["reason"], result["state"])
    robot.look("all")
else:
    print(check["reason"], check["recovery"])
```

完成后核对夹爪已空、源位腾空、落点及物体朝向。夹宽和运动返回值无法单独确认落物效果。

## 失败恢复

按 completed 和实测 TCP 确定停止位置。空抓时确认可安全张爪再垂直退出，持物时先确认支撑与退路。 夹宽变化超过 3 mm、碰撞或 holding 异常时，复查双视角并更新相关记忆。
