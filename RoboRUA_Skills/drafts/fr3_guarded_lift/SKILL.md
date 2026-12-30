---
name: fr3_guarded_lift
description: 按可见净空选择同一接近与试提高度，夹距合格才上提，停在抓点上方复观。
---

# FR3 自适应行程顶抓试提 · v2

按可见净空选择同一接近与试提高度，夹距合格才上提，停在抓点上方复观。

FR3 空爪，实测夹距 70–82 mm。确认目标静止、可见，接近通道及手指扫掠区无干涉。 仅适用刚性小件俯抓，预期夹距 12–75 mm。以全局和腕部同帧标定分别反投影，目标对应不唯一或偏差超过 5 mm 时重测。 技能内取帧检查相机有效性。抓点由调用方提供，接近期间不重新识别。仅在周围空间足够时采用短行程。

## 取参

用 `params = dict(pick=measured_tcp, yaw=closing_deg, rise=[0,0,dz])`。dz 允许 45–160 mm，同时决定接近点和终点。无遮挡低矮件可取 48 mm，路径有高障碍时提高净空或分段处理。

```python
sid = "fr3_guarded_lift"
check = robot.skills.check(sid, **params)
if check["ok"]:
    result = robot.skills.run(sid, **params)
    print(result["stage"], result["reason"], result["state"])
    robot.look("all")
else:
    print(check["reason"], check["recovery"])
```

检查 holding、闭合至试提的夹距变化及物体随动，三者符合再继续搬运。

## 失败恢复

按 completed 和实测 TCP 确定停止位置。空抓时确认可安全张爪再垂直退出，持物时先确认支撑与退路。 夹宽变化超过 3 mm、碰撞或 holding 异常时，复查双视角并更新相关记忆。
