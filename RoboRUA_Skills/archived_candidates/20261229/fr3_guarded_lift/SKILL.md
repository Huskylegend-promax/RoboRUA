---
name: fr3_guarded_lift
description: 对已测得抓点的静止刚体，从上方接近、直降并按实测夹宽筛除空抓，竖直试提后等待持物确认。
---

# FR3 顶抓与试提

对已测得抓点的静止刚体，从上方接近、直降并按实测夹宽筛除空抓，竖直试提后等待持物确认。

## 使用条件

- 仅用于 FR3 空爪、无遮挡的静止刚体。实测开度至少 70 mm，确认 holding 为假。
- 用相机标定与同一帧的深度确定目标。排除夹爪、底座和邻件干涉，核对指尖下方余量及上方通道。
- 预期夹紧宽度 12–75 mm，俯仰 90°。仅限上方进出，斜抓、柔性物和动态目标另行规划。
- 调用方负责目标身份与几何定位。进入技能后取帧检查有效性，不能在途中改抓点。

## 取参和调用

用全局帧测粗中心，以腕部同一物体的表面边界修正。若两者对应不唯一或偏差超过 5 mm，先换视角。输入示意为 `params = dict(pick=measured_tcp, yaw=closing_axis_deg, rise=[0,0,0.10])`。夹持高度要结合目标厚度确定。试提后只有 holding 为真且腕部看到物体随动才可搬运。

```python
sid = "fr3_guarded_lift"
check = robot.skills.check(sid, **params)
if check["ok"]:
    result = robot.skills.run(sid, **params)
    print(result["ok"], result["stage"], result["state"], result["reason"])
    if result["ok"]:
        print(result["state"]["arms"]["arm"]["holding"])
        robot.look("all")
else:
    print(check["reason"], check["recovery"])
```

- 夹宽在范围内后向上试提，停留于抓点上方指定高度，携带同一轮腕部观测统计。

## 异常处理

- 检查返回的 stage、completed、reason 和当前 robot.state()。执行中止时先看全局与腕部，必要时复核相关记忆。
- 空抓时在确认可安全张爪后原路上撤至无遮挡处，重新测量。若仍持物，保持夹持并核实退路，避免直接回零或重放。

操作只读取公开相机和机器人状态。示例中的数值只说明格式，实际调用时重新计算。历史片段见 experience.md，发版前从桌面审核页查看本机验证。
