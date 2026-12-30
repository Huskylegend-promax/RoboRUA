---
name: fr3_tabletop_relocate
description: 已知抓点和空落区时，俯抓小件并以相同朝向高位横移、低位松爪、上撤复观。
---

# FR3 桌面小件移位

已知抓点和空落区时，俯抓小件并以相同朝向高位横移、低位松爪、上撤复观。

## 使用条件

- 仅用于 FR3 空爪、无遮挡的静止刚体。实测开度至少 70 mm，确认 holding 为假。
- 用相机标定与同一帧的深度确定目标。排除夹爪、底座和邻件干涉，核对指尖下方余量及上方通道。
- 落区为稳定、宽敞的平面，物体居中，移动过程中无需调整姿态。确认横移全程底部净空。
- 预期夹距 12–66 mm。抓点和释放点须处在同一工作平面附近，二者高度差建议不超过 15 mm。
- 技能连续执行，夹宽异常会中止。需要人工复核或易滑的大件优先使用分段试提。排除挂杆、投掷、套柱与接触插入。

## 取参和调用

对孤立平顶小件，用俯视轮廓的短边确定闭指方向。将同一抓取高度从源支撑面换算到目标支撑面。用 `params = dict(pick=measured_tcp, place=release_tcp, yaw=closing_axis_deg)`。两点都要按本轮观测测量。只有在抓点和落区均确认、允许连续执行时使用；腕部取帧提供观测统计，途中不重新识别目标。

```python
sid = "fr3_tabletop_relocate"
check = robot.skills.check(sid, **params)
if check["ok"]:
    result = robot.skills.run(sid, **params)
    print(result["ok"], result["stage"], result["state"], result["reason"])
    if result["ok"]:
        robot.look("all")
else:
    print(check["reason"], check["recovery"])
```

- 从抓点升高 100 mm，移至释放点上方 90 mm，直降、张开至至少 76 mm，竖直上撤 80 mm 后再取腕部帧。

## 异常处理

- 检查返回的 stage、completed、reason 和当前 robot.state()。执行中止时先看全局与腕部，必要时复核相关记忆。
- 空抓时在确认可安全张爪后原路上撤至无遮挡处，重新测量。若仍持物，保持夹持并核实退路，避免直接回零或重放。
- 释放后位置偏离时，确认物体已停稳和夹爪已空，再按新观测重新规划。

操作只读取公开相机和机器人状态。示例中的数值只说明格式，实际调用时重新计算。历史片段见 experience.md，发版前从桌面审核页查看本机验证。
