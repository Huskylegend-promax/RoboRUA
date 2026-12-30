---
name: piper_right_closeup
description: 由头部 RGB-D 确认静态目标，右臂停到观察点上方 50 mm，获取腕部帧，再直降至观察点复观。
---

# PiPER-X 右腕分段近观

由头部 RGB-D 确认静态目标，右臂停到观察点上方 50 mm，获取腕部帧，再直降至观察点复观。

## 使用条件

- 右爪空闲且开度至少 70 mm，左臂静止并远离右臂路径。
- 目标静止且位于右侧工作区。观察点在目标上方约 80–100 mm，检查接近线、相机与夹指的扫掠空间。
- 末段保持俯仰 80°、偏航 −90°、滚转 180°。不改变夹爪开度。
- 头部定位由调用方完成，腕部仅检查标定与有效帧。多解和运动目标须重新分配观察点。

## 取参和调用

从头部 RGB-D 分离目标，用其可见轮廓中心 (x,y) 与最高表面 top_z 设置 `params = dict(stop=[x,y,top_z+0.09])`。若手指或相机与邻物有干涉，改用更高的观察点。到位后重新调用 `robot.to_world("right_wrist", (u,v))` 测量可见功能点。整幅图的中位采样尺度和目标处的尺度可能不同。

```python
sid = "piper_right_closeup"
check = robot.skills.check(sid, **params)
if check["ok"]:
    result = robot.skills.run(sid, **params)
    print(result["ok"], result["stage"], result["state"], result["reason"])
    if result["ok"]:
        print(result["observations"])
        robot.look("right_wrist")
else:
    print(check["reason"], check["recovery"])
```

- 保持左臂静止，右臂先到观察点上方 50 mm 再直降，返回头部及两次右腕 RGB-D 的有效性与采样尺度。

## 异常处理

- 不能到位时读取双臂 TCP 和 holding，重看头部及右腕。受阻后按实际位姿检查退路，禁止原路反复前推。
- 腕部遮挡或相关记忆转为 needs_review 时，重新观测可见边缘并更新记忆，目标无法确认时停止下探。

操作只读取公开相机和机器人状态。示例中的数值只说明格式，实际调用时重新计算。历史片段见 experience.md，发版前从桌面审核页查看本机验证。
