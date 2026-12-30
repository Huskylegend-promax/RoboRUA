---
name: fr3_lift_tcp
description: "FR3 观察外部相机后，沿世界坐标系 Z 正方向将末端抬高 1 至 3 厘米。适用于上方留有余量的空夹爪。"
---

# FR3 小幅抬升

用于抓取前调整末端高度。技能发起一次 RGB-D 观测，再从当前 TCP 沿世界 Z 轴直线上移。它不会判断上方是否有障碍。

## 适用条件

- 在 `general_pickup` 中验证。使用 Franka FR3，夹爪空闲，相机 `external` 可用，末端上方有足够空隙。
- `delta` 的单位是米。X、Y 必须为零，Z 范围为 0.01 至 0.03。

## 使用方法

审核发布后，在启用该版本的 SkyRUA 会话中调用。执行前观察环境并检查路径。

```python
params = {"delta": [0.0, 0.0, 0.02]}
plan = robot.skills.check("fr3_lift_tcp", **params)
if plan["ok"]:
    result = robot.skills.run("fr3_lift_tcp", **params)
    print(result["ok"], result["completed"], result["state"])
```

## 失败恢复

检查返回值中的 `stage`、`reason` 和 `completed`。相机异常时重新获取图像。规划失败时核对当前 TCP 与上方空间，必要时在允许范围内减小抬升量。已经发生移动时，重新读取 `robot.state()` 并按剩余位移规划。
