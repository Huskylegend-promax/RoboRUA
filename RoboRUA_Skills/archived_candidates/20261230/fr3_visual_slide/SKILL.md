---
name: fr3_visual_slide
description: 全局识别单个 T 形平件，悬停后用腕部修正中心，夹住细柄贴桌转向滑移，到位松爪并上撤。
---

# FR3 双视角平面滑移对准 · v1

全局识别单个 T 形平件，悬停后用腕部修正中心，夹住细柄贴桌转向滑移，到位松爪并上撤。

FR3 空爪，实测夹距 70–82 mm。确认目标静止、可见，接近通道及手指扫掠区无干涉。 仅适用于水平桌面、约 15 mm 高、60 × 80 mm 的刚性 T 形件，细柄宽约 20 mm。先核对轮廓、方向和落区。 全局与腕部均要求唯一顶面，腕部搜索限于粗测点 25 mm 内。大角度、障碍物或需中继的路径单独规划。

## 取参

从外部 RGB-D 测出有向柄轴单位向量 u（从横翼向柄端）、灰色目标轮廓中心 c 及目标柄轴 v。传入
`params = dict(grasp_offset=[.012*u[0],.012*u[1],.0015], yaw=a, goal=[c[0]+.012*v[0],c[1]+.012*v[1],.0165], goal_yaw=a+turn)`。
a 为垂直于 u 的可达闭指角，turn 为从 u 到 v 的有向角差。核对沿途无干涉、夹持高度与释放高度一致。预检中的腕部定位会出现在 deferred。

```python
sid = "fr3_visual_slide"
check = robot.skills.check(sid, **params)
if check["ok"]:
    result = robot.skills.run(sid, **params)
    print(result["stage"], result["reason"], result["state"])
    robot.look("all")
else:
    print(check["reason"], check["recovery"])
```

腕部复测在执行阶段完成。检查已松爪、工件与目标的中心及有向轴重合，再按任务要求单独回零。

## 失败恢复

外部或腕部匹配失败时停止，重看占用与边缘，勿复用失效目标。 若滑移中止，查 completed、夹距及实际姿态。保持桌面支撑，确认可以松爪后再撤回。
