---
name: piper_x_transfer_27eae95906
description: "fr3 迁移至 piper_x 的外部观察 → 下探 → 收拢夹爪 → 下探 → 腕部观察。left 相对移动 59.0–66.0 mm，夹爪宽度变化 -45.0 至 -37.0 mm"
---

# 外部观察 → 下探 → 收拢夹爪 → 下探 → 腕部观察

fr3 迁移至 piper_x 的外部观察 → 下探 → 收拢夹爪 → 下探 → 腕部观察。left 相对移动 59.0–66.0 mm，夹爪宽度变化 -45.0 至 -37.0 mm

## 适用条件

机型 piper_x，来源任务 fasten_screws, insert_key。

- piper_x 使用 left，夹爪空闲，路径可达
- left 初始开度 93.7–100.0 mm
- 输入范围来自演示，仅适用于相同参考系与可达区域。
- 发生碰撞或路径受阻后需要重新规划。

## 使用方法

根据 manifest.json 检查输入范围。先用 robot.skills.check 检查相同参数，通过后运行示例。

```python
result = robot.skills.run('piper_x_transfer_27eae95906', **{'delta_2': [0.0, 0.0, -0.039], 'opening_3': 0.55, 'delta_4': [0.0, 0.0, -0.02]})
```

## 失败恢复

- 停止后读取 robot.state()，对照已完成阶段，重新观察并从第一个未完成动作继续。
- 目标遮挡或相机深度无效时调整视角，重新测量目标。
