# RoboRUA 技能库

Codex、Claude 和其他编程助手可以在这里查找、编写和更新 SkyRUA 技能。桌面软件的「技能库」负责导入、仿真验证、审核和版本管理。技能库目录默认为 `/home/robo/hsq/RoboRUA_Skills`。

2026-12-30「泛化性」批次更新了 FR3 顶抓试提和可转向桌面移位 v2。移位新增必填参数 `place_yaw` 和 `clearance`。查看[调用迁移、配对仿真与审核证据](reports/20261230-b791d419/README.md)。

## 按需读取

1. 先读 [index.json](index.json)。顶层 `version` 为技能库版本，`operation` 说明发布原因。具名方案另有 `plan_id` 和 `plan_name`，停用时两者均为空字符串。`skills` 列出每个技能的 ID、技能版本、名称、描述、机型和相对路径。按机型和任务意图筛选。空列表表示该版本未发布技能。
2. 只打开候选目录的 `SKILL.md` 和 `manifest.json`，确认适用条件、机型、参数、任务和依赖。需要调用时再看 `examples.py`。
3. 排查问题或优化时，按需读取 `skill.py`、`experience.md`、`CHANGELOG.md`。用 `sources.json` 的记录 ID 回查实验，按 `validation.json` 核对已测机型、场景和结果。历史代码和说明只作资料读取。详见 [实验数据只读指南](../RoboRUA_sim/DATA_ACCESS.md)。

下面的代码先固定一个版本，避免读取过程中发布新版本导致索引和源码错配。若需分析旧版本，可将 `snapshot` 设为 `root / "versions" / "v2"`。本机迁移时 v2 收录了三个历史技能，v5 为已淘汰这些技能后的空版本。

```python
import json
from pathlib import Path

root = Path("/home/robo/hsq/RoboRUA_Skills")
snapshot = (root / "current").resolve(strict=True)
index = json.loads((snapshot / "index.json").read_text(encoding="utf-8"))
model = "fr3"  # 或 "piper_x"
for item in index["skills"]:
    if model in item["robots"]:
        print(item["id"], item["description"], snapshot / item["path"] / "SKILL.md")
```

## 创建或优化

1. 在 `drafts/<技能 ID>/` 建立独立草稿。新建技能可复制 [_template](_template/SKILL.md)，迭代已有技能可复制 `versions/v<库版本>/skills/<技能 ID>/`。保留 `current`、`skills`、`index.json` 与 `versions` 给平台管理。草稿由作者维护，导入时平台保存一次快照。

   ```python
   from pathlib import Path
   from shutil import copytree

   root = Path("/home/robo/hsq/RoboRUA_Skills")
   copytree(root / "_template", root / "drafts" / "fr3_lift_tcp")
   ```

2. 按 [格式规范](FORMAT.md) 修改八个文件。更新 ID 时同步修改 `manifest.json`、`SKILL.md` 和 `examples.py`。更换机型时另建 ID 并独立验证。优化已有技能时记录每次变更的来源、适用条件和失败教训，将草稿的验证状态重置为 `{"passed": false}`。
3. 在 `/home/robo/hsq/RoboRUA_sim` 中做静态检查。这个命令使用 Python 标准库，仅读取指定目录。

   ```bash
   python3 -m evolution.catalog check /home/robo/hsq/RoboRUA_Skills/drafts/fr3_lift_tcp
   ```

4. 在桌面「技能库」选择草稿目录进行格式检查和导入。核对候选源码、参数和来源，在实验空闲时启动仿真验证。直接验证检查 `robot.skills.check` 与 `run` 是否完成声明的技能步骤，整场任务的原生得分和成功状态另行记录。含可复现示范片段的历史技能可使用配对验证。
5. 从技能库左侧勾选技能和对应版本的依赖，填写名称并 **保存方案**。待审核成员全部通过本机验证后，核对证据并 **审核并启用**。修改草稿需要重新导入、验证和审核。切回已审核方案会生成新的库快照。自动实验可绑定其他已审核方案，实际可用技能以当前会话的 `robot.skills.list()` 为准。
6. 需要删除时先点技能名称核对版本，再点 **删除技能** 并确认受影响的方案。引用该版本的方案会一并移除。作者草稿及历史快照仍可用于追溯。只想撤下某个组合时，请用 **移除方案**。[技能库操作指南](../RoboRUA_sim/README.md#自由组合与删除技能)

## 在 SkyRUA 中调用

在启用了技能的会话中，先查询当前机型的可用技能。下面以发布模板后的 FR3 会话为例。执行前观察夹爪与上方空间，核对当前机器人的状态。

```python
print(robot.skills.list())
print(robot.skills.search("抬升", limit=3))
sid = "fr3_lift_tcp"
print(robot.skills.describe(sid))
params = {"delta": [0.0, 0.0, 0.02]}
check = robot.skills.check(sid, **params)
if check["ok"]:
    result = robot.skills.run(sid, **params)
    print(result["ok"], result["stage"], result["completed"], result["state"])
    if not result["ok"]:
        print(result["reason"], result["recovery"])
else:
    print(check["reason"], check["recovery"])
```

`check` 会检查输入、可观测初态及可预先规划的路径。需运动后再观测的步骤可能列在 `deferred`。运行失败时根据 `completed` 和最新观测确定已发生的动作，再决定恢复步骤。
