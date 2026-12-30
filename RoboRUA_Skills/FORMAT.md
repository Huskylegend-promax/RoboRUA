# RoboRUA 技能包规范 v1

每项技能使用一个独立目录。八个文件均采用 UTF-8，文件名区分大小写。技能目录本身及文件需要是普通目录和普通文件，禁止符号链接。单个文件上限为 128 KiB，`sources.json` 和 `validation.json` 各允许 2 MiB。JSON 顶层为对象，键唯一，数值有限。

| 文件 | 内容 |
| --- | --- |
| [SKILL.md](_template/SKILL.md) | 建议以 `name` 和 `description` 开头，正文说明功能、适用条件、操作、失败恢复。 |
| [manifest.json](_template/manifest.json) | 机型、任务、参数约束、依赖、前置条件和效果。 |
| [skill.py](_template/skill.py) | 一个 `def run(ctx)` 函数，按顺序声明受控动作。 |
| [examples.py](_template/examples.py) | 使用字面量参数调用本技能的示例。也是直接验证的默认输入。 |
| [experience.md](_template/experience.md) | 记录成功和失败的初态、参数、观测、原因、补救操作及证据 ID。缺少实测时注明待验证。 |
| [sources.json](_template/sources.json) | 来源实验记录 ID 及可选的历史示范片段。 |
| [validation.json](_template/validation.json) | 草稿声明待验证。已发布的版本由平台写入本机仿真报告。 |
| [CHANGELOG.md](_template/CHANGELOG.md) | 按技能版本记录动机、变更、兼容性和复验范围。 |

## manifest.json

以下是必填字段，完整示例见 [模板](_template/manifest.json)。

| 字段 | 约束 |
| --- | --- |
| `format_version`、`version` | 格式版本固定为整数 1，技能版本为正整数。技能版本和库版本独立。同一 ID 绑定一种机型。平台在导入和发布时对照全部历史版本，沿用大于已发布最高版本的声明值，否则分配下一个版本号。回退只恢复当时的快照。 |
| `id`、`name`、`description` | ID 匹配 `[a-zA-Z][a-zA-Z0-9_-]{0,95}`。名称与描述为非空字符串。描述应说明触发条件和效果，便于检索。 |
| `robots`、`tasks` | 机型数组为 `["fr3"]` 或 `["piper_x"]`。任务数组须包含至少一个 [场景清单](../RoboRUA_sim/scene_manifest.json) 中的 ID，区分大小写。 |
| `parameters` | 参数名到类型约束的对象，名称规则同技能 ID。无参数用 `{}`。最多 96 项，全部在动作中使用且调用时全部显式传入。 |
| `dependencies` | 通过 `ctx.skill` 调用的技能 ID 列表。依赖已发布且机型相同，禁止重复、循环和超过四层的调用。 |
| `preconditions`、`limits`、`effects`、`recovery` | 字符串数组。分别说明初态、限制、预期效果和失败恢复。文字条件由操作者对照观测确认，数值约束由运行时检查。 |
| `perception` | 本机型相机名称列表，包含所有 `ctx.sense` 使用的相机。无相机时用 `[]`。 |

可选字段包括 `start_width_mm`（臂名到初始夹爪宽度闭区间，单位毫米，介于 0 和 105）、`failure_modes`、`outputs`、`operations`（字符串列表）、`objects`（观测特征列表）和 `transfer_from`（来源技能 ID）。`requires` 保存依赖程序指纹，新草稿可填 `{}`，导入时由平台按当前库重新绑定。修改依赖后需重新验证组合技能。

每个参数指定 `type`，可用 `description` 说明含义、单位与参考系。

| 类型 | 约束 |
| --- | --- |
| `number` | `min` 和 `max` 为闭区间端点，位于 −360 至 360，另受具体动作限制。 |
| `vector3` | `min` 和 `max` 为三维数组，逐轴取值介于 −0.75 和 0.75 米，适用于偏移量。 |
| `point` | 运行时从允许的观测测得的世界 XYZ 点，每轴在 −2 至 2 米内，边界框对角线至少 2 毫米，无默认值。 |
| `choice` | `choices` 包含 1 至 32 个布尔值或不超过 80 字符的字符串，可透传给依赖技能。 |

## 受控 Python 动作

平台只解析 `skill.py` 的语法树，将合法调用转换为动作序列，交给 SkyRUA 解释执行。入口为无装饰器、无类型注解、无默认参数的 `def run(ctx):`。函数内按顺序写 1 至 48 次 `ctx` 方法调用，序列化后的动作上限为 65,536 字符。使用具名参数，值为有限数字、字符串、布尔值、列表或字符串键字典。通过 `{"param": "参数名"}` 引用输入。可以加注释。

解释器只提供下列动作。禁止模块导入、任意函数或属性访问、循环、动态求值、文件读写、网络和仿真内部物体真值访问。感知使用公开 RGB-D 和机械臂观测。不要直接导入或运行外部技能目录中的 Python 文件。

| 动作 | 语义 |
| --- | --- |
| `ctx.goto(arm="arm", base="tcp", offset={"param":"delta"}, options={"path":"line"})` | 从当前 TCP、技能开始时的 `origin`、`point` 参数名或已定位的视觉标记出发，加世界坐标系 XYZ 偏移，单位米。单段长度不超过 0.85 米。 |
| `ctx.gripper(arm="arm", opening="open")` | `opening` 可取 `"open"`、`"close"`、0 至 1 的开度比例或数值参数。可用 `expected_mm=[下限,上限]` 检查移动后的夹爪宽度。 |
| `ctx.sense(camera="external", attempts=1)` | 获取相机观测，尝试次数为 1 或 2。需要定位时同时提供 `save` 标记名和 `feature` 特征，`prior` 可引用已建立的标记。 |
| `ctx.both(parts=[...], together=True)` | PiPER-X 用两个动作字典分别指定左臂和右臂，每侧为 `goto` 或 `gripper`。 |
| `ctx.wait(n=2)` | 等待 1 至 40 个 SkyRUA 步。 |
| `ctx.skill(id="child", kwargs={"delta":{"param":"delta"}})` | 将输入参数转交同机型依赖技能，无参数时用 `kwargs={}`。 |

`goto` 的 `options` 可含 `pitch`、`yaw`、`roll`（度），`path`（`line`、`auto`、`swing`），`gentle`、`contact`（布尔值），以及 `grip`（同夹爪开度）。FR3 使用 `arm` 和 `external`、`wrist`。PiPER-X 使用 `left`、`right` 和 `head`、`left_wrist`、`right_wrist`。

视觉标记可用 `chroma`（三通道，0 至 1）、`radius`（0.005 至 0.2）与 `size_m`（0.002 至 0.30 米）描述。另一种特征由 `top_z_m`、`short_m`、`long_m` 三个米制闭区间组成，分别限制顶面高度、可见短边和长边。顶面高度范围不超过 9 毫米，边长在 0.002 至 0.35 米内且上界不超过下界的两倍。可加 `"center": "boundary"` 使用边界中心。

下面是 PiPER-X 双臂示例。将模板另存为 `piper_open_both`，更新 ID、文档、机型和示例。设 `parameters` 为 `{}`、`perception` 为 `["head"]`，并在适用条件中明确双爪可安全张开。

```python
def run(ctx):
    ctx.sense(camera="head")
    ctx.both(
        parts=[
            {"op": "gripper", "arm": "left", "opening": "open"},
            {"op": "gripper", "arm": "right", "opening": "open"},
        ],
        together=True,
    )
```

## 调用示例、来源与验证

`examples.py` 只写一条 `result = robot.skills.run("piper_open_both")` 形式的赋值，可加注释。ID 与清单一致，参数使用具名字面量或单个 `**{...}` 字典，满足全部类型及取值约束。预检查和错误恢复示例写在 `SKILL.md`。

`sources.json` 的最小形式为 `{"sources": [], "examples": []}`。有来源时在 `sources` 中填写 [实验记录](../RoboRUA_sim/DATA_ACCESS.md) 的 `episodes.id`。历史配对验证还使用 `examples` 中的 `episode`、`start`、`end`、`kwargs` 和 `meta`。动作区间从 0 开始，含起点、不含终点。仅掌握记录 ID 时保留空的 `examples` 并使用直接验证。迭代历史技能时保留对应片段的原始元数据。

`validation.json` 至少包含布尔值 `passed`，新草稿应为 `false`。每次导入都进入待验证流程。验证报告由平台依据本机运行生成，审核依赖本机记录、当前版本和程序指纹。编辑目录中的结果文件无法发布技能。
