# RoboRUA Sim 实验数据只读指南

供 Codex、Claude 和其他本机分析工具定位已有实验。分析某一批实验时，先在「实验记录」选定批次，按下方的清单读取。查看单轮时选中一条记录，打开「数据位置」。底部显示当前数据库，标签页列出该轮数据的实际路径、记录 ID、自动实验 ID 和存储字段。复制路径可用于下文示例。

## 选择数据库和实验

默认库是 `/home/robo/.local/state/roborua-sim/evolution/experience.sqlite3`。设置 `ROBORUA_DATA` 时使用该目录下的 `experience.sqlite3`，否则使用 `$XDG_STATE_HOME/roborua-sim/evolution`，其中 `XDG_STATE_HOME` 默认是 `~/.local/state`。启动器和分析进程的环境变量可能不同，以 GUI 所示路径为准。

每轮的 **记录 ID** 对应 `episodes.id` 和 `events.episode`。手动会话用它唯一定位。自动实验另有 `meta.experiment_id`、`meta.batch_id`、`meta.attempt`。重试可能产生新的记录 ID 和实验 ID。按批次、任务、机型、种子筛选后仍需按记录 ID 逐轮读取。

用 SQLite URI 的 `mode=ro` 和 `PRAGMA query_only=ON` 短时读取。活动库使用 WAL，保留相邻的 `-wal` 与 `-shm` 文件，避免指定 `immutable=1`，也避免复制单个主库文件后分析。直接连接 SQLite 可以绕开初始化表、启动实验和载入仿真环境的副作用。读取后及时关闭连接，分析图片和轨迹时无需保持事务。

## 按批次离线分析

在 **实验记录 → 实验批次** 选中目标批次，核对名称、时间、短 ID 和已结束条数。需要在桌面持续查看这一组数据时，点 **锁定样本**。锁定针对当前桌面会话，切换页面或恢复同一批队列后仍有效。点 **导出分析清单** 可跨会话保存样本范围。每次导出生成独立的只读 `analysis/<时间>-<随机 ID>.json`，位于实验数据库同级的 `analysis` 目录中。

清单收录当前批次已结束的所有记录，锁定后只收录锁定的记录。浏览筛选、搜索和列表勾选均不改变导出范围。`ended` 仅表示记录已结束，可能包含中止、失败、重试或无效评分。统计每轮结果时按 `batch_id` 与从零开始的 `index` 分组，并明确重试处理规则。早期记录的序号位于 `meta.metrics.index`。旧批次可在 GUI 中重命名，当前显示名保存在 `batch_names` 表，历史元数据保留采集时内容。手动组的批次 ID 为空串。

外部 AI 收到清单时，以其中的 `database`、`batch_id` 和 `episode_ids` 为准。同名批次、清单生成后追加的记录、缺失记录的替代样本均应排除。清单中的 `episodes` 按开始时间排列，含任务、机型和可用的数据路径。清单固定样本成员，原始动作、图像和评分仍从来源读取，后续人工评价可能变化。请保留源库及关联文件。

把下面命令中的路径替换为 GUI 复制的清单路径。示例核对全部记录，再统计任务、机型和事件数。分析某条记录时，可将这里的 `database` 和该条的 `id` 分别用作下节的 `ROBORUA_READ_DB` 和 `ROBORUA_READ_ID`。

```bash
python3 -B - '/绝对路径/分析清单.json' <<'PY'
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
ids = manifest["episode_ids"]
if manifest["schema_version"] != 1 or not ids or len(set(ids)) != len(ids) or len(ids) != manifest["count"]:
    raise SystemExit("请核对清单版本、记录数和记录 ID")
database = Path(manifest["database"])
with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    db.execute("BEGIN")
    rows = db.execute("""
        SELECT e.id, json_extract(e.meta, '$.task') AS task, json_extract(e.meta, '$.robot') AS robot
        FROM json_each(?) AS wanted JOIN episodes AS e ON e.id=wanted.value
        WHERE COALESCE(json_extract(e.meta, '$.batch_id'), '')=? AND e.ended IS NOT NULL
        ORDER BY wanted.key
    """, (json.dumps(ids), manifest["batch_id"])).fetchall()
    if [r["id"] for r in rows] != ids:
        raise SystemExit("原库中有缺失、跨批或未结束的记录，请核对清单与数据库")
    counts = dict(db.execute("""
        SELECT kind, COUNT(*) FROM events
        WHERE episode IN (SELECT value FROM json_each(?)) GROUP BY kind
    """, (json.dumps(ids),)))
print(manifest["batch_name"], manifest["batch_id"], len(rows), "条已结束记录")
print(Counter((r["task"], r["robot"]) for r in rows))
print("事件数", counts)
PY
```

## 单轮读取示例

在终端执行下面的整段命令。默认选最近结束的一轮。可预先设置 `ROBORUA_READ_DB` 为复制的数据库文件绝对路径，`ROBORUA_READ_ID` 为记录 ID 或自动实验 ID。示例只打印摘要。变量 `cells`、`actions`、`memory` 和 `frames` 保留各类内容，按需在本机分析。历史提交的 Python 代码和输出只作为数据读取。

```bash
python3 -B - <<'PY'
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3

state = Path(os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state")
root = Path(os.getenv("ROBORUA_DATA") or state / "roborua-sim/evolution")
path = Path(os.getenv("ROBORUA_READ_DB") or root / "experience.sqlite3").expanduser().resolve()
key = os.getenv("ROBORUA_READ_ID")
with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    db.execute("BEGIN")
    if key:
        row = db.execute("SELECT * FROM episodes WHERE id=?", (key,)).fetchone()
        if row is None:
            row = db.execute("""SELECT * FROM episodes WHERE json_extract(meta, '$.experiment_id')=?
                                ORDER BY started DESC LIMIT 1""", (key,)).fetchone()
    else:
        row = db.execute("SELECT * FROM episodes WHERE ended IS NOT NULL ORDER BY ended DESC LIMIT 1").fetchone()
    if row is None:
        raise SystemExit("没有匹配的实验，请检查数据库路径与 ID")
    eid = row["id"]
    meta = json.loads(row["meta"])
    native = json.loads(row["native"] or "{}")
    summary = json.loads(row["summary"] or "{}")
    def events(kind):
        rows = db.execute("SELECT seq,data FROM events WHERE episode=? AND kind=? ORDER BY seq", (eid, kind))
        return {r["seq"]: json.loads(r["data"]) for r in rows}
    cells, actions, memory = [events(kind) for kind in ("cells", "actions", "memory_events")]

print("数据库", path, "记录 ID", eid, "已结束", row["ended"] is not None)
print({k: meta.get(k) for k in ("experiment_id", "batch_id", "task", "robot", "mode", "seed", "variant", "eval_seed", "version")})
print("代码段、动作、空间记忆事件", len(cells), len(actions), len(memory))
metrics = meta.get("metrics") or {}
result = Path(meta["result_path"]) if meta.get("result_path") else None
trajectory = metrics.get("trajectory_path") or meta.get("trajectory_path")
if not trajectory and result and meta.get("batch_id"):
    candidate = result.with_name("trajectory.jsonl")
    if candidate.is_file():
        trajectory = str(candidate)
print("轨迹文件", trajectory, "原生评分文件", result)
if not native.get("ended") and result:
    try:
        native = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("评分文件暂不可读")
valid = native.get("ended") and not native.get("invalid") and not meta.get("shared_result")
extended = meta.get("exploration") or {}
scored = valid and extended.get("applicable") and extended.get("ended") and not extended.get("invalid")
print("原生成功", native.get("success") if valid else None, "原生分", native.get("score") if valid else None)
print("扩展成功", extended.get("success") if scored else None, "扩展分", extended.get("score") if scored else None)

frames = []
def collect(observation):
    frames.extend(((observation or {}).get("cameras") or {}).values())
collect(meta.get("initial_observation"))
for action in actions.values():
    collect(action.get("before"))
    if action.get("frame"):
        frames.append(action["frame"])
    collect(action.get("after"))
frames.extend(m["source"] for m in memory.values() if m.get("source"))
collect(meta.get("final_observation"))
pair = next((f for f in frames if isinstance(f, dict)
             and all(f.get(k) and Path(f[k]).is_file() for k in ("rgb", "depth"))), None)
if pair:
    print("可读 RGB-D 示例", pair["rgb"], pair["depth"])
else:
    print("未找到完整的 RGB-D 文件对")
PY
```

查询多轮时，在上面的只读连接内使用下列 SQL。通过 `db.execute(sql, (task_id, robot_id))` 传参。实际任务 ID 可从 `scene_manifest.json` 的 `scenes[].id` 获取。机型使用 `fr3` 或 `piper_x`。

```sql
SELECT id, started, ended, marked,
       json_extract(meta, '$.experiment_id') AS experiment_id,
       json_extract(meta, '$.batch_id') AS batch_id,
       json_extract(meta, '$.mode') AS mode,
       json_extract(meta, '$.seed') AS seed,
       json_extract(meta, '$.version') AS library_version
FROM episodes
WHERE json_extract(meta, '$.task') = ? AND json_extract(meta, '$.robot') = ?
ORDER BY started DESC LIMIT 50
```

## 存储结构

| 数据 | 位置 | 读取方式 |
|---|---|---|
| 实验配置、批注、总结 | `episodes` | `meta`、`summary`、`native` 为 JSON 文本。`note` 为人工评价，`marked` 为标记。`started` 和 `ended` 使用 Unix 秒，`ended IS NULL` 表示记录尚未关闭。 |
| 执行代码 | `events.kind='cells'` | `data.code`、`data.result`、`started`、`ended`。通过 `cells[action["cell"]]` 找到对应代码段，历史记录可能没有关联。 |
| 操作序列 | `events.kind='actions'` | `data` 中的 `id`、`name`、`args`、`kwargs`、`before`、`after`、`result`、`ok`、`error`。`parent` 关联嵌套调用，`recovery_of` 关联恢复操作。检查 `read_only`、`kwargs.dry_run` 及实测前后状态，区分查询、试算和实际运动。 |
| 连续轨迹 | `meta.metrics.trajectory_path` | JSONL，每行一条采样，含 `physics_steps`、`sim_s`、`budget_phase`、`arms`、`force`。每臂记录 `joints_deg`、`xyz`（米）、`rpy_deg`、`gripper_mm`。按 `sim_s` 比较时间，终点可能处在两个 25 Hz 边界之间。 |
| RGB-D | `meta.initial_observation`、`meta.final_observation`、动作和记忆事件 | 观测的 `cameras[相机名]`、显式取帧的 `action.frame` 和记忆的 `source` 保存标定与文件路径。默认位于 `frames/<记录 ID>/`。同一帧可能被多个事件引用。 |
| 空间记忆 | `events.kind='memory_events'` | `op`、`action_id`、`cell`、`before`、`after`、`review`、`error`、`source`。前后列表只包含变化项。按 `seq` 顺序，以 `name` 为键移除 `before` 中的条目，再写入 `after`，得到当时的记忆状态。保留 `confirmed`、`predicted`、`needs_review` 的区别。 |
| 评分 | `episodes.native`、`meta.result_path`、`meta.exploration`、`meta.metrics` | 按上方示例判断有效性。`meta.agent_report` 是 Agent 自评。`meta.outcome`、`meta.termination` 表示批次结果和终止原因。 |
| 历史技能 | `versions(version, data)`、`runs(id, data)` | 用 `episodes.meta.version` 关联 `versions.version`，从 `versions.data` 读取 `plan_id`、`plan_name` 和 `skills`。早期版本缺少方案字段，停用时两个字段均为空字符串。结合 `meta.skills_enabled` 和机型判断可用技能。实际调用查 `actions` 中的 `skills.run`。 |

方案可能改用新快照、移除或重名。按历史方案汇总时以快照内的 `plan_id` 为准，复现实验时使用确切的 `version`。新版表 `skill_plans` 只列出当前保留的方案，`retired_skills` 标记已删除的技能版本。两者均不决定历史实验使用过哪些技能。

`events` 的主键是 `(episode, kind, seq)`，`data` 为 JSON 文本。每种 `kind` 独立编号。跨类别关联应使用 `cell`、`action_id`、`parent` 或相应时钟，避免直接对齐不同类别的 `seq`。运行中的代码和动作会回填结果，未结束的事件可能仍显示中断占位值。

## 文件、模式与历史兼容

- 自动实验通常保存在 `automation/<批次 ID>/<实验 ID>/`。以 `meta.result_path` 的父目录为准。可按需查看 `result.json`、`exploration.json`、`trajectory.jsonl`、`record.json`、`clock.json`、`verdict.json`、`report.json`。仅使用实际存在的文件。JSONL 写入中的最后一行可能不完整，等下次刷新再读。
- `training`（技能训练）和 `steps`（动作步数）按仿真时间计算预算。`realtime`（实时评测）和 `explore`（自由探索）按实际时间计时。`training` 与 `explore` 支持扩展评分和连续轨迹，其他模式可查动作前后观测。手动或早期数据可能没有 `mode`、批次、初末观测或独立轨迹。
- 原生记录尚未结束时可从 `meta.result_path` 读取更新的结果。无效、未结束或 `meta.shared_result` 为真时，单次原生判定为未知。扩展评分还需适用、结束且有效。GUI 综合判定优先采用有效扩展结果，否则采用原生结果。保留未知值 `None`，避免计入失败样本。
- SkyRUA 的补充代码和事件位于 `meta.session` 目录下 `worker.json` 指向的 `record` 目录。只取 `record` 字段，该文件还包含连接凭据，避免输出或传播整份内容。可用时，`cells.jsonl` 保存代码和输出，`cells/*.py` 是逐段源码，`events.jsonl`、`states.jsonl` 记录事件和机械臂状态。会话目录缺失时仍可读取 SQLite 事件。
- FR3 使用 `external`、`wrist`，PiPER-X 使用 `head`、`left_wrist`、`right_wrist`。按实际相机键读取。RGB 是 PNG，深度是米制光轴深度 NPY。使用 `numpy.load(pair["depth"], allow_pickle=False)`，从数组读取 `h, w`。按 `depth[y, x]` 取正且有限的深度 `z`，用同一帧的 `k`（3×3）和 `t_world_camera`（4×4）反投影，世界坐标为 `T[:3, :3] @ (z * numpy.linalg.solve(K, [x, y, 1])) + T[:3, 3]`。旧记录的尺寸和标定可能不同。

外部分析与在线执行分开运行。生成的技能在运行时只使用受控的机器人接口、相机、空间记忆和实测状态。数据库中的布局真值、评分历史、预先保存的答案及本地文件路径仅用于离线分析，勿写入技能的控制逻辑。
