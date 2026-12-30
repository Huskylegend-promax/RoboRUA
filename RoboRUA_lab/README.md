# RoboRUA_lab 仿真实验

所有自定义实验在这里开发。启动器自动调用相邻的 [IsaacLab31 运行环境](../IsaacLab31/README.md)。以下命令在本机终端分别运行。

```bash
cd /home/robo/hsq/RoboRUA_lab
./lab --list
./lab reach --robot fr3 --skyrua
./lab lift_cube --robot piper_x --skyrua --headless
./lab factory_peg_insert --robot fr3 --check --headless --steps 120 --capture experiments/factory_peg_insert/captures/test1
./lab nist --official --headless --steps 4
```

- 默认启动 FR3 单臂和 Isaac Sim 视窗。`--robot piper_x` 使用两台 PiPER-X 共用桌面。自定义工位运行在 `cuda:0`，物理频率为 240 Hz。
- `--skyrua` 启用相机和本机看板。等终端打印 `[SkyRUA] http://127.0.0.1:.../?key=...`，在本机浏览器打开完整链接，在代码单元中调用 `robot`。端口和访问密钥按会话生成。按终端 Ctrl+C 结束仿真和服务。会话保存在对应的 `experiments/<任务>/sessions/`。
- `--headless` 关闭视窗。普通无界面运行默认 120 步，启用看板后持续运行。`--steps N` 限制初始化后的步数。`--seed` 默认为 7。
- `--check` 先令各臂工具中心点（TCP）沿 Z 轴上移 1 厘米，检查逆解、实际跟踪误差和腕力，再执行指定步数。自检失败会以非零退出码结束。最后一行的 `success` 针对实验本身，单次上移通常还未达到实验目标。
- `--capture 目录` 在预热和可选自检之后保存一组 RGB-D 帧。同一目录再次采集会覆盖同名相机文件。

## 从多任务轨迹学习 SkyRUA 技能

在本目录执行。两种机型各有独立的策略和版本。训练会在本机启动无界面 Isaac Lab，使用 240 Hz PhysX、RTX RGB-D 和看板同款 SkyRUA 规划与执行服务。

```bash
./lab --skills --robot fr3
./lab --learn --robot fr3 --trials 2 --seed 7
./lab --learn --robot piper_x --trials 2 --seed 7 --test-seed 19
./lab --evaluate --robot fr3 --trials 2 --seed 19
./lab stack_cube --robot fr3 --skyrua
```

在新工位的看板单元里先运行 `print(robot.skill("list"))` 查询已发布的技能。下表中每行对应一个独立会话。PiPER-X 默认左臂抓取，目标在另一侧时经桌面中转到右臂。

| 工位 | 单元代码 |
| --- | --- |
| lift_cube | `r = robot.skill("pick")` |
| pick_and_place | `r = robot.skill("carry", target="green")` |
| stack_cube | `r = robot.skill("carry", target="blue")` |

查看 `print(r["status"], r["stage"], r["reason"])` 和 `print(r["trace"])`。状态为 `ok`、`refused` 或 `failed`。最后可用 `print(robot.metrics())` 单独核对物理评分。当前视觉原语识别桌面上的直立 40 mm 橙色、蓝色方块和绿色方形区域，默认抓橙块。`target` 也可指定 SkyRUA 坐标系下期望的方块中心 `(x,y,z)`，单位为米。夹爪已持物、来源歧义、腕部测量与外部先验相差超过 12 mm 或路径不可达时会中止操作。

手写动作程序可以调用 `robot.frame("wrist")`，同一次采集返回 `rgb`、`depth_m`、`K`、`T_world_camera`、`timestamp` 和 `camera`。PiPER-X 用 `left_wrist`、`right_wrist`。通过 `robot.sequence` 可一次预检并执行多段轨迹，相对位移从上一个目标开始。下面的往返示例从初始姿态起步，PiPER-X 可额外传入 `arm="left"`。

```python
steps = [dict(by=(0, 0, 0.03), speed_m_s=0.20),
         dict(by=(0, 0, -0.03), speed_m_s=0.08)]
if robot.sequence(steps, dry_run=True)["ok"]:
    print(robot.sequence(steps))
```

### 数据、学习与筛选

1. [布局采样](roborua/dojo_data.py) 读取相邻 RoboDojo 的 `Assets/Eval_Layout/RoboDojo/arx_x5`。第一版取 stack_blocks、stack_blocks_random、stack_blocks_by_language、align_blocks、swap_blocks、cover_blocks 六种配置。将原始方块平面坐标旋转、缩放和平移到 Lab 工位。每条记录包含原始文件、标签、坐标和映射矩阵。物体尺寸、接触参数、任务要求和判定采用 Lab 工位定义。原始布局提供初始位置，动作示范由 SkyRUA 在 Lab 重新执行生成。
2. 按来源目录 0、1、2 固定分配训练、验证、测试，按 0.1 mm 网格去重。当前资产共 915 份文件，三个分区各有 201、195、195 个不同的抓取位置，三个工位共享这些来源。`--trials N` 指每个工位每个分区抽取的布局数，`--seed` 控制分区内的抽样顺序，`--test-seed` 可为最终测试单独指定抽样种子。用 `./lab --collect --robot fr3 --trials 4` 单独采集，再用 `./lab --learn --robot fr3 --from-run skills/runs/采集目录名 --trials 4` 复用数据。
3. [学习器](roborua/learning.py) 从给定的基础示范程序出发，在夹持、抬起和放置检查点切分轨迹。相同程序需在至少两个工位、两种来源和两个布局上重复验证。一次中转里的左右臂重复动作只计一次。将连续运动编为批次，保留检查点。根据跟踪误差调整自由空间速度，从持物时的指间距估计复核区间，并按像素尺度选择近距复测。若实物评分已成功而视觉复核失败，系统在同一训练布局测试切换相机，成功后才保留恢复规则。
4. [执行器](third_party/SkyRUA/skyrua/skills.py) 只读取图像、相机标定和本体状态，运行时重新定位。评分器从独立的物理测量计算结果。验证按同一布局比较基础动作、候选和已有版本。原来成功的布局须继续成功，并检查执行耗时、运动调用数和定位或放置误差。若平均抓取定位误差回退超过 0.05 mm，系统会另取训练分区的 10 个位置，拟合主操作臂腕部 XY 残差中位数，校正量上限为 0.5 mm。训练误差下降后重新验证整个候选。仅在抓取与放置连续出现并通过验证时开放 `carry`。选定程序在独立测试分区回放，全部通过后原子替换 `skills/<机型>.json`。再次训练会重放已发布策略并比较新旧版本。
5. `skills/runs/<版本>/` 保存逐回合 JSONL、候选、入选程序和 `summary.json`。其中 `sim_s` 为仿真推进时间，`wall_s` 为宿主机耗时，`motion_calls` 为内部运动请求次数。相机的 `mm_per_px` 是目标顶面像素覆盖尺度，`survey_mm`、`refine_mm` 是粗定位和腕部测量相对同一物块实际中心的平面误差，`placement_mm` 是最终放置误差。

该实现借鉴 Robota-RSI 第 2 节，采用固定原语、轨迹挖掘和受限策略更新。它不依赖外部模型服务，模型权重保持固定。已接入的三个方块工位用于研究技能迁移，42 个场景的原始任务得分不在这套实验中统计。

### 第一轮保留结果

两种机械臂分别使用 6 条初始示范，每个工位 2 条。仅使用抓举数据时没有跨任务候选。加入搬运数据后提取出 `pick`，再加入堆叠数据后，放置程序达到跨任务支持要求，可以组成 `carry`。两种机型均保留了这两个调用入口。

| 机型与运行记录 | 验证集平均仿真秒数，基础动作 → 技能 | 验证集平均运动请求次数 | 留出测试通过数 | 测试集平均 XY 定位误差，外部 → 腕部 | 四次放置平均 XY 误差 |
| --- | --- | --- | --- | --- | --- |
| [FR3](skills/runs/20261227-104101-349327-fr3/summary.json) | 13.58 → 11.28 | 6.67 → 4.33 | 6/6 | 0.497 → 0.115 mm | 0.363 mm |
| [PiPER-X](skills/runs/20261227-105657-455427-piper_x/summary.json) | 23.28 → 18.54 | 12.67 → 8.33 | 6/6 | 0.555 → 0.124 mm | 0.220 mm |

每种机型的验证集与测试集各 6 回合。基础程序逐段执行长位移，抓取前只看外部相机。验证集的两次 PiPER-X 堆叠原本已达到物理目标，但腕部复核失败。换视角恢复后，端到端通过数从 4/6 提升至 6/6。清除重置时的残留接触后，重测了初始位置偏移的记录。PiPER-X 额外在训练分区做了 10 次腕部标定，并使用新测试种子 19 复测。上述数据反映小样本仿真表现，宿主机墙钟耗时受并行运行影响。

## 八个独立实验

| 目录 | 自定义工位的判定 | 对应的官方 Gym ID |
| --- | --- | --- |
| [reach](experiments/reach) | 任一 TCP 距目标球心 ≤ 5 mm | `Isaac-Reach-Franka` |
| [lift_cube](experiments/lift_cube) | 方块中心高于桌面 12 cm | `Isaac-Lift-Franka` |
| [pick_and_place](experiments/pick_and_place) | 在绿色区域松开方块，中心平面误差 < 32 mm | `IsaacContrib-TableTop-PickPlace-Franka` |
| [stack_cube](experiments/stack_cube) | 橙块叠在蓝块上并松爪，水平偏差 < 12 mm | `IsaacContrib-Stack-Cube-Franka-IK-Rel` |
| [open_drawer](experiments/open_drawer) | 沿 −X 拉开抽屉至少 10 cm | `Isaac-Open-Drawer-Franka` |
| [factory_peg_insert](experiments/factory_peg_insert) | 8 mm 圆销竖直插入至少 21 mm | `IsaacContrib-Factory-PegInsert-Direct` |
| [forge](experiments/forge) | 在 ±15 mm 的随机孔位插销，滤波腕力满足随机 5–10 N 阈值 | `IsaacContrib-Forge-PegInsert-Direct` |
| [nist](experiments/nist) | NIST 任务板的 16 mm 圆销插入至少 7 mm | `IsaacContrib-NIST-Franka` |

自定义工位面向交互控制，每个目录的 `task.json` 定义参数、目标及官方 ID，`task.py` 中的 `build` 搭建场景，`measure` 返回当前指标和 `success`。可复制一个任务目录并修改这两个文件，`./lab --list` 会自动发现。新增控制器、模型和任务脚本均放在本项目内。

`--official` 运行 Isaac Lab 注册环境和零动作策略，用于检查官方任务加载、重置和步进。它使用官方机器人、场景和观测，独立于上述双机型交互工位。Reach、Lift、Stack 和 Drawer 选用 Isaac Sim PhysX，Factory 和 FORGE 采用 OvPhysX。Pick and Place 使用 Newton 的 SimReady 多物体场景，将 MJWarp 线搜索上限调到 50。NIST 经 [play.py](experiments/nist/play.py) 使用官方 Newton 评估配置和 32 个并行环境。其他官方任务各用一个环境。官方模式与 `--robot`、`--skyrua`、`--capture`、`--check` 互斥。

## SkyRUA 控制示例

以下代码分别用于相应任务的新会话。位置以米计，角度参数以度计。桌面为 Z = 0，X 向前，Y 向左。`task.json` 和 `robot.metrics()` 使用仿真世界坐标。FR3 的 SkyRUA 坐标与之相同。PiPER-X 左、右底座的世界 Y 分别为 +0.30 和 −0.30 m，SkyRUA 以左底座为原点，所以传给 `robot.goto` 的 Y 为世界 Y 减 0.30 m。

**Reach，FR3 单臂**

```python
print(robot.goto(xyz=(0.40, 0.05, 0.24)))
print(robot.metrics())
print(robot.state().wrench, robot.state().wrench_frame)
```

**Reach，PiPER-X 左臂**

```python
print(robot.goto("left", xyz=(0.40, -0.25, 0.24)))
print(robot.metrics())
print(robot.state().left.wrench, robot.state().right.wrench)
```

**Lift Cube，FR3 单臂**

```python
robot.goto(xyz=(0.38, 0.045, 0.12), grip="open")
robot.goto(xyz=(0.38, 0.045, 0.020))
print(robot.gripper("close"))
robot.goto(by=(0, 0, 0.15))
print(robot.metrics())
```

**Lift Cube，PiPER-X 左臂**

```python
robot.goto("left", xyz=(0.38, -0.255, 0.08), pitch=90, yaw=-90, roll=180, grip="open")
robot.goto("left", xyz=(0.38, -0.255, 0.012))
print(robot.gripper("left", "close"))
robot.goto("left", xyz=(0.32, -0.21, 0.155))
print(robot.metrics())
```

双臂可使用 `robot.both(left=dict(by=(0,0,0.01)), right=dict(by=(0,0,0.01)), together=True)` 同步上移。给 `goto` 加 `dry_run=True` 可以先检查路径。PiPER-X 在远离底座且手指竖直向下时，腕关节行程会限制抬升高度，示例在抬升时同步向底座收回。

**Pick and Place 或 Stack Cube，FR3 单臂**

启动相应任务后，下面的代码根据工位指标选择方块和放置点。这里使用各任务的默认布局。

```python
if "base_xyz" in robot.metrics():
    y, target = 0.12, (0.43, -0.045, 0.062)
else:
    y, target = 0.11, (0.42, -0.08, 0.023)
robot.goto(xyz=(0.37, y, 0.11), grip="open")
robot.goto(xyz=(0.37, y, 0.020))
robot.gripper("close")
robot.goto(by=(0, 0, 0.10))
robot.goto(xyz=(target[0], target[1], 0.12))
robot.goto(xyz=target)
robot.gripper("open")
robot.goto(by=(0, 0, 0.09))
print(robot.metrics())
```

## 观测与精度

- `rgb, depth_m = robot.rgbd()` 从主相机读取同一帧的 RGB 和光轴深度，分辨率为 640 × 360，缺失深度为 NaN。`robot.camera()` 返回相机模型，`robot.to_world("external", (320, 180))` 可将 FR3 主相机像素反投影到 SkyRUA 坐标。
- FR3 相机名为 `external`、`wrist`，PiPER-X 为 `head`、`left_wrist`、`right_wrist`。例如 `robot.rgbd("left_wrist")`。每个 NPZ 含 `rgb`、`depth_m`、`K`、`T_world_camera` 和采集时间 `timestamp`。外参将 OpenCV 相机坐标映射到 SkyRUA 坐标。双臂腕部存档文件为 `hand_left.npz` 和 `hand_right.npz`。
- `wrench` 是 PhysX 腕部入向关节反力和力矩，顺序为 Fx、Fy、Fz、Mx、My、Mz，单位为 N 和 N·m。局部参考系由 `wrench_frame` 标明。读数包含运动产生的关节载荷。FORGE 计算滤波后的力、随机力限值和超限惩罚，供控制器反馈使用。
- FR3 使用阻尼最小二乘和零空间优化，PiPER-X 从 USD 读取关节坐标和限位，采用有界非线性最小二乘。IK 的目标容差为 0.05 mm 和 0.05°。物理跟踪误差单独实测，`--check` 的位置误差上限为 1 mm。

## 项目位置与验证

[models](models) 存放从本机 RoboRUA_sim 复制的 FR3、PiPER-X 模型及 NVIDIA Factory 和 NIST 资产。[roborua](roborua) 存放工位、轨迹规划、物理与相机采集、SkyRUA 仿真服务及看板启动器。[third_party/SkyRUA](third_party/SkyRUA) 基于本机 SkyRUA 提交 `4e645c2995daa5862994604f36272e7dbb63813b` 的独立副本，包含本项目使用的 IK 容差、腕力、同步 RGB-D 和任务评分接口。

本机已验证 16 个组合的 GPU 步进、1 cm 跟踪和六轴反馈。两种机器人均通过看板完成 Reach、Lift Cube 和 Stack Cube，FR3 还通过看板完成了 Pick and Place。三个方块工位的批量物理验证见上方技能实验记录。官方模式的零动作检查用于验证运行环境。详见 [部署及测试记录](../IsaacLab31/README.md)。
