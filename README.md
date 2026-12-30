# RoboRUA

面向 Franka FR3 和 PiPER-X 的动作接口、技能库与仿真平台源码。新机开发 ROS 2 后端可从以下入口开始。

| 模块 | 代码 |
| --- | --- |
| Agent 动作、观测和技能接口 | [proxy.py](SkyRUA/skyrua/real/proxy.py) · [host.py](SkyRUA/skyrua/real/host.py) |
| Franka 服务、规划与现有 Franky 驱动 | [service.py](SkyRUA/skyrua/real/franka/service.py) · [planner.py](SkyRUA/skyrua/real/franka/planner.py) · [driver.py](SkyRUA/skyrua/real/franka/driver.py) |
| 仿真动作语义对照 | [sky_service.py](RoboRUA_sim/scripts/sky_service.py) · [sky_motion.py](RoboRUA_sim/scripts/sky_motion.py) |
| 技能及模型 | [技能草稿](RoboRUA_Skills/drafts) · [历史版本](RoboRUA_Skills/versions) · [方案清单](RoboRUA_Skills/plans.json) · [机器人模型](RoboRUA_lab/models) |

使用 Python 3.11 在本地测试动作接口和模拟驱动。

```bash
cd SkyRUA
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q tests/test_franka.py tests/test_sim_memory.py
```

ROS 2 后端待在真机电脑开发。现有 `robot.skills` 绑定仿真会话，技能迁移到真机前需重新适配和验证。仓库省略大型仿真资产、运行环境、实验数据及本机凭据。

源码基于 [SkyRUA](https://github.com/HexaFuture/SkyRUA/tree/4e645c2995daa5862994604f36272e7dbb63813b) 和 [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/d419d611ff7c5541be986c43e63420fa70e792c8)，包含本机定制。
