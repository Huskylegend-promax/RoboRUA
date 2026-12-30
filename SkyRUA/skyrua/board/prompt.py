"""What the board tells whoever writes the code (the texts are in ``prompts/``).

``full(kind)`` describes the rules, the world, the ``robot`` calls and how to work with them, for an agent; ``quick(lang,
kind)`` has the calls on one screen; ``manual(lang)`` is how to use the board.  ``kind`` is "" for RoboDojo's robot, or one of the
real robots' kinds, whose texts are in a folder of that name.
"""

from __future__ import annotations

from inspect import signature
from pathlib import Path

from ..real.kinds import KINDS
from ..real.proxy import SimOneArm, SimTwoArms

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
PARTS = ("01_rules", "02_world", "03_api", "04_seeing", "05_acting", "06_checking")


def full(kind: str = "") -> str:
    return "\n".join(_read(name, kind) for name in PARTS)


def quick(lang: str = "en", kind: str = "") -> str:
    return _read("quick." + _lang(lang), kind)


def manual(lang: str = "en", idle_minutes: float = 60.0, *, robodojo: bool = True, robots: bool = False) -> str:
    """How to use the board: with RoboDojo's robot, with a real one, or both."""
    parts = [name for name, there in (("manual", robodojo), ("manual_robots", robots)) if there]
    return "\n".join(_read(f"{part}.{_lang(lang)}") for part in parts).replace("{idle}", f"{idle_minutes:g}")


def _simulation_timing(lang: str) -> str:
    if lang == "zh":
        return ("仿真运行时，即使在编写代码或等待推理，时间也持续推进。桌面端按任务原生步数上限和成功条件自动评测。\n"
                "网页显示的是累计运动时间。请另点「结束」提交完成情况和经验总结，原生评分以桌面端为准。")
    return ("Simulation time advances while you write code or wait for inference. The desktop scores the task automatically "
            "using its native step limit and success criteria.\nThe board shows accumulated motion time. Use Finish to submit "
            "your observations and summary separately. The desktop records the native result.")


def simulation(kind: str, panel: dict, lang: str, quick: bool) -> str:
    """RoboRUA Sim has its own cameras, robot limits and independent desktop evaluator."""
    def reference(*rows):
        text = "\n".join(rows)
        return text if quick else f"```\n{text}\n```"

    dual, zh = kind == "urai", lang == "zh"
    robot, width = ("PiPER-X", 100) if dual else ("Franka FR3", 80)
    camera = KINDS[kind].plan_camera
    arm = "'left', " if dual else ""
    controls = ["print(robot.task, robot.state())", f"frame = robot.frame('{camera}')",
                "# rgb · depth (m) · k · t_world_camera · timestamp · sim_time · arms · image_id",
                "height, width = frame['depth'].shape",
                "x, y = width // 2, height // 2",
                "robot.camera(cam) · robot.image(cam) · robot.to_world(cam, xy) · robot.to_pixel(xyz, cam)",
                f"robot.goto({arm}xyz, dry_run=True) · robot.gripper({arm}opening)",
                "robot.home() · robot.wait(n) · robot.look('all', tile=True)"]
    if dual:
        controls.append("robot.both(left=left_plan, right=right_plan, together=False)")
    lines = [f"## RoboRUA Sim · {robot}", _simulation_timing(lang), "",
             "## 任务与技能" if zh else "## Task and skills", panel["prompt"],
             reference("robot.skills.list() · robot.skills.search(query) · robot.skills.describe(skill_id)",
                       "robot.skills.check(skill_id, **kwargs) · robot.skills.run(skill_id, **kwargs)"), "",
             "## 观察与控制" if zh else "## Observation and control", reference(*controls)]
    if zh:
        lines.extend(["双臂调用 goto、gripper 时指定 'left' 或 'right'。" if dual else "单臂调用时省略臂名。",
                      f"世界坐标用米，z 向上，角度用度。夹爪开度为 0 到 1，最大 {width} mm。",
                      "先试算目标，再执行。用 .ok 和 .err_mm 检查到位误差，用 .holding 和新画面确认抓取。"])
    else:
        lines.extend(["Pass 'left' or 'right' to goto and gripper." if dual else "Omit the arm name.",
                      f"World coordinates in metres, z up, angles in degrees. Gripper opening 0 to 1, maximum {width} mm.",
                      "Plan before moving. Check .ok and .err_mm, then verify .holding and fresh images."])
    attach = "robot.memory.attach(name, arm='left')" if dual else "robot.memory.attach(name)"
    lines.extend(["", "## 本轮空间记忆" if zh else "## Spatial memory for this episode",
                  reference(f"robot.memory.save(name, camera='{camera}', pixel=(x, y), image_id=frame['image_id'])",
                            "robot.memory.save(name, xyz) · robot.memory.update(name, xyz)",
                            "robot.memory.get(name) · robot.memory.list() · robot.memory.delete(name)",
                            "robot.memory.relative(a, b, keypoint_a=None, keypoint_b=None)",
                            f"{attach} · robot.memory.detach(name)"),
                  "用新名称保存世界点或同帧像素，复测后用 update 校正。relative 返回 b − a 的 vector 和 distance_m。"
                  "抓稳后 attach，释放后 detach。预测位置和待复核位置需用新观测确认。" if zh else
                  "Save a new name from world coordinates or a pixel in the identified frame. Re-measure with update. "
                  "relative returns vector b − a and distance_m. Attach after grasping and detach after release. "
                  "Verify predicted and needs_review positions with a fresh observation."])
    if not quick:
        lines.append("save 和 update 可带 rpy_deg、keypoints={名称: 世界坐标}、direction。"
                     "用 update(name, status='needs_review', reason='…') 标出不确定的点。" if zh else
                     "save and update accept rpy_deg, keypoints={name: world_xyz} and direction. "
                     "Flag uncertainty with update(name, status='needs_review', reason='…').")
        lines.extend(["", "## Python 接口" if zh else "## Python API",
                      "robot.task 是属性。用 help(robot.goto) 查看参数说明。" if zh else
                      "robot.task is a property. Use help(robot.goto) for argument details."])
        proxy = SimTwoArms if dual else SimOneArm
        for method in (*KINDS[kind].calls, "frame"):
            if method == "task":
                continue
            sig = signature(getattr(proxy, method))
            public = sig.replace(parameters=list(sig.parameters.values())[1:])
            lines.append(f"- `robot.{method}{public}`")
    return "\n".join(lines) + "\n"


def simulation_manual(lang: str) -> str:
    if lang == "zh":
        guide = """## 使用 RoboRUA Sim 看板
在「写代码」中输入 Python，按 Ctrl+Enter 运行。robot、np 和 math 已就绪，变量可跨单元使用。按 Esc 停止当前操作。
同步查看全局和腕部画面。「设为主视角」会保留其他相机，点「恢复默认布局」复原。点「放大」打开精密预览，可锁定当前帧，按 2×、4×、8× 或用滚轮缩放，拖动平移。锁帧期间仿真仍按当前模式运行。
点击画面查询该帧像素的世界坐标（米）。可插入像素、XYZ 或记忆代码。插入记忆会绑定原始帧，修改名称并运行后保存。使用 frame['depth'].shape 获取实际高和宽，像素从左上角按列、行计数。
下方左侧是编辑器，通过「插入代码」选择 frame 读取当前相机的同步 RGB-D。拖动画面下沿调整编辑区高度，双击分隔条还原。展开或收起面板均会保留代码。
右侧显示本次结果，历史、状态、任务和接口说明可在对应页签查看。「空间记忆」中展开坐标查看关键点、方向和来源，点「原图」回看观测。用复选框隐藏全部或单个投影。
已抓稳的物体可用 robot.memory.attach 跟踪，释放后调用 detach。预测和待复核位置需用新观测确认，再用 robot.memory.update 校正。
在「技能库」搜索名称、用途或 ID，展开后核对参数、范围和恢复步骤。插入示例后先用 robot.skills.check 试算。"""
    else:
        guide = """## Using the RoboRUA Sim board
Write Python and press Ctrl+Enter to run. robot, np and math are available. Variables persist between cells. Esc stops the current action.
View global and wrist cameras together. Choose Make primary to enlarge a view alongside the others or Default layout to reset. Zoom opens a precise viewer. Lock a frame, use 2×, 4×, 8× or the wheel to zoom, and drag to pan. Locking the image leaves the simulation clock in its current mode.
Click a point for its world coordinates in metres. Insert the pixel, XYZ or memory call. A memory call retains the frame ID. Edit its name and run it to save the point. Read height and width from frame['depth'].shape. Pixels count columns and rows from the top left.
Use Insert call and frame in the left editor for synchronized RGB-D. Drag the divider to resize the editor or double-click it to reset. Expanding or collapsing the panel preserves code.
The right pane shows the latest result, history, status, task and API. Expand a memory for keypoints, direction and source. Open Original to see the source image. Toggle markers globally or individually.
Track a grasped object with robot.memory.attach and detach it on release. Re-observe predicted and needs_review points, then correct them with robot.memory.update.
Search Skills by name, purpose or ID. Open the details for parameters, limits and recovery. Check examples with robot.skills.check before running."""
    return (f"{guide}\n\n{_simulation_timing(lang)}\n\n## HTTP · /s/<run>/api/\n"
            "- GET state · cells · frame/<cam>.jpg · prompt · help\n"
            "- GET views · pin?frame=<views.id>&camera=<cam> · locate?frame=<views.id>&camera=<cam>&x=<column>&y=<row> · memory/<image_id>.jpg\n"
            '- POST code  `{"code":"print(robot.state())"}`\n'
            "- POST halt · go_on\n"
            '- POST finish  `{"done":true,"note":"..."}`\n')


def _lang(lang: str) -> str:
    return "zh" if lang == "zh" else "en"


def _read(name: str, kind: str = "") -> str:
    if kind:
        KINDS[kind]  # no other folder is read
    return (PROMPTS / kind / f"{name}.md").read_text(encoding="utf-8").strip() + "\n"
