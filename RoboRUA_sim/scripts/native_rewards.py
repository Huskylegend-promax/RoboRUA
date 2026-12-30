"""Run the installed RoboDojo predicates against one isolated Isaac Sim stage.

Only the simulation-facing TaskEnv and object accessors are replaced. Task
methods, score gradients, ordering, triggers and predicate implementations are
loaded from the user's RoboDojo checkout on every launch.
"""
import __future__
import ast
from copy import deepcopy
from functools import lru_cache
from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOJO = ROOT.parent / "RoboDojo"
TASK_DIR = DOJO / "task/RoboDojo/tasks"
KINDS = ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid")


def _dependency(package, candidates):
    """Allow offline installation using Kit and the local pure-Python dependency."""
    try:
        return import_module(package)
    except ModuleNotFoundError as exc:
        if exc.name != package:
            raise
    for folder in candidates:
        if (folder / package / "__init__.py").is_file():
            # Don't leave another Python environment on Isaac's import path.
            sys.path.append(str(folder))
            try:
                return import_module(package)
            finally:
                sys.path.remove(str(folder))
    raise ImportError(f"Isaac Sim Python requires {package} for RoboDojo evaluation")


_dependency("shapely", Path(sys.prefix).glob(
    "lib/python*/site-packages/isaacsim/extscache/omni.cip.pip-*/pip_prebundle"))
t3d = _dependency("transforms3d", (Path.home() / "miniforge3/envs/RoboDojo/lib").glob(
    "python*/site-packages"))
if str(DOJO) not in sys.path:
    sys.path.insert(0, str(DOJO))

import torch
from env.description_manager.desc_manager import DescManager
from env.reward_manager.reward_manager import RewardManager
from utils.load_file import load_desc_info, load_object_metadata, load_pkl
from utils.transformer import _get_link_matrix_from_usd, cal_quat_dis, pose_to_matrix
from seed_layout import native_name, object_dir


def _layout_accessors():
    """Use upstream frame, support and bounding-box math without loading Isaac Lab."""
    path = DOJO / "env/scene_manager/layout_manager.py"
    tree = ast.parse(path.read_text(), str(path))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LayoutManager")
    names = {
        "get_layout_records", "get_instance_metadata", "get_labels_by_prefix",
        "get_instance_bbox_vertices", "get_label_descriptions", "to_transformation_matrix",
        "get_functional_points", "get_support_points", "check_layout_stability",
    }
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in cls.body} != names:
        raise RuntimeError("RoboDojo LayoutManager API changed")
    tree.body = [cls]
    namespace = dict(globals())
    # The original annotations refer to the upstream environment's config types.
    exec(compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace["LayoutManager"]


class _Object:
    def __init__(self, state, kind, record):
        self.state = state
        self.label = record["inst_name"]
        self.prim_path = self.usd_prim_path = f"/World/{kind}/{self.label}"
        self.scale = np.asarray(record.get("scale", (1, 1, 1)), dtype=float)

    def get_all_joints_info(self):
        return self.state.joints(self.label)

    def get_joint_info(self, joint_name):
        return self.get_all_joints_info()[joint_name]

    def get_link_pose(self, name):
        return np.asarray(self.state.link_pose(self.label, name), dtype=float).copy()

    def sample_mesh_vertices(self):
        # The state adapter expands the welded mesh to the original vertex IDs.
        world = self.state.garment(self.label)
        pos, quat = self.state.pose(self.label)
        return world, None, pos, quat

    def get_particle_positions(self):
        # Native Func_Parser applies init_pos/ori if present. Already in world space.
        return self.state.particles(self.label)


class _Layout(_layout_accessors()):
    def __init__(self, layout, state):
        self.num_envs = 1
        self.state = state
        self.instance_type_by_env = [{}]
        self.object_records_by_type = {}
        self.objects = {}
        self.table_info = [{}]
        if "Table" in layout:
            table = layout["Table"]
            x, y, z = np.asarray(table["scale"]) / 2
            pos = table["default_pos"]
            self.table_info[0] = dict(height=pos[2] + z, pos=pos, size=[-x, -y, x, y])
        for kind in KINDS:
            records, metadata = [], {}
            self.object_records_by_type[kind] = SimpleNamespace(
                layout_records_by_env=[records], metadata_by_env=[metadata])
            for category, items in layout.get(kind, {}).items():
                for index, item in enumerate(items):
                    clutter = item.get("type") == "cluttered"
                    name = f"clutter_{category}_{index}" if clutter else item["label"]
                    model = item["category_idx"]
                    folder = object_dir("Clutter" if clutter else kind, category, model)
                    data = load_object_metadata(folder.parent, model)
                    if data is None:
                        raise FileNotFoundError(f"Missing RoboDojo metadata for {name}: {folder}")
                    data.update(model_name=category, model_id=model)
                    data.update(load_desc_info(folder.parent, model, kind) or {})
                    record = dict(item, inst_name=name)
                    records.append(record)
                    metadata[name] = data
                    self.instance_type_by_env[0][name] = kind.lower()
                    self.objects[name] = _Object(state, kind, record)

    def get_instance_name(self, env_idx, label):
        return label if label in self.objects else None

    def get_scene_object(self, env_idx, inst_name):
        return self.objects.get(inst_name)

    def get_instance_pose(self, env_idx, label=None, inst_name=None, relative=True):
        name = inst_name or label
        if name not in self.objects:
            return None, None
        xyz, quat = self.state.pose(name)
        xyz = np.asarray(xyz, dtype=np.float32).reshape(3)
        quat = np.asarray(quat, dtype=np.float32).reshape(4)
        if not (np.isfinite(xyz).all() and np.isfinite(quat).all() and np.any(quat)):
            raise ValueError(f"Invalid pose for {name}")
        return xyz, quat


class _Robots:
    def __init__(self, state):
        self.state = state
        self.robot_list = [
            SimpleNamespace(arm_name=name, type="support" if name == "support_arm0" else "target",
                            gripper_scale=(0.0, 1.0))
            for name in state.arms
        ]
        self.by_name = {robot.arm_name: robot for robot in self.robot_list}
        if "right_arm" not in self.by_name:
            # Both named guards must read the single physical arm. A missing
            # robot otherwise always trips is_robot_not_back_to_origin.
            self.by_name["right_arm"] = self.by_name["left_arm"]

    def get_robot_by_arm_name(self, arm_tag):
        return self.by_name[arm_tag]

    def get_real_endpose(self, robot, env_idx_list=None, is_relative=True):
        pose = np.asarray(self.state.arm_pose(robot.arm_name), dtype=float).reshape(7)
        if not np.isfinite(pose).all() or not np.any(pose[3:]):
            raise ValueError(f"Invalid end effector pose for {robot.arm_name}")
        return {0: pose}

    def get_end_effector_real_val(self, robot, env_idx_list=None):
        value = float(self.state.gripper(robot.arm_name))
        if not np.isfinite(value):
            raise ValueError(f"Invalid gripper state for {robot.arm_name}")
        return {0: value}


class _TaskEnv:
    """Single-environment contract consumed by the native task mixins."""
    def __init__(self, config, app, **kwargs):
        self.num_envs = 1
        self.success, self.end_flag = [True], [False]
        self.unstable = False
        self.env_seeds = [config.seed]
        self.eval_seed = config.eval_seed
        self.dt = getattr(app, "dt", 0.004)
        self.contact_monitor = getattr(app, "contact_monitor", None)
        self.placement_monitor = getattr(app, "placement_monitor", None)
        self.robot_manager = _Robots(app)
        layout = _Layout(config.layout, app)
        self.scene_manager = SimpleNamespace(
            layout_manager=layout, env_origins=np.zeros((1, 3)), env_roots=["/World"],
            _tables=[SimpleNamespace(prim_path="/World/Table")],
            set_physics_overrides=self._record_overrides,
        )
        layout.scene_manager = self.scene_manager

    def _record_overrides(self, overrides):
        self.scene_manager.physics_overrides = overrides

    def enable_contact_monitor(self, **kwargs):
        if self.contact_monitor is None:
            raise RuntimeError("The native contact monitor is required for this task")
        return self.contact_monitor

    def enable_placement_monitor(self, **kwargs):
        if self.placement_monitor is None:
            raise RuntimeError("The native placement monitor is required for this task")
        return self.placement_monitor

    def get_env_seed(self, env_idx):
        return self.env_seeds[env_idx]

    def _set_env_seed(self, env_idx):
        # The opponent and DescManager draw from NumPy's legacy seeded RNG.
        np.random.seed(self.get_env_seed(env_idx))

    def mark_env_unstable(self, env_idx):
        self.unstable = True
        self.success[env_idx] = False
        self.end_flag[env_idx] = True


def _local_trajectory(path):
    relative = Path(path).resolve().relative_to(DOJO / "Assets/Traj/RoboDojo")
    task, *parts = relative.parts
    return load_pkl(ROOT / task / "assets/Traj" / Path(*parts))


@lru_cache(maxsize=54)
def _task_class(name):
    if not name.isidentifier():
        raise ValueError(f"Invalid RoboDojo task {name!r}")
    path = TASK_DIR / f"{name}.py"
    tree = ast.parse(path.read_text(), str(path))
    # Keep all upstream task code intact. Only supply our TaskEnv instead of
    # starting another Isaac application and resolve local trajectory assets.
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.ImportFrom) and n.module == "env.environment.task_env")]
    namespace = {"TaskEnv": _TaskEnv, "__file__": str(path), "__name__": f"roborua.dojo.{name}"}
    exec(compile(tree, str(path), "exec"), namespace)
    if "load_pkl" in namespace:
        namespace["load_pkl"] = _local_trajectory
    return namespace[name]


class _Descriptions(DescManager):
    def _set_env_seed(self, env_id):
        self.env._set_env_seed(env_id)


def _milestones(task, manager):
    """Display names only. Completion comes from native queues and score events."""
    count = len(manager.score_meta[0]["gradient"])
    item = {
        "arrange_largest_number": "数字就位", "classify_objects": "完成一篮分类",
        "classify_objects_by_language": "按指令分类", "fasten_screws": "螺母就位",
        "fill_egg_holder": "鸡蛋入盒", "fill_pen_holder": "笔入筒", "hang_mugs": "杯子挂好",
        "imitate_sorting_sequence": "按序分拣", "insert_tubes": "试管就位",
        "make_toast": "面包入槽", "organize_table": "物品归位", "pack_objects_into_box": "物品装箱",
        "play_stacking_toy": "套柱完成", "play_tic_tac_toe": "棋子落位",
        "put_bottles_into_dustbin": "瓶子入桶", "store_tools_in_toolbox": "工具入槽",
    }.get(task)
    if item:
        return [f"{item} {i+1}/{count}" for i in range(count)]
    if task == "press_by_number":
        return [("按下" if checks[0][0].endswith("below_ratio") else "松开") +
                {"button0": "左键", "button1": "中键", "button2": "确认键"}[checks[0][1]["label"]]
                for checks in manager.check_list[0]]
    if task == "play_Xylophone":
        return [f"敲击第 {i//2+1} 键" if i % 2 == 0 else "抬起琴槌"
                for i in range(len(manager.check_list[0]))]
    if task == "swap_blocks":
        return [f"第 {i//4+1} 次{('抬起', '放置', '按键', '松开')[i%4]}"
                for i in range(len(manager.check_list[0]))]
    return {
        "align_blocks": ["用三角尺推齐方块并复位"],
        "general_pickup": ["抬起指定物品"],
        "match_and_pick_from_conveyor": ["抓取再次出现的目标"],
        "pick_from_conveyor_by_image": ["抬起篮子，将图中物品放入篮内"],
        "plug_in_charger": ["插好充电器"],
        "pour_balls_into_vase": ["将小球倒入花瓶"],
        "pour_liquid_into_cup": ["将液体倒入杯中并等待稳定"],
        "push_T": ["推至目标位置并对齐"],
        "solve_equation": ["补全算式并复位"],
        "sort_nesting_dolls_by_size": ["按大小排列套娃并复位"],
        "swap_T": ["互换两个 T 形块"],
        "sweep_blocks": ["将方块扫入簸箕"],
        "cover_blocks": ["盖住左侧", "盖住中间", "盖住右侧", "揭开红色", "揭开绿色", "揭开蓝色"],
        "deposit_coin": ["抬起硬币", "硬币入罐"],
        "fold_clothes": ["整理衣袖", "对折衣身"],
        "insert_key": ["抬起钥匙", "插入并转动"],
        "build_tower": ["搭好底层", "完成中层", "完成塔顶"],
        "make_kong": ["翻牌并取补牌", "补牌归位"],
        "pour_by_language": ["第一次倒液", "第二次倒液", "第三次倒液", "机械臂复位"],
        "stack_bowls": ["两碗叠放", "三碗叠放"],
        "stack_blocks": ["两块堆叠", "三块堆叠"],
        "stack_blocks_by_language": ["按序堆叠两块", "按序堆叠三块"],
    }.get(task, ["完成任务"])


class NativeRewards:
    """Evaluate one layout. A reset creates a new instance and fresh monitors."""
    def __init__(self, task, layout, state, variant="standard", seed=0, eval_seed=2):
        self.task = task
        self.native_task = native_name(task, variant)
        self.steps = 0
        self.history = []
        self.differences = []
        if "right_arm" not in state.arms:
            self.differences.append("FR3 按单臂实测末端与 80 mm 夹爪开度判定，原生左右臂具名约束均作用于同一只 FR3。")
            two_hand = {
                "insert_key": "FR3 无法完成原生指令要求的双手交接。原生判定检查钥匙插入深度、位置及朝向。",
                "fill_pen_holder": "FR3 无法同时扶住笔筒和插笔。原生判定检查笔、笔筒姿态与机械臂复位。",
                "put_bottles_into_dustbin": "FR3 不能双手交接瓶子，仍需满足原生全部投放条件。",
                "pick_from_conveyor_by_image": "FR3 无法用两只夹爪同时抓篮子和目标。原生判定仍要求两者同时抬起且目标在篮内。",
            }
            if task in two_hand:
                self.differences.append(two_hand[task])
        else:
            self.differences.append("PiPER-X 左右臂分别按实测 gripper_base 位姿和 100 mm 夹爪开度判定。")
        config = SimpleNamespace(layout=layout, seed=seed, eval_seed=eval_seed)
        self.env = env = _task_class(self.native_task)(config, state)
        self.manager = rm = env.reward_manager
        if not isinstance(rm, RewardManager):
            raise TypeError("Expected the installed RoboDojo RewardManager")
        rm.initialize(env)
        rm.reset()
        rm.init_state()
        rng = np.random.get_state()
        try:
            descriptions = _Descriptions(1, {}, "seen", [seed])
            descriptions.initialize(env)
            self.instruction = str(descriptions.get_one_description()[0])
            env.run_reward()
            if hasattr(env, "get_score"):
                env.get_score()
        finally:
            np.random.set_state(rng)
        self.total_checks = self._pending()
        self.milestones = _milestones(task, rm)
        # The headset and the final combined check both award 20 points.
        # Track the entries themselves to identify independently earned items.
        self.paired_entries = list(rm.score_list[0]) if rm.score_meta[0]["mode"] == "paired" else []
        self.status = self._report(False, False)

    def _pending(self):
        rm = self.manager
        return len(rm.check_list[0]) + len(rm.final_check_list[0]) + len(rm.trigger_check_list[0])

    def step(self, final=False, after_action=None):
        if self.status["ended"] or self.env.unstable:
            return self.finish()
        self.steps += 1
        self.manager.step(env_idx_list=[0])
        if self.env.placement_monitor is not None:
            self.env.placement_monitor.snapshot_positions([0], self.manager.func_parser)
        # TaskEnv advances the support-arm queue after sensor sampling and
        # before checking success. Its stability guard may invalidate a trial.
        if after_action is not None:
            after_action()
            if self.env.unstable:
                return self.finish()
        terminal = final or self.steps >= self.env.step_lim or not self.env.success[0]
        # eval_client.is_episode_end samples every active slot before rerunning
        # terminal checks on the subset ending through failure or step limit.
        reward = self.manager.get_reward(final_check=False, env_idx_list=[0])[0]
        if terminal:
            return self.finish()
        return self._evaluate(reward, False)

    def finish(self):
        """Mirror eval_client.run_eval after the last (possibly zero) action."""
        if self.status["ended"] and self.status["invalid"] == self.env.unstable:
            return self.status
        # Unstable layouts are excluded from both terminal checks and scores.
        reward = 0.0 if self.env.unstable else self.manager.get_reward(final_check=True, env_idx_list=[0])[0]
        return self._evaluate(reward, True)

    def _evaluate(self, reward, terminal):
        success = bool(reward > 1 - 1e-3 and not self.env.unstable)
        ended = bool(terminal or success or not self.env.success[0])
        self.env.end_flag[0] = ended
        if ended:
            self.env.success[0] = success
        result = self._report(success, ended)
        if any(result[k] != self.status[k] for k in result if k != "steps"):
            self.history.append(dict(result))
        self.status = result
        return result

    def _report(self, success, ended):
        rm = self.manager
        # eval_client forces successful samples to 100, including binary tasks.
        score = None
        if not self.env.unstable:
            score = 100.0 if success else float(rm.get_score(reward_lst=[0.0])[0])
        checks = self.total_checks - self._pending()
        meta = rm.score_meta[0]
        count = meta.get("reported_count", rm.score_completed_count[0])
        if meta["mode"] == "paired":
            pending = {id(entry) for entry in rm.score_list[0]}
            completed = [name for name, entry in zip(("耳机归位", "电脑入架"), self.paired_entries)
                         if id(entry) not in pending]
            stage = "收纳电脑和耳机"
        else:
            total = len(self.milestones)
            # A single overall success check does not prove that any earlier
            # process score was earned (for example, lifting the key first).
            progress = count if meta["mode"] and self.total_checks == 1 else max(checks, count)
            completed = self.milestones[:progress]
            if progress < total:
                stage = self.milestones[progress]
                counter = f"{progress + 1}/{total}"
                if total > 1 and not stage.endswith(counter):
                    stage = f"{counter} · {stage}"
            else:
                stage = {"fill_egg_holder": "合上蛋盒并复位", "make_toast": "按下烤面包机拉杆并复位",
                         "fill_pen_holder": "保持笔筒直立并复位"}.get(self.task, "等待终态条件")
        if success:
            stage = "任务成功"
            if not completed or completed[-1] != "完成任务":
                completed.append("完成任务")
        elif self.env.unstable:
            stage = "场景无效"
        elif ended:
            stage = "达到步数上限" if self.steps >= self.env.step_lim else "任务未完成"
        triggers = [bool(row[3]) for row in (*rm.trigger_check_list[0], *rm.trigger_query_list[0])]
        if rm.score_trigger_meta[0]:
            triggers.append(bool(rm.score_trigger_meta[0]["pre_status"]))
        return dict(stage=stage, score=score, max_score=100, completed=completed, triggers=triggers,
                    steps=self.steps, step_limit=self.env.step_lim,
                    success=success, failed=ended and not success and not self.env.unstable,
                    ended=ended, invalid=self.env.unstable,
                    queries=[int(row[-1]) for row in (*rm.query_list[0], *rm.trigger_query_list[0])])
