"""Seed controls and local evaluation readout for the GTK launcher."""
import json
import secrets

from gi.repository import Gtk, Pango

from evolution.dropdown import Dropdown
from seed_layout import available_seeds, instruction, load_layout, variants


def text(value, style="hint"):
    label = Gtk.Label(label=value, xalign=0)
    label.get_style_context().add_class(style)
    return label


def button(title, callback):
    widget = Gtk.Button(label=title)
    widget.get_style_context().add_class("remote-button")
    widget.connect("clicked", callback)
    return widget


class SeedControls(Gtk.Box):
    def __init__(self, saved, reset, changed):
        super().__init__(spacing=9)
        self.get_style_context().add_class("seed-controls")
        self.changed = changed
        self.refreshing = False
        self.task = None
        self.current_seed = None
        self.saved = saved
        self.options = Gtk.Box(spacing=9, hexpand=False)
        self.pack_start(self.options, False, False, 0)
        self.variant = Dropdown("Generalization 任务另有原生随机配置")
        self.group = Dropdown("RoboDojo 评测种子组（eval_seed）", {str(i): str(i) for i in range(3)})
        self.seed = Dropdown("原生布局编号（layout ID）。随机模式每次启动时抽取。")
        self.variant.caption.set_width_chars(7)
        self.seed.caption.set_width_chars(4)
        if not self.group.set_active_id(str(saved.get("eval_seed", 2))):
            self.group.set_active_id("2")
        for title, widget in (("配置", self.variant), ("评测组", self.group), ("种子", self.seed)):
            self.options.add(text(title, "field-title"))
            self.options.add(widget)
        self.variant.connect("changed", self.refresh_ids)
        self.group.connect("changed", self.refresh_ids)
        self.seed.connect("changed", self.on_change)
        self.replay = button("重置当前", lambda _: reset(False))
        self.shuffle = button("随机重置", lambda _: reset(True))
        self.replay.set_tooltip_text("保存本次结果，用相同任务、配置和种子重新启动")
        self.shuffle.set_tooltip_text("保存本次结果，在当前评测组抽取另一个布局并重新启动")
        self.pack_end(self.shuffle, False, False, 0)
        self.pack_end(self.replay, False, False, 0)

    def select_task(self, task):
        if task == self.task:
            return
        variant = self.variant.get_active_id() or self.saved.get("variant", "standard")
        self.task = task
        self.refreshing = True
        self.variant.remove_all()
        self.variant.append("standard", "标准")
        if "random" in variants(task):
            self.variant.append("random", "泛化随机")
        if variant != "random" or not self.variant.set_active_id("random"):
            self.variant.set_active_id("standard")
        self.variant.set_sensitive(len(variants(task)) > 1)
        self.refreshing = False
        self.refresh_ids()

    def refresh_ids(self, *_args):
        if self.refreshing:
            return
        self.refreshing = True
        selected = self.seed.get_active_id() or str(self.saved.get("seed_mode", "0"))
        self.ids = available_seeds(self.task, self.variant.get_active_id(), int(self.group.get_active_id()))
        self.seed.remove_all()
        self.seed.append("random", "随机")
        for value in self.ids:
            self.seed.append(str(value), str(value))
        if not self.seed.set_active_id(selected):
            self.seed.set_active_id(str(self.ids[0]))
        self.refreshing = False
        self.on_change()

    def on_change(self, *_args):
        if not self.refreshing:
            self.current_seed = None
            self.changed()

    def resolve(self, reset=None):
        selected = self.seed.get_active_id()
        if reset == "same" and self.current_seed is not None:
            return self.current_seed
        if reset == "random" or selected == "random":
            exclude = self.current_seed
            if exclude is None and selected.isdigit():
                exclude = int(selected)
            choices = [s for s in self.ids if s != exclude] if reset == "random" else self.ids
            value = secrets.choice(choices or self.ids)
            if reset == "random" and selected != "random":
                self.seed.set_active_id(str(value))
        else:
            value = int(selected)
        self.current_seed = value
        return value

    def config(self):
        return dict(variant=self.variant.get_active_id(), eval_seed=int(self.group.get_active_id()),
                    seed_mode=self.seed.get_active_id(), seed=self.current_seed)

    def description(self):
        seed = self.current_seed
        if seed is None:
            selected = self.seed.get_active_id()
            if selected == "random":
                return "启动时随机选择布局并显示对应任务指令。"
            seed = int(selected)
        variant = self.variant.get_active_id()
        layout = load_layout(self.task, seed, variant, int(self.group.get_active_id()))
        return instruction(self.task, layout, variant)

    def set_phase(self, phase, busy):
        self.options.set_sensitive(not busy)
        self.replay.set_sensitive(phase == "running" or (not busy and self.current_seed is not None))
        self.shuffle.set_sensitive(phase == "running" or not busy)


class Results(Gtk.Box):
    def __init__(self):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.get_style_context().add_class("experiment")
        self.data = None
        self.modified = None
        top = Gtk.Box(spacing=16)
        self.add(top)
        self.outcome = text("", "outcome")
        self.outcome.set_ellipsize(Pango.EllipsizeMode.END)
        top.pack_start(self.outcome, True, True, 0)
        self.elapsed = text("", "field-title")
        top.pack_end(self.elapsed, False, False, 0)
        self.score = text("", "score-number")
        top.pack_end(self.score, False, False, 0)
        self.progress = Gtk.ProgressBar()
        self.add(self.progress)
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_min_content_height(92)
        self.pack_start(scroll, True, True, 0)
        details = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        scroll.add(details)
        self.phase = self.line(details, "phase-text")
        self.done = self.line(details, "field-title")
        self.goal = self.line(details, "instruction")
        self.feedback = self.line(details, "hint")

    @staticmethod
    def line(box, style):
        label = text("", style)
        label.set_line_wrap(True)
        label.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
        label.set_max_width_chars(1)
        label.set_selectable(True)
        box.pack_start(label, False, False, 0)
        return label

    def begin(self, task_name, config, goal):
        self.modified = self.data = None
        self.title = f"{task_name}  ·  组 {config['eval_seed']}  ·  种子 {config['seed']}"
        self.outcome.set_name("pending")
        self.outcome.set_text(self.title)
        self.elapsed.set_text("00:00")
        self.score.set_text("— / 100")
        self.progress.set_fraction(0)
        self.phase.set_text("正在初始化物理场景…")
        self.done.set_text("已完成　—")
        self.goal.set_text(goal)
        self.feedback.set_text("")

    def read(self, path):
        if not path:
            return
        try:
            modified = path.stat().st_mtime_ns
            if self.modified == modified:
                return
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.data, self.modified = data, modified
        score = data["score"]
        self.score.set_text(f"{score:g} / {data['max_score']}" if score is not None else "无效样本")
        self.progress.set_fraction((score or 0) / data["max_score"])
        seconds = int(data["elapsed_s"])
        self.elapsed.set_text(f"{seconds // 60:02d}:{seconds % 60:02d}")
        phase = data["stage"]
        if data.get("reason"):
            phase = f"{phase}　·　{data['reason']}"
        elif data["support_phase"] and (not data["ended"] or data["invalid"]):
            phase = f"{data['support_phase']}　·　{phase}"
        self.phase.set_text(phase)
        self.outcome.set_text(self.title)
        self.outcome.set_name("success" if data["success"] else "pending")
        self.done.set_text("已完成　" + ("、".join(data["completed"]) or "—"))
        self.goal.set_text(data["instruction"])
        footer = f"评测步 {data['steps']} / {data['step_limit']}　·　仿真时间 {data['simulation_s']:.2f} 秒"
        if data["ended"]:
            footer += "　·　结果已保存"
        self.feedback.set_text(footer)
        self.feedback.set_tooltip_text(str(path))
