"""GTK controls for the persistent experiment controller."""

from functools import cached_property
from pathlib import Path

from gi.repository import Gdk, GLib, Gtk, Pango

from evolution.desktop import (
    MANIFEST, MODES, REASONS, ROBOTS, ROOT, TASKS, button, column, label, result_text,
    scroll, styled, text_view, when,
)
from evolution.dropdown import Dropdown
from evolution.skill_plans import plan_choices

from .controller import Controller, DEFAULTS


STATES = {
    "IDLE": "空闲", "PENDING": "待执行", "QUEUED": "待执行", "LOADING": "加载中",
    "READY": "已就绪", "WAITING_AGENT": "等待 Agent", "RUNNING": "进行中", "PAUSED": "已暂停",
    "SUCCESS": "成功", "FAILED": "失败", "TIMEOUT": "超时", "REPORTING": "等待总结",
    "SAVING": "保存中", "TRANSITIONING": "切换中", "COMPLETED": "已完成", "ERROR": "异常",
    "INTERRUPTED": "已中断", "SKIPPED": "已跳过", "STOPPED": "已停止", "CANCELLED": "已取消",
}
MODE_HINTS = {
    "training": "动作推进仿真，可超出原生预算训练",
    "steps": "动作推进仿真，按原生步数结束",
    "realtime": "思考与操作共用原生时长",
    "explore": "按实际时间探索，原生预算后可继续",
}
PROMPT = ROOT / "prompts/skydive_experiment.md"


def state_name(value):
    return STATES.get((value or "").upper(), value or "—")


def duration(seconds):
    return f"{seconds:.1f} s" if seconds is not None else "—"


def budget_text(seconds):
    return f"{seconds:g} s" if seconds is not None else "—"


def line(*children):
    row = Gtk.Box(spacing=6)
    for child in children:
        row.add(child)
    return row


def number(value, minimum, maximum):
    field = Gtk.SpinButton.new_with_range(minimum, maximum, 1)
    field.set_numeric(True)
    field.set_value(value)
    field.set_width_chars(5)
    return field


class Automation(Gtk.Box):
    """Keep draft, selected historical batch and live controller state distinct."""

    def __init__(self, studio):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        self.studio = studio
        self.live = {}
        self.displayed = {}
        self.draft = None
        self.plans = {}
        self.plan_titles = {}
        self.operation = None
        self.updating = False
        self.preview_timer = None
        self.revision = 0
        self.valid = False
        self.previous_index = None
        self.selected_tasks = {studio.window.task}
        self.task_order = list(TASKS)
        self.arm_order = list(ROBOTS)
        self.fields = {}
        styled(self, "auto-page")
        body = Gtk.Box(spacing=12)
        self.pack_start(body, True, True, 0)
        self.form = self.configuration()
        self.form.set_hexpand(False)
        body.pack_start(self.form, False, False, 0)
        body.pack_start(self.queue_panel(), True, True, 0)
        body.pack_start(self.monitor(), False, False, 0)
        self.add(self.footer())
        self.show_tasks()
        self.set_status({})

    @cached_property
    def controller(self):
        # Construction opens the SQLite journal. Access from the Studio worker.
        return Controller()

    @property
    def busy(self):
        return bool(self.live.get("active") or self.operation)

    @property
    def batch(self):
        return self.history.get_active_id() or None

    def configuration(self):
        panel = styled(column(7), "studio-panel")
        panel.set_size_request(268, -1)
        self.task_count = label(expand=True)
        panel.add(line(label("实验配置", "studio-title"), self.task_count))
        self.task_count.set_xalign(1)
        self.category = Dropdown("任务分类", width=12)
        self.category.set_hexpand(True)
        self.category.append("", "全部分类")
        for name in MANIFEST["categories"]:
            self.category.append(name, name)
        self.category.set_active(0)
        self.category.connect("changed", self.show_tasks)
        select = button("全选", self.select_visible)
        clear = button("清空", self.clear_tasks)
        select.set_tooltip_text("将当前分类的全部任务加入队列")
        clear.set_tooltip_text("清空所有分类的已选任务")
        panel.add(line(self.category, select, clear))
        self.tasks = Gtk.ListStore(str, bool, str)
        table = self.task_table = Gtk.TreeView(model=self.tasks, headers_visible=False, search_column=2)
        check = Gtk.CellRendererToggle()
        check.connect("toggled", self.toggle_task)
        table.append_column(Gtk.TreeViewColumn("", check, active=1))
        text = Gtk.CellRendererText(ellipsize=Pango.EllipsizeMode.END, ypad=4)
        table.append_column(Gtk.TreeViewColumn("任务", text, text=2))
        table.set_tooltip_column(0)
        table.connect("row-activated", lambda _, path, __: self.toggle_task(None, path))
        task_list = scroll(table)
        task_list.set_min_content_height(119)
        panel.pack_start(task_list, True, True, 0)
        panel.add(Gtk.Separator())
        self.arms = {}
        for key, title in ROBOTS.items():
            field = Gtk.CheckButton(label=title, active=key == self.studio.window.robot)
            field.connect("toggled", self.changed)
            self.arms[key] = field
        panel.add(line(*self.arms.values()))
        self.add_field(panel, "mode", "实验模式", Dropdown("实验模式", MODES))
        self.mode_hint = label(expand=True)
        panel.add(self.mode_hint)
        self.budget = Gtk.Stack(homogeneous=False)
        custom = column(0)
        self.add_field(custom, "timeout_s", "实验时长 (秒)", number(DEFAULTS["timeout_s"], 1, 86400))
        self.budget.add_named(custom, "custom")
        self.native_summary = label("", "auto-budget", expand=True)
        self.budget.add_named(self.native_summary, "native")
        panel.add(self.budget)
        self.random = Gtk.CheckButton(label="随机")
        self.random.connect("toggled", self.changed)
        self.seeds = Gtk.Entry(text="0", placeholder_text="0,2-4", width_chars=7, hexpand=True)
        self.seeds.set_tooltip_text("输入布局编号，例如 0,2-4。勾选随机后填写每组抽取的布局数。")
        self.seeds.connect("changed", self.changed)
        self.random_count = number(1, 1, 1000)
        self.random_count.set_tooltip_text("每组随机抽取的布局数")
        self.random_count.connect("value-changed", self.changed)
        self.seed_stack = Gtk.Stack(homogeneous=False, hexpand=True)
        self.seed_stack.add_named(self.seeds, "fixed")
        self.seed_stack.add_named(self.random_count, "random")
        panel.add(line(label("布局种子"), self.seed_stack, self.random))
        self.add_field(panel, "repeats", "每组重复", number(1, 1, 1000))
        self.enable = Gtk.CheckButton(label="启用", active=True)
        self.enable.connect("toggled", self.changed)
        self.version = Dropdown("本批固定使用的技能方案", width=12)
        self.add_field(panel, "version", "技能方案", self.version, self.enable)
        network = Dropdown("从 Mac 访问时请选择工作站的局域网 IP", width=17)
        manual = self.studio.window.network
        for title, address in manual.get_model():
            network.append(address, title)
        network.set_active_id(manual.get_active_id() or "127.0.0.1")
        self.add_field(panel, "host", "Web 地址", network)
        extra = column(6)
        self.add_field(extra, "variant", "布局配置", Dropdown(
            "泛化随机只用于 Generalization 任务，其他任务使用标准布局", {"standard": "标准", "random": "泛化随机"}))
        self.add_field(extra, "eval_seed", "评测组", Dropdown("评测种子组", {str(i): str(i) for i in (2, 1, 0)}))
        self.add_field(extra, "agent_timeout_s", "Agent 超时 (秒)", number(DEFAULTS["agent_timeout_s"], 1, 86400))
        self.add_field(extra, "report_timeout_s", "等待总结 (秒)", number(DEFAULTS["report_timeout_s"], 0, 86400))
        self.add_field(extra, "retries", "失败重试", number(0, 0, 100))
        self.add_field(extra, "agent_name", "Agent", Gtk.Entry(text="Skydive", width_chars=10))
        self.add_field(extra, "agent_model", "模型版本", Gtk.Entry(placeholder_text="未指定", width_chars=10))
        expander = Gtk.Expander(label="布局、超时与 Agent 设置", spacing=8)
        expander.add(extra)
        panel.add(expander)
        self.inputs = [select, clear, table, *self.arms.values(), self.random, self.seed_stack, self.enable]
        self.inputs.extend(field for key, field in self.fields.items() if key not in ("timeout_s", "version"))
        self.updating = True
        self.fields["mode"].set_active_id(DEFAULTS["mode"])
        self.updating = False
        frame = scroll(panel)
        frame.set_size_request(270, -1)
        return styled(frame, "auto-settings")

    def add_field(self, panel, key, title, field, *suffix):
        field.set_hexpand(True)
        if key.endswith("_s"):
            field.set_digits(1)
        field.get_accessible().set_name(title)
        field.connect("value-changed" if isinstance(field, Gtk.SpinButton) else "changed", self.changed)
        self.fields[key] = field
        panel.add(line(label(title), field, *suffix))

    def show_tasks(self, *_):
        category = self.category.get_active_id()
        self.tasks.clear()
        for scene in MANIFEST["scenes"]:
            if not category or scene["category"] == category:
                key = scene["id"]
                self.tasks.append((key, key in self.selected_tasks, TASKS[key]))
        first = next((row.path for row in self.tasks if row[1]), None)
        if first is not None:
            self.task_table.scroll_to_cell(first, None, True, 0.2, 0)
        self.task_count.set_text(f"已选 {len(self.selected_tasks)} / {len(TASKS)}")

    def toggle_task(self, _, path):
        row = self.tasks[path]
        self.selected_tasks.symmetric_difference_update([row[0]])
        row[1] = row[0] in self.selected_tasks
        self.task_count.set_text(f"已选 {len(self.selected_tasks)} / {len(TASKS)}")
        self.changed()

    def select_visible(self):
        self.selected_tasks.update(row[0] for row in self.tasks)
        self.show_tasks()
        self.changed()

    def clear_tasks(self):
        self.selected_tasks.clear()
        self.show_tasks()
        self.changed()

    def config(self):
        config = dict(tasks=[key for key in self.task_order if key in self.selected_tasks],
                      robots=[key for key in self.arm_order if self.arms[key].get_active()],
                      seeds="random" if self.random.get_active() else self.seeds.get_text().strip(),
                      random_count=self.random_count.get_value_as_int(), skills_enabled=self.enable.get_active())
        for key, field in self.fields.items():
            if isinstance(field, Gtk.SpinButton):
                config[key] = field.get_value() if key.endswith("_s") else field.get_value_as_int()
            elif isinstance(field, Dropdown):
                value = field.get_active_id()
                config[key] = int(value) if value is not None and key in ("version", "eval_seed") else value
            else:
                config[key] = field.get_text().strip()
        return config

    def show_plans(self, version, *, historical=False):
        # A saved or running batch retains the exact version it used. Retired
        # versions only appear when viewing that batch, never as new choices.
        self.version.remove_all()
        for number, title in self.plans.items():
            self.version.append(str(number), title)
        if historical and version is not None and version not in self.plans:
            self.version.append(str(version), self.plan_titles.get(version, f"历史版本 · v{version}"))
        if not self.version.set_active_id(str(version)):
            if not self.enable.get_active():
                self.version.set_active(0)
            else:
                self.version.caption.set_text("请重新选择")
        self.version.set_tooltip_text(self.version.get_active_text() or "原方案已归档，请重新选择技能方案")

    def apply_config(self, config):
        self.updating = True
        self.selected_tasks = set(config["tasks"])
        self.task_order = list(dict.fromkeys([*config["tasks"], *TASKS]))
        self.arm_order = list(dict.fromkeys([*config["robots"], *ROBOTS]))
        self.category.set_active(0)
        self.show_tasks()
        for key, arm in self.arms.items():
            arm.set_active(key in config["robots"])
        self.random.set_active(config["seeds"] == "random")
        self.random_count.set_value(config.get("random_count", 1))
        if not self.random.get_active():
            self.seeds.set_text(str(config["seeds"]))
        self.enable.set_active(config["skills_enabled"])
        for key, field in self.fields.items():
            value = config.get(key, DEFAULTS.get(key))
            if key == "version":
                self.show_plans(value, historical=bool(self.batch))
            elif isinstance(field, Gtk.SpinButton):
                field.set_value(value)
            elif isinstance(field, Dropdown):
                if not field.set_active_id(str(value)):
                    field.set_active(-1)
            else:
                field.set_text(str(value or ""))
        self.updating = False
        self.changed()

    def queue_panel(self):
        panel = styled(column(9), "studio-panel")
        self.queue_title = label("实验队列", "studio-title", expand=True)
        self.export = button("导出 CSV / JSON", self.export_batch)
        panel.add(line(self.queue_title, self.export))
        self.history = Dropdown("当前队列与历史批次")
        self.history.set_hexpand(True)
        self.history.append("", "新建实验")
        self.history.set_active(0)
        self.history.connect("changed", self.choose_history)
        self.duplicate = button("复用配置", self.duplicate_batch)
        panel.add(line(self.history, self.duplicate))
        name = Gtk.Entry(max_length=80, width_chars=16, placeholder_text="例如 测试泛化性，留空按时间命名")
        self.add_field(panel, "batch_name", "批次名称", name)
        self.inputs.append(name)
        self.rows = Gtk.ListStore(*([str] * 9))
        self.queue = Gtk.TreeView(model=self.rows, enable_search=False, fixed_height_mode=True)
        self.queue.set_tooltip_column(8)
        self.queue.connect("row-activated", self.open_record)
        for i, (name, width) in enumerate((("编号", 37), ("任务", 90), ("机械臂", 59), ("种子", 38),
                                           ("原生预算", 69), ("状态", 72), ("结果", 43), ("耗时", 62))):
            cell = Gtk.CellRendererText(ellipsize=Pango.EllipsizeMode.END, ypad=5, xpad=4)
            col = Gtk.TreeViewColumn(name, cell, text=i)
            col.set_sizing(Gtk.TreeViewColumnSizing.FIXED)
            col.set_fixed_width(width)
            col.set_expand(i == 1)
            col.set_resizable(True)
            self.queue.append_column(col)
        frame = Gtk.ScrolledWindow()
        frame.add(self.queue)
        panel.pack_start(frame, True, True, 0)
        self.queue_note = label(expand=True)
        panel.add(self.queue_note)
        return panel

    def monitor(self):
        panel = styled(column(7), "studio-panel")
        panel.set_hexpand(False)
        panel.set_size_request(255, -1)
        self.phase = label("", "studio-version")
        panel.add(line(label("运行状态", "studio-title", expand=True), self.phase))
        self.current = label("", "studio-heading", expand=True)
        self.identity = label(expand=True)
        panel.add(self.current)
        panel.add(self.identity)
        panel.add(Gtk.Separator())
        self.agent = label(expand=True)
        self.agent.set_tooltip_text("根据最近的网页访问判断连接状态")
        self.agent.set_xalign(1)
        panel.add(line(label("固定 Web 入口", "studio-title"), self.agent))
        self.url = Gtk.Entry(editable=False, width_chars=12, placeholder_text="启动后显示访问链接")
        self.url.set_tooltip_text("完整链接含访问凭证，在 Mac 的浏览器中打开。")
        panel.add(self.url)
        self.copy_url = button("复制链接", lambda: self.copy(self.url.get_text(), "已复制访问链接"))
        self.open_url = button("打开网页", self.open_web)
        links = line(self.copy_url, self.open_url)
        links.set_homogeneous(True)
        panel.add(links)
        panel.add(button("复制 Skydive Prompt", self.copy_prompt))
        panel.add(Gtk.Separator())
        self.round_progress, self.batch_progress = Gtk.ProgressBar(), Gtk.ProgressBar()
        self.round_label, self.batch_label = label(expand=True), label(expand=True)
        self.clock = label()
        self.round_label.set_xalign(1)
        panel.add(line(self.clock, self.round_label))
        panel.add(self.round_progress)
        self.stage = label("", "auto-stage")
        self.native_remaining = label(expand=True)
        self.native_remaining.set_xalign(1)
        panel.add(line(self.stage, self.native_remaining))
        self.scores = label("", "studio-version", expand=True)
        self.scores.set_no_show_all(True)
        panel.add(self.scores)
        self.batch_label.set_xalign(1)
        panel.add(line(label("批次进度"), self.batch_label))
        panel.add(self.batch_progress)
        self.stats = label(expand=True)
        self.average = label(expand=True)
        panel.add(self.stats)
        panel.add(self.average)
        panel.add(label("实时日志", "studio-title"))
        self.logs = text_view()
        self.logs.set_left_margin(0)
        self.logs.set_right_margin(0)
        panel.pack_start(scroll(self.logs), True, True, 0)
        return panel

    def footer(self):
        self.start = button("启动自动实验", self.start_batch, "studio-primary")
        self.buttons = {}
        for key, title in (("pause", "暂停"), ("resume", "继续"), ("skip", "跳过当前任务"), ("stop", "停止实验")):
            self.buttons[key] = button(title, lambda action=key: self.command(action))
        self.notice = label(expand=True)
        self.save = button("保存配置", self.save_config)
        self.load = button("加载配置", self.load_config)
        return line(self.start, *self.buttons.values(), self.notice, self.load, self.save)

    def controls(self):
        state = self.live.get("state")
        blocked = self.studio.window.process is not None or self.studio.library.busy
        active = self.live.get("active") and not self.operation
        selected = bool(self.batch and self.displayed.get("batch_id") == self.batch)
        recovery = (selected and self.displayed.get("state") in ("INTERRUPTED", "STOPPED", "ERROR")
                    and any(not item.get("final") for item in self.displayed["rows"]))
        editable = not self.busy and not self.batch
        for field in self.inputs:
            field.set_sensitive(editable)
        self.version.set_sensitive(editable and self.enable.get_active())
        self.fields["timeout_s"].set_sensitive(editable and self.fields["mode"].get_active_id() in ("training", "explore"))
        self.history.set_sensitive(not self.busy)
        self.duplicate.set_sensitive(selected and not self.busy)
        self.load.set_sensitive(not self.busy)
        self.save.set_sensitive(self.valid or selected)
        self.export.set_sensitive(selected)
        self.start.set_sensitive(self.valid and editable and not blocked and "auto-refresh" not in self.studio.pending)
        self.buttons["pause"].set_sensitive(bool(active and state in ("WAITING_AGENT", "RUNNING")))
        self.buttons["resume"].set_label("恢复队列" if recovery else "继续")
        self.buttons["resume"].set_sensitive(bool((active and state == "PAUSED") or
                                                 (recovery and not self.busy and not blocked)))
        self.buttons["skip"].set_sensitive(bool(active and state in
            ("LOADING", "READY", "WAITING_AGENT", "RUNNING", "PAUSED", "REPORTING")))
        self.buttons["stop"].set_sensitive(bool(active))
        block_reason = "请先停止手动仿真或等待技能验证结束"
        self.start.set_tooltip_text(block_reason if blocked else None)
        if blocked and not self.busy and not self.batch:
            self.feedback(block_reason)
        elif self.notice.get_text() == block_reason:
            self.feedback("")

    def changed(self, *_):
        if self.updating:
            return
        if not self.enable.get_active() and self.version.get_active_id() is None and self.plans:
            self.version.set_active(0)
            return
        if self.version.get_active_id() is not None:
            self.version.set_tooltip_text(self.version.get_active_text())
        mode = self.fields["mode"].get_active_id()
        self.mode_hint.set_text(MODE_HINTS.get(mode, ""))
        self.budget.set_visible_child_name("custom" if mode in ("training", "explore") else "native")
        self.seed_stack.set_visible_child_name("random" if self.random.get_active() else "fixed")
        self.revision += 1
        self.valid = False
        self.controls()
        if self.preview_timer:
            GLib.source_remove(self.preview_timer)
            self.preview_timer = None
        if not self.busy and not self.batch:
            self.preview_timer = GLib.timeout_add(180, self.preview)

    def preview(self):
        self.preview_timer = None
        if self.busy or self.batch or self.studio.closing:
            return False
        revision = self.revision
        config = self.config()
        self.draft = config

        def show(rows, error=""):
            if revision != self.revision or self.busy or self.batch:
                return
            self.valid = bool(rows)
            self.set_status(dict(rows=rows, config=config, total=len(rows)))
            self.set_note(error or ("启动时随机抽取布局" if config["seeds"] == "random" else ""))
            self.controls()

        if not config["tasks"] or not config["robots"]:
            show([], "请至少选择一个任务和一种机械臂。")
        elif config["host"] is None:
            show([], "配置中的 IP 不可用，请重新选择 Web 地址。")
        elif config["version"] is None:
            show([], "原方案已归档，请重新选择技能方案或取消启用。")
        else:
            self.studio.query("auto-preview", lambda _: self.controller.preview(config), show,
                              lambda message: show([], message))
        return False

    def set_note(self, message):
        self.queue_note.set_text(message)
        self.queue_note.set_tooltip_text(message or None)

    def show_budget(self, status, row, config):
        # The worker measures both clocks. Do not advance either countdown
        # on the GUI while waiting for an agent or while physics is paused.
        clock = status.get("budget_clock") or row.get("budget_clock")
        budget = status.get("budget_s", row.get("budget_s"))
        remaining = status.get("remaining_s")
        self.clock.set_text({"simulation": "仿真时间", "wall": "实际时间"}.get(clock, "本轮预算"))
        left = f"剩余 {remaining:.2f} / {budget:g} s" if remaining is not None and budget else budget_text(budget)
        if not status.get("batch_id") and config.get("mode") in ("steps", "realtime"):
            left = "按任务原生预算"
        self.round_label.set_text(left)
        self.round_progress.set_fraction(min(1, max(0, 1 - remaining / budget)) if remaining is not None and budget else 0)
        self.round_label.set_tooltip_text(f"仿真时间 {duration(status.get('sim_s'))} · 实际用时 {duration(status.get('elapsed_s'))}")
        phase = status.get("budget_phase")
        self.stage.set_text("扩展阶段" if phase == "extended" else "原生阶段" if phase == "native" else "原生预算")
        self.stage.set_name("extended" if phase == "extended" else "native")
        native = status.get("native_budget_s", row.get("native_budget_s"))
        remaining = status.get("native_remaining_s")
        native_text = budget_text(native)
        if remaining is not None and native is not None:
            native_text = f"原生剩余 {remaining:.2f} / {native:g} s"
        elif not status.get("batch_id"):
            native_text = "见队列 · 25 Hz"
        self.native_remaining.set_text(native_text)
        self.native_remaining.set_tooltip_text(native_text)
        scores = []
        if status.get("native_invalid"):
            scores.append("原生无效")
        elif status.get("native_score") is not None or status.get("native_success") is not None:
            scores.append("原生" + result_text(status.get("native_success"), status.get("native_score")))
        if status.get("exploration_applicable"):
            scores.append("扩展" + result_text(status.get("exploration_success"), status.get("exploration_score")))
        self.scores.set_text("  /  ".join(scores))
        self.scores.set_tooltip_text(self.scores.get_text())
        self.scores.set_visible(bool(scores))

    def set_status(self, status):
        previous = self.displayed
        self.displayed = status
        rows = status.get("rows", [])
        index = status.get("index")
        config = status.get("config", {})
        draft = not status.get("batch_id")
        self.queue_title.set_text(f"实验队列  ·  {len(rows)}")
        self.update_rows(rows, previous.get("rows", []), draft, config.get("seeds") == "random")
        row = rows[0] if rows else {}
        limits = {item.get("native_step_limit") for item in rows}
        if len(limits) == 1 and row.get("native_step_limit") is not None:
            summary = f"原生预算   {row['native_step_limit']} 步  ·  {budget_text(row.get('native_budget_s'))}"
        else:
            summary = "原生预算   按队列中的任务分别计算"
        self.native_summary.set_text(summary)
        if index is not None and 0 <= index < len(rows):
            row = rows[index]
            if self.previous_index != index:
                self.queue.get_selection().select_path(index)
                self.queue.scroll_to_cell(Gtk.TreePath.new_from_indices([index]), None, False, 0, 0)
            self.current.set_text(TASKS.get(row["task"], row["task"]))
            self.identity.set_text(f"{ROBOTS.get(row['robot'])}   ·   种子 {row['seed']}   ·   {MODES.get(row['mode'], '')}")
        else:
            self.current.set_text("尚未开始" if draft else "—")
            self.identity.set_text(MODES.get(config.get("mode"), ""))
        self.previous_index = index
        self.identity.set_tooltip_text(status.get("experiment_id"))
        self.phase.set_text(state_name(status.get("state", "IDLE")))
        url = status.get("url") or ""
        if self.url.get_text() != url:
            self.url.set_text(url)
        self.copy_url.set_sensitive(bool(url))
        self.open_url.set_sensitive(bool(url))
        self.agent.set_text("Agent 已连接" if status.get("connected") else "Agent 未连接")
        self.show_budget(status, row, config)
        done, total = status.get("completed", 0), status.get("total", len(rows))
        self.batch_label.set_text(f"{done} / {total}")
        self.batch_progress.set_fraction(min(1, done / total) if total else 0)
        self.stats.set_text(f"成功  {status.get('successes', 0)}      失败  {status.get('failures', 0)}")
        self.stats.set_tooltip_text(f"异常 {status.get('errors', 0)} 次，跳过 {status.get('skipped', 0)} 次")
        self.average.set_text("平均完成时间   " + duration(status.get("average_s")))
        if previous.get("logs") != status.get("logs"):
            buf = self.logs.get_buffer()
            buf.set_text("\n".join(status.get("logs") or []))
            self.logs.scroll_to_iter(buf.get_end_iter(), 0, True, 0, 1)
        reason = status.get("reason")
        self.set_note(status.get("loading") or REASONS.get(reason, reason) or
                      ("双击已记录的实验可打开回放" if not draft else ""))

    def update_rows(self, rows, previous, draft, random_seeds):
        replace = len(rows) != len(self.rows)
        if replace:
            self.queue.set_model(None)
            self.rows.clear()
            self.previous_index = None
        for i, row in enumerate(rows):
            if not replace and not draft and row == previous[i]:
                continue
            arm = "FR3" if row["robot"] == "fr3" else "PiPER-X"
            task = TASKS.get(row["task"], row["task"])
            seed = "随机" if draft and random_seeds else str(row["seed"])
            result = state_name(row.get("outcome"))
            phase = state_name(row.get("state", "PENDING"))
            elapsed = "—" if draft or row["state"] == "PENDING" else duration(row.get("elapsed_s"))
            variant = "泛化随机" if row["variant"] == "random" else "标准"
            steps = row.get("native_step_limit")
            native = (f"{steps} 步" if steps is not None else "—", budget_text(row.get("native_budget_s")))
            tooltip = (f"{task} · {arm} · {variant} · 评测组 {row['eval_seed']} · 种子 {seed}\n"
                       f"第 {row.get('repeat', 1)} 轮 · 第 {row.get('attempt', 1)} 次尝试\n"
                       f"原生预算 (25 Hz) · {' · '.join(native)}\n"
                       f"{phase} · {result} · {elapsed}")
            if not draft and row.get("experiment_id"):
                tooltip += "\nExperiment ID  " + row["experiment_id"]
            if not draft and row.get("episode_id"):
                tooltip += "\nEpisode ID  " + row["episode_id"]
            values = (str(i + 1), task, arm, seed, "\n".join(native), phase, result, elapsed,
                      GLib.markup_escape_text(tooltip))
            if replace:
                self.rows.append(values)
            else:
                self.rows[i] = values
        if replace:
            self.queue.set_model(self.rows)

    def open_record(self, _, path, __):
        row = self.displayed["rows"][path.get_indices()[0]]
        if self.batch and row.get("episode_id") and row.get("state") != "PENDING":
            self.studio.records.open_source(row["episode_id"])

    def refresh(self):
        def read(store):
            return (plan_choices(store), plan_choices(store, include_archived=True),
                    self.controller.history(), self.controller.status())

        def display(data):
            plans, self.plan_titles, history, status = data
            initial = not self.live
            self.updating = True
            old_default = next(iter(self.plans), None)
            self.plans = plans
            default = next(iter(plans))
            if self.draft and self.draft.get("version") == old_default:
                self.draft["version"] = default
            version = self.config()["version"]
            if not self.batch and version == old_default:
                version = default
            self.show_plans(version, historical=bool(self.batch))
            selected = self.batch
            if status.get("active") or (initial and status.get("state") == "INTERRUPTED"):
                selected = status["batch_id"]
            if not self.batch:
                self.draft = self.config()
            self.history.remove_all()
            self.history.append("", "新建实验")
            for entry in history:
                title = state_name(entry["state"])
                bid = entry["batch_id"]
                if status.get("active") and bid == status.get("batch_id"):
                    title = "当前批次"
                name = entry["batch_name"]
                created = when(entry["created"])
                parts = [name]
                if created not in name:
                    parts.append(created)
                parts.append(title)
                if bid[:8] not in name:
                    parts.append(bid[:8])
                self.history.append(bid, "  ·  ".join(parts))
            if not selected or not self.history.set_active_id(selected):
                self.history.set_active(0)
            self.updating = False
            self.observe(status)
            if not status.get("active"):
                self.choose_history()

        self.start.set_sensitive(False)
        self.studio.query("auto-refresh", read, display, self.error)

    def choose_history(self, *_):
        if self.updating or self.busy:
            return
        batch = self.batch
        self.history.set_tooltip_text(batch or "当前队列与历史批次")
        if not batch and self.draft and self.displayed.get("batch_id"):
            self.apply_config(self.draft)
            return
        if batch and not self.displayed.get("batch_id"):
            self.draft = self.config()
        self.changed()
        if batch:
            def display(status):
                if self.batch == batch and not self.busy:
                    self.apply_config(status["config"])
                    self.set_status(status)
                    self.controls()

            self.studio.query("auto-history", lambda _: self.controller.status(batch), display, self.error)

    def duplicate_batch(self):
        self.draft = dict(self.displayed["config"], batch_name="")
        self.history.set_active(0)

    def observe(self, status):
        old = self.live
        self.live = status
        active = status.get("active")
        if active:
            if self.batch != status["batch_id"]:
                self.updating = True
                if not self.history.set_active_id(status["batch_id"]):
                    self.history.insert(1, status["batch_id"], status["batch_name"] + "  ·  当前批次")
                    self.history.set_active(1)
                self.updating = False
            if (self.displayed.get("batch_id") != status["batch_id"]
                    or self.fields["batch_name"].get_text() != status["batch_name"]):
                self.apply_config(status["config"])
            self.set_status(status)
        elif old.get("active"):
            self.set_status(status)
            self.refresh()
        elif self.batch and self.batch == status.get("batch_id") == self.displayed.get("batch_id"):
            self.set_status(status)
        if bool(old.get("active")) != bool(active):
            self.studio.refresh_version()
        if old.get("completed") != status.get("completed") and self.studio.records.get_mapped():
            self.studio.records.batches.on_progress(status.get("batch_id"))
        self.sync_controls()

    def sync_controls(self):
        self.studio.library.update_controls()
        self.controls()

    def poll(self):
        monitor_web = self.get_mapped() and self.live.get("online") and self.batch == self.live.get("batch_id")
        if (self.live.get("active") or monitor_web) and not self.operation and "auto-status" not in self.studio.pending:
            self.studio.query("auto-status", lambda _: self.controller.status(), self.observe, self.error)
        self.controls()

    def run(self, action, operation, callback):
        if self.operation:
            return
        self.operation = action
        if action == "start" or (action == "resume" and not self.live.get("active")):
            self.set_note("正在启动调度器…")
        self.sync_controls()

        def done(result):
            self.operation = None
            callback(result)
            self.sync_controls()

        def failed(message):
            self.operation = None
            self.sync_controls()
            self.studio.error(message)
            self.refresh()

        self.studio.query("auto-operation", lambda _: operation(), done, failed)

    def prepare_manual(self, launch):
        def ready(_):
            self.url.set_text("")
            self.copy_url.set_sensitive(False)
            self.open_url.set_sensitive(False)
            launch()

        self.run("manual", lambda: self.controller.close_web(), ready)

    def start_batch(self):
        if self.start.get_sensitive():
            config = self.config()
            self.run("start", lambda: self.controller.status(self.controller.start(config)), self.started)

    def started(self, status):
        self.observe(status)
        self.refresh()

    def command(self, action):
        if not self.buttons[action].get_sensitive():
            return
        if action == "resume" and not self.live.get("active"):
            batch = self.batch
            self.run(action, lambda: self.controller.status(self.controller.resume(batch)), self.started)
            return

        batch_id = self.live["batch_id"]
        experiment_id = self.live.get("experiment_id")

        def send():
            self.controller.command(action, batch_id=batch_id, experiment_id=experiment_id)
            return self.controller.status()

        self.run(action, send, self.observe)

    def choose_file(self, title, action):
        dialog = Gtk.FileChooserDialog(title=title, transient_for=self.studio.window, action=action)
        dialog.add_buttons("取消", Gtk.ResponseType.CANCEL, title, Gtk.ResponseType.OK)
        if action == Gtk.FileChooserAction.SAVE:
            dialog.set_do_overwrite_confirmation(True)
            dialog.set_current_name("roborua-experiment.json")
        filename = dialog.get_filename() if dialog.run() == Gtk.ResponseType.OK else None
        dialog.destroy()
        return Path(filename) if filename else None

    def save_config(self):
        path = self.choose_file("保存配置", Gtk.FileChooserAction.SAVE)
        if path:
            config = self.displayed["config"] if self.batch else self.config()
            self.studio.query("auto-save", lambda _: self.controller.save_config(config, path),
                              lambda _: self.feedback(f"已保存 {path}"))

    def load_config(self):
        path = self.choose_file("加载配置", Gtk.FileChooserAction.OPEN)

        def apply(config):
            if not self.busy:
                self.history.set_active(0)
                self.apply_config(config)
                self.feedback(f"已加载 {path}")

        if path:
            self.studio.query("auto-load", lambda _: self.controller.load_config(path), apply)

    def export_batch(self):
        batch = self.batch
        folder = self.choose_file("导出到文件夹", Gtk.FileChooserAction.SELECT_FOLDER)
        if folder and batch:
            self.studio.query("auto-export", lambda _: self.controller.export(batch, folder),
                              lambda _: self.feedback(f"已导出 CSV 和 JSON 至 {folder}"))

    def feedback(self, text):
        self.notice.set_text(text)
        self.notice.set_tooltip_text(text)

    def error(self, message):
        self.feedback(message)
        self.set_note(message)

    def copy(self, text, message):
        clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        clipboard.set_text(text, -1)
        clipboard.store()
        self.feedback(message)

    def copy_prompt(self):
        try:
            self.copy(PROMPT.read_text(encoding="utf-8"), "已复制 Skydive Prompt")
        except OSError as exc:
            self.studio.error(str(exc))

    def open_web(self):
        try:
            Gtk.show_uri_on_window(self.studio.window, self.url.get_text(), Gdk.CURRENT_TIME)
        except GLib.Error:
            self.feedback("请复制链接到浏览器")

    def shutdown(self):
        if self.preview_timer:
            GLib.source_remove(self.preview_timer)
