"""GTK 3 management pages for the local RoboRUA Sim launcher."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk, Pango

from . import ROOT
from .dropdown import Dropdown
from .skill_plans import plan_choices
from .store import Store
from .skill_bundle import render_program


MANIFEST = json.loads((ROOT / "scene_manifest.json").read_text())
TASKS = {s["id"]: s["title_zh"] for s in MANIFEST["scenes"]}
ROBOTS = {"fr3": "Franka FR3", "piper_x": "PiPER-X"}
MODES = {"training": "技能训练", "steps": "动作步数", "realtime": "实时评测", "explore": "自由探索"}
RESULTS = {True: "成功", False: "失败", None: "未判定"}
REASONS = {"training_timeout": "训练预算耗尽", "native_timeout": "原生预算耗尽",
           "wall_timeout": "实际时间预算耗尽", "agent_timeout": "等待 Agent 超时"}


def styled(widget, name):
    widget.get_style_context().add_class(name)
    return widget


def column(spacing=10):
    return Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=spacing)


def label(value="", style="studio-muted", *, expand=False):
    item = styled(Gtk.Label(label=value, xalign=0), style)
    if expand:
        item.set_hexpand(True)
        item.set_ellipsize(Pango.EllipsizeMode.END)
        item.set_max_width_chars(1)
    return item


def button(title, callback, style="studio-button"):
    item = styled(Gtk.Button(label=title), style)
    item.connect("clicked", lambda _: callback())
    return item


def combo(options, title):
    return Dropdown(title, options)


def scroll(widget):
    frame = Gtk.ScrolledWindow()
    # NEVER makes a TextView's last wrapped line width the minimum pane width.
    horizontal = Gtk.PolicyType.AUTOMATIC if isinstance(widget, Gtk.TextView) else Gtk.PolicyType.NEVER
    frame.set_policy(horizontal, Gtk.PolicyType.AUTOMATIC)
    frame.add(widget)
    return frame


def text_view():
    view = Gtk.TextView(editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR,
                        left_margin=15, right_margin=15, top_margin=12, bottom_margin=12)
    buf = view.get_buffer()
    buf.create_tag("section", foreground="#195ac1", weight=Pango.Weight.BOLD, pixels_below_lines=4)
    buf.create_tag("code", family="monospace", foreground="#14345f")
    return view


def formatted(value):
    if value is None or value == "" or value == [] or value == {}:
        return "未记录"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)


def sections(view, *entries):
    buf = view.get_buffer()
    buf.set_text("")
    for title, value in entries:
        buf.insert_with_tags_by_name(buf.get_end_iter(), title + "\n", "section")
        text = formatted(value) + "\n\n"
        if isinstance(value, (dict, list)) or title in ("调用示例", "skill.py", "examples.py") or title.startswith("第 "):
            buf.insert_with_tags_by_name(buf.get_end_iter(), text, "code")
        else:
            buf.insert(buf.get_end_iter(), text)
    view.props.vadjustment.set_value(0)


def when(timestamp):
    return datetime.fromtimestamp(timestamp).strftime("%m-%d %H:%M:%S") if timestamp else "时间未知"


def result_text(success, score=None):
    verdict = RESULTS.get(success, "未判定")
    return verdict if score is None else f"{verdict} · {score}"


def learning_result(episode):
    return episode.get("learning_success", episode.get("success"))


def evaluation_summary(episode, *, scores=False, overall=True):
    native = episode.get("native") or {}
    metrics = episode.get("metrics") or {}
    native_score = episode.get("native_score") if scores else None
    extended_score = episode.get("extended_score") if scores else None
    invalid = native.get("invalid") or metrics.get("native_invalid")
    parts = ["原生无效" if invalid else "原生" + result_text(episode.get("success"), native_score)]
    if episode.get("extended_success") is not None or extended_score is not None:
        parts.append("扩展" + result_text(episode.get("extended_success"), extended_score))
    if scores and overall:
        parts.append("综合判定 · " + result_text(learning_result(episode)))
    return "   /   ".join(parts)


def supported(skill):
    return " / ".join(ROBOTS.get(r, r) for r in skill.get("robots", [])) or "机型未记录"


def comparison(validation):
    lines = []
    for robot, result in validation.get("robots", {}).items():
        base, skill = result.get("baseline"), result.get("skill")
        lines.append(ROBOTS.get(robot, robot) + (" · 已通过" if result.get("passed") else " · 未通过"))
        lines.extend(result.get("reasons", []))
        if result.get("trial"):
            trial = result["trial"]
            lines.append(f"技能执行 {trial.get('simulation_s', '—')} 秒 · 运动调用 {trial.get('motion_calls', '—')} 次")
            lines.append("整任务原生结果  " + result_text(trial.get("native_success"), trial.get("native_score")))
        if base and skill:
            lines.append(f"配对实验 {skill['trials']} 次   ·   基础动作 → 技能")
            for key, title, unit in (("success_rate", "子任务成功率", "%"), ("wall_s", "实际耗时", "秒"),
                                     ("simulation_s", "仿真耗时", "秒"), ("submissions", "代码提交", "次"),
                                     ("motion_calls", "动作调用", "次"), ("operation_mm", "示范末态复现误差", "mm"),
                                     ("final_tcp_xy_mm", "末端到目标中心 XY 距离", "mm"),
                                     ("localization_xy_mm", "视觉定位误差", "mm")):
                a, b = base.get(key), skill.get(key)
                if a is None and b is None:
                    continue
                fmt = ".1%" if unit == "%" else ".4g"
                values = ["未记录" if x is None else format(x, fmt) for x in (a, b)]
                suffix = "" if unit == "%" else f" {unit}"
                lines.append(f"{title}   {values[0]} → {values[1]}{suffix}")
    for reason in validation.get("reasons", []):
        if reason not in lines:
            lines.append(reason)
    return "\n".join(lines)


def short_combo(title):
    return Dropdown(title)


class Browser(Gtk.TreeView):
    """Click anywhere on a row to inspect it and toggle its check mark."""

    def __init__(self, on_select, on_check=None):
        self.rows = Gtk.ListStore(str, bool, bool, str, str)
        super().__init__(model=self.rows, headers_visible=False, enable_search=False)
        self.on_select = on_select
        self.on_check = on_check
        self.get_selection().connect("changed", self.changed)
        if on_check:
            check = Gtk.CellRendererToggle()
            check.connect("toggled", lambda _, path: self.toggle(path))
            self.append_column(Gtk.TreeViewColumn("", check, active=1, activatable=2, sensitive=2))
            self.connect("button-press-event", self.click_row)
            self.connect("row-activated", lambda _, path, column: self.toggle(path))
        text = Gtk.CellRendererText(wrap_mode=Pango.WrapMode.WORD_CHAR, wrap_width=220, ypad=9, xpad=7)
        col = Gtk.TreeViewColumn("", text, markup=3)
        col.set_sizing(Gtk.TreeViewColumnSizing.FIXED)
        col.set_fixed_width(1)
        col.set_expand(True)
        col.connect("notify::width", self.wrap_text, text)
        self.append_column(col)
        self.set_tooltip_column(4)

    @staticmethod
    def wrap_text(col, _, text):
        # Let the allocated column determine row height, even for long unbroken IDs.
        width = max(1, col.get_width() - 2 * text.props.xpad - 4)
        if text.props.wrap_width != width:
            text.props.wrap_width = width
            col.queue_resize()

    def current(self):
        model, it = self.get_selection().get_selected()
        return model[it][0] if it is not None else None

    def changed(self, _):
        if self.current():
            self.on_select(self.current())

    def toggle(self, path):
        row = self.rows[path]
        if row[2]:
            self.on_check(row[0])

    def click_row(self, _, event):
        if event.button != 1:
            return False
        # GDK sends an extra event after a double or triple press.
        if event.type != Gdk.EventType.BUTTON_PRESS:
            return True
        hit = self.get_path_at_pos(int(event.x), int(event.y))
        if not hit:
            return False
        path = hit[0]
        self.grab_focus()
        self.set_cursor(path)
        self.toggle(path)
        # A toggle can remove the row from a filtered view. Consume the event
        # before GTK can activate the checkbox at the same location again.
        return True

    @staticmethod
    def entry(key, title, meta, *, checked, enabled=True, result="", verdict="", success=None):
        heading = f"<b>{GLib.markup_escape_text(title)}</b>"
        if verdict:
            color = {True: "#087660", False: "#ad3947"}.get(success, "#526b8b")
            heading += (f'    <span foreground="{color}" weight="bold" allow_breaks="false">'
                        f'{GLib.markup_escape_text(verdict)}</span>')
        lines = [heading]
        if result:
            lines.append(GLib.markup_escape_text(result))
        lines.append(f'<span size="small" foreground="#536c8b">{GLib.markup_escape_text(meta)}</span>')
        hint = "\n".join(part for part in (title, verdict, result, meta, key) if part)
        return key, checked, enabled, "\n".join(lines), GLib.markup_escape_text(hint)

    def fill(self, entries):
        active = self.current()
        self.rows.clear()
        index = 0
        for entry in entries:
            if entry[0] == active:
                index = len(self.rows)
            self.rows.append(entry)
        if len(self.rows):
            self.get_selection().select_path(index)
        else:
            self.on_select(None)


class Replay(Gtk.Box):
    def __init__(self):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.actions = []
        self.timer = None
        self.camera = short_combo("回放相机")
        self.camera.set_hexpand(False)
        self.camera.caption.set_width_chars(13)
        self.camera.connect("changed", self.show_action)
        controls = Gtk.Box(spacing=7)
        self.play = button("播放", self.toggle)
        self.position = label("", "studio-title", expand=True)
        for w in (self.play, self.position, self.camera):
            controls.add(w)
        self.add(controls)
        self.line = Gtk.Box(spacing=8)
        self.slider = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 1, 2, 1)
        self.slider.set_draw_value(False)
        self.slider.set_round_digits(0)
        self.slider.set_hexpand(True)
        self.slider.connect("value-changed", self.show_action)
        self.line.add(button("上一步", lambda: self.move(-1)))
        self.line.add(self.slider)
        self.line.add(button("下一步", lambda: self.move(1)))
        self.add(self.line)
        frames = Gtk.Box(spacing=10, homogeneous=True)
        self.frames = {}
        for key in ("before", "after"):
            box = styled(column(3), "studio-frame")
            image, caption = Gtk.Image(), label(expand=True)
            caption.set_xalign(.5)
            preview = styled(Gtk.Button(), "studio-preview")
            preview.add(image)
            preview.connect("clicked", self.enlarge, key)
            box.add(preview)
            box.add(caption)
            frames.add(box)
            self.frames[key] = (image, caption)
        self.add(frames)
        self.detail = text_view()
        self.pack_start(scroll(self.detail), True, True, 0)
        self.connect("unmap", lambda _: self.stop())

    def load(self, actions):
        self.stop()
        self.actions = actions
        previous = self.camera.get_active_id()
        self.camera.remove_all()
        names = dict.fromkeys(name for action in actions for phase in ("before", "after")
                              for name in (action.get(phase) or {}).get("cameras", {}))
        for name in names:
            self.camera.append(name, name)
        if not previous or not self.camera.set_active_id(previous):
            self.camera.set_active(0)
        self.slider.set_range(1, max(2, len(actions)))
        self.slider.set_value(1)
        self.line.set_sensitive(len(actions) > 1)
        self.play.set_sensitive(len(actions) > 1)
        self.show_action()

    def stop(self):
        if self.timer:
            GLib.source_remove(self.timer)
            self.timer = None
        self.play.set_label("播放")

    def toggle(self):
        if self.timer:
            self.stop()
            return
        if self.slider.get_value() >= len(self.actions):
            self.slider.set_value(1)
        self.play.set_label("暂停")
        self.timer = GLib.timeout_add(1100, self.move, 1)

    def move(self, step):
        n = self.slider.get_value() + step
        self.slider.set_value(min(len(self.actions), max(1, n)))
        if n >= len(self.actions):
            self.stop()
            return False
        return True

    def enlarge(self, _, key):
        self.stop()
        image, caption = self.frames[key]
        dialog = Gtk.Dialog(transient_for=self.get_toplevel(), title=caption.get_text(), modal=True)
        dialog.add_button("关闭", Gtk.ResponseType.CLOSE)
        dialog.get_content_area().add(Gtk.Image.new_from_file(image.path))
        dialog.show_all()
        dialog.run()
        dialog.destroy()

    def show_action(self, *_):
        index = int(self.slider.get_value()) - 1
        action = self.actions[index] if 0 <= index < len(self.actions) else {}
        status = {True: "完成", False: "失败"}.get(action.get("ok"), "状态未知")
        self.position.set_text(f"{index + 1} / {len(self.actions)}   {action.get('name', '')} · {status}"
                               if action else "暂无动作记录")
        camera = self.camera.get_active_id()
        for key, title in (("before", "动作前"), ("after", "动作后")):
            frame = action.get(key) or {}
            image, caption = self.frames[key]
            files = frame.get("cameras", {}).get(camera) or {}
            time = frame.get("sim_time")
            note = f"  ·  {time:.3f} s" if isinstance(time, (int, float)) else ""
            image.path = files.get("rgb") or ""
            try:
                image.set_from_pixbuf(GdkPixbuf.Pixbuf.new_from_file_at_scale(image.path, 290, 149, True))
            except GLib.Error:
                image.path = ""
                image.set_from_icon_name("image-missing-symbolic", Gtk.IconSize.DIALOG)
                note += "  ·  关键帧缺失"
            caption.set_text(title + note)
            image.get_parent().set_sensitive(bool(image.path))
            image.get_parent().set_tooltip_text("打开原图" if image.path else None)
        cell = action.get("cell")
        details = [("调用参数" + (f" · 第 {cell + 1} 段代码" if isinstance(cell, int) else ""),
                    {"args": action.get("args"), "kwargs": action.get("kwargs")})]
        if action.get("error"):
            details.append(("失败原因", action["error"]))
        details.append(("执行结果", action.get("result")))
        details.append(("执行信息", {k: action[k] for k in ("id", "parent", "started", "ended", "recovery_of")
                                     if k in action}))
        for key, title in (("before", "动作前状态"), ("after", "动作后状态")):
            details.append((title, action.get(key)))
        sections(self.detail, *details if action else [("执行轨迹", "此实验没有可回放的基础动作。")])


class Records(Gtk.Box):
    def __init__(self, studio):
        from .record_batches import BatchBar

        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        self.studio = studio
        self.episodes = {}
        self.selected = set()
        self.deleting = False
        self.drafts = {}
        self.loaded = None
        self.updating = False
        self.batches = BatchBar(self)
        self.plan_titles = {}
        self.add(self.batches)
        self.search = Gtk.SearchEntry(placeholder_text="在本批中搜索任务、实验 ID 或评价", hexpand=True)
        self.robot = Dropdown("机械臂", {"": "全部机型", **ROBOTS})
        self.mode = Dropdown("实验模式", {"": "全部模式", **MODES})
        self.outcome = Dropdown("实验结果", {"": "全部结果", "ok": "原生成功", "failed": "原生失败", "unknown": "原生未判定",
                              "extended_ok": "扩展成功", "extended_failed": "扩展失败",
                              "learning_ok": "综合判定成功", "learning_failed": "综合判定失败"})
        self.version = Dropdown("技能方案", {"": "全部方案"}, width=16)
        self.marked = Gtk.CheckButton(label="只看标记")
        filters = Gtk.Box(spacing=10)
        self.filters = (self.robot, self.mode, self.outcome, self.version)
        for field in (self.search, *self.filters, self.marked, button("刷新", self.refresh)):
            filters.add(field)
        for item in (self.search, *self.filters):
            item.connect("changed", self.filter)
        self.marked.connect("toggled", self.filter)
        self.add(filters)
        body = self.body = styled(Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL), "record-split")
        body.set_wide_handle(True)
        body.set_position(424)
        self.pack_start(body, True, True, 0)
        left = styled(column(), "studio-panel")
        left.set_size_request(300, -1)
        body.pack1(left, resize=True, shrink=False)
        toolbar = Gtk.Box(spacing=6)
        self.count = label("", "studio-title", expand=True)
        toolbar.add(self.count)
        self.toggle_selection = button("全选", self.select_all)
        self.toggle_selection.set_tooltip_text("切换当前筛选结果中已结束实验的勾选状态")
        toolbar.add(self.toggle_selection)
        self.delete_button = button("删除已选", self.delete_selected)
        self.delete_button.set_tooltip_text("删除已勾选的实验记录，包括筛选隐藏的已选记录")
        toolbar.add(self.delete_button)
        left.add(toolbar)
        self.list = Browser(self.select, self.check)
        left.pack_start(scroll(self.list), True, True, 0)
        self.checked = label()
        left.add(self.checked)
        self.content = styled(Gtk.Stack(homogeneous=False), "studio-panel")
        body.pack2(self.content, resize=True, shrink=False)
        right = column()
        empty = column()
        empty.set_halign(Gtk.Align.CENTER)
        empty.set_valign(Gtk.Align.CENTER)
        self.empty_title = label("", "studio-heading")
        self.empty_note = label()
        empty.add(self.empty_title)
        empty.add(self.empty_note)
        self.content.add_named(empty, "empty")
        self.content.add_named(right, "details")
        self.title = label("", "studio-heading", expand=True)
        self.info = label(expand=True)
        self.verdict = label("", "studio-verdict")
        self.verdict.set_line_wrap(True)
        self.verdict.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self.verdict.set_max_width_chars(48)
        self.verdict.set_no_show_all(True)
        right.add(self.title)
        right.add(self.info)
        right.add(self.verdict)
        notebook = Gtk.Notebook()
        self.replay, self.code, self.result = Replay(), text_view(), text_view()
        for name, widget in (("动作与回放", self.replay), ("代码与输出", scroll(self.code)),
                             ("评测与总结", scroll(self.result)), ("数据位置", self.location_page())):
            notebook.append_page(widget, Gtk.Label(label=name))
        right.pack_start(notebook, True, True, 0)
        self.annotation = Gtk.Box(spacing=8)
        self.star = Gtk.CheckButton(label="标记")
        self.note = Gtk.Entry(placeholder_text="输入人工评价", hexpand=True)
        self.note.connect("activate", lambda _: self.save())
        self.annotation.add(self.star)
        self.annotation.add(self.note)
        self.annotation.add(button("保存", self.save))
        right.add(self.annotation)
        footer = Gtk.Box(spacing=8)
        footer.add(label("实验数据库", "studio-title"))
        self.database = self.path_controls(footer, "实验数据库路径")
        footer.add(button("AI 读取说明", lambda: self.open_uri(ROOT / "DATA_ACCESS.md")))
        self.add(footer)
        self.filter()

    def open_uri(self, path):
        try:
            if not path.exists():
                raise FileNotFoundError(f"找不到 {path}")
            Gtk.show_uri_on_window(self.studio.window, path.as_uri(), Gdk.CURRENT_TIME)
        except (OSError, ValueError, GLib.Error) as exc:
            self.studio.error(str(exc))

    def path_controls(self, row, title):
        entry = Gtk.Entry(editable=False, hexpand=True, width_chars=8)
        entry.get_accessible().set_name(title)
        row.add(entry)

        def copy():
            clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
            clipboard.set_text(entry.get_text(), -1)
            clipboard.store()

        def open_folder():
            path = Path(entry.get_text())
            self.open_uri(path if path.is_dir() else path.parent)

        copy_path = button("复制路径", copy)
        show_folder = button("打开文件夹", open_folder)
        row.add(copy_path)
        row.add(show_folder)

        def changed(field):
            path = field.get_text()
            field.set_tooltip_text(path)
            field.set_position(0)
            copy_path.set_sensitive(bool(path))
            show_folder.set_sensitive(bool(path))

        entry.connect("changed", changed)
        changed(entry)
        return entry

    def location_page(self):
        page = column(8)
        page.set_border_width(10)
        self.locations = {}
        self.location_type = Dropdown("实验数据类别")
        self.location_type.connect("changed", self.show_locations)
        self.identifiers = label(expand=True)
        self.identifiers.set_selectable(True)
        header = Gtk.Box(spacing=8)
        header.add(self.location_type)
        header.add(self.identifiers)
        page.add(header)
        self.sources = Gtk.ListStore(str, str)
        self.source_list = Gtk.TreeView(model=self.sources)
        for index, title in enumerate(("数据来源", "实际存储路径")):
            cell = Gtk.CellRendererText(ellipsize=Pango.EllipsizeMode.MIDDLE, ypad=5)
            field = Gtk.TreeViewColumn(title, cell, text=index)
            field.set_expand(index == 1)
            if index == 0:
                field.set_min_width(225)
                field.set_resizable(True)
            self.source_list.append_column(field)
        self.source_list.get_selection().connect("changed", self.show_path)
        page.pack_start(scroll(self.source_list), True, True, 0)
        path_row = Gtk.Box(spacing=8)
        self.data_path = self.path_controls(path_row, "所选数据路径")
        page.add(path_row)
        self.storage_note = label()
        self.storage_note.set_line_wrap(True)
        self.storage_note.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self.storage_note.set_max_width_chars(48)
        self.storage_note.set_selectable(True)
        page.add(self.storage_note)
        return page

    def show_locations(self, *_):
        self.sources.clear()
        self.storage_note.set_text("")
        self.data_path.set_text("")
        group = self.locations.get(self.location_type.get_active_id())
        if group:
            for title, path in group.paths:
                self.sources.append((title, str(path)))
            self.source_list.get_selection().select_path(0)

    def show_path(self, selection):
        model, it = selection.get_selected()
        if it is None:
            return
        path = model[it][1]
        self.data_path.set_text(path)
        group = self.locations[self.location_type.get_active_id()]
        hint = "以 mode=ro 只读连接 SQLite。按记录 ID 查询 episodes.id 或 events.episode，按 seq 排序事件。"
        missing = "此路径当前不存在，可能尚未写入或已移走。\n" if not Path(path).exists() else ""
        self.storage_note.set_text(f"{missing}{group.description}\n{hint}")

    def refresh(self):
        self.batches.refresh()

    def open_source(self, key):
        self.batches.focus_episode = key
        if self.studio.stack.get_visible_child() is self:
            self.refresh()
        else:
            self.studio.open("records")

    def populate(self, episodes, *, reset=False, focus=None):
        self.updating = True
        if reset:
            self.select(None)
            self.selected.clear()
            self.search.set_text(focus or "")
            for field in self.filters:
                field.set_active(0)
            self.marked.set_active(False)
        self.episodes = {e["id"]: e for e in episodes}
        self.selected.intersection_update(e["id"] for e in episodes if e.get("ended") is not None)
        if self.loaded not in self.episodes:
            self.loaded = None
        current = self.version.get_active_id()
        self.version.remove_all()
        self.version.append("", "全部方案")
        if any(e.get("skills_enabled") is False for e in episodes):
            self.version.append("off", "技能未启用")
        versions = {e["version"] for e in episodes if e.get("version") is not None and e.get("skills_enabled", True)}
        for v in sorted(versions, reverse=True):
            self.version.append(str(v), self.plan_titles.get(v, f"历史版本 · v{v}"))
        if not current or not self.version.set_active_id(current):
            self.version.set_active(0)
        self.updating = False
        self.filter()

    def filter(self, *_):
        if self.updating:
            return
        robot, outcome, version = (item.get_active_id() for item in (self.robot, self.outcome, self.version))
        if version is None:
            return
        self.version.set_tooltip_text(self.version.get_active_text())
        query = self.search.get_text().strip().casefold()
        mode = self.mode.get_active_id()
        entries = []
        for key, e in self.episodes.items():
            task_id = e.get("task") or "任务未记录"
            robot_id = e.get("robot") or "机型未记录"
            task = TASKS.get(task_id, task_id)
            automatic = bool(e.get("batch_id"))
            if mode and e.get("mode") != mode:
                continue
            mode_name = MODES.get(e.get("mode"), "自动")
            plan = self.plan_title(e)
            searchable = (task, task_id, key, e.get("batch_id"), e.get("batch_name"), e.get("experiment_id"),
                          e.get("agent_name"), e.get("agent_model"), e.get("mode"), e.get("note"), plan,
                          mode_name if automatic else "")
            if query not in " ".join(str(value) for value in searchable if value).casefold():
                continue
            if robot and robot != robot_id:
                continue
            if outcome:
                kind, _, expected = outcome.rpartition("_")
                verdict = {"": e.get("success"), "extended": e.get("extended_success"),
                           "learning": learning_result(e)}[kind]
                if expected != {True: "ok", False: "failed"}.get(verdict, "unknown"):
                    continue
            key_version = str(e.get("version")) if e.get("skills_enabled", True) else "off"
            if (version and version != key_version) or (self.marked.get_active() and not e.get("marked")):
                continue
            finished = e.get("ended") is not None
            success = learning_result(e) if finished else None
            result = ""
            if not finished:
                verdict = "记录中"
            elif automatic:
                verdict = "综合" + result_text(success)
                result = evaluation_summary(e, scores=True, overall=False)
            else:
                verdict = result_text(success, e.get("native_score"))
            title = ("★ " if e.get("marked") else "") + task
            robot_name = "FR3" if robot_id == "fr3" else ROBOTS.get(robot_id, robot_id)
            meta = f"{when(e.get('started'))}  ·  {robot_name}  ·  {plan}"
            if automatic:
                if isinstance(e.get("index"), int):
                    attempt = f"（第 {e['attempt']} 次）" if (e.get("attempt") or 1) > 1 else ""
                    title = f"#{e['index'] + 1}{attempt}  {title}"
                meta = mode_name + "  ·  " + meta
            entries.append(self.list.entry(key, title, meta, checked=key in self.selected, enabled=finished,
                                           verdict=verdict, success=success, result=result))
        self.list.fill(entries)
        self.selectable_ids = {row[0] for row in self.list.rows if row[2]}
        self.toggle_selection.set_sensitive(bool(self.selectable_ids))
        self.count.set_text(f"{len(entries)} 次实验")
        self.selection_changed()

    def plan_title(self, episode):
        if episode.get("skills_enabled") is False:
            return "技能未启用"
        version = episode.get("version")
        if version is None:
            return "方案未记录"
        return self.plan_titles.get(version, f"历史版本 · v{version}")

    def selection_changed(self):
        self.checked.set_text(f"已选 {len(self.selected)} 次")
        self.delete_button.set_sensitive(bool(self.selected) and not self.deleting and not self.batches.locked)
        all_checked = self.selectable_ids and self.selectable_ids <= self.selected
        self.toggle_selection.set_label("全不选" if all_checked else "全选")
        for row in self.list.rows:
            checked = row[0] in self.selected
            if row[1] != checked:
                row[1] = checked

    def check(self, key):
        self.selected.symmetric_difference_update([key])
        self.selection_changed()

    def select_all(self):
        if self.selectable_ids <= self.selected:
            self.selected.difference_update(self.selectable_ids)
        else:
            self.selected.update(self.selectable_ids)
        self.selection_changed()

    def delete_selected(self):
        if not self.selected or self.deleting or self.batches.locked:
            return
        ids = frozenset(self.selected)
        hidden = len(ids - self.selectable_ids)
        message = "将一并删除代码、动作、评价和回放帧。此操作无法撤销。"
        if hidden:
            message = f"其中 {hidden} 条已被当前筛选条件隐藏。\n" + message
        dialog = Gtk.MessageDialog(transient_for=self.studio.window, modal=True,
                                   message_type=Gtk.MessageType.WARNING,
                                   text=f"删除已选的 {len(ids)} 条实验记录？")
        dialog.format_secondary_text(message)
        dialog.add_button("取消", Gtk.ResponseType.CANCEL)
        dialog.add_button("确认删除", Gtk.ResponseType.OK).get_style_context().add_class("destructive-action")
        dialog.set_default_response(Gtk.ResponseType.CANCEL)
        accepted = dialog.run() == Gtk.ResponseType.OK
        dialog.destroy()
        if not accepted:
            return

        self.deleting = True
        self.delete_button.set_sensitive(False)

        def finished(failures):
            self.deleting = False
            self.selected.difference_update(ids)
            for key in ids:
                self.drafts.pop(key, None)
            self.populate([e for key, e in self.episodes.items() if key not in ids])
            self.refresh()
            if failures:
                self.studio.error(f"记录已删除，仍有 {failures} 个回放目录未能清理。")

        def failed(message):
            self.deleting = False
            self.selection_changed()
            self.studio.error(message)

        self.studio.query("delete-episodes", lambda store: store.delete_episodes(ids), finished, failed)

    def select(self, key):
        if self.loaded:
            old = self.episodes.get(self.loaded, {})
            draft = self.star.get_active(), self.note.get_text()
            if draft != (bool(old.get("marked")), old.get("note") or ""):
                self.drafts[self.loaded] = draft
            else:
                self.drafts.pop(self.loaded, None)
        self.loaded = key
        self.content.set_visible_child_name("details" if key else "empty")
        if not key:
            self.empty_title.set_text("没有匹配的实验" if self.episodes else "还没有实验记录")
            self.empty_note.set_text("请调整筛选条件。" if self.episodes else "启动仿真并通过 SkyRUA 操作后，可在这里回放实验。")
        e = self.episodes.get(key, {})
        marked, note = self.drafts.get(key, (bool(e.get("marked")), e.get("note") or ""))
        self.star.set_active(marked)
        self.note.set_text(note)
        self.title.set_text(TASKS.get(e.get("task"), e.get("task") or "任务未记录"))
        self.verdict.hide()
        info = [key]
        for field, title in (("seed", "布局 "), ("eval_seed", "评测组 "), ("variant", "")):
            if e.get(field) is not None:
                info.append(title + str(e[field]))
        if e.get("version") is not None:
            info.append(self.plan_title(e))
        self.info.set_text("   ·   ".join(info) if key else "")
        self.info.set_tooltip_text(self.info.get_text())
        self.replay.load([])
        self.code.get_buffer().set_text("")
        self.result.get_buffer().set_text("")
        self.identifiers.set_text("")
        self.locations = {}
        self.show_locations()
        if key:
            def read(store):
                from .record_locations import location_groups
                item = store.episode(key)
                return item, location_groups(item, store.path)

            self.studio.query("episode", read, self.details)

    def details(self, result):
        item, locations = result
        if not item or item["id"] != self.loaded:
            return
        self.locations = locations
        if item.get("experiment_id"):
            identifiers = f"记录 ID  {item['id']}\n实验 ID  {item['experiment_id']}"
            if item.get("batch_id"):
                identifiers += "\n批次 ID  " + item["batch_id"]
        else:
            identifiers = "实验 ID（记录 ID）  " + item["id"]
        self.identifiers.set_text(identifiers)
        self.identifiers.set_tooltip_text(identifiers)
        if self.location_type.get_active_id() is None:
            for title in locations:
                self.location_type.append(title, title)
            self.location_type.set_active(0)
        else:
            self.show_locations()
        self.replay.load(item.get("actions", []))
        cells = item.get("cells", [])
        parts = []
        for index, cell in enumerate(cells, 1):
            parts.append((f"第 {index} 段代码  ·  {when(cell.get('started'))}", cell.get("code")))
            parts.append(("执行输出", cell.get("result")))
        sections(self.code, *parts if cells else [("代码提交", "未记录")])
        metadata = {k: v for k, v in item.items() if k not in
                    ("cells", "actions", "memory_events", "native", "summary", "agent_report", "metrics", "exploration")}
        verdict = "任务评测"
        if item.get("shared_result"):
            verdict += " · 共用物理仿真的原生评分，仅供参考"
        details = []
        if item.get("batch_id"):
            mode = MODES.get(item.get("mode"), "自动实验")
            summary = evaluation_summary(item, scores=True) if item.get("ended") else "记录中"
            self.verdict.set_text(f"{mode}    ·    {summary}")
            self.verdict.set_tooltip_text(self.verdict.get_text())
            self.verdict.show()
            details.append(("评测与综合判定", summary))
            metrics = item.get("metrics") or {}
            timing = {**item, **metrics}
            if timing.get("budget_s") is not None:
                clock = "仿真时间" if timing.get("budget_clock") == "simulation" else "实际时间"
                budget = f"{mode} · {clock} {timing['budget_s']:g} s"
                if timing.get("remaining_s") is not None:
                    budget += f"  ·  剩余 {timing['remaining_s']:g} s"
                if timing.get("native_step_limit") is not None and timing.get("native_budget_s") is not None:
                    budget += f"\n原生预算 {timing['native_step_limit']} 步 · {timing['native_budget_s']:g} s"
                details.append(("计时与预算", budget))
            reason = item.get("termination")
            details.extend([("批次名称", item.get("batch_name")), ("批次 ID", item["batch_id"]),
                            ("实验 ID", item.get("experiment_id")),
                            ("终止原因", REASONS.get(reason, reason)), ("最终结果", item.get("outcome")),
                            ("Agent 总结与自评", item.get("agent_report")), ("人工评价", item.get("note")),
                            ("实验统计", item.get("metrics"))])
            if item.get("exploration") is not None:
                details.append(("扩展评分与终态", item["exploration"]))
        else:
            details.append(("实验总结", item.get("summary")))
        if item.get("memory_events"):
            details.append(("空间记忆操作与状态变化", item["memory_events"]))
        details.extend([(verdict, item.get("native")), ("实验配置", metadata)])
        sections(self.result, *details)

    def save(self):
        key, marked, note = self.loaded, self.star.get_active(), self.note.get_text()
        if key:
            self.studio.query("annotate", lambda s: s.annotate(key, marked, note), lambda _: self.refresh())


class SkillDetail(Gtk.Box):
    def __init__(self, studio):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.skill = None
        self.studio = studio
        self.present_sources = set()
        head = Gtk.Box(spacing=8)
        self.name = label("", "studio-heading", expand=True)
        self.copy = button("复制示例", self.copy_example)
        head.add(self.name)
        head.add(self.copy)
        self.add(head)
        tabs = Gtk.Notebook()
        self.overview, self.program, self.evidence = text_view(), text_view(), text_view()
        self.documentation = text_view()
        for title, view in (("说明与边界", self.overview), ("Python 源码", self.program),
                            ("经验与变更", self.documentation)):
            tabs.append_page(scroll(view), Gtk.Label(label=title))
        evidence = column(6)
        self.sources = short_combo("来源实验 ID")
        self.open_source = button("打开记录", lambda: studio.records.open_source(self.sources.get_active_id()))
        self.sources.connect("changed", self.update_source)
        self.source_row = Gtk.Box(spacing=8)
        self.source_row.add(label("来源实验", "studio-title"))
        self.source_row.pack_start(self.sources, True, True, 0)
        self.source_row.add(self.open_source)
        evidence.add(self.source_row)
        evidence.pack_start(scroll(self.evidence), True, True, 0)
        tabs.append_page(evidence, Gtk.Label(label="验证与来源"))
        self.pack_start(tabs, True, True, 0)

    def update_source(self, *_):
        eid = self.sources.get_active_id()
        self.sources.set_tooltip_text(eid)
        self.open_source.set_sensitive(eid in self.present_sources)

    def load_sources(self, skill, ids):
        def read(store):
            with store.connection() as db:
                rows = db.execute("SELECT id FROM episodes WHERE id IN (SELECT value FROM json_each(?))",
                                  (json.dumps(ids),))
                return {row[0] for row in rows}

        def display(present):
            if self.skill is not skill:
                return
            self.present_sources = present
            for eid in ids:
                self.sources.append(eid, eid if eid in present else "原记录缺失 · " + eid)
            self.sources.set_active(0)
            self.source_row.set_sensitive(True)

        self.studio.query("skill-sources", read, display)

    def load(self, skill, run=None):
        self.skill = skill
        self.copy.set_sensitive(bool(skill and skill.get("example")))
        self.sources.remove_all()
        self.source_row.set_sensitive(False)
        if skill and skill.get("sources"):
            self.load_sources(skill, skill["sources"])
        if not skill:
            self.name.set_text("尚未选择技能")
            self.name.set_tooltip_text(None)
            for view in (self.program, self.evidence, self.documentation):
                view.get_buffer().set_text("")
            sections(self.overview, ("导入技能", "选择含 SKILL.md 和 skill.py 的技能目录。标准模板位于技能库的 _template 文件夹。"),
                     ("组合方案", "在左侧勾选技能，输入方案名称并保存。通过验证后可审核并启用。"))
            return
        name = skill.get("name") or skill["id"]
        self.name.set_text(name)
        self.name.set_tooltip_text(name)
        tasks = "、".join(TASKS.get(task, task) for task in skill.get("tasks", []))
        sections(self.overview, ("技能 ID", skill["id"]), ("技能版本", f"v{skill.get('version', 1)}"),
                 ("功能说明", skill.get("description")), ("适用机械臂", supported(skill)),
                 ("适用场景", tasks), ("调用示例", skill.get("example")),
                 ("参数", skill.get("parameters") or "无需参数"), ("前置条件", skill.get("preconditions")),
                 ("能力边界", skill.get("limits")), ("感知要求", skill.get("perception")),
                 ("预期效果", skill.get("effects")), ("失败原因", skill.get("failure_modes")),
                 ("失败恢复", skill.get("recovery")), ("返回字段", skill.get("outputs")))
        sections(self.program, ("skill.py", render_program(skill)), ("examples.py", skill.get("example")),
                 ("依赖技能", skill.get("dependencies") or "无"), ("依赖版本指纹", skill.get("requires")))
        sections(self.documentation, ("使用说明", skill.get("skill_md") or skill.get("description")),
                 ("经验记录", skill.get("experience") or skill.get("analysis")),
                 ("变更记录", skill.get("changelog") or skill.get("history")))
        sections(self.evidence, ("验证结果", comparison(skill.get("validation", {}))), ("来源实验", skill.get("sources")),
                 ("任务", skill.get("tasks")), ("本库版本的实际调用", skill.get("usage")),
                 ("仿真验证统计", skill.get("stats")), ("版本记录", skill.get("history")),
                 ("导入目录", (run or {}).get("bundle_path")), ("验证批次", (run or {}).get("id") or skill.get("run_id")),
                 ("验证明细", skill.get("validation")))

    def copy_example(self):
        Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD).set_text(formatted(self.skill["example"]), -1)


class Studio(Gtk.Box):
    def __init__(self, window, simulation):
        from automation.desktop import Automation
        from .skill_desktop import Library

        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.window = window
        self.simulation = simulation
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio")
        self.pending = {}
        self.closing = False
        self.store = None
        self.result_path = None
        self.next_version_check = 0
        self.stack = Gtk.Stack(homogeneous=False)
        bar = styled(Gtk.Box(spacing=6), "studio-nav")
        tabs = styled(Gtk.StackSwitcher(stack=self.stack), "studio-tabs")
        bar.pack_start(tabs, False, False, 0)
        self.version = label("技能库", "studio-version")
        self.version.set_ellipsize(Pango.EllipsizeMode.END)
        self.version.set_max_width_chars(44)
        bar.pack_end(self.version, False, False, 0)
        self.add(bar)
        self.pack_start(self.stack, True, True, 0)
        self.automation = Automation(self)
        self.records = Records(self)
        self.library = Library(self)
        self.stack.add_titled(simulation, "simulation", "仿真环境")
        for page, key, title in ((self.automation, "automation", "自动实验"),
                                 (self.records, "records", "实验记录"), (self.library, "library", "技能库")):
            self.stack.add_titled(styled(page, "studio-page"), key, title)
        self.stack.connect("notify::visible-child-name", self.page_changed)
        self.timer = GLib.timeout_add_seconds(1, self.tick)
        self.connect("destroy", self.shutdown)
        self.refresh_version()
        self.library.poll()
        self.automation.refresh()

    def open(self, name):
        self.stack.set_visible_child_name(name)

    def page_changed(self, *_):
        page = self.stack.get_visible_child()
        if page is not None and page != self.simulation:
            page.refresh()
        self.refresh_version()

    def refresh_version(self):
        path = self.active_result()

        def read(store):
            titles = plan_choices(store, include_archived=True)
            fixed = None
            if path:
                # Each Web session pins a snapshot on opening. Other sessions
                # of the same task and arm may be using different snapshots.
                fixed = store.session_version(path)
            return titles, fixed

        def display(versions):
            titles, fixed = versions
            self.result_path = path
            delay = 1 if path and fixed is None else 5
            self.next_version_check = GLib.get_monotonic_time() + delay * GLib.USEC_PER_SEC
            title = titles[max(titles)]
            text = title if title.startswith("未启用方案 · ") else f"默认方案  {title}"
            if self.automation.live.get("active"):
                config = self.automation.live["config"]
                plan = titles.get(config["version"], f"v{config['version']}")
                text = f"本批方案  {plan}" if config["skills_enabled"] else "本批未启用技能"
            elif path:
                plan = titles.get(fixed, f"v{fixed}") if fixed is not None else "正在加载"
                text = f"本次方案  {plan}"
            self.version.set_text(text)
            self.version.set_tooltip_text(text)

        self.query("version", read, display)

    def active_result(self):
        if self.window.process and self.window.result_file and self.window.remote.get_active():
            return str(self.window.result_file.resolve())
        return None

    def tick(self):
        self.library.poll()
        self.automation.poll()
        if "version" not in self.pending and (
            self.active_result() != self.result_path or GLib.get_monotonic_time() >= self.next_version_check
        ):
            self.refresh_version()
        return True

    def query(self, key, operation, callback, on_error=None):
        # Keep SQLite busy waits, episode decoding and snapshot writes off GTK's
        # main thread. Changing a filter invalidates older pending detail reads.
        def execute():
            if self.store is None:
                self.store = Store()
            return operation(self.store)

        def done(future):
            if self.closing or self.pending.get(key) != future:
                return False
            self.pending.pop(key)
            try:
                result = future.result()
            except Exception as exc:
                (on_error or self.error)(str(exc))
            else:
                callback(result)
            return False

        if key in self.pending:
            if key == "runs":
                return
            if key not in ("annotate", "review", "auto-save", "auto-export"):
                self.pending[key].cancel()
        future = self.worker.submit(execute)
        self.pending[key] = future
        future.add_done_callback(lambda f: GLib.idle_add(done, f))

    def confirm(self, question, action, operation, *, destructive=False):
        if self.automation.busy or self.library.busy or self.window.process is not None:
            self.error("当前实验或技能验证结束后才可审核。")
            return
        dialog = Gtk.MessageDialog(transient_for=self.window, modal=True, message_type=Gtk.MessageType.QUESTION,
                                   text=question)
        dialog.add_button("取消", Gtk.ResponseType.CANCEL)
        accept = dialog.add_button(action, Gtk.ResponseType.OK)
        if destructive:
            accept.get_style_context().add_class("destructive-action")
            dialog.set_default_response(Gtk.ResponseType.CANCEL)
        accepted = dialog.run() == Gtk.ResponseType.OK
        dialog.destroy()
        if accepted:
            self.query("review", operation, lambda _: self.page_changed())
            self.library.update_controls()

    def error(self, message):
        dialog = Gtk.MessageDialog(transient_for=self.window, modal=True, message_type=Gtk.MessageType.ERROR,
                                   buttons=Gtk.ButtonsType.CLOSE, text="操作未完成")
        dialog.format_secondary_text(message)
        dialog.connect("response", lambda d, _: d.destroy())
        dialog.show_all()

    def shutdown(self, *_):
        self.closing = True
        self.automation.shutdown()
        GLib.source_remove(self.timer)
        self.worker.shutdown(wait=False, cancel_futures=True)


def mount(window, simulation_widget):
    """Wrap the launcher's completed layout before adding it to its window."""
    window.set_title("RoboRUA Sim")
    css = Gtk.CssProvider()
    css.load_from_path(str(Path(__file__).with_name("studio.css")))
    Gtk.StyleContext.add_provider_for_screen(window.get_screen(), css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION + 1)
    return Studio(window, simulation_widget)
