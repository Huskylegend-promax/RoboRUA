#!/usr/bin/python3
"""Native desktop launcher for the local RoboRUA Isaac Sim scenes."""
import json
import ipaddress
import os
import subprocess
import sys
import time
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GdkPixbuf, Gio, GLib, Gtk, Pango


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evolution import desktop
from evolution.dropdown import Dropdown
from experiment import interrupt_result, result_path
from experiment_panel import Results, SeedControls, button as panel_button

IMAGES = HERE / "images"
MANIFEST = json.loads((ROOT / "scene_manifest.json").read_text(encoding="utf-8"))
SCENES = {item["id"]: item for item in MANIFEST["scenes"]}
TASKS = {key: scene["title_zh"] for key, scene in SCENES.items()}
CATEGORIES = {
    category: [key for key, scene in SCENES.items() if scene["category"] == category]
    for category in MANIFEST["categories"]
}
ROBOTS = {
    "fr3": ("Franka FR3", "单臂  ·  7 自由度"),
    "piper_x": ("AgileX PiPER-X", "双臂  ·  每臂 6 自由度"),
}
ISAAC = Path(os.environ.get("ISAAC_PY") or ROOT.parent / "IsaacSim63/bin/python")
RUNNER = ROOT / "scripts/run_scene.py"
SKY_PY = Path(os.environ.get("SKYRUA_PY") or Path.home() / "miniforge3/envs/skyrua/bin/python")
BOARD = ROOT / "scripts/sky_board.py"
STATE = Path(GLib.get_user_state_dir()) / "roborua-sim"
LOG = STATE / "isaac-sim.log"
LAST = STATE / "selection.json"


def addresses():
    """Prefer physical LAN adapters over VPNs and local-only access."""
    try:
        interfaces = json.loads(subprocess.check_output(
            ["ip", "-j", "-4", "addr", "show", "up"], timeout=2, stderr=subprocess.DEVNULL
        ))
    except (OSError, ValueError, subprocess.SubprocessError):
        interfaces = []
    lan, other = {}, {}
    for interface in interfaces:
        device = interface["ifname"]
        for info in interface.get("addr_info", []):
            address = ipaddress.ip_address(info["local"])
            if info["scope"] != "global" or not address.is_private or address.is_loopback:
                continue
            if device.startswith(("en", "eth", "wl")):
                lan[str(address)] = f"局域网   {address}   ·   {device}"
            else:
                other[str(address)] = f"{device}   ·   {address}"
    return {**lan, **other, "127.0.0.1": "仅本机   127.0.0.1"}


def styled(widget, style):
    widget.get_style_context().add_class(style)
    return widget


def label(text, style):
    return styled(Gtk.Label(label=text, xalign=0), style)


def icon(name, size):
    path = IMAGES / (name + ".png")
    if not path.is_file():
        path = IMAGES / "roborua.png"
    image = GdkPixbuf.Pixbuf.new_from_file_at_scale(str(path), size, size, True)
    return Gtk.Image.new_from_pixbuf(image)


def column(spacing=0):
    return Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=spacing)


def search_key(text):
    return "".join(char for char in text.casefold() if char.isalnum())


class TaskGroup(Gtk.Expander):
    """Keep every category header in reach while the expanded list scrolls."""
    def __init__(self, name, keys):
        super().__init__()
        self.keys = keys
        styled(self, "category")
        self.set_vexpand(False)
        row = Gtk.Box(spacing=8)
        row.pack_start(label(name, "category-name"), True, True, 0)
        self.count = label(str(len(keys)), "category-count")
        self.count.set_xalign(.5)
        row.pack_end(self.count, False, False, 0)
        self.set_label_widget(row)
        self.get_accessible().set_name(name)
        self.scroll = Gtk.ScrolledWindow()
        self.scroll.set_vexpand(True)
        self.scroll.set_propagate_natural_height(True)
        self.scroll.set_overlay_scrolling(False)
        self.scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.scroll.set_min_content_height(56)
        self.items = column(2)
        self.scroll.add(self.items)
        self.add(self.scroll)
        self.target = None
        self.scroll.connect_after("size-allocate", self.scroll_to_target)

    def reveal(self, button):
        self.target = button
        self.scroll.queue_resize()

    def scroll_to_target(self, _widget, _allocation):
        if self.target is None:
            return
        adjustment = self.scroll.get_vadjustment()
        if self.target.get_parent() == self.items and self.target.get_visible():
            rect = self.target.get_allocation()
            adjustment.set_value(rect.y + (rect.height - adjustment.get_page_size()) / 2)
        else:
            adjustment.set_value(0)
        self.target = None


def last_selection():
    try:
        data = json.loads(LAST.read_text(encoding="utf-8"))
        if data["task"] in TASKS and data["robot"] in ROBOTS:
            return data
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return {"task": next(iter(TASKS)), "robot": next(iter(ROBOTS))}


class Preview(Gtk.Box):
    """GTK scales the render with its container, independent of image size."""
    def __init__(self):
        super().__init__()
        self.provider = Gtk.CssProvider()
        self.get_style_context().add_provider(
            self.provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION + 1
        )

    def load(self, path):
        self.path = path
        image = f'url("{path.as_uri()}")' if path.is_file() else "none"
        self.provider.load_from_data(
            f"box {{ background-image: {image}; background-size: contain; "
            "background-repeat: no-repeat; background-position: center; "
            "border-radius: 13px; }".encode()
        )


class Launcher(Gtk.ApplicationWindow):
    def __init__(self, application):
        super().__init__(application=application, title="RoboRUA Sim")
        self.set_icon_from_file(str(IMAGES / "roborua.png"))
        self.set_default_size(1100, 780)
        self.set_position(Gtk.WindowPosition.CENTER)
        saved = last_selection()
        self.task, self.robot = saved["task"], saved["robot"]
        self.saved_host = saved.get("host") if isinstance(saved.get("host"), str) else None
        self.process = None
        self.result_file = None
        self.restart = None
        self.task_buttons = {}
        self.robot_buttons = {}
        self.set_titlebar(self.header())

        layout = column()
        content = Gtk.Box()
        layout.pack_start(content, True, True, 0)
        self.task_list = self.sidebar()
        content.pack_start(self.task_list, False, False, 0)

        main = styled(column(12), "main")
        content.pack_start(main, True, True, 0)
        main.pack_start(label("机械臂型号", "heading"), False, False, 0)
        self.robot_list = Gtk.Box(spacing=14, homogeneous=True)
        main.pack_start(self.robot_list, False, False, 0)
        for key, (title, subtitle) in ROBOTS.items():
            self.add_option(key, title, subtitle, "robot", self.robot_list)

        self.seeds = SeedControls(saved, self.reset_scene, self.show_sample)
        main.pack_start(self.seeds, False, False, 0)
        caption = Gtk.Box(spacing=12)
        self.caption = label("场景样例", "heading")
        caption.pack_start(self.caption, False, False, 0)
        self.hint = label("", "hint")
        self.hint.set_ellipsize(Pango.EllipsizeMode.END)
        self.hint.set_max_width_chars(22)
        self.goal_button = panel_button("任务指令", self.show_instruction)
        caption.pack_end(self.goal_button, False, False, 0)
        caption.pack_end(self.hint, False, False, 0)
        main.pack_start(caption, False, False, 0)
        self.display = Gtk.Stack()
        main.pack_start(self.display, True, True, 0)
        frame = Gtk.AspectFrame(xalign=0.5, yalign=0.5, ratio=16/9, obey_child=False)
        frame.set_shadow_type(Gtk.ShadowType.NONE)
        frame.set_size_request(400, 180)
        overlay = Gtk.Overlay()
        frame.add(overlay)
        self.display.add_named(frame, "preview")
        self.results = Results()
        self.display.add_named(self.results, "results")
        self.preview = Preview()
        overlay.add(self.preview)
        self.expand = styled(Gtk.Button(), "expand")
        self.expand.add(icon("expand", 19))
        self.expand.set_tooltip_text("放大预览")
        self.expand.set_halign(Gtk.Align.END)
        self.expand.set_valign(Gtk.Align.END)
        self.expand.connect("clicked", self.show_preview)
        overlay.add_overlay(self.expand)
        self.missing = label("预览图不可用", "hint")
        self.missing.set_halign(Gtk.Align.CENTER)
        self.missing.set_no_show_all(True)
        overlay.add_overlay(self.missing)
        layout.pack_start(self.remote_panel(), False, False, 0)
        layout.pack_end(self.footer(), False, False, 0)
        self.studio = desktop.mount(self, layout)
        self.add(self.studio)

        self.task_buttons[self.task].set_active(True)
        self.robot_buttons[self.robot].set_active(True)
        self.groups[SCENES[self.task]["category"]].set_expanded(True)
        self.set_focus(self.task_buttons[self.task])
        self.update_selection()
        self.connect("delete-event", self.on_close)
        self.connect("key-press-event", self.shortcut)

    def sidebar(self):
        sidebar = styled(column(10), "sidebar")
        sidebar.set_hexpand(False)
        heading = Gtk.Box()
        heading.pack_start(label("仿真任务", "heading"), True, True, 0)
        self.total = label(f"{len(TASKS)} 个场景", "hint")
        heading.pack_end(self.total, False, False, 0)
        sidebar.pack_start(heading, False, False, 0)
        self.search = styled(Gtk.SearchEntry(), "search")
        self.search.set_placeholder_text("搜索任务名称或 ID")
        self.search.set_tooltip_text("搜索中文名、英文名或任务 ID  (Ctrl+F)")
        self.search.connect("changed", self.filter_tasks)
        self.search.connect("activate", self.select_result)
        self.search.connect("stop-search", lambda entry: entry.set_text(""))
        sidebar.pack_start(self.search, False, False, 0)
        categories = column(3)
        sidebar.pack_start(categories, True, True, 0)
        self.groups = {}
        for name, keys in CATEGORIES.items():
            group = TaskGroup(name, keys)
            self.groups[name] = group
            for key in keys:
                self.add_option(key, TASKS[key], key.replace("_", " ").title(), "task", group.items)
            group.connect("notify::expanded", self.expand_group)
            categories.pack_start(group, False, True, 0)
        self.no_results = label("没有匹配的任务", "hint")
        self.no_results.set_halign(Gtk.Align.CENTER)
        self.no_results.set_no_show_all(True)
        categories.pack_start(self.no_results, True, True, 0)
        return sidebar

    def expand_group(self, group, _property):
        if group.get_expanded():
            for other in self.groups.values():
                if other != group:
                    other.set_expanded(False)
            group.reveal(self.task_buttons[self.task])

    def filter_tasks(self, entry):
        query = search_key(entry.get_text())
        matches = []
        exact = None
        for group in self.groups.values():
            count = 0
            for key in group.keys:
                names = search_key(key), search_key(TASKS[key])
                visible = any(query in name for name in names)
                self.task_buttons[key].set_visible(visible)
                if visible:
                    count += 1
                    matches.append(key)
                    if query in names:
                        exact = key
            group.set_visible(count > 0)
            group.count.set_text(str(count))
        self.total.set_text(f"{len(matches)} / {len(TASKS)}" if query else f"{len(TASKS)} 个场景")
        self.no_results.set_visible(not matches)
        if matches:
            key = exact or (self.task if self.task in matches else matches[0])
            group = self.groups[SCENES[key]["category"]]
            group.set_expanded(True)
            group.reveal(self.task_buttons[key])

    def select_result(self, _entry):
        for group in self.groups.values():
            if not group.get_expanded() or not group.get_visible():
                continue
            for key in group.keys:
                button = self.task_buttons[key]
                if button.get_visible():
                    button.set_active(True)
                    button.grab_focus()
                    return

    def shortcut(self, _window, event):
        if self.studio.stack.get_visible_child_name() != "simulation" or not self.search.is_sensitive():
            return False
        if event.state & Gdk.ModifierType.CONTROL_MASK and event.keyval == Gdk.KEY_f:
            self.search.grab_focus()
            self.search.select_region(0, -1)
            return True
        if event.keyval == Gdk.KEY_Escape and self.search.get_text():
            self.search.set_text("")
            return True
        return False

    def header(self):
        bar = styled(Gtk.HeaderBar(show_close_button=True), "topbar")
        bar.set_custom_title(Gtk.Box())
        bar.pack_start(icon("roborua", 36))
        bar.pack_start(label("RoboRUA Sim", "brand"))
        bar.pack_start(label("仿真启动器", "app-title"))
        logs = styled(Gtk.Button(), "logs")
        row = Gtk.Box(spacing=6)
        row.add(icon("log", 17))
        row.add(label("运行日志", "log-title"))
        logs.add(row)
        logs.connect("clicked", self.show_log)
        bar.pack_end(logs)
        records = styled(Gtk.Button(label="评分目录"), "logs")
        records.connect("clicked", self.open_results)
        bar.pack_end(records)
        version = label("Isaac Sim " + MANIFEST["isaac_sim"], "version")
        version.set_valign(Gtk.Align.CENTER)
        bar.pack_end(version)
        return bar

    def add_option(self, key, title, subtitle, kind, parent):
        is_task = kind == "task"
        buttons = self.task_buttons if is_task else self.robot_buttons
        button = Gtk.RadioButton.new_from_widget(next(iter(buttons.values()), None))
        button.set_mode(False)
        button.set_relief(Gtk.ReliefStyle.NONE)
        styled(button, kind)
        button.get_accessible().set_name(title + " " + subtitle)
        button.set_tooltip_text(f"{title}  ·  {key}" if is_task else MANIFEST["robot_variants"][key])
        row = Gtk.Box(spacing=10 if is_task else 12)
        badge = styled(Gtk.Box(), "badge" if is_task else "product")
        badge.set_valign(Gtk.Align.CENTER)
        badge.pack_start(icon(key, 23 if is_task else 74), True, True, 0)
        row.pack_start(badge, False, False, 0)
        texts = column(3)
        texts.set_valign(Gtk.Align.CENTER)
        for text, style in ((title, "primary"), (subtitle, "secondary")):
            line = label(text, style)
            if is_task:
                line.set_ellipsize(Pango.EllipsizeMode.END)
                line.set_max_width_chars(1)
            texts.add(line)
        row.pack_start(texts, True, True, 0)
        if is_task:
            marker = styled(Gtk.Image.new_from_icon_name(
                "go-next-symbolic", Gtk.IconSize.MENU), "arrow")
        else:
            marker = styled(Gtk.Box(), "radio-mark")
        marker.set_valign(Gtk.Align.CENTER)
        row.pack_end(marker, False, False, 0)
        button.add(row)
        buttons[key] = button
        parent.pack_start(button, not is_task, True, 0)
        button.connect("toggled", self.choose, kind, key)

    def choose(self, button, kind, key):
        if button.get_active():
            if kind == "task":
                self.task = key
            else:
                self.robot = key
            self.update_selection()

    @property
    def stage(self):
        return ROOT / self.task / (self.robot + ".usda")

    def update_selection(self):
        self.seeds.select_task(self.task)
        self.show_sample()
        self.preview.load(IMAGES / f"{self.task}_{self.robot}.jpg")
        self.expand.set_sensitive(self.preview.path.is_file())
        self.missing.set_visible(not self.preview.path.is_file())
        self.summary.set_text(f"{TASKS[self.task]}   /   {ROBOTS[self.robot][0]}")
        self.summary.set_tooltip_text(str(self.stage))
        self.status("ready", "准备就绪")

    def show_sample(self):
        self.display.set_visible_child_name("preview")
        self.caption.set_text("场景样例")
        self.hint.set_text(SCENES[self.task].get("hint_zh", ""))
        self.seeds.replay.set_sensitive(self.seeds.current_seed is not None)
        self.goal_button.set_tooltip_text(self.seeds.description())

    def show_instruction(self, _button):
        dialog = Gtk.MessageDialog(transient_for=self, modal=True, buttons=Gtk.ButtonsType.CLOSE,
                                   text=TASKS[self.task])
        dialog.format_secondary_text(self.seeds.description())
        dialog.run()
        dialog.destroy()

    def open_results(self, _button):
        folder = STATE / "results"
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        Gtk.show_uri_on_window(self, folder.as_uri(), Gdk.CURRENT_TIME)

    def reset_scene(self, randomize):
        self.restart = "random" if randomize else "same"
        self.on_action(None)

    def read_result(self):
        self.results.read(self.result_file)
        data = self.results.data
        if not data:
            return
        self.caption.set_text("最终结果" if data["ended"] else "实验进度")
        if data["ended"]:
            verdict = "样本无效" if data["invalid"] else ("成功" if data["success"] else "未成功")
        else:
            verdict = "评测中"
        self.hint.set_text(verdict)

    def remote_panel(self):
        row = styled(Gtk.Box(spacing=12), "remote")
        row.pack_start(label("SkyRUA", "remote-title"), False, False, 0)
        self.remote = Gtk.Switch(active=True, valign=Gtk.Align.CENTER)
        self.remote.set_tooltip_text("启动仿真时同时开启 SkyRUA 远程控制")
        row.pack_start(self.remote, False, False, 0)
        row.pack_start(Gtk.Separator(), False, False, 5)
        self.network = Dropdown("选择另一台电脑可访问的本机 IP 地址", addresses(), width=38)
        if self.saved_host:
            if not self.network.set_active_id(self.saved_host):
                self.network.set_active_id("127.0.0.1")
        self.link = styled(Gtk.Entry(editable=False), "link")
        self.link.set_tooltip_text("复制并保存完整链接。使用相同 IP 时，切换场景或机械臂后可继续使用。")
        self.connection = Gtk.Stack()
        self.connection.add_named(self.network, "network")
        self.connection.add_named(self.link, "link")
        self.connection.set_hhomogeneous(False)
        row.pack_start(self.connection, True, True, 0)
        self.remote_note = label("", "hint")
        row.pack_start(self.remote_note, False, False, 0)
        self.copy_button = styled(Gtk.Button(label="复制链接"), "remote-button")
        self.copy_button.connect("clicked", self.copy_link)
        self.open_button = styled(Gtk.Button(label="打开看板"), "remote-button")
        self.open_button.connect("clicked", self.open_board)
        for button in (self.copy_button, self.open_button):
            button.set_no_show_all(True)
            row.pack_start(button, False, False, 0)
        self.remote.connect("notify::active", self.update_remote)
        self.network.connect("changed", self.update_remote)
        return row

    def update_remote(self, *_args):
        enabled = self.remote.get_active()
        connected = enabled and self.phase == "running"
        self.remote.set_sensitive(self.process is None)
        self.network.set_sensitive(enabled and self.process is None)
        self.connection.set_visible_child_name("link" if connected else "network")
        self.copy_button.set_visible(connected)
        self.open_button.set_visible(connected)
        if connected:
            self.remote_note.set_text("")
        else:
            self.link.set_text("")
            self.copy_button.set_label("复制链接")
            note = "启动后可复制固定链接" if enabled else "仅启动 Isaac Sim"
            if enabled and self.saved_host and self.network.get_active_id() != self.saved_host:
                note = "IP 已改变，请重新复制链接"
            self.remote_note.set_text(note)

    def copy_link(self, _button):
        clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        clipboard.set_text(self.link.get_text(), -1)
        clipboard.store()
        self.copy_button.set_label("已复制")
        GLib.timeout_add(1800, self.copy_button.set_label, "复制链接")

    def open_board(self, _button):
        try:
            Gtk.show_uri_on_window(self, self.link.get_text(), Gdk.CURRENT_TIME)
        except GLib.Error:
            self.remote_note.set_text("请复制链接到浏览器")

    def footer(self):
        row = styled(Gtk.Box(spacing=11), "footer")
        self.dot = styled(Gtk.Box(), "dot")
        self.dot.set_valign(Gtk.Align.CENTER)
        self.spinner = Gtk.Spinner()
        self.spinner.set_no_show_all(True)
        self.message = label("", "status")
        self.summary = label("", "summary")
        self.summary.set_ellipsize(Pango.EllipsizeMode.END)
        row.pack_start(self.dot, False, False, 0)
        row.pack_start(self.spinner, False, False, 0)
        row.pack_start(self.message, False, False, 0)
        row.pack_start(self.summary, True, True, 0)
        self.action = styled(Gtk.Button(), "launch")
        self.action.connect("clicked", self.on_action)
        action_box = Gtk.Box(spacing=8)
        action_box.set_halign(Gtk.Align.CENTER)
        self.action_icon = icon("play", 19)
        self.action_label = label("启动仿真", "action-title")
        action_box.add(self.action_icon)
        action_box.add(self.action_label)
        self.action.add(action_box)
        row.pack_end(self.action, False, False, 0)
        return row

    def status(self, phase, message):
        self.phase = phase
        self.message.set_text(message)
        self.message.set_name(phase)
        self.dot.set_name(phase)
        busy = phase in ("starting", "stopping")
        self.dot.set_visible(not busy)
        self.spinner.set_visible(busy)
        self.spinner.props.active = busy
        self.action_label.set_text({
            "starting": "取消启动", "running": "停止仿真", "stopping": "正在停止"
        }.get(phase, "启动仿真"))
        self.action.set_sensitive(phase != "stopping")
        self.action.set_name("stop" if self.process else "start")
        self.action_icon.set_from_pixbuf(icon("stop" if self.process else "play", 19).get_pixbuf())
        self.task_list.set_sensitive(self.process is None)
        self.robot_list.set_sensitive(self.process is None)
        self.seeds.set_phase(phase, self.process is not None)
        self.update_remote()

    def on_action(self, _button):
        if self.process:
            self.process.terminate()
            self.stop_time = time.monotonic()
            self.status("stopping", "正在重置场景…" if self.restart else "正在关闭仿真…")
            return
        if self.studio.library.busy or self.studio.automation.busy:
            return
        self.studio.automation.prepare_manual(self.start_simulation)

    def start_simulation(self):
        try:
            self.launch()
        except OSError as error:
            self.status("error", "启动失败")
            dialog = Gtk.MessageDialog(
                transient_for=self, modal=True, message_type=Gtk.MessageType.ERROR,
                buttons=Gtk.ButtonsType.CLOSE, text="无法启动 Isaac Sim",
            )
            dialog.format_secondary_text(str(error))
            dialog.run()
            dialog.destroy()

    def launch(self):
        required = [ISAAC, RUNNER, self.stage, self.stage.parent / "environment.usda"]
        command = [str(ISAAC), str(RUNNER), str(self.stage)]
        if self.remote.get_active():
            required.extend([SKY_PY, BOARD, ROOT.parent / "SkyRUA/skyrua/board/manager.py"])
            command = [str(SKY_PY), str(BOARD), str(self.stage), "--host", self.network.get_active_id()]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(f"找不到文件 {path}")
        STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.seeds.resolve(self.restart)
        self.restart = None
        config = self.seeds.config()
        self.result_file = result_path(STATE / "results", self.task, self.robot)
        command.extend(["--seed", str(config["seed"]), "--variant", config["variant"],
                        "--eval-seed", str(config["eval_seed"]), "--result", str(self.result_file)])
        if self.remote.get_active():
            self.saved_host = self.network.get_active_id()
        selection = {"task": self.task, "robot": self.robot, "host": self.saved_host, **config}
        LAST.write_text(json.dumps(selection), encoding="utf-8")
        read_fd, write_fd = os.pipe()
        try:
            os.set_blocking(read_fd, False)
            with LOG.open("wb") as log:
                self.process = subprocess.Popen(
                    [*command, "--ready-fd", str(write_fd)],
                    cwd=ROOT, env=dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES"),
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=(write_fd,), start_new_session=True,
                )
        except OSError:
            os.close(read_fd)
            raise
        finally:
            os.close(write_fd)
        self.ready_fd = read_fd
        self.events = b""
        self.start_error = None
        goal = self.seeds.description()
        self.goal_button.set_tooltip_text(goal)
        self.results.begin(TASKS[self.task], config, goal)
        self.display.set_visible_child_name("results")
        self.caption.set_text("实验进度")
        self.hint.set_text("准备中")
        self.status("starting", "正在启动 Isaac Sim…")
        GLib.timeout_add(300, self.poll)

    def poll(self):
        result = self.process.poll()
        # A bind failure can be reported and the process can exit between
        # two GTK polls. Drain its final event before closing the pipe.
        if self.phase == "starting":
            self.read_events()
        self.read_result()
        if result is not None:
            failed = self.phase != "stopping" and (result != 0 or self.phase == "starting")
            os.close(self.ready_fd)
            self.process = None
            interrupt_result(self.result_file, f"仿真进程退出，返回值 {result}")
            self.read_result()
            if failed:
                self.restart = None
                if self.results.data is None:
                    self.show_sample()
                self.status("error", self.start_error or "仿真异常退出，请查看运行日志")
                self.present()
            elif self.restart:
                self.on_action(None)
            else:
                if self.results.data is None:
                    self.show_sample()
                self.status("ready", "仿真已结束")
                if not self.get_visible():
                    self.destroy()
            return GLib.SOURCE_REMOVE
        if self.phase == "stopping" and time.monotonic() - self.stop_time > 20:
            self.process.kill()
        return GLib.SOURCE_CONTINUE

    def read_events(self):
        while True:
            try:
                chunk = os.read(self.ready_fd, 4096)
            except BlockingIOError:
                break
            if not chunk:
                break
            self.events += chunk
        while b"\n" in self.events:
            line, self.events = self.events.split(b"\n", 1)
            event = json.loads(line)
            if event["phase"] == "loading":
                self.message.set_text(event["message"])
            elif event["phase"] == "connecting":
                self.message.set_text("正在连接 SkyRUA…")
            elif event["phase"] == "running":
                self.link.set_text(event["url"])
                self.status("running", "仿真与 SkyRUA 运行中")
            elif event["phase"] == "error":
                self.start_error = event["message"]
        if not self.remote.get_active() and self.events == b"1":
            self.events = b""
            self.status("running", "仿真运行中")

    def on_close(self, *_args):
        if self.process:
            self.hide()
            return True
        return False

    def show_preview(self, _button):
        window = Gtk.Window(title=self.summary.get_text(), transient_for=self, modal=True)
        window.set_default_size(1200, 675)
        preview = Preview()
        preview.load(self.preview.path)
        window.add(preview)
        window.connect("key-press-event", lambda w, e: w.close() if e.keyval == Gdk.KEY_Escape else False)
        window.show_all()

    def show_log(self, _button):
        dialog = Gtk.Dialog(title="运行日志", transient_for=self, modal=True)
        dialog.set_default_size(800, 480)
        dialog.add_button("刷新", Gtk.ResponseType.APPLY)
        dialog.add_button("关闭", Gtk.ResponseType.CLOSE)
        scroller = Gtk.ScrolledWindow()
        text = Gtk.TextView(editable=False, cursor_visible=False, monospace=True,
                            left_margin=14, right_margin=14, top_margin=12, bottom_margin=12)
        text.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        scroller.add(text)
        dialog.get_content_area().pack_start(scroller, True, True, 0)
        dialog.show_all()
        while True:
            try:
                with LOG.open("rb") as stream:
                    stream.seek(max(0, os.fstat(stream.fileno()).st_size - 100000))
                    tail = stream.read().decode(errors="replace")
            except FileNotFoundError:
                tail = "启动仿真后，这里将显示最近一次运行的日志。"
            except OSError as error:
                tail = str(error)
            buffer = text.get_buffer()
            buffer.set_text(tail)
            text.scroll_to_iter(buffer.get_end_iter(), 0, True, 0, 1)
            if dialog.run() != Gtk.ResponseType.APPLY:
                break
        dialog.destroy()


def activate(application):
    window = next(iter(application.get_windows()), None)
    if window is None:
        provider = Gtk.CssProvider()
        provider.load_from_path(str(HERE / "style.css"))
        Gtk.StyleContext.add_provider_for_screen(
            Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )
        window = Launcher(application)
        window.show_all()
    window.present()


if __name__ == "__main__":
    GLib.set_prgname("roborua-sim")
    GLib.set_application_name("RoboRUA Sim")
    app = Gtk.Application(application_id="org.roborua.Sim", flags=Gio.ApplicationFlags.FLAGS_NONE)
    app.connect("activate", activate)
    sys.exit(app.run(sys.argv))
