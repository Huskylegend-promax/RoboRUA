"""GTK controls for importing, testing and reviewing a frozen robot skill."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

from gi.repository import Gdk, GLib, Gtk

from . import ROOT
from .catalog import import_bundle, library_root, revalidate
from .desktop import (Browser, ROBOTS, TASKS, SkillDetail, button, column, combo, label, scroll,
                      styled, supported)
from .dropdown import Dropdown
from .skill_plans import activate_plan, delete_skill, disable_plan, remove_plan, save_plan, workspace
from .program import _value_ok
from .skill_bundle import load_bundle
from .store import occupancy


STATES = {"draft": "待验证", "running": "验证中", "failed": "未通过", "review": "待审核",
          "published": "已发布", "rejected": "已拒绝", "empty": "未入选"}


class TrialDialog(Gtk.Dialog):
    def __init__(self, studio, skill):
        super().__init__(title="仿真验证", transient_for=studio.window, modal=True)
        self.skill = skill
        self.add_button("取消", Gtk.ResponseType.CANCEL)
        self.start = self.add_button("开始验证", Gtk.ResponseType.OK)
        self.set_default_size(540, -1)
        body = styled(self.get_content_area(), "studio-page")
        body.set_spacing(12)
        body.add(label(supported(skill) + "   ·   " + skill["id"], "studio-title", expand=True))
        modes = {"direct": "执行验证"}
        examples = skill.get("examples", [])
        if examples and all("episode" in ex and "meta" in ex for ex in examples):
            modes["paired"] = "来源复现与留出布局对照"
        self.mode = combo(modes, "验证方式")
        body.add(self.mode)
        self.form = Gtk.Stack(homogeneous=False)
        body.add(self.form)
        direct = column()
        self.task = combo({t: TASKS[t] for t in skill["tasks"] if t in TASKS}, "任务")
        direct.add(self.task)
        row = Gtk.Box(spacing=8)
        self.variant = combo({}, "原生配置")
        self.draw = combo({str(i): f"评测组 {i}" for i in (2, 1, 0)}, "评测组")
        self.seed = Gtk.SpinButton.new_with_range(0, 1, 1)
        self.seed.set_numeric(True)
        for widget in (self.variant, self.draw, label("布局 ID"), self.seed):
            row.add(widget)
        direct.add(row)
        direct.add(label("调用参数（JSON）", "studio-title"))
        initial = examples[0].get("kwargs", {}) if examples else {}
        self.params = Gtk.Entry(text=json.dumps(skill.get("example_kwargs", initial), ensure_ascii=False))
        direct.add(self.params)
        self.form.add_named(direct, "direct")
        paired = column()
        paired.add(label("验证器会使用来源实验的示范片段和独立布局进行对照。"))
        self.transfer = combo({"": "自动选择迁移任务", **TASKS}, "额外迁移任务")
        paired.add(self.transfer)
        self.form.add_named(paired, "paired")
        self.hint = label(expand=True)
        body.add(self.hint)
        self.mode.connect("changed", self.update)
        self.task.connect("changed", self.task_changed)
        self.variant.connect("changed", self.update)
        self.draw.connect("changed", self.update)
        self.params.connect("changed", self.update)
        self.task_changed()
        self.show_all()

    def task_changed(self, *_):
        from seed_layout import variants
        self.variant.remove_all()
        task = self.task.get_active_id()
        if task:
            for key in variants(task):
                self.variant.append(key, "标准配置" if key == "standard" else "泛化配置")
            self.variant.set_active(0)
        self.update()

    def update(self, *_):
        from seed_layout import available_seeds
        mode = self.mode.get_active_id()
        self.form.set_visible_child_name(mode)
        self.start.set_sensitive(False)
        try:
            if mode == "direct":
                task, variant = self.task.get_active_id(), self.variant.get_active_id()
                if not task or not variant:
                    raise ValueError("请选择适用场景")
                layouts = available_seeds(task, variant, int(self.draw.get_active_id()))
                self.seed.set_range(0, len(layouts) - 1)
                params = json.loads(self.params.get_text())
                schema = self.skill["parameters"]
                if not isinstance(params, dict) or params.keys() != schema.keys():
                    raise ValueError("请按技能参数表输入 JSON 对象")
                for key, spec in schema.items():
                    if not _value_ok(params[key], spec):
                        raise ValueError(f"{key} 超出允许范围")
        except (ValueError, TypeError, OSError, OverflowError, RecursionError) as exc:
            self.hint.set_text(str(exc))
            self.hint.set_tooltip_text(str(exc))
            return
        self.hint.set_text("验证会独占仿真环境，结果保存在本机，发布需要人工审核。")
        self.hint.set_tooltip_text(None)
        self.start.set_sensitive(True)

    def arguments(self):
        if self.mode.get_active_id() == "paired":
            task = self.transfer.get_active_id()
            return ["--paired", "--transfer-task", task] if task else ["--paired"]
        self.seed.update()
        return ["--task", self.task.get_active_id(), "--variant", self.variant.get_active_id(),
                "--eval-seed", self.draw.get_active_id(), "--seed", str(self.seed.get_value_as_int()),
                "--params", self.params.get_text()]


class Library(Gtk.Box):
    def __init__(self, studio):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        self.studio = studio
        self.root = library_root()
        self.child = None
        self.external = self.starting = False
        self.next_check = 0
        self.items = {}
        self.plans = {}
        self.selected = []
        self.active = ""
        self.latest = self.run = self.skill = None
        self.updating = False
        self.validating = self.validating_key = None

        toolbar = Gtk.Box(spacing=9)
        self.plan = Dropdown("选择已有方案或新建方案", width=24)
        self.plan.set_hexpand(True)
        self.plan.connect("changed", self.choose_plan)
        self.name = Gtk.Entry(max_length=60, width_chars=16, hexpand=True, placeholder_text="输入新方案名称")
        self.name.get_accessible().set_name("方案名称")
        self.name.connect("changed", self.selection_changed)
        self.save_plan = button("保存方案", self.save_selection)
        self.publish = button("审核并启用", self.release, "studio-primary")
        self.remove = button("移除方案", self.remove_selection)
        for widget in (label("技能方案", "studio-title"), self.plan, self.name, self.save_plan,
                       self.publish, self.remove):
            toolbar.add(widget)
        self.add(toolbar)
        self.summary = label(expand=True)
        self.add(self.summary)

        body = Gtk.Box(spacing=14)
        self.pack_start(body, True, True, 0)
        left = styled(column(), "studio-panel")
        left.set_size_request(336, -1)
        left.set_hexpand(False)
        header = Gtk.Box(spacing=6)
        self.count = label("", "studio-title", expand=True)
        self.select_all = button("全选", self.check_visible)
        self.select_all.set_tooltip_text("勾选当前筛选结果")
        self.clear = button("清空", self.clear_selection)
        self.clear.set_tooltip_text("取消所有勾选，包括筛选条件隐藏的技能")
        for widget in (self.count, self.select_all, self.clear):
            header.add(widget)
        left.add(header)
        self.search = Gtk.SearchEntry(placeholder_text="搜索技能名称、ID 或功能")
        self.search.connect("changed", self.filter)
        left.add(self.search)
        filters = Gtk.Box(spacing=7)
        self.status = Dropdown("审核状态", {"": "全部技能", "pending": "待验证与审核", "approved": "已审核"})
        self.robot = combo({"": "全部机型", **ROBOTS}, "适用机型")
        for widget in (self.status, self.robot):
            widget.connect("changed", self.filter)
            filters.add(widget)
        left.add(filters)
        self.list = Browser(self.select, self.toggle_member)
        left.pack_start(scroll(self.list), True, True, 0)
        footer = Gtk.Box(spacing=8)
        self.checked = label("", "studio-version", expand=True)
        self.only_selected = Gtk.CheckButton(label="只看已选")
        self.only_selected.connect("toggled", self.filter)
        footer.add(self.checked)
        footer.add(self.only_selected)
        left.add(footer)
        body.pack_start(left, False, False, 0)

        panel = styled(column(10), "studio-panel")
        self.detail = SkillDetail(studio)
        panel.pack_start(self.detail, True, True, 0)
        row = Gtk.Box(spacing=8)
        self.progress = label("", "studio-verdict", expand=True)
        self.validate = button("仿真验证", self.start)
        self.delete_skill = button("删除技能", self.discard, "studio-danger")
        for widget in (self.progress, self.validate, self.delete_skill):
            row.add(widget)
        panel.add(row)
        body.pack_start(panel, True, True, 0)

        footer = Gtk.Box(spacing=8)
        path = label(str(self.root), expand=True)
        path.set_selectable(True)
        path.set_tooltip_text(str(self.root))
        self.add_skill = button("导入技能", lambda: self.choose(True))
        for item in (label("技能目录", "studio-title"), path, button("打开技能库", self.open_folder),
                     button("格式规范", self.open_format), button("格式检查", lambda: self.choose(False)),
                     self.add_skill, button("刷新", self.refresh)):
            footer.add(item)
        self.add(footer)
        self.filter()

    @property
    def busy(self):
        return self.starting or self.child is not None or self.external

    def open_folder(self):
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            Gtk.show_uri_on_window(self.studio.window, self.root.as_uri(), Gdk.CURRENT_TIME)
        except (OSError, GLib.Error) as exc:
            self.studio.error(str(exc))

    def open_format(self):
        self.studio.records.open_uri(ROOT.parent / "RoboRUA_Skills" / "FORMAT.md")

    def message(self, text):
        self.progress.set_text(text)
        self.progress.set_tooltip_text(text)

    def refresh(self, *, target=None, focus=None):
        def display(data):
            first = self.latest is None
            self.latest, self.active = data["latest"], data["active"]
            self.plans, self.items = data["plans"], data["items"]
            previous = self.plan.get_active_id()
            chosen = target if target is not None else self.active if first else previous
            self.updating = True
            self.plan.remove_all()
            self.plan.append("", "新建方案")
            for key, plan in self.plans.items():
                state = "已启用" if key == self.active else "已审核" if plan["version"] else "草稿"
                self.plan.append(key, f"{plan['name']}  ·  {len(plan['members'])} 项  ·  {state}")
            if not self.plan.set_active_id(chosen or ""):
                self.plan.set_active(0)
            self.updating = False
            if target is not None or first or previous != self.plan.get_active_id():
                self.choose_plan()
            else:
                self.selected = [key for key in self.selected if key in self.items]
                self.filter()
            if focus in self.items:
                for index, row in enumerate(self.list.rows):
                    if row[0] == focus:
                        self.list.get_selection().select_path(index)
                        self.list.scroll_to_cell(index, None, False, 0, 0)
                        break

        self.studio.query("skill-workspace", workspace, display)

    def choose_plan(self, *_):
        if self.updating:
            return
        plan = self.plans.get(self.plan.get_active_id())
        self.updating = True
        self.selected = list(plan["members"]) if plan else []
        self.name.set_text(plan["name"] if plan else "")
        self.search.set_text("")
        self.robot.set_active(0)
        self.status.set_active(0)
        self.only_selected.set_active(False)
        self.updating = False
        self.filter()

    def filter(self, *_):
        if self.updating:
            return
        query = self.search.get_text().strip().casefold()
        robot, status = self.robot.get_active_id(), self.status.get_active_id()
        visible = []
        for key, item in self.items.items():
            skill, run = item["skill"], item["run"]
            if self.only_selected.get_active() and key not in self.selected:
                continue
            if status and status != ("pending" if run else "approved"):
                continue
            if robot and robot not in skill["robots"]:
                continue
            if query not in f"{skill['id']} {skill.get('name')} {skill.get('description')}".casefold():
                continue
            state = STATES.get(run["status"], run["status"]) if run else "已审核"
            if item.get("stale"):
                state = "需复验"
            meta = f"{state}  ·  {supported(skill)}  ·  v{skill.get('version', 1)}"
            visible.append(self.list.entry(key, skill.get("name") or skill["id"], meta, checked=key in self.selected))
        self.count.set_text(f"技能池  ·  {len(visible)} 项")
        self.list.fill(visible)
        self.selection_changed()

    def select(self, key):
        item = self.items.get(key)
        self.run = item["run"] if item else None
        self.skill = item["skill"] if item else None
        self.detail.load(self.skill, self.run)
        if not item:
            self.message("暂无匹配的技能" if self.items else "请导入技能")
        elif not self.run:
            self.message("已审核  ·  " + supported(self.skill))
        elif item["stale"]:
            self.message("基准版本已更新，需重新验证")
        elif self.run["status"] == "running" and not self.busy:
            self.message("上次验证已中断，可以重新验证")
        else:
            self.message(self.run.get("error") or self.run.get("progress") or STATES[self.run["status"]])
        self.update_controls()

    def toggle_member(self, key):
        if key in self.selected:
            self.selected.remove(key)
        else:
            self.selected.append(key)
        self.selection_changed()

    def check_visible(self):
        self.selected.extend(row[0] for row in self.list.rows if row[0] not in self.selected)
        self.selection_changed()

    def clear_selection(self):
        self.selected.clear()
        self.selection_changed()

    def selection_changed(self, *_):
        if self.updating:
            return
        if self.only_selected.get_active() and any(row[0] not in self.selected for row in self.list.rows):
            self.filter()
            return
        for row in self.list.rows:
            checked = row[0] in self.selected
            if checked != row[1]:
                row[1] = checked
        self.checked.set_text(f"已选 {len(self.selected)} 项")
        summary = "勾选左侧技能，输入名称后保存方案。"
        if self.selected:
            names = [self.items[key]["skill"]["name"] for key in self.selected if key in self.items]
            summary = "方案技能    " + "   ·   ".join(names)
            if len(names) < len(self.selected):
                summary = "部分技能已移除，请重新选择"
            elif any(p["name"] == self.name.get_text().strip() and p["members"] != self.selected
                     for p in self.plans.values()):
                summary += "    请为新组合另取名称"
        self.summary.set_text(summary)
        self.summary.set_tooltip_text(summary)
        self.update_controls()

    def update_controls(self):
        automatic = self.studio.automation.busy
        simulation = self.studio.window.process is not None
        self.studio.simulation.set_sensitive(simulation or not (automatic or self.busy))
        editing = "review" in self.studio.pending or "save-plan" in self.studio.pending
        writable = not (self.busy or automatic or simulation or editing or "import" in self.studio.pending)
        self.add_skill.set_sensitive(writable)
        self.validate.set_sensitive(writable and bool(self.skill))
        self.validate.set_tooltip_text(None if writable else "请等待当前实验或操作结束")
        self.delete_skill.set_sensitive(writable and bool(self.skill))
        self.select_all.set_sensitive(any(not row[1] for row in self.list.rows))
        self.clear.set_sensitive(bool(self.selected))
        plan_id = self.plan.get_active_id()
        plan = self.plans.get(plan_id)
        self.remove.set_sensitive(writable and bool(plan) and plan_id != self.active)
        name = self.name.get_text().strip()
        available = bool(name and all(p["name"] != name for p in self.plans.values()))
        self.save_plan.set_label("另存为新方案" if plan else "保存方案")
        self.save_plan.set_sensitive(bool(self.selected and available and not editing))
        self.save_plan.set_tooltip_text(None if available else "输入未使用的方案名称")
        active = bool(plan and self.active == plan_id)
        self.publish.set_label("停用方案" if active else "启用方案" if plan and plan["version"] else "审核并启用")
        reason = None
        if not plan or plan["members"] != self.selected or plan["name"] != name:
            reason = "请先保存方案"
        elif set(self.selected) - self.items.keys():
            reason = "部分技能已移除，请重新选择"
        elif not plan["version"]:
            for key in self.selected:
                item = self.items[key]
                if item["run"] and (item["stale"] or item["run"]["status"] != "review"
                                    or not item["skill"]["validation"].get("passed")):
                    reason = "请先验证 " + item["skill"]["name"]
                    break
        self.publish.set_sensitive(writable and reason is None)
        self.publish.set_tooltip_text(reason if writable else "请等待当前实验或操作结束")

    def save_selection(self):
        name = self.name.get_text().strip()
        members = tuple(self.selected)
        self.studio.query("save-plan", lambda store: save_plan(store, name, members),
                          lambda key: self.refresh(target=key))
        self.update_controls()

    def release(self):
        key, latest = self.plan.get_active_id(), self.latest
        plan = self.plans[key]
        if key == self.active:
            self.studio.confirm(f"停用「{plan['name']}」？", "停用方案",
                                lambda s: disable_plan(s, expected_version=latest))
            return
        members = [self.items[k]["skill"] for k in plan["members"]]
        names = "、".join(f"{s['name']} v{s['version']}" for s in members)
        self.studio.confirm(f"确认{self.publish.get_label()}「{plan['name']}」？\n\n{names}",
                            self.publish.get_label(), lambda s: activate_plan(s, key, expected_version=latest))

    def remove_selection(self):
        key = self.plan.get_active_id()
        self.studio.confirm(f"移除「{self.plans[key]['name']}」？技能仍可用于新方案。", "移除方案",
                            lambda s: remove_plan(s, key), destructive=True)

    def discard(self):
        key, latest = self.list.current(), self.latest
        affected = {k: p["name"] for k, p in self.plans.items() if key in p["members"]}
        question = f"删除技能「{self.skill['name']}」v{self.skill['version']}？"
        if affected:
            question += "\n\n同时移除引用此技能的方案 " + "、".join(affected.values()) + "。"
            if self.active in affected:
                question += "当前方案将停用。"
        question += "\n历史实验仍可按原版本查看。"
        self.studio.confirm(question, "删除技能",
                            lambda s: delete_skill(s, key, expected_version=latest, affected_plans=affected),
                            destructive=True)

    def choose(self, importing):
        title = "导入技能" if importing else "格式检查"
        dialog = Gtk.FileChooserDialog(title=title, transient_for=self.studio.window,
                                       action=Gtk.FileChooserAction.SELECT_FOLDER)
        dialog.add_button("取消", Gtk.ResponseType.CANCEL)
        dialog.add_button(title, Gtk.ResponseType.OK)
        if self.root.is_dir():
            dialog.set_current_folder(str(self.root))
        folder = dialog.get_filename() if dialog.run() == Gtk.ResponseType.OK else None
        dialog.destroy()
        if folder:
            self.load_folder(Path(folder), importing)

    def load_folder(self, path, importing):
        if importing:
            self.studio.query("import", lambda store: import_bundle(store, path), self.focus_run)
            self.update_controls()
        else:
            def checked(skill):
                message = f"{skill['id']}   ·   v{skill['version']}   ·   {supported(skill)}"
                dialog = Gtk.MessageDialog(transient_for=self.studio.window, modal=True,
                                           buttons=Gtk.ButtonsType.CLOSE, text="格式检查通过")
                dialog.format_secondary_text(message + "\n" + str(path))
                dialog.connect("response", lambda d, _: d.destroy())
                dialog.show_all()
            self.studio.query("format", lambda _: load_bundle(path), checked)

    def focus_run(self, run):
        self.search.set_text("")
        self.robot.set_active(0)
        key = run["id"] + "/" + run["candidates"][0]["id"]
        self.status.set_active_id("pending")
        self.only_selected.set_active(False)
        self.refresh(focus=key)

    def start(self):
        if not self.validate.get_sensitive():
            return
        skill, run = self.skill, self.run
        dialog = TrialDialog(self.studio, skill)
        accepted = dialog.run() == Gtk.ResponseType.OK
        args = dialog.arguments() if accepted else None
        dialog.destroy()
        if not accepted:
            return
        self.starting = True
        self.update_controls()
        if (run and run.get("source") in ("bundle", "revalidation")
                and len(run["candidates"]) == 1 and run["base"] == self.latest
                and run["status"] in ("draft", "failed", "review", "running")
                and not skill.get("published") and not skill.get("rejected")):
            self.launch(run, args)
        else:
            self.studio.query("stage", lambda s: revalidate(s, skill),
                              lambda staged: self.launch(staged, args), self.failed_start)

    def failed_start(self, message):
        self.starting = False
        self.update_controls()
        self.studio.error(message)

    def launch(self, run, args):
        python = os.environ.get("SKYRUA_PY") or str(Path.home() / "miniforge3/envs/skyrua/bin/python")
        sid = run["candidates"][0]["id"]
        command = [python, "-B", "-m", "evolution.validate_skill", "--run", run["id"],
                   "--skill", sid, "--robot", run["candidates"][0]["robots"][0], *args]
        try:
            self.log = tempfile.TemporaryFile()
            self.child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                          stdout=self.log, stderr=subprocess.STDOUT)
        except OSError as exc:
            if getattr(self, "log", None):
                self.log.close()
            self.failed_start(str(exc))
            return
        self.starting = False
        self.validating = run["id"]
        self.validating_key = run["id"] + "/" + sid
        self.focus_run(run)
        self.message("正在启动仿真验证…")
        self.update_controls()

    def poll(self):
        if self.child is not None:
            if self.child.poll() is not None:
                if self.child.returncode:
                    self.log.seek(max(0, self.log.tell() - 1400))
                    self.studio.error(self.log.read().decode(errors="replace") or "技能验证进程异常退出")
                self.log.close()
                self.child = self.validating = None
                self.refresh(focus=self.validating_key)
                self.validating_key = None
            elif "validation-progress" not in self.studio.pending:
                rid = self.validating
                def show(run):
                    if self.validating == rid:
                        self.message(run.get("progress") or "正在验证…")
                self.studio.query("validation-progress", lambda s: s.run(rid), show)
        elif not self.studio.automation.busy and GLib.get_monotonic_time() >= self.next_check:
            self.next_check = GLib.get_monotonic_time() + 3 * GLib.USEC_PER_SEC
            self.studio.query("activity", self.occupied, self.set_external)
        self.update_controls()

    @staticmethod
    def occupied(store):
        try:
            with occupancy(False, root=store.root):
                return False
        except RuntimeError:
            return True

    def set_external(self, value):
        if self.external != value:
            self.external = value
            self.update_controls()
            if self.get_mapped():
                self.refresh()
