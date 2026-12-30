"""Select one batch at a time and freeze its completed episode IDs for analysis."""
from gi.repository import Gtk

from .desktop import button, column, label, styled, when
from .dropdown import Dropdown
from .skill_plans import plan_choices


class BatchBar(Gtk.Box):
    def __init__(self, records):
        super().__init__(spacing=9)
        self.records = records
        self.studio = records.studio
        self.current = None
        self.groups = {}
        self.frozen = {}
        self.finished = ()
        self.focus_episode = None
        self.loading = self.updating = self.exporting = False
        self.selector = Dropdown("按批次查看实验记录", width=38)
        self.selector.set_hexpand(True)
        self.selector.connect("changed", self.choose)
        self.rename = button("重命名", self.rename_current)
        self.summary = label("", "studio-verdict")
        self.lock = button("锁定样本", self.toggle_lock)
        self.export = button("导出分析清单", self.export_manifest, "studio-primary")
        self.export.set_tooltip_text("保存整批已结束的记录 ID 和数据路径。锁定后只导出固定样本，下方筛选仅用于浏览。")
        for item in (label("实验批次", "studio-title"), self.selector, self.rename, self.summary, self.lock, self.export):
            self.add(item)
        self.update_controls()

    @property
    def locked(self):
        return self.current in self.frozen

    def update_controls(self):
        count = len(self.finished)
        missing = 0
        if self.locked:
            total = len(self.frozen[self.current])
            missing = total - count
            text = f"已锁定 {total} 条"
            if missing:
                text += f" · 缺失 {missing} 条"
            self.lock.set_tooltip_text("解除后显示本批后续新增的记录")
        else:
            text = f"已结束 {count} / {len(self.records.episodes)}"
            self.lock.set_tooltip_text("固定本批所有已结束的记录。切换页面或刷新时保留这组样本。")
        self.summary.set_text("读取中…" if self.loading else text)
        self.lock.set_label("解除锁定" if self.locked else "锁定样本")
        self.lock.set_sensitive(not self.loading and (self.locked or count > 0))
        self.rename.set_sensitive(not self.loading and bool(self.current) and bool(self.records.episodes))
        self.export.set_sensitive(not (self.loading or self.exporting or missing) and count > 0)
        self.selector.set_sensitive(bool(self.groups))

    def choose(self, *_):
        if self.updating:
            return
        self.focus_episode = None
        self.refresh()

    def on_progress(self, batch_id):
        # A new attempt elsewhere must not reset an older batch's selection,
        # playback position, unsaved annotation or in-progress popup.
        if (not self.loading and not self.locked and self.current in (None, batch_id)
                and not self.selector.popover.get_visible()):
            self.refresh()

    @staticmethod
    def title(group):
        bid, name = group["batch_id"], group["batch_name"]
        fields = [name, f"{group['count']} 条"]
        if bid:
            started = when(group["started"])
            if started not in name:
                fields.append(started)
            if bid[:8] not in name:
                fields.append(bid[:8])
        return "  ·  ".join(fields)

    def refresh(self):
        requested = self.selector.get_active_id()
        focus = self.focus_episode
        frozen = self.frozen.copy()
        self.loading = True
        self.update_controls()
        if requested != self.current or focus:
            self.records.body.set_sensitive(False)

        def read(store):
            groups = {group["batch_id"]: group for group in store.batches()}
            target = store.batch_for_episode(focus) if focus else requested
            if target is None:
                target = next(iter(groups), None)
            if focus and target in frozen and focus not in frozen[target]:
                raise ValueError("这条记录在该批已锁定的样本范围之外。请先切换至该批并解除锁定。")
            ids = frozen.get(target)
            episodes = store.episodes(target, episode_ids=ids) if target is not None else []
            return store.path, groups, target, episodes, plan_choices(store, include_archived=True)

        def loaded(result):
            path, groups, target, episodes, self.records.plan_titles = result
            self.records.database.set_text(str(path))
            # Deleting the last row must not silently move the operator to
            # another batch, especially while a new experiment is recording.
            if target is not None and target not in groups and target in self.groups:
                groups[target] = dict(self.groups[target], count=0, ended=0)
            changed = self.current != target
            self.current, self.groups = target, groups
            self.focus_episode = None
            self.updating = True
            self.selector.remove_all()
            for bid, group in groups.items():
                self.selector.append(bid, self.title(group))
            self.selector.set_active_id(target)
            self.updating = False
            group = groups.get(target)
            hint = (group["batch_name"] + ("\n批次 ID  " + target if target else "")) if group else "暂无实验"
            self.selector.set_tooltip_text(hint)
            self.finished = tuple(e["id"] for e in episodes if e.get("ended") is not None)
            self.records.populate(episodes, reset=changed or bool(focus), focus=focus)
            self.loading = False
            self.records.body.set_sensitive(True)
            self.update_controls()

        def failed(message):
            self.focus_episode = None
            self.loading = False
            self.updating = True
            self.selector.set_active_id(self.current)
            self.updating = False
            self.records.body.set_sensitive(True)
            self.update_controls()
            self.studio.error(message)

        self.studio.query("episodes", read, loaded, failed)

    def toggle_lock(self):
        if self.loading:
            return
        if self.locked:
            del self.frozen[self.current]
        elif self.finished:
            self.frozen[self.current] = self.finished
        self.refresh()

    def rename_current(self):
        bid = self.current
        if not bid or bid not in self.groups:
            return
        dialog = Gtk.Dialog(title="重命名批次", transient_for=self.studio.window, modal=True)
        dialog.add_button("取消", Gtk.ResponseType.CANCEL)
        save = dialog.add_button("保存", Gtk.ResponseType.OK)
        dialog.set_default_response(Gtk.ResponseType.OK)
        body = styled(column(), "studio-page")
        body.add(label("批次 ID  " + bid))
        field = Gtk.Entry(text=self.groups[bid]["batch_name"], max_length=80, width_chars=38, activates_default=True)
        field.connect("changed", lambda entry: save.set_sensitive(bool(entry.get_text().strip())))
        body.add(field)
        dialog.get_content_area().add(body)
        dialog.show_all()
        field.grab_focus()
        field.select_region(0, -1)
        accepted = dialog.run() == Gtk.ResponseType.OK
        name = field.get_text().strip()
        dialog.destroy()
        if accepted and name:
            self.studio.query("batch-name", lambda store: store.rename_batch(bid, name), lambda _: self.refresh())

    def export_manifest(self):
        if self.loading or self.exporting or not self.finished:
            return
        bid = self.current
        name = self.groups[bid]["batch_name"]
        ids = self.frozen.get(bid, self.finished)
        self.exporting = True
        self.update_controls()

        def saved(path):
            self.exporting = False
            self.update_controls()
            self.show_manifest(path, name, len(ids))

        def failed(message):
            self.exporting = False
            self.update_controls()
            self.studio.error(message)

        self.studio.query("batch-manifest", lambda store: store.analysis_manifest(bid, ids), saved, failed)

    def show_manifest(self, path, name, count):
        dialog = Gtk.Dialog(title="已导出分析清单", transient_for=self.studio.window, modal=True)
        dialog.set_default_size(700, -1)
        dialog.add_button("关闭", Gtk.ResponseType.CLOSE)
        panel = styled(column(), "studio-page")
        panel.add(label(f"{name}  ·  {count} 条已结束记录", "studio-title", expand=True))
        panel.add(label("将清单路径交给分析工具，按其中的记录 ID 只读访问原始数据。"))
        row = Gtk.Box(spacing=8)
        entry = self.records.path_controls(row, "分析清单路径")
        entry.set_text(str(path))
        panel.add(row)
        dialog.get_content_area().add(panel)
        dialog.connect("response", lambda widget, _: widget.destroy())
        dialog.show_all()

