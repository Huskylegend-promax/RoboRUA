"""Click-to-toggle GTK selectors shared by all desktop pages."""
import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GLib, GObject, Gtk, Pango


class Dropdown(Gtk.Box):
    """A menu button owns the popup grab. Only an activated row commits a change."""
    __gsignals__ = {"changed": (GObject.SignalFlags.RUN_FIRST, None, ())}

    def __init__(self, title, options=None, *, width=23):
        super().__init__()
        self.model = Gtk.ListStore(str, str)
        self._active = -1
        self.get_accessible().set_name(title)
        self.set_tooltip_text(title)
        self.button = Gtk.MenuButton(hexpand=True, sensitive=False)
        self.button.get_accessible().set_name(title)
        self.button.get_style_context().add_class("studio-dropdown")
        self.add(self.button)
        face = Gtk.Box(spacing=6)
        self.caption = Gtk.Label(xalign=0, hexpand=True, ellipsize=Pango.EllipsizeMode.END,
                                 max_width_chars=width)
        face.add(self.caption)
        face.add(Gtk.Image.new_from_icon_name("pan-down-symbolic", Gtk.IconSize.MENU))
        self.button.add(face)

        self.popover = Gtk.Popover(position=Gtk.PositionType.BOTTOM)
        self.popover.get_style_context().add_class("studio-options")
        self.button.set_popover(self.popover)
        self.scroll = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER,
                                         vscrollbar_policy=Gtk.PolicyType.AUTOMATIC,
                                         propagate_natural_height=True, max_content_height=290)
        self.popover.add(self.scroll)
        self.list = Gtk.TreeView(model=self.model, headers_visible=False, activate_on_single_click=True,
                                 enable_search=False)
        self.list.get_accessible().set_name(title)
        self.text = Gtk.CellRendererText(wrap_mode=Pango.WrapMode.WORD_CHAR, xpad=10, ypad=8)
        column = Gtk.TreeViewColumn("", self.text, text=0)
        column.set_expand(True)
        self.list.append_column(column)
        self.scroll.add(self.list)
        self.scroll.show_all()
        self.list.connect("row-activated", self._choose)
        self.popover.connect("show", self._show)
        self.button.connect("key-press-event", self._key)
        for key, value in (options or {}).items():
            self.append(key, value)
        if options:
            self.set_active(0)

    def _show(self, *_):
        # The collapsed caption can be short. Allow the popup to grow for batch
        # names and wrap longer labels instead of clipping their distinguishing IDs.
        longest = max((len(row[0]) for row in self.model), default=0)
        space = max(120, self.get_toplevel().get_allocated_width() - 60)
        width = min(space, max(205, self.button.get_allocated_width() - 8, min(560, longest * 13 + 45)))
        self.scroll.set_size_request(width, -1)
        self.text.set_property("wrap-width", max(100, width - 40))
        if len(self.model):
            path = Gtk.TreePath.new_from_indices([max(0, self._active)])
            self.list.set_cursor(path)
        self.list.grab_focus()
        GLib.idle_add(self._center_selection)

    def _center_selection(self):
        path, _ = self.list.get_cursor()
        if path is not None and self.popover.get_visible():
            self.list.scroll_to_cell(path, None, True, .5, 0)
        return GLib.SOURCE_REMOVE

    def _choose(self, _, path, column):
        self.popover.popdown()
        self.set_active(path.get_indices()[0])

    def _key(self, _, event):
        if event.keyval in (Gdk.KEY_Down, Gdk.KEY_Up) and not self.popover.get_visible():
            self.button.set_active(True)
            return True
        return False

    def get_model(self):
        return self.model

    def append(self, key, text):
        self.model.append((text, key))
        if len(self.model) == 1:
            self.button.set_sensitive(True)

    def insert(self, position, key, text):
        if 0 <= position <= self._active:
            self._active += 1
        self.model.insert(position, (text, key))
        self.button.set_sensitive(True)

    def remove_all(self):
        self.button.set_sensitive(False)
        self.model.clear()
        self.set_active(-1)

    def get_active(self):
        return self._active

    def get_active_id(self):
        return self.model[self._active][1] if self._active >= 0 else None

    def get_active_text(self):
        return self.model[self._active][0] if self._active >= 0 else None

    def set_active_id(self, key):
        if key is None:
            self.set_active(-1)
            return True
        for index, row in enumerate(self.model):
            if row[1] == key:
                self.set_active(index)
                return True
        return False

    def set_active(self, index):
        if not 0 <= index < len(self.model):
            index = -1
        if self._active != index:
            self._active = index
            self.caption.set_text(self.get_active_text() or "")
            self.emit("changed")
