"""Selection semantics for the GTK experiment menus. No window is presented."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gtk
except (ImportError, ValueError):
    Gtk = None


@unittest.skipUnless(Gtk and Gtk.init_check()[0], "GTK 3 and a display are required")
class DropdownTests(unittest.TestCase):
    def setUp(self):
        from evolution.dropdown import Dropdown
        self.selector = Dropdown("实验队列", {"": "新建队列", "old": "测试泛化性"})
        self.addCleanup(self.selector.destroy)
        self.changes = []
        self.selector.connect("changed", lambda menu: self.changes.append(menu.get_active_id()))

    def test_single_activation_commits_once(self):
        self.assertEqual(self.selector.get_active_id(), "")
        view = self.selector.list
        path = Gtk.TreePath.new_from_indices([1])
        view.set_cursor(path)
        self.assertEqual(self.changes, [])
        self.assertTrue(view.get_activate_on_single_click())
        view.row_activated(path, view.get_column(0))
        self.assertTrue(self.selector.set_active_id("old"))
        self.assertFalse(self.selector.set_active_id("missing"))
        self.assertEqual(self.changes, ["old"])
        self.assertEqual(self.selector.caption.get_text(), "测试泛化性")

    def test_refresh_and_insert_keep_selection_by_id(self):
        self.selector.set_active_id("old")
        self.selector.insert(1, "new", "测试泛化性")
        self.assertEqual(self.selector.get_active(), 2)
        self.assertEqual(self.selector.get_active_id(), "old")
        self.selector.remove_all()
        self.assertIsNone(self.selector.get_active_text())
        self.assertEqual(self.selector.caption.get_text(), "")
        self.assertFalse(self.selector.button.is_sensitive())
        self.selector.append("", "新建队列")
        self.assertTrue(self.selector.button.is_sensitive())
        self.assertTrue(self.selector.set_active_id(""))
        self.assertEqual(self.changes, ["old", None, ""])


if __name__ == "__main__":
    unittest.main()
