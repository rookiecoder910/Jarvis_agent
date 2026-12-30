"""The floating command bar. Simulated: no window is created here."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import ultron_bar as bar


class Placement(unittest.TestCase):
    def test_top_center_at_125_percent_scaling(self):
        with patch("ctypes.windll", create=True) as dll:
            dll.user32.GetSystemMetrics.return_value = 1920
            dll.user32.GetDpiForSystem.return_value = 120
            self.assertEqual(bar.place(), ((1536 - bar.SIZE[0]) // 2, 8))


class Visibility(unittest.TestCase):
    def test_shown_only_while_another_program_is_in_front(self):
        main, mine, other = 10, 20, 30
        self.assertFalse(bar.should_show(main, main, mine))                 # Ultron itself is in front
        self.assertTrue(bar.should_show(other, main, mine))
        self.assertTrue(bar.should_show(mine, main, mine, dismissed=True))  # typing in it never hides it
        self.assertFalse(bar.should_show(other, main, mine, dismissed=True))
        self.assertFalse(bar.should_show(other, main, mine, enabled=False))
        self.assertFalse(bar.should_show(other, None, mine, main_exists=False))

    def _controller(self, floating=True):
        cfg = SimpleNamespace(get=lambda *a, **k: {"floating_bar": floating})
        controller = bar.BarController(cfg, "U.L.T.R.O.N.")
        controller.window, controller.main = Mock(), Mock()
        patcher = patch.object(bar.BarController, "_native")
        self.native = patcher.start()
        self.addCleanup(patcher.stop)
        return controller

    def test_follows_the_foreground_window(self):
        controller = self._controller()
        with patch.object(bar.BarController, "_find", side_effect=lambda title: 10 if title == "U.L.T.R.O.N." else 20), \
                patch.object(bar.BarController, "_foreground", return_value=30):
            controller.tick()
            controller.tick()
        self.native.assert_called_once_with(20, True)                        # shown once, without taking focus
        controller.window.show.assert_not_called()
        with patch.object(bar.BarController, "_find", side_effect=lambda title: 10 if title == "U.L.T.R.O.N." else 20), \
                patch.object(bar.BarController, "_foreground", return_value=10):
            controller.tick()
        self.native.assert_called_with(20, False)

    def test_dismissed_until_ultron_is_used_again(self):
        controller = self._controller()
        find = lambda title: 10 if title == "U.L.T.R.O.N." else 20
        with patch.object(bar.BarController, "_find", side_effect=find):
            with patch.object(bar.BarController, "_foreground", return_value=30):
                controller.tick()
                controller.dismiss()
                controller.tick()
                self.assertFalse(controller.visible)
            with patch.object(bar.BarController, "_foreground", return_value=10):
                controller.tick()
            with patch.object(bar.BarController, "_foreground", return_value=30):
                controller.tick()
        self.assertTrue(controller.visible)

    def test_setting_turns_it_off(self):
        controller = self._controller(floating=False)
        with patch.object(bar.BarController, "_find", return_value=10), patch.object(bar.BarController, "_foreground", return_value=30):
            controller.tick()
        self.native.assert_not_called()


class Events(unittest.TestCase):
    def test_only_state_events_reach_the_bar(self):
        events = [{"t": "frame", "jpg": "x"}, {"t": "state", "state": "thinking"}, {"t": "log", "text": "secret path"},
                  {"t": "msg_tok", "id": "m1", "text": "Hi"}, {"t": "settings", "settings": {}}]
        self.assertEqual([e["t"] for e in bar.wanted(events)], ["state"])

    def test_activity_excludes_private_content(self):
        task = {"status": "running", "request": "private", "steps": [
            {"title": "private URL", "capability": "navigate", "status": "running"}]}
        self.assertEqual(bar.wanted([{"t": "task", "task": task}]),
                         [{"t": "activity", "label": "Opening page", "status": "running"}])
        task["activity"] = "Moving pointer"
        self.assertEqual(bar.wanted([{"t": "task", "task": task}])[0]["label"], "Moving pointer")

    def test_nothing_is_pushed_while_hidden(self):
        controller = bar.BarController(SimpleNamespace(get=lambda *a, **k: {}), "U.L.T.R.O.N.")
        controller.window = Mock()
        controller.push([{"t": "state", "state": "idle"}])
        controller.window.evaluate_js.assert_not_called()
        controller.visible = True
        controller.push([{"t": "state", "state": "idle"}, {"t": "frame", "jpg": "x"}])
        script = controller.window.evaluate_js.call_args.args[0]
        self.assertIn('"state"', script)
        self.assertNotIn("frame", script)


class Buttons(unittest.TestCase):
    def test_bar_buttons_reach_the_same_core_as_the_main_window(self):
        core, controller = Mock(), Mock()
        api = bar.BarApi(core, controller)
        self.assertTrue(api.send("  now make it shorter  "))
        core.send_chat.assert_called_once_with("now make it shorter")
        self.assertFalse(api.send("   "))
        api.voice(); api.stop(); api.dismiss(); api.open_main()
        core.voice_command.assert_called_once()
        core.stop.assert_called_once()
        controller.dismiss.assert_called_once()
        controller.open_main.assert_called_once()
        self.assertEqual([n for n in dir(api) if not n.startswith("_")], ["dismiss", "open_main", "send", "stop", "voice"])


if __name__ == "__main__":
    unittest.main()
