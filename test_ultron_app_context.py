import threading
import unittest
from unittest.mock import AsyncMock, Mock, patch

from ultron_app_context import AppContext
from ultron_task import Cancelled, TaskRun


def player(name):
    s = Mock(source_app_user_model_id=name)
    s.get_playback_info.return_value.playback_status.name = "PAUSED"
    s.try_pause_async = AsyncMock(return_value=True)
    s.try_get_media_properties_async = AsyncMock(side_effect=[Mock(title="A"), Mock(title="B")])
    s.try_skip_next_async = AsyncMock(return_value=True)
    return s


class UnifiedContext(unittest.TestCase):
    def setUp(self):
        self.ctx = AppContext()
        self.first = player("First.exe")
        self.second = player("Second_123!Player")
        clients = patch("ultron_app_context.sessions", new_callable=AsyncMock,
                        return_value=[self.first, self.second])
        self.sessions = clients.start()
        self.addCleanup(clients.stop)

    def command(self, text):
        return self.ctx.media(text, TaskRun(text, "media"))

    def test_named_then_followup(self):
        self.assertIn("already paused", self.command("Pause first"))
        self.first.try_pause_async.assert_not_called()
        self.command("next")
        self.first.try_skip_next_async.assert_awaited_once()
        self.ctx.opened("Second")
        self.command("next track")
        self.second.try_skip_next_async.assert_awaited_once()

    def test_ambiguous_or_closed_player(self):
        self.assertIn("Several", self.command("next song"))
        self.ctx.opened("Missing")
        self.assertIn("No active", self.command("next track"))
        self.first.try_skip_next_async.assert_not_called()
        self.second.try_skip_next_async.assert_not_called()

    def test_context_expires_and_resets(self):
        self.ctx.opened("First")
        self.ctx.until = 0
        self.assertIsNone(self.command("next"))
        self.ctx.opened("First")
        self.ctx.clear()
        self.assertIsNone(self.command("next"))

    def test_cancelled(self):
        run = TaskRun("next track", "media")
        run.cancel.set()
        with self.assertRaises(Cancelled):
            self.ctx.media("next track", run)
        self.first.try_skip_next_async.assert_not_called()

    def test_general_ui_followup(self):
        self.ctx.opened("First")
        brain = Mock()
        brain.actions.apps.resolve.return_value = {"name":"First","target":"First.exe"}
        with patch("ultron_system._windows", return_value=[{"process":"first","hwnd":5}]), \
                patch("ultron_system._activate", return_value=True):
            goal = self.ctx.screen_goal("in that app, click search", brain, TaskRun("", "desktop"))
            self.assertIn("First window only, click search", goal)
            goal = self.ctx.screen_goal("play Example", brain, TaskRun("", "desktop"))
            self.assertIn("First window only, play Example", goal)
            self.assertIsNone(self.ctx.screen_goal("what can I play?", brain, TaskRun("", "chat")))


class TransportButtons(unittest.TestCase):
    def test_only_unique_player_control(self):
        from ultron_player_ui import PlayerUI
        ui = Mock()
        def buttons(*names):
            ui.controls.return_value = [Mock(CurrentName=n, CurrentIsOffscreen=False,
                                             CurrentIsEnabled=True) for n in names]
        buttons("Next")
        self.assertFalse(PlayerUI.transport_button(ui, "next"))
        buttons("Previous", "Pause", "Next", "Next")
        self.assertFalse(PlayerUI.transport_button(ui, "next"))
        ui.invoke.assert_not_called()
        buttons("Previous", "Pause", "Next")
        self.assertTrue(PlayerUI.transport_button(ui, "next"))
        ui.invoke.assert_called_once_with(ui.controls.return_value[-1])
