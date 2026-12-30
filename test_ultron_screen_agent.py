"""Choosing the screen agent's model and handing tasks to it. Simulated: nothing is launched,
no screen is captured and no key is read from disk."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import ultron_freefall as f
import ultron_policy
from jarvis_config import Config
from ultron_tools import Tools

KEY = "AIza-not-a-real-key-0123456789"


class Planner(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(ultron_policy.uninstall)
        self.cfg = Config(str(Path(folder.name) / "config.json"))
        self.policy = ultron_policy.install(self.cfg)
        self.cfg.set("freefall", "planner", "auto")
        self.cfg.set("brain", "provider", "gemini")
        self.cfg.set("brain", "gemini_model", "gemini-3.8-flash")
        f._process = None
        patcher = patch("ultron_cloud.gemini_key", return_value=KEY)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_cloud_only_when_the_user_chose_online(self):
        self.policy.set_mode("online")
        planner = f.choose_planner(self.cfg)
        self.assertEqual((planner["provider"], planner["cloud"]), ("gemini:gemini-3.8-flash", "Google"))
        self.assertEqual(planner["env"], {"GEMINI_API_KEY": KEY})
        for mode in ("auto", "offline"):
            self.policy.set_mode(mode)
            self.assertEqual(f.choose_planner(self.cfg)["provider"], "ollama:qwen3.5:4b", mode)

    def test_privacy_mode_and_the_local_setting_keep_the_screen_on_this_pc(self):
        self.policy.set_mode("online")
        self.policy.set_privacy(True)
        self.assertEqual(f.choose_planner(self.cfg)["cloud"], "")
        self.policy.set_privacy(False)
        self.cfg.set("freefall", "planner", "local")
        self.assertEqual(f.choose_planner(self.cfg)["cloud"], "")
        self.cfg.set("freefall", "planner", "brain")
        self.policy.set_mode("auto")
        self.assertEqual(f.choose_planner(self.cfg)["cloud"], "Google")       # asked for explicitly

    def test_no_key_or_local_brain_means_local(self):
        self.policy.set_mode("online")
        with patch("ultron_cloud.gemini_key", return_value=""):
            self.assertEqual(f.choose_planner(self.cfg)["cloud"], "")
        self.cfg.set("brain", "provider", "ollama")
        self.assertEqual(f.choose_planner(self.cfg)["cloud"], "")

    def test_cloud_session_keeps_consent_says_where_the_screen_goes_and_hides_the_key(self):
        self.policy.set_mode("online")
        with patch.object(f.Path, "is_file", return_value=True), patch.object(f.subprocess, "Popen") as start, \
                patch.dict(f.os.environ, {}, clear=False):
            reply = f.launch("click the Compose button", live=True, planner=f.choose_planner(self.cfg))
            args, env = start.call_args.args[0], start.call_args.kwargs["env"]
            self.assertNotIn("GEMINI_API_KEY", {k for k in f.os.environ if f.os.environ[k] == KEY})   # child only
        self.assertIn("gemini:gemini-3.8-flash", args)
        self.assertEqual(env["GEMINI_API_KEY"], KEY)
        self.assertNotIn(KEY, " ".join(args))                    # never on the command line
        self.assertNotIn(KEY, reply)
        self.assertIn("sent to Google", reply)
        self.assertIn("Type live", reply)
        for flag in ("--yes-live", "--no-confirm", "--no-tap"):
            self.assertNotIn(flag, args)

    def test_instructions_about_what_is_on_screen(self):
        self.assertEqual(f.desktop_task("on my screen, click the blue Subscribe button"), "click the blue Subscribe button")
        self.assertEqual(f.desktop_task("close the cookie popup on this page"), "close the cookie popup")
        self.assertEqual(f.desktop_task("use my computer to rename the first file to notes"), "rename the first file to notes")
        for question in ("what is on my screen", "on my screen, what does the error say", "explain this page", "hello"):
            self.assertIsNone(f.desktop_task(question), question)


class HandOff(unittest.TestCase):
    def _tools(self, query, desktop):
        from ultron_tasks import PersonalData
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        data = PersonalData(str(Path(folder.name) / "p.sqlite3"))
        return Tools(Mock(), data, query, lambda event: None, threading.Event(), effects={}, desktop=desktop)

    def test_tool_is_offered_only_for_on_screen_work_and_only_with_access(self):
        started = Mock(return_value="Requested a Freefall session.")
        self.assertIn("desktop_task", self._tools("click the Compose button in this window", started).names)
        self.assertNotIn("desktop_task", self._tools("what is the capital of France", started).names)
        self.assertNotIn("desktop_task", self._tools("click the Compose button", None).names)   # below Advanced

    def test_tool_starts_one_session(self):
        started = Mock(return_value="Requested a Freefall session.")
        tools = self._tools("fill this form with my name", started)
        call = {"function": {"name": "desktop_task", "arguments": {"task": "fill the form with the name Manas"}}}
        self.assertTrue(json.loads(tools.execute(call))["ok"])
        self.assertFalse(json.loads(tools.execute(call))["ok"])       # the same task is not started twice
        started.assert_called_once_with("fill the form with the name Manas")

    def test_access_level_decides_whether_the_brain_gets_the_tool(self):
        from ultron_agent import _desktop
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(ultron_policy.uninstall)
        cfg = Config(str(Path(folder.name) / "config.json"))
        policy = ultron_policy.install(cfg)
        brain = Mock(cfg=cfg)
        policy.set_access("control")
        self.assertIsNone(_desktop(brain))
        policy.set_access("advanced")
        with patch("ultron_freefall.launch", return_value="started") as launch:
            self.assertEqual(_desktop(brain)("scroll down"), "started")
        self.assertTrue(launch.call_args.kwargs["live"])


if __name__ == "__main__":
    unittest.main()
