"""App naming, discovery contracts and launch routing; never opens real apps."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from jarvis_brain import ActionRunner, Brain
from jarvis_config import Config
from ultron_apps import AppCatalog, launch_targets
from ultron_tasks import PersonalData


class AppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = Config(str(self.root / "config.json"))
        self.catalog = AppCatalog(self.cfg)
        for name, target in [("Brave", "Brave.Test"), ("Google Chrome", "Chrome"), ("Camera", "Camera!App"),
                             ("Codex", "OpenAI.Codex_Test!App"), ("Claude", "Claude_Test!App"),
                             ("Visual Studio Code", "VSCode"), ("Calculator", "Calc!App"), ("Notepad", "Note!App")]:
            self.catalog._add(name, target, "app_id", 0)
        self.catalog._loaded = True
        self.actions = ActionRunner(self.cfg, Mock())
        self.actions.apps = self.catalog
        self.brain = Brain(self.cfg, self.actions, personal=PersonalData(str(self.root / "personal.db")))

    @patch("ultron_apps.subprocess.Popen")
    def test_compound_browser_navigation(self, launch):
        exe = self.root / "brave.exe"
        exe.touch()
        self.catalog._add("Brave", exe, "executable", 2)
        for request, url in [
            ("open Brave and visit GitHub", "https://github.com"),
            ("open Brave and search GitHub for pandas", "https://github.com/search?q=pandas"),
            ("open Brave and search GitHub for C++", "https://github.com/search?q=C%2B%2B"),
            ("Ultron, launch Brave browser then search for cats & dogs", "https://www.google.com/search?q=cats+%26+dogs"),
        ]:
            reply = self.brain.quick_command(request)
            self.assertIn("unverified", reply)
            launch.assert_called_once_with([str(exe), url], shell=False)
            launch.reset_mock()
        launch.side_effect = OSError("denied")
        self.assertIn("denied", self.brain.quick_command("open brave and search github"))

    @patch("ultron_apps.subprocess.Popen")
    def test_bare_github_search_asks_for_term(self, launch):
        exe = self.root / "brave.exe"
        exe.touch()
        self.catalog._add("Brave", exe, "executable", 2)
        reply = self.brain.quick_command("Can you open Brave for me and search GitHub?")
        self.assertEqual(reply, "Requested the GitHub homepage in Brave. What should I search GitHub for?")
        launch.assert_called_once_with([str(exe), "https://github.com"], shell=False)

    @patch("ultron_apps.subprocess.Popen")
    def test_github_followup_through_chat(self, launch):
        exe = self.root / "brave.exe"
        exe.touch()
        self.catalog._add("Brave", exe, "executable", 2)
        def send(text):
            self.brain.cancel()  # same sequence as the desktop UI
            return self.brain.handle(text, on_start=Mock(), on_token=Mock(), on_done=Mock())
        self.assertIn("What should I search GitHub for?", send("Can you open Brave for me and search GitHub?"))
        self.assertIn("unverified", send("pandas"))
        self.assertEqual(launch.call_count, 2)
        launch.assert_called_with([str(exe), "https://github.com/search?q=pandas"], shell=False)
        self.assertIsNone(self.brain.quick_command("another"))
        self.assertEqual(self.brain.history[-2]["content"], "pandas")

    def test_github_followup_is_scoped_and_rechecks_permissions(self):
        ask = "open Brave and search GitHub for"
        quick = self.brain.quick_command
        with patch.object(self.catalog, "navigate") as navigate:
            for other in ("cancel", "never mind", "what time is it", "Who are you?", "clear chat"):
                quick(ask)
                quick(other)
                self.assertIsNone(quick("pandas"))
            with patch("jarvis_brain.time.monotonic", return_value=0):
                quick(ask)
            with patch("jarvis_brain.time.monotonic", return_value=121):
                self.assertIsNone(quick("pandas"))
            quick(ask)
            self.cfg.set("brain", "allow_actions", False)
            self.assertIn("disabled", quick("pandas"))
            navigate.assert_not_called()

    @patch("ultron_apps.subprocess.Popen")
    def test_browser_needs_query_and_executable(self, launch):
        self.assertIn("What", self.brain.quick_command("open Brave and search for?"))
        self.assertIn("What", self.brain.quick_command("open Brave and search GitHub for"))
        self.assertIn("couldn't locate", self.brain.quick_command("open Brave and search GitHub"))
        self.cfg.set("brain", "allow_actions", False)
        self.assertIn("disabled", self.brain.quick_command("open Brave and search GitHub"))
        launch.assert_not_called()
        with patch("jarvis_brain.webbrowser.open", return_value=False), self.assertRaises(OSError):
            self.actions.open_url("https://github.com")

    def test_requested_apps_and_common_spoken_names_resolve(self):
        for spoken, actual in {"brave browser": "Brave", "google": "Google Chrome", "chrome": "Google Chrome",
                               "camera": "Camera", "code x": "Codex", "codex": "Codex", "cloud": "Claude",
                               "claude": "Claude", "vscode": "Visual Studio Code", "note pad": "Notepad"}.items():
            with self.subTest(spoken=spoken):
                self.assertEqual(self.catalog.resolve(spoken)["name"], actual)

    def test_polite_hinglish_and_multi_app_commands_use_desktop_launcher(self):
        with patch("ultron_apps.subprocess.Popen") as launch, patch("jarvis_brain.webbrowser.open") as browser:
            for command in ("Ultron, can you please open Google for me?", "please can you open Codex",
                            "Brave kholo", "Claude khol do", "open Camera app", "run calculator", "Ultron, OpenNodePad",
                            "open Brave, Calculator, and Notepad"):
                result = self.brain.quick_command(command)
                self.assertIn("Launch requested", result)
            self.assertEqual(launch.call_count, 10)
            browser.assert_not_called()
            self.assertTrue(all(not call.kwargs.get("shell", False) for call in launch.call_args_list))

    def test_google_and_claude_websites_require_explicit_website_request(self):
        with patch("ultron_apps.subprocess.Popen") as launch, patch("jarvis_brain.webbrowser.open") as browser:
            self.assertIn("website", self.brain.quick_command("open Google website"))
            self.assertIn("website", self.brain.quick_command("open Claude website"))
            self.assertEqual(browser.call_count, 2)
            launch.assert_not_called()

    def test_unknown_or_injected_names_never_launch_a_shell_or_guess_an_app(self):
        with patch("ultron_apps.subprocess.Popen") as launch:
            for name in ("notepadd", "notepad & calc", "calculator; whoami", "cmd /c calc", "C:/evil.exe"):
                self.assertFalse(self.catalog.launch(name))
            message = self.brain.quick_command("open missing app")
            self.assertIn("couldn't find", message)
            launch.assert_not_called()
        self.assertIn("Notepad", self.catalog.suggestions("notepadd"))

    def test_ambiguous_prefix_requires_full_name(self):
        self.catalog._add("Visual Studio Installer", "VSInstaller", "app_id", 0)
        with self.assertRaisesRegex(ValueError, "Several apps"):
            self.catalog.resolve("visual studio")

    def test_alias_is_persisted_and_cannot_hijack_another_app_name(self):
        self.catalog.save_alias("work browser", "Brave")
        self.assertEqual(self.catalog.resolve("work browser")["name"], "Brave")
        restored = Config(self.cfg.path)
        self.assertEqual(restored.get("apps", "aliases")["work browser"], "Brave")
        with self.assertRaises(ValueError):
            self.catalog.save_alias("Camera", "Brave")
        self.catalog.remove_alias("work browser")
        self.assertIsNone(self.catalog.resolve("work browser"))

    def test_custom_app_path_is_a_file_not_an_arbitrary_command(self):
        executable = self.root / "portable editor.exe"
        executable.write_bytes(b"test file; never executed")
        with patch.object(self.catalog, "refresh"):
            self.catalog.save_custom("Portable Editor", str(executable))
        self.assertEqual(self.cfg.get("apps", "custom")["Portable Editor"], str(executable.resolve()))
        for path in (str(executable) + " --run-command", "https://example.com/editor.exe", "relative.exe", str(self.root)):
            with self.assertRaises(ValueError):
                self.catalog.validate_path(path)

    def test_routines_accept_discovered_apps_and_aliases(self):
        self.catalog.save_alias("my browser", "Brave")
        self.brain.personal.save_routine("work", "app:my browser\napp:Claude", self.catalog.can_launch)
        self.assertEqual(len(self.brain.personal.snapshot()["routines"][0]["steps"]), 2)

    def test_start_app_discovery_reads_metadata_without_launching_apps(self):
        result = Mock(stdout=json.dumps([{"name": "Codex", "target": "OpenAI.Codex_Test!App", "kind": "app_id"}]))
        with patch("ultron_apps.subprocess.run", return_value=result) as run:
            self.catalog._discover_windows()
        self.assertIn("Get-StartApps", run.call_args.args[0][-1])
        self.assertIn("Get-AppxPackage", run.call_args.args[0][-1])
        self.assertFalse(run.call_args.kwargs.get("shell", False))

    def test_failed_launch_is_reported_instead_of_claimed_success(self):
        with patch("ultron_apps.subprocess.Popen", side_effect=OSError("launch denied")):
            done = Mock()
            reply = self.brain.handle("open Brave", on_start=lambda: None, on_token=lambda _: None, on_done=done)
        self.assertIn("launch denied", reply)
        self.assertNotIn("Launch requested", reply)

    def test_camera_releases_the_gesture_webcam_before_launch(self):
        from ultron import UltronCore
        core = UltronCore.__new__(UltronCore)
        thread = Mock()
        thread.is_alive.return_value = False
        core.gesture_thread = thread
        core.stop_gestures, core.log, core.push_settings = Mock(), Mock(), Mock()
        core.cfg = self.cfg
        core._before_app_launch("Camera")
        core.stop_gestures.assert_called_once()
        thread.join.assert_called_once_with(timeout=4)
        self.assertFalse(self.cfg.get("gestures", "enabled"))


if __name__ == "__main__":
    unittest.main()
