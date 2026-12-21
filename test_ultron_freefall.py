import unittest
from unittest.mock import MagicMock, patch
import ultron_freefall as f

class BridgeTests(unittest.TestCase):
    def setUp(self):
        f._process = None
    def test_parser_and_gate(self):
        with patch.object(f, "launch") as launch:
            self.assertIsNone(f.handle_request("hello"))
            self.assertIn("disabled", f.handle_request("freefall live open app", False))
            self.assertIn("disabled", f.handle_request("freefall live open app"))
            launch.assert_not_called()
            f.handle_request("freefall dry run open app", True)
            launch.assert_called_once_with("open app", live=False)
            launch.reset_mock()
            f.handle_request("FrEeFaLl LiVe open app", True)
            launch.assert_called_once_with("open app", live=True)
    def test_launch_args_and_singleton(self):
        proc = MagicMock()
        proc.poll.return_value = None
        with patch.object(f.Path, "is_file", return_value=True), patch.object(f.subprocess, "Popen", return_value=proc) as popen:
            self.assertIn("dry-run", f.launch("hello"))
            args, kw = popen.call_args
            self.assertEqual(args[0][-2:], ["run", "--text=hello"])
            self.assertFalse(kw["shell"])
            self.assertEqual(kw["creationflags"], f.subprocess.CREATE_NEW_CONSOLE)
            self.assertIn("already running", f.launch("again", True))
            popen.assert_called_once()
    def test_live_keeps_prompts(self):
        with patch.object(f.Path, "is_file", return_value=True), patch.object(f.subprocess, "Popen") as popen:
            f.launch("--yes-live", True)
            args = popen.call_args.args[0]
            self.assertIn("--live", args)
            self.assertIn("--text=--yes-live", args)
            for flag in ("--yes-live", "--no-confirm", "--no-tap"):
                self.assertNotIn(flag, args)
    def test_local_desktop_keeps_consent_and_limits_provider_to_child(self):
        with patch.object(f.Path, "is_file", return_value=True), patch.object(
                f.subprocess, "Popen") as start, patch.dict(f.os.environ, {"FREEFALL_OLLAMA_BASE_URL": "original"}):
            reply = f.launch("open Notepad and type hello", live=True, local_desktop=True)
            self.assertIn("Type live", reply)
            self.assertEqual(start.call_args.args[0][1:], ["run", "--text=open Notepad and type hello",
                                                           "--provider", "ollama:qwen3.5:4b", "--live"])
            env = start.call_args.kwargs["env"]
            self.assertEqual(env["FREEFALL_OLLAMA_BASE_URL"], "http://127.0.0.1:11434/v1")
            self.assertIn(f._HALO_ENV, env)
            self.assertEqual(env[f._TYPING_ENV], "native")
            self.assertEqual(f.os.environ["FREEFALL_OLLAMA_BASE_URL"], "original")

    def test_blank_notepad_guard_is_scoped_to_live_child(self):
        with patch.object(f.Path, "is_file", return_value=True), patch.object(
                f.subprocess, "Popen") as start, patch.dict(f.os.environ, {f._TYPING_ENV: "original"}):
            f.launch("type Hello in the blank Notepad editor", live=True, local_desktop=True)
            self.assertEqual(start.call_args.kwargs["env"][f._TYPING_ENV], "blank-notepad")
            self.assertEqual(f.os.environ[f._TYPING_ENV], "original")
            self.assertNotIn("--yes-live", start.call_args.args[0])
            self.assertNotIn("--no-confirm", start.call_args.args[0])

    def test_invalid_and_missing_launcher(self):
        with patch.object(f.Path, "is_file", return_value=False), patch.object(f.subprocess, "Popen") as popen:
            self.assertIn("non-empty", f.launch(""))
            self.assertIn("not found", f.launch("hello"))
            popen.assert_not_called()

class BrainRouteTests(unittest.TestCase):
    def test_enabled_and_disabled(self):
        from jarvis_brain import Brain
        from types import SimpleNamespace
        cfg = MagicMock()
        cfg.title = "Jarvis"
        cfg.get.return_value = {"allow_actions": False}
        harness = MagicMock()
        harness.command.return_value = None
        brain = SimpleNamespace(cfg=cfg, harness=harness)
        with patch.object(f, "launch", return_value="started") as launch:
            self.assertIn("disabled", Brain.quick_command(brain, "freefall live open app"))
            launch.assert_not_called()
            cfg.get.return_value = {"allow_actions": True}
            self.assertEqual("started", Brain.quick_command(brain, "Jarvis freefall live open app"))
            launch.assert_called_once_with("open app", live=True)
@unittest.skipUnless(f.os.name == "nt", "Windows shared memory")
class HaloBridgeTests(unittest.TestCase):
    def setUp(self):
        self.saved = f._process
        f._process = None

    def tearDown(self):
        f._process = self.saved

    def test_live_only_and_unique(self):
        with patch.object(f.Path, "is_file", return_value=True), patch.object(
            f.subprocess, "Popen"
        ) as start, patch.dict(f.os.environ, {f._HALO_ENV: "stale"}):
            start.return_value.poll.return_value = 0
            f.launch("test")
            self.assertNotIn(f._HALO_ENV, start.call_args.kwargs["env"])
            self.assertNotIn(f._TYPING_ENV, start.call_args.kwargs["env"])
            tokens = set()
            for _ in range(2):
                f.launch("test", live=True)
                self.assertEqual(start.call_args.args[0][1:], ["run", "--text=test", "--live"])
                token = start.call_args.kwargs["env"][f._HALO_ENV]
                self.assertRegex(token, "^[0-9a-f]{48}$")
                tokens.add(token)
            self.assertEqual(len(tokens), 2)
            self.assertEqual(f.os.environ[f._HALO_ENV], "stale")

    def test_channel_failure_keeps_live_prompts(self):
        with patch.object(f, "_channel", side_effect=OSError), patch.object(
            f.Path, "is_file", return_value=True
        ), patch.object(f.subprocess, "Popen") as start:
            self.assertIn("authorize", f.launch("test", live=True))
            self.assertNotIn(f._HALO_ENV, start.call_args.kwargs["env"])
            self.assertEqual(start.call_args.args[0][1:], ["run", "--text=test", "--live"])

    def test_invalid_stale_and_torn_frames_are_ignored(self):
        with patch("ultron_pointer.halo.show") as show:
            for age, delta, x in [(500_000_000, 0, 1), (0, 1, 1), (0, 0, 999999)]:
                page, _ = f._channel()
                stamp = f.time.perf_counter_ns() - age
                page[:] = f._FRAME.pack(stamp, x, 30, 0, stamp + delta)
                f._watch(MagicMock(), page)
                self.assertTrue(page.closed)
            show.assert_not_called()

    @unittest.skipUnless(f.Path(r"D:\freefall\.venv\Scripts\python.exe").is_file(), "local Freefall venv")
    def test_real_cross_process_mapping_fake_input(self):
        # Exercise the installed source without running CLI, capture, or SendInput.
        script = """
from freefall.act.windows import WindowsBackend, _ultron_channel
from freefall.act.events import OSEvent
backend = WindowsBackend.__new__(WindowsBackend)
backend._virtual_screen = lambda: (-500, 0, 1920, 1080)
backend._dispatch = lambda events: None
backend._halo = _ultron_channel()
assert backend._halo is not None and _ultron_channel() is None
backend.post(OSEvent('mouse_move', -42, 55))
backend.post(OSEvent('mouse_down', -42, 55))
backend.post(OSEvent('mouse_up', -42, 55))
"""
        page, token = f._channel()
        other, _ = f._channel()
        with other, patch("ultron_pointer.halo.show") as show:
            proc = f.subprocess.Popen(
                [r"D:\freefall\.venv\Scripts\python.exe", "-I", "-c", script],
                env={**f.os.environ, f._HALO_ENV: token}, shell=False,
                creationflags=f.subprocess.CREATE_NO_WINDOW)
            f._watch(proc, page)
            self.assertEqual(proc.returncode, 0)
            self.assertTrue(page.closed)
            self.assertEqual(other[:], bytes(f._FRAME.size))
            show.assert_any_call(-42, 55, click=True)
