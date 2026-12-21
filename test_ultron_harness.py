from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ultron_harness import Harness


class Config:
    def __init__(self):
        self.values = {}
    def get(self, group, key, default=None):
        return self.values.get((group, key), default)
    def set(self, group, key, value):
        self.values[group, key] = value


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.bridge = Harness(Config())

    def test_task_is_one_argument_and_asks_permissions(self):
        task = 'inspect this; $(whoami) & "quoted" --mode full'
        with patch.object(self.bridge, "run", return_value='{"id":"one"}') as run:
            result = self.bridge.action("new", {"task": task, "engine": "codex"})
        self.assertTrue(result["ok"])
        args = run.call_args.args
        self.assertEqual(args[-2:], ("--", task))
        self.assertEqual(args[args.index("--mode") + 1], "ask")

    def test_no_elevated_mode_or_arbitrary_engine(self):
        with patch.object(self.bridge, "run") as run:
            for payload in ({"mode": "full", "task": "x"}, {"engine": "cmd.exe", "task": "x"}):
                self.assertFalse(self.bridge.action("new", payload)["ok"])
            run.assert_not_called()

    def test_no_option_injection_or_forced_close(self):
        with patch.object(self.bridge, "run", return_value='{"ok":true}') as run:
            self.assertFalse(self.bridge.action("close", {"session": "--now"})["ok"])
            self.assertTrue(self.bridge.action("close", {"session": "my task"})["ok"])
            run.assert_called_once_with("close", "my task", "--json")

    def test_folder_must_exist_and_be_absolute(self):
        self.assertFalse(self.bridge.action("project", {"project": "."})["ok"])
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(self.bridge.action("project", {"project": folder})["ok"])
            self.assertEqual(Path(self.bridge.project), Path(folder).resolve())

    def test_voice_and_unknown_commands_never_fall_through(self):
        with patch.object(self.bridge, "action", return_value={"ok": True, "text": "receipt"}) as action:
            self.assertEqual(self.bridge.command("harness ask Claude to review my code"), "receipt")
            action.assert_called_once_with("new", {"engine": "claude", "mode": "ask", "task": "review my code"})
        self.assertIsNone(self.bridge.command("open calculator"))
        self.assertIn("Use Harness", self.bridge.command("harness delete everything"))

    def test_upstream_refusal_is_visible(self):
        with patch.object(self.bridge, "run", side_effect=ValueError("SIGNED_OUT: harness login")):
            self.assertIn("SIGNED_OUT", self.bridge.command("harness task codex: inspect"))

    def test_session_answer_and_permission_state_are_readable(self):
        with patch.object(self.bridge, "run", return_value='{"state":"needs-input","answer":"Trust this folder?","needsPerson":true}'):
            result = self.bridge.action("show", {"session": "one"})
        self.assertIn("Answer: Trust this folder?", result["text"])
        self.assertIn("Open the Harness terminal", result["text"])
        with patch.object(self.bridge, "run", return_value='{"ok":false,"error":"NOT_IDLE"}'):
            self.assertFalse(self.bridge.action("close", {"session": "one"})["ok"])

    def test_duplicate_concurrent_launch_is_refused(self):
        self.bridge.lock.acquire()
        try:
            self.assertFalse(self.bridge.action("new", {"task": "one"})["ok"])
        finally:
            self.bridge.lock.release()


if __name__ == "__main__":
    unittest.main()
