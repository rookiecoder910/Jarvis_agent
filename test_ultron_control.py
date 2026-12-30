"""Exercise the real request router and Windows session protocol without desktop input."""
import os
from pathlib import Path
import subprocess
import threading
import unittest
from unittest.mock import Mock, patch

import ultron_control as control
import ultron_freefall as engine
import ultron_policy
from test_ultron_engine import Base


@unittest.skipUnless(os.name == "nt", "Windows desktop")
class ComputerControl(Base):
    def setUp(self):
        super().setUp()
        self.policy = ultron_policy.install(self.cfg)
        self.policy.set_access("advanced")
        self.states = ["consent", "running", "done"]
        self.status = 0
        self.tokens = []
        for target, kw in [
            ("ultron_editors.new_document", {"side_effect": self._new_doc}),
            ("ultron_freefall._process", {"new": None}),
            ("ultron_freefall.Path.is_file", {"return_value": True}),
            ("ultron_freefall._channel", {"side_effect": OSError}),
            ("ultron_freefall.subprocess.Popen", {"side_effect": self.fake_process}),
        ]:
            p = patch(target, **kw)
            self.start = p.start()
            self.addCleanup(p.stop)

    def fake_process(self, argv, **kwargs):
        import mmap
        token = kwargs["env"]["ULTRON_CONTROL_V1"]
        page = mmap.mmap(-1, 64, tagname="Local\\UltronControl_" + token)
        self.addCleanup(page.close)
        self.page = page
        states = iter(self.states)
        def poll():
            state = next(states, None)
            if state is None:
                return self.status
            page[16:48] = state.encode().ljust(32, b"\0")
            return None
        return Mock(poll=poll, returncode=self.status)

    def ask(self, text):
        self.brain.cancel()
        return self.brain.handle(text, on_start=Mock(), on_token=self.tokens.append, on_done=Mock())

    def test_bar_preview_is_local_and_never_live(self):
        self.states = ["running", "done"]
        reply = self.ask("Freefall dry run click Save")
        self.assertIn("No mouse or keyboard input", reply)
        argv = self.start.call_args.args[0]
        self.assertIn("--dry-run", argv)
        self.assertNotIn("--live", argv)
        self.assertIn("ollama:qwen3.5:4b", argv)
        self.assertEqual(self.start.call_args.kwargs["creationflags"], subprocess.CREATE_NO_WINDOW)

    def test_live_bar_uses_ollama_and_dialogs(self):
        self.ask("Freefall live scroll down")
        argv = self.start.call_args.args[0]
        self.assertIn("ollama:qwen3.5:4b", argv)
        self.assertEqual(argv[argv.index("--decider") + 1], "local")
        self.assertEqual(self.start.call_args.kwargs["env"]["ULTRON_DIALOGS_V1"], "1")
        self.assertEqual(self.start.call_args.kwargs["creationflags"], subprocess.CREATE_NO_WINDOW)

    def test_entire_goal_in_one_session_no_partial_launch(self):
        for text in ("Open Canva and create five slides about AI", "In Figma, select the top layer",
                     "Fill this form with the sample data", "Open Krita, draw a circle and resize it",
                     "Click the blue button", "Close the popup on this page"):
            self.start.reset_mock()
            self.tokens.clear()
            reply = self.ask("Altron, " + text)
            self.assertIn("reported completion", reply, text)
            self.assertIn("Review the Ultron control dialog", self.tokens[0])
            self.start.assert_called_once()
            argv = self.start.call_args.args[0]
            self.assertIn("--text=" + text, argv)
            self.assertTrue({"--live", "--ultron-session"}.issubset(argv))
            self.assertFalse({"--yes-live", "--no-confirm", "--no-tap"}.intersection(argv))
            self.assertFalse(self.start.call_args.kwargs["shell"])
            self.assertEqual(self.last()["intent"], "desktop_control")
            self.assertNotIn("verified", [s["status"] for s in self.last()["steps"]])
        self.llm.chat_stream.assert_not_called()
        self.actions.app.assert_not_called()

    def test_explicit_control_beats_shortcut(self):
        self.ask("Use my computer to open Notepad and type hello")
        self.assertIn("--text=open Notepad and type hello", self.start.call_args.args[0])
        self.assertFalse(self.docs)

    def test_native_and_questions(self):
        self.actions.apps.resolve.return_value = None
        self.assertIn("verified", self.ask("Open Notepad and write a paragraph about AI"))
        self.start.assert_not_called()
        for question in ("How do I click this button?", "What is on my screen?",
                         "Explain how to create a design in Canva", "Do not click Save",
                         "Write a story in Hindi", "open Brave and search GitHub for pandas",
                         "On my screen, how do I click Save?", "freefall dry run scroll on this page"):
            self.assertIsNone(control.instruction(question, self.brain), question)

    def test_access_denial_does_not_fall_through(self):
        self.policy.set_access("control")
        self.assertIn("Advanced", self.ask("Open Canva and create a poster"))
        self.assertEqual(self.last()["status"], "failed")
        self.start.assert_not_called()
        self.actions.app.assert_not_called()
        self.llm.chat_stream.assert_not_called()

    def test_stop_during_consent_revokes_session(self):
        self.tokens = Mock()
        self.tokens.append.side_effect = lambda _: self.brain.cancel()
        self.ask("click the menu")
        self.assertEqual(self.page[8], 1)
        self.assertEqual(self.last()["status"], "cancelled")

    def test_access_revocation_while_prompt_open(self):
        self.tokens = Mock()
        self.tokens.append.side_effect = lambda _: self.policy.set_access("read")
        self.ask("open the photo editor and resize the image")
        self.assertEqual(self.page[8], 1)
        self.assertEqual(self.last()["status"], "cancelled")

    def test_session_grant_is_volatile_and_scoped(self):
        self.assertIsNone(self.policy.control_grant())
        self.policy.grant_control("Local")
        grant = self.policy.control_grant()
        self.assertIsNotNone(grant)
        self.assertIsNone(ultron_policy.Policy(self.cfg).control_grant())
        self.policy.set_mode("offline")
        self.assertIsNone(self.policy.control_grant())
        self.policy.grant_control("Local")
        self.assertIsNot(self.policy.control_grant(), grant)
        self.policy.set_privacy(True)
        self.assertIsNone(self.policy.control_grant())
        with self.assertRaises(ultron_policy.Denied):
            self.policy.grant_control("Local")
        self.policy.set_privacy(False)
        self.policy.set_access("control")
        with self.assertRaises(ultron_policy.Denied):
            self.policy.grant_control("Local")

    def test_reselecting_current_settings_keeps_same_grant(self):
        self.policy.set_mode("online")
        self.policy.grant_control("Local")
        grant = self.policy.control_grant()
        self.policy.set_access("advanced")
        self.policy.set_mode("online")
        self.policy.set_privacy(False)
        self.policy.grant_control("Local")
        self.assertIs(self.policy.control_grant(), grant)
        self.ask("Freefall live scroll down")
        self.assertEqual(self.page[9], 1)
        self.assertFalse(self.tokens[:-1])

    def test_multiple_requests_one_grant_no_action_approval_flags(self):
        self.policy.grant_control("Local")
        for ask in ("Scroll down", "Move the pointer on this page"):
            self.ask(ask)
            self.assertEqual(self.page[9], 1)
            self.assertFalse({"--yes-live", "--no-confirm", "--no-tap"}.intersection(self.start.call_args.args[0]))
        self.assertNotIn("Review the Ultron control dialog", "".join(self.tokens))
        self.policy.revoke_control()
        self.ask("Scroll up")
        self.assertEqual(self.page[9], 2)
        self.assertIn("Review the Ultron control dialog", "".join(self.tokens))

    def test_scope_mismatch_forces_prompt(self):
        self.policy.grant_control("Google")
        self.ask("Scroll down")
        self.assertEqual(self.page[9], 2)

    def test_session_keyboard_only_for_literal_blank_notepad(self):
        import ultron_session_input as routine
        self.policy.grant_control("Local")
        for ask in ("Send email to Bob", "type secret", "open Word and type hello",
                    "open Notepad and write a paragraph about AI", "press Enter", "type a\nb in Notepad"):
            self.assertIsNone(routine.literal(ask))
        with patch.object(routine, "_type", return_value=True) as keyboard:
            self.assertIn("verified", self.ask("Open Notepad and type Hello from Ultron"))
            self.assertEqual(keyboard.call_args.args[1], "Hello from Ultron")
            self.start.assert_not_called()
            self.llm.chat_stream.assert_not_called()
            self.policy.revoke_control()
            from ultron_task import Cancelled
            with self.assertRaises(Cancelled):
                keyboard.call_args.args[2]()

    def test_keyboard_failure_never_replays(self):
        self.policy.grant_control("Local")
        with patch("ultron_session_input._type", return_value=False) as keyboard:
            self.assertIn("couldn't verify", self.ask("open Notepad and type hello"))
            self.assertEqual(keyboard.call_count, 1)
            self.start.assert_not_called()
            self.assertEqual(self.last()["status"], "failed")

    def test_exit_code_is_not_evidence_of_completion(self):
        for state, status in [("asked", "needs_input"), ("max_turns", "failed"),
                              ("declined", "cancelled"), ("stopped", "cancelled"),
                              ("unverified", "failed"), ("running", "failed"), ("", "failed")]:
            self.states = [state]
            self.assertNotIn("reported completion", self.ask("Scroll down"))
            self.assertEqual(self.last()["status"], status, state)
        self.status, self.states = 1, ["done"]
        self.assertNotIn("reported completion", self.ask("scroll up"))

    def test_dry_run_does_not_attach(self):
        with patch.dict(os.environ, {"ULTRON_CONTROL_V1": "old"}):
            self.start.side_effect = None
            engine.launch("click the menu")
            self.assertNotIn("--ultron-session", self.start.call_args.args[0])
            self.assertNotIn("ULTRON_CONTROL_V1", self.start.call_args.kwargs["env"])

    def test_managed_launch_failure_does_not_retry(self):
        self.start.side_effect = OSError("unavailable")
        self.assertIn("could not start", self.ask("Click the menu"))
        self.assertEqual(self.last()["status"], "failed")
        self.start.assert_called_once()
        self.llm.chat_stream.assert_not_called()


PYTHON = Path(r"D:\freefall\.venv\Scripts\python.exe")


@unittest.skipUnless(os.name == "nt" and PYTHON.is_file(), "Windows executor environment")
class Channel(unittest.TestCase):
    def test_real_child_observes_stop_without_live_control(self):
        session = control.Session(threading.Event())
        self.addCleanup(session.close)
        script = """
from freefall.cli import build_parser
from freefall.ultron_session import Session
from freefall.safety import KillSwitch
import time
args = build_parser().parse_args(['run', '--text=hello', '--ultron-session', '--live'])
assert args.ultron_session and args.live and not (args.no_confirm or args.no_tap or args.yes_live)
child = Session()
assert child.valid()
assert child.session_consent()
switch = KillSwitch()
child.watch(lambda: switch.trigger('test stop'))
child.report('running')
until = time.monotonic() + 3
while not switch.stopped and time.monotonic() < until:
    time.sleep(.01)
assert switch.stopped and not child.valid()
child.report('stopped')
child.close()
"""
        import time
        with subprocess.Popen([str(PYTHON), "-I", "-c", script],
                              env=dict(os.environ, ULTRON_CONTROL_V1=session.token)) as proc:
            until = time.monotonic() + 8
            while session.state() != "running" and time.monotonic() < until and proc.poll() is None:
                session.renew()
                if session.state() == "consent":
                    session.page[9] = 1
                time.sleep(.02)
            self.assertEqual(session.state(), "running")
            session.page[8] = 1
            self.assertEqual(proc.wait(timeout=6), 0)
            self.assertEqual(session.state(), "stopped")
