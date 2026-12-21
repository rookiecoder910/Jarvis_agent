from ultron_freefall import LOCAL_PLANNER
"""Offline checks: no mic/camera capture, model downloads, or desktop actions."""
import json
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from jarvis_brain import APPS, ActionRunner, Brain, OllamaClient
from jarvis_config import Config
from jarvis_mic import record_utterance
from ultron_tasks import PersonalData, duration_seconds


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name) / "personal.sqlite3")
        self.data = PersonalData(self.path)
        self.cfg = Config(str(Path(self.tmp.name) / "config.json"))
        self.actions = Mock()
        self.brain = Brain(self.cfg, self.actions, personal=self.data)

    def test_computer_access_switch_persists_and_stops_desktop_work(self):
        from ultron import Api, UltronCore
        core = UltronCore.__new__(UltronCore)
        core.cfg, core.brain, core.actions = self.cfg, self.brain, self.actions
        core.gesture_thread = Mock(mouse_mode=True)
        core.mouse_on = True
        core.stop, core.msg, core.push_settings = Mock(), Mock(), Mock()
        api = Api(core, Mock())
        self.assertFalse(api.set_computer_access("false")["ok"])
        self.assertEqual(api.set_computer_access(False), {"ok": True, "enabled": False})
        self.assertFalse(Config(self.cfg.path).get("brain", "allow_actions"))
        core.stop.assert_called_once()
        self.assertFalse(core.gesture_thread.mouse_mode)
        self.assertFalse(core.mouse_on)
        for text in ("open Brave", "close Notepad", "freefall live click Save", "type hello",
                     "search for pandas", "screenshot", "run coding mode", "analyze screen",
                     "Notepad kholo aur likho test", "harness ask Codex to launch Notepad"):
            self.assertIn("disabled", self.brain.quick_command(text), text)
        self.assertIsNone(self.brain.quick_command("Explain photosynthesis"))
        self.assertFalse(api.personal_action("launch_app", {"name": "Brave"})["ok"])
        self.assertFalse(api.harness_action("task", {})["ok"])
        core.set_toggle("mouse", True)
        self.assertFalse(core.mouse_on)
        self.actions.app.assert_not_called()
        self.actions.apps.close.assert_not_called()
        self.actions.search.assert_not_called()
        self.assertTrue(api.set_computer_access(True)["enabled"])
        self.assertTrue(Config(self.cfg.path).get("brain", "allow_actions"))
        self.assertIn("Launch requested", self.brain.quick_command("open Notepad"))
        self.actions.app.assert_called_once_with("Notepad")

    def test_failed_access_change_leaves_permission_off(self):
        from ultron import UltronCore
        self.cfg.set("brain", "allow_actions", False)
        core = UltronCore.__new__(UltronCore)
        core.cfg = self.cfg
        with patch.object(self.cfg, "save", side_effect=OSError("disk full")):
            self.assertFalse(core.set_computer_access(True)["ok"])
        self.assertFalse(self.cfg.get("brain", "allow_actions"))

    def test_memory_history_and_deletion_survive_restart(self):
        self.brain.quick_command("remember that my project is Ultron")
        self.data.save_history([{"role": "user", "content": "hello"}])
        restored = Brain(self.cfg, self.actions, personal=PersonalData(self.path))
        self.assertEqual(restored.history[0]["content"], "hello")
        facts = restored.personal.snapshot()["facts"]
        restored.personal.edit_memory(facts[0]["id"], "project folder D:/Jarvis_agent")
        self.assertIn("D:/Jarvis_agent", self.brain.quick_command("list memories"))
        restored.reset()
        self.assertEqual(restored.personal.load_history(), [])
        self.assertEqual(len(restored.personal.snapshot()["facts"]), 1)
        self.assertTrue(restored.personal.forget(facts[0]["id"]))
        self.assertEqual(PersonalData(self.path).snapshot()["facts"], [])

    def test_older_topic_recalled_after_restart_and_cleared(self):
        self.brain._remember_turn("Our Marigold project", "The codename is Copper Finch.")
        for n in range(30):
            self.brain._remember_turn(f"Other question {n}", "Unrelated answer")
        restored = Brain(self.cfg, self.actions, personal=PersonalData(self.path))
        self.assertEqual(len(restored.history), 62)
        prompt = restored.model_history("What did we call Marigold?")
        self.assertIn("Copper Finch", prompt[1]["content"])
        self.assertEqual(prompt[-2]["content"], "Other question 29")
        self.assertNotIn("Copper Finch", str(restored.model_history("Explain baseball")))
        with patch.object(restored, "cloud", return_value=True):
            self.assertNotIn("Copper Finch", str(restored.model_history("Marigold")))
        restored.reset()
        self.assertEqual(Brain(self.cfg, self.actions, personal=self.data).model_history("Marigold"), [])

    def test_history_window_rolls_over_and_respects_zero(self):
        self.data.save_history([{"role": role, "content": str(n)} for n in range(200)
                                for role in ("user", "assistant")])
        brain = Brain(self.cfg, self.actions, personal=self.data)
        brain._remember_turn("next", "answer")
        self.assertEqual(len(brain.history), 400)
        self.assertEqual(brain.history[0]["content"], "1")
        self.assertEqual(self.data.load_history(), brain.history)
        self.cfg.set("brain", "history_turns", 0)
        self.assertEqual(brain.model_history("next"), [])

    @patch("ultron_freefall.launch")
    def test_desktop_commands_are_explicit_and_gated(self, launch):
        launch.return_value = "Awaiting consent"
        for request, task in [
            ("Ultron, use my computer to open Brave and search GitHub", "open Brave and search GitHub"),
            ("Click the blue button", "Click the blue button"),
            ("Move the cursor to the title", "Move the cursor to the title"),
        ]:
            self.assertEqual(self.brain.quick_command(request), "Awaiting consent")
            launch.assert_called_once_with(task, live=True, planner=LOCAL_PLANNER)   # local model unless Online with a cloud brain
            launch.reset_mock()
        self.assertIsNone(self.brain.quick_command("How do I click a button?"))
        self.assertIsNone(self.brain.quick_command("type Hello", original=False))
        self.cfg.set("brain", "allow_actions", False)
        self.assertIn("disabled", self.brain.quick_command("type Hello"))
        launch.assert_not_called()

    @patch("ultron_dictation.write", return_value=True)
    @patch("ultron_freefall.launch")
    def test_notepad_spoken_dictation_and_followup(self, launch, write):
        def send(text):
            self.brain.cancel()
            return self.brain.handle(text, on_start=Mock(), on_token=Mock(), on_done=Mock())
        self.brain.llm = Mock()
        words = "probabilistic token prediction, same AI model, same quotient, but different"
        for request in [
            "Ultron, I want you to open the Notepad for me and when you open Notepad, write " + words,
            "Open Notepad for me and type " + words,
            "Could you open Notepad, and then write " + words,
            "Write in Notepad: " + words,
            "Altron, नोटपैड खोल के लिखो " + words,
            "Ultron Notepad khol ke likho " + words,
        ]:
            self.assertIn("verified", send(request))
            self.assertEqual(write.call_args.args[:2], ("Notepad", words))
        self.assertIn("Launch requested", send("Can you open Notepad for me?"))
        self.assertIn("verified", send("Can you write " + words + "?"))
        self.assertEqual(write.call_args.args[:2], ("Notepad", words + "?"))
        self.assertIn("What exact text", send("Open Notepad and type something"))
        self.assertIn("verified", send("Hello from Ultron"))
        self.assertEqual(write.call_args.args[:2], ("Notepad", "Hello from Ultron"))
        self.assertEqual(write.call_count, 8)
        self.brain.llm.chat_stream.assert_not_called()
        launch.assert_not_called()

    @patch("ultron_dictation.write", side_effect=ValueError("No safe target"))
    @patch("ultron_freefall.launch")
    def test_notepad_does_not_act_on_explanations_or_unsafe_target(self, launch, write):
        quick = self.brain.quick_command
        self.assertIsNone(quick("Can you write a poem?"))
        self.assertIsNone(quick("Why does open Notepad and type hello fail?"))
        self.assertIn("What exact text", quick("Open Notepad and write"))
        self.assertIn("cancelled", quick("cancel"))
        self.assertIsNone(quick("Hello"))
        write.assert_not_called()
        self.assertEqual(quick("Open Notepad and type hello"), "No safe target")
        self.cfg.set("brain", "allow_actions", False)
        self.assertIn("disabled", quick("Open Notepad and type hello"))
        self.assertEqual(write.call_count, 1)
        launch.assert_not_called()

    @patch("ultron_dictation.write", return_value=False)
    def test_office_speech_and_unverified_outcome(self, write):
        for app, request in [("Word", "वर्ड खोलो और लिखो नमस्ते"),
                             ("PowerPoint", "open PowerPoint and write नमस्ते"),
                             ("Excel", "Excel kholo aur likho नमस्ते")]:
            self.assertIn("couldn't verify", self.brain.quick_command(request))
            self.assertEqual(write.call_args.args[:2], (app, "नमस्ते"))

    def test_office_only_writes_new_documents(self):
        from ultron_dictation import office_draft
        factory = Mock()
        app = factory.return_value
        doc = app.Documents.Add.return_value
        doc.Content.Text = "demo\r"
        self.assertTrue(office_draft("Word", "demo", threading.Event(), factory))
        doc.Range.return_value.InsertBefore.assert_called_once_with("demo")
        cell = app.Workbooks.Add.return_value.Worksheets.return_value.Range.return_value
        cell.HasFormula = False
        self.assertTrue(office_draft("Excel", "=1+1", threading.Event(), factory))
        self.assertEqual(cell.NumberFormat, "@")
        self.assertEqual(cell.Value2, "=1+1")
        deck = app.Presentations.Add.return_value
        deck.PageSetup.SlideWidth = 800
        self.assertTrue(office_draft("PowerPoint", "demo", threading.Event(), factory))
        deck.Slides.Add.assert_called_once_with(1, 12)
        app.ActiveDocument.Save.assert_not_called()

    def test_durations_reminders_restore_fire_once_and_cancel(self):
        self.assertEqual(duration_seconds("1 hour and 20 minutes"), 4800)
        for invalid in ("0 seconds", "-2 minutes", "1 month", "2 minutes then delete files", "9999999999 days"):
            with self.assertRaises(ValueError):
                duration_seconds(invalid)
        with patch("ultron_tasks.time.time", return_value=100):
            self.brain.quick_command("remind me in 20 minutes to stretch")
            cancelled = self.data.remind("1 second", "cancel me")
        self.data.cancel_reminder(cancelled)
        due = []
        restored = PersonalData(self.path)
        with patch("ultron_tasks.time.time", return_value=1400):
            self.assertTrue(restored.fire_due(due.append))
            self.assertFalse(restored.fire_due(due.append))
        self.assertEqual([r["text"] for r in due], ["stretch"])
        self.assertEqual(restored.snapshot()["reminders"], [])

    def test_routines_validate_all_steps_before_save_and_stop_on_failure(self):
        self.data.save_routine("coding mode", "app:vs code\nopen:https://github.com\ntimer:25 minutes", APPS)
        for bad in ("shell:del *", "open:file:///C:/secret", "app:notepad & calc", "timer:forever"):
            with self.assertRaises(ValueError):
                self.data.save_routine("coding mode", "app:notepad\n" + bad, APPS)
        self.assertIn("3 steps", self.brain.quick_command("run coding mode"))
        self.actions.app.assert_called_once_with("vs code")
        self.actions.open_url.assert_called_once_with("https://github.com")
        self.assertEqual(len(self.data.snapshot()["reminders"]), 1)
        self.actions.app.side_effect = OSError("missing app")
        self.assertIn("step 1", self.brain.quick_command("run coding mode"))
        self.assertEqual(len(self.data.snapshot()["reminders"]), 1)

    def test_immediate_quiet_speech_is_not_discarded(self):
        class Hub:
            sr = 16000
            chunk = 400
            stopped = False
            noise_floor = 0.0001
            def subscribe(self, **kwargs):
                q = queue.Queue()
                for level in [0.002] * 20 + [0.0] * 40:
                    q.put(np.full((self.chunk, 1), level, dtype=np.float32))
                return q
            def unsubscribe(self, q):
                self.unsubscribed = True
        hub = Hub()
        audio = record_utterance(hub)
        self.assertIsNotNone(audio)
        self.assertAlmostEqual(float(audio[0]), 0.002, places=5)
        self.assertTrue(hub.unsubscribed)
        cancel = threading.Event()
        cancel.set()
        self.assertIsNone(record_utterance(hub, cancel=cancel))

    def test_background_noise_does_not_start_or_prolong_a_recording(self):
        rng = np.random.default_rng(7)
        def chunk(level):
            return np.full((400, 1), level, dtype=np.float32)
        noise = lambda n: [chunk(float(v)) for v in rng.uniform(0.0003, 0.0011, n)]
        class Hub:
            sr, chunk, noise_floor = 16000, 400, 0.0006
            def __init__(self, chunks):
                self.q = queue.Queue()
                for c in chunks:
                    self.q.put(c)
            stopped = property(lambda self: self.q.empty())
            def subscribe(self, **kwargs):
                return self.q
            def unsubscribe(self, q):
                pass
        # Lone spikes above the start level, inside steady hiss, are not speech.
        spiky = noise(200)
        for i in range(10, 200, 25):
            spiky[i] = chunk(0.004)
        self.assertIsNone(record_utterance(Hub(spiky), start_timeout=60))
        # Real speech is captured and ends at the following hiss, not at max_seconds.
        audio = record_utterance(Hub(noise(40) + [chunk(0.02)] * 40 + noise(120)), start_timeout=60, silence_seconds=0.5)
        self.assertIsNotNone(audio)
        self.assertLess(len(audio) / 16000, 2.5)

    def test_document_and_multi_step_requests_are_not_browser_searches(self):
        for text in ("Search my documents for the maintenance window and tell me when it is.",
                     "find me a pasta recipe and open it",
                     "look up the Python release notes and summarize them"):
            self.assertIsNone(self.brain.quick_command(text), text)
        self.actions.search.assert_not_called()
        self.assertEqual(self.brain.quick_command("search lofi beats"), "Searching for lofi beats.")
        self.actions.search.assert_called_once_with("lofi beats")

    def test_history_sent_to_the_model_is_bounded(self):
        self.brain.history = []
        for i in range(12):
            self.brain.history += [{"role": "user", "content": f"question {i}"},
                                   {"role": "assistant", "content": "x" * 3000}]
        recent = self.brain.recent_history()
        self.assertEqual(recent[0]["role"], "user")
        self.assertEqual(recent[-1]["role"], "assistant")
        self.assertLessEqual(sum(len(m["content"]) for m in recent), 4000)
        self.assertEqual(len(self.brain.history[-1]["content"]), 3000)

    def test_follow_up_search_names_its_subject(self):
        llm = self.brain.llm = Mock()
        llm.is_up.return_value = True
        llm.chat_stream.return_value = "search for Mount Kilimanjaro."
        self.brain.history = [{"role": "user", "content": "What is the tallest mountain in Africa?"},
                              {"role": "assistant", "content": "Mount Kilimanjaro."}]
        done = Mock()
        self.brain.handle("search for it", on_start=lambda: None, on_token=lambda _: None, on_done=done)
        self.actions.search.assert_called_once_with("Mount Kilimanjaro")
        self.assertEqual(self.brain.history[-2]["content"], "search for it")
        # nothing to refer back to, or no referring word: the text is left alone and no model call is made
        llm.chat_stream.reset_mock()
        self.assertEqual(self.brain.standalone("search for lofi beats"), "search for lofi beats")
        self.brain.history = []
        self.assertEqual(self.brain.standalone("search for it"), "search for it")
        llm.chat_stream.assert_not_called()

    def test_stalled_stream_times_out(self):
        hub = Mock(sr=16000, chunk=400, stopped=False, noise_floor=0.0001)
        hub.subscribe.return_value = queue.Queue()
        start = time.monotonic()
        self.assertIsNone(record_utterance(hub, start_timeout=0.01, max_seconds=0.01))
        self.assertLess(time.monotonic() - start, 1.5)

    def test_screen_capability_check_payload_and_no_actions_or_image_history(self):
        llm = self.brain.llm = Mock()
        llm.resolve_model.return_value = "vision-model"
        llm.host = "http://localhost:11434"
        self.actions.screen_image.return_value = "base64-png"
        def emit(messages, callback, cancel, model_override=None):
            self.assertEqual(messages[-1]["images"], ["base64-png"])
            self.assertEqual(model_override, "vision-model")
            callback("This is an error. <<app: notepad>>")
        llm.chat_stream.side_effect = emit
        response = Mock()
        response.json.return_value = {"capabilities": ["vision"]}
        with patch("jarvis_brain.requests.post", return_value=response), patch.object(self.brain._cancel, "wait", return_value=False):
            result = self.brain._ask_llm("explain this error", lambda _: None, screen=True)
        self.assertEqual(result, "This is an error.")
        self.actions.run_tag.assert_not_called()
        self.assertNotIn("images", json.dumps(self.data.load_history()))
        self.assertNotIn("base64-png", json.dumps(self.data.load_history()))
        self.actions.screen_image.reset_mock()
        response.json.return_value = {"capabilities": ["completion"]}
        with patch("jarvis_brain.requests.post", return_value=response):
            with self.assertRaisesRegex(ValueError, "cannot read images"):
                self.brain._ask_llm("analyze screen", lambda _: None, screen=True)
        self.actions.screen_image.assert_not_called()

    def test_actual_ollama_request_keeps_images_and_override(self):
        client = OllamaClient(self.cfg)
        response = Mock(ok=True, status_code=200)
        response.iter_lines.return_value = [json.dumps({"message": {"content": "screen"}, "done": True})]
        messages = [{"role": "user", "content": "explain", "images": ["encoded"]}]
        with patch("jarvis_brain.requests.post", return_value=response) as post:
            self.assertEqual(client.chat_stream(messages, lambda _: None, threading.Event(), model_override="vision-model"), "screen")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "vision-model")
        self.assertEqual(post.call_args.kwargs["json"]["messages"], messages)

    def test_invalid_command_reports_error_and_completes(self):
        done = Mock()
        self.brain.handle("set a timer for zero minutes", on_start=lambda: None, on_token=lambda _: None, on_done=done)
        self.assertIn("couldn't complete", done.call_args.args[0])

    def test_stop_cancels_queued_request_before_it_can_run(self):
        done = threading.Event()
        self.brain._busy.acquire()
        self.brain.handle_async("open notepad", on_start=lambda: None, on_token=lambda _: None,
                                on_done=lambda _: done.set())
        self.brain.cancel()
        self.brain._busy.release()
        self.assertTrue(done.wait(2))
        self.actions.app.assert_not_called()


if __name__ == "__main__":
    unittest.main()
