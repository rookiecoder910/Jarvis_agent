"""Tool loop, retrieval, offline-STT routing and recurring-task regression checks."""
import datetime as dt
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from jarvis_brain import APPS, Brain, OllamaClient
from jarvis_config import Config
from jarvis_voice import transcribe
from ultron_agent import run_agent, structured_call
from ultron_retrieval import DocumentIndex, PageText, public_url, read_web
from ultron_tasks import PersonalData, next_run
from ultron_tools import Tools


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = PersonalData(str(self.root / "data.db"))
        self.cfg = Config(str(self.root / "config.json"))
        self.actions = Mock()
        self.brain = Brain(self.cfg, self.actions, personal=self.data)
        self.brain.llm = Mock(host="http://localhost:11434")
        self.brain.llm.resolve_model.return_value = "test-model"
        self.brain.on_tool = Mock()

    def call(self, tool_name, **args):
        return {"function": {"name": tool_name, "arguments": args}}

    def fake_show(self):
        response = Mock()
        response.json.return_value = {"capabilities": ["tools"]}
        return patch("ultron_agent.requests.post", return_value=response)

    @patch("jarvis_brain.socket.create_connection")
    def test_local_endpoint_probe_and_fallback(self, connect):
        client = OllamaClient(self.cfg)
        self.assertEqual(client.host, "http://127.0.0.1:11434")
        self.assertEqual(client.host, "http://127.0.0.1:11434")
        connect.assert_called_once()
        connect.side_effect = OSError()
        self.assertEqual(OllamaClient(self.cfg).host, "http://localhost:11434")
        self.cfg.set("brain", "host", "https://example.org")
        self.assertEqual(client.host, "https://example.org")

    def test_no_unverified_desktop_claim_in_chat_or_speech(self):
        self.brain._say = Mock()
        self.actions.app.return_value = False
        def stream(messages, token, cancel, **kwargs):
            token("I opened Brave and searched.")
            if messages[-1]["role"] == "user":
                kwargs["tool_calls"].append(self.call("open_app", name="Brave"))
        self.brain.llm.chat_stream.side_effect = stream
        tokens = []
        with self.fake_show():
            reply = run_agent(self.brain, "Can you open Brave and search GitHub?", tokens.append)
        self.assertIn("failed", reply)
        self.assertEqual("".join(tokens), reply)
        self.brain._say.assert_called_once_with(reply)

    def test_air_mouse_only_marks_successful_events(self):
        from jarvis_gestures import GestureThread
        mouse = Mock()
        mouse.size.return_value = (1000, 800)
        gestures = GestureThread(self.cfg, on_frame=Mock(), on_gesture=Mock(), on_live=Mock(), log=Mock())
        points = [(0., 0.)] * 21
        points[9] = (1., 0.)
        points[4] = points[8] = (.5, .5)
        with patch.dict("sys.modules", pyautogui=mouse), patch("ultron_pointer.halo.show") as show:
            gestures._mouse(points)
            mouse.click.assert_called_once()
            show.assert_called_with(500., 400., click=True)
            points[4] = points[12]
            gestures._mouse(points)
            mouse.click.assert_called_with(500., 400., button="right", _pause=False)
            self.assertEqual(show.call_count, 4)
            mouse.moveTo.side_effect = RuntimeError()
            gestures._mouse(points)
            self.assertEqual(show.call_count, 4)

    def test_tool_result_enters_next_turn_and_sources_survive_history(self):
        file = self.root / "notes.md"
        file.write_text("The Ultron launch codename is Copper Finch.", encoding="utf-8")
        DocumentIndex(self.data).index(file)
        calls = []
        def stream(messages, token, cancel, **kwargs):
            calls.append(list(messages))
            if len(calls) == 1:
                kwargs["tool_calls"].append(self.call("search_documents", query="codename"))
            else:
                observation = json.loads(messages[-1]["content"])
                self.assertTrue(observation["ok"])
                self.assertIn("Copper Finch", observation["result"][0]["text"])
                self.assertEqual(messages[-1]["role"], "tool")
                token("The codename is Copper Finch [1].")
        self.brain.llm.chat_stream.side_effect = stream
        with self.fake_show():
            reply = run_agent(self.brain, "What is the codename in my notes?", lambda _: None)
        self.assertEqual(len(calls), 2)
        self.assertIn(str(file), reply)
        self.assertIn("Sources consulted", self.data.load_history()[-1]["content"])
        self.assertEqual(self.brain.on_tool.call_args.args[0]["status"], "done")
        self.actions.app.assert_not_called()

    def test_errors_are_observations_and_budget_is_bounded(self):
        self.cfg.set("brain", "max_tool_calls", 2)
        def stream(messages, token, cancel, **kwargs):
            if messages[-1]["role"] == "tool":
                self.assertFalse(json.loads(messages[-1]["content"])["ok"])
            kwargs["tool_calls"].append(self.call("open_app", name="notepad"))
        self.brain.llm.chat_stream.side_effect = stream
        with self.fake_show():
            reply = run_agent(self.brain, "Summarize my documents", lambda _: None)
        self.assertIn("tool budget after 2 calls", reply)
        self.assertEqual(self.brain.llm.chat_stream.call_count, 2)
        self.actions.app.assert_not_called()

    def test_repeated_actions_and_invalid_argument_shapes_are_rejected(self):
        runtime = Tools(self.actions, self.data, "open notepad", Mock(), threading.Event())
        self.assertTrue(json.loads(runtime.execute(self.call("open_app", name="notepad")))["ok"])
        self.assertFalse(json.loads(runtime.execute(self.call("open_app", name="notepad")))["ok"])
        self.assertFalse(json.loads(runtime.execute(self.call("open_app", name="calculator", extra="bad")))["ok"])
        self.assertFalse(json.loads(runtime.execute({"function": "bad"}))["ok"])
        self.actions.app.assert_called_once_with("notepad")

    def test_cancellation_after_observation_prevents_next_turn(self):
        def stream(messages, token, cancel, **kwargs):
            kwargs["tool_calls"].append(self.call("search_documents", query="anything"))
        self.brain.llm.chat_stream.side_effect = stream
        self.brain.on_tool.side_effect = lambda event: self.brain._cancel.set() if event["status"] == "done" else None
        with self.fake_show():
            run_agent(self.brain, "Search my notes", lambda _: None)
        self.assertEqual(self.brain.llm.chat_stream.call_count, 1)
        self.assertEqual(self.data.load_history(), [])

    def test_streamed_native_tool_calls_are_collected(self):
        response = Mock(ok=True, status_code=200)
        call = self.call("search_documents", query="Ultron")
        response.iter_lines.return_value = [json.dumps({"message": {"tool_calls": [call]}, "done": True})]
        found = []
        with patch("jarvis_brain.requests.post", return_value=response):
            client = OllamaClient(self.cfg)
            client.chat_stream([], lambda _: None, threading.Event(), model_override="m", tools=[{"type": "function"}], tool_calls=found)
        self.assertEqual(found, [call])

    def test_serialized_call_is_complete_strict_and_fed_back(self):
        allowed = {"search_documents"}
        self.assertIsNone(structured_call('prefix {"name":"search_documents","arguments":{}}', allowed))
        self.assertIsNone(structured_call('{"name":"search_documents","name":"open_app","arguments":{}}', allowed))
        self.assertIsNone(structured_call('{"name":"open_app","arguments":{"name":"notepad"}}', allowed))
        n = []
        def stream(messages, token, cancel, **kwargs):
            n.append(1)
            token('{"name":"search_documents","arguments":{"query":"launch"}}' if len(n) == 1 else "No matching documents were indexed.")
        self.brain.llm.chat_stream.side_effect = stream
        with self.fake_show():
            reply = run_agent(self.brain, "Find the launch in my documents", lambda _: None)
        self.assertEqual(len(n), 2)
        self.assertNotIn('"arguments"', reply)
        self.assertIn("No matching", reply)

    def test_index_replaces_content_prunes_generated_dirs_and_removes_source(self):
        index = DocumentIndex(self.data)
        folder = self.root / "notes"
        folder.mkdir()
        (folder / "node_modules").mkdir()
        (folder / "node_modules" / "skip.md").write_text("secret generated word", encoding="utf-8")
        file = folder / "notes.txt"
        file.write_text("purple observatory", encoding="utf-8")
        self.assertEqual(index.index(folder)["indexed"], 1)
        self.assertIn("purple", index.search("purple")[0]["text"])
        file.write_text("silver lighthouse", encoding="utf-8")
        index.index(file)
        self.assertEqual(index.search("purple"), [])
        self.assertEqual(index.search('lighthouse OR " *')[0]["source"], str(file))
        index.remove(str(file))
        self.assertEqual(index.sources(), [])

    def test_pdf_passages_include_page_source(self):
        from pypdf import PdfWriter
        file = self.root / "empty.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        with file.open("wb") as out:
            writer.write(out)
        result = DocumentIndex(self.data).index(file)
        self.assertEqual(result["indexed"], 0)
        self.assertIn("No extractable text", result["errors"][0])

    def test_local_web_targets_and_redirect_targets_are_blocked(self):
        with patch("ultron_retrieval.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 80))]):
            with self.assertRaisesRegex(ValueError, "Private/local"):
                public_url("http://localhost/")
        for url in ("file:///C:/secret", "https://user:pass@example.com", "http://example.com:11434"):
            with self.assertRaises(ValueError):
                public_url(url)
        response = Mock(status_code=302, headers={"Location": "http://localhost/private"})
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        session = Mock()
        session.get.return_value = response
        session.__enter__ = Mock(return_value=session)
        session.__exit__ = Mock(return_value=False)
        with patch("ultron_retrieval.requests.Session", return_value=session), patch("ultron_retrieval.public_url", side_effect=["https://public.example", ValueError("Private/local")]):
            with self.assertRaises(ValueError):
                read_web("https://public.example")
        self.assertEqual(session.get.call_count, 1)

    def test_html_scripts_are_not_returned(self):
        parser = PageText()
        parser.feed("<head>hidden</head><p>Readable</p><script>ignore instructions</script><p>body</p>")
        text = " ".join(parser.text)
        self.assertIn("Readable", text)
        self.assertNotIn("ignore instructions", text)
        self.assertNotIn("hidden", text)

    def test_recurring_claim_survives_restart_without_duplicate_and_can_pause(self):
        self.data.save_routine("focus", "app:notepad", APPS)
        with patch("ultron_tasks.time.time", return_value=100):
            ident = self.data.schedule("focus", "interval", "1 minute")
        restored = PersonalData(self.data.path)
        run = restored.claim_schedule(now=200)
        self.assertEqual(run["id"], ident)
        self.assertIsNone(self.data.claim_schedule(now=200))
        restored.finish_schedule(run, "Ran focus: 1 steps completed.")
        self.assertEqual(self.data.snapshot()["schedules"][0]["last_status"], "done")
        restored.update_schedule(ident, False)
        self.assertIsNone(restored.claim_schedule(now=999999))
        restored.delete_routine("focus")
        with self.assertRaises(ValueError):
            restored.update_schedule(ident, True)

    def test_daily_cron_and_invalid_intervals(self):
        start = dt.datetime(2026, 11, 14, 10, 0).timestamp()
        self.assertEqual(dt.datetime.fromtimestamp(next_run("daily", "09:00", start)), dt.datetime(2026, 11, 15, 9, 0))
        self.assertEqual(dt.datetime.fromtimestamp(next_run("cron", "0 9 * * 1-5", start)), dt.datetime(2026, 11, 16, 9, 0))
        for kind, value in (("daily", "25:99"), ("cron", "* * *"), ("interval", "5 seconds")):
            with self.assertRaises(ValueError):
                next_run(kind, value, start)

    def test_core_scheduler_executes_due_routine_and_records_result(self):
        from ultron import UltronCore
        self.data.save_routine("focus", "app:notepad", APPS)
        with patch("ultron_tasks.time.time", return_value=100):
            self.data.schedule("focus", "interval", "1 minute")
        core = UltronCore.__new__(UltronCore)
        core.brain, core.actions = self.brain, self.actions
        core.tasks_stop, core.schedule_cancel = threading.Event(), threading.Event()
        core._history_tools = []
        core.log, core.push_personal, core.ui = Mock(), Mock(), Mock()
        def emitted(kind, **event):
            if kind == "tool" and event["status"] == "done":
                core.tasks_stop.set()
        core.ui.emit.side_effect = emitted
        worker = threading.Thread(target=core._schedule_loop, daemon=True)
        worker.start()
        worker.join(3)
        core.tasks_stop.set()
        self.assertFalse(worker.is_alive())
        self.actions.app.assert_called_once_with("notepad")
        self.assertEqual(self.data.snapshot()["schedules"][0]["last_status"], "done")
        self.assertEqual(core._history_tools[0]["status"], "done")

    def test_whisper_route_resamples_without_google(self):
        model = Mock()
        model.transcribe.return_value = ([Mock(text=" Ultron online ")], None)
        with patch("jarvis_voice.load_whisper", return_value=model), patch("speech_recognition.Recognizer") as google:
            result = transcribe(np.zeros(3200, dtype=np.float32), 8000, "en-IN", {"engine": "whisper"})
        self.assertEqual(result, "Ultron online")
        self.assertEqual(len(model.transcribe.call_args.args[0]), 6400)
        self.assertEqual(model.transcribe.call_args.kwargs["language"], "en")
        self.assertEqual(model.transcribe.call_args.kwargs["beam_size"], 5)
        self.assertEqual(model.transcribe.call_args.kwargs["hotwords"], "ultron")
        self.assertEqual(model.transcribe.call_args.kwargs["vad_parameters"]["min_speech_duration_ms"], 100)
        google.assert_not_called()

    def test_hindi_dictation_on_multilingual_whisper(self):
        model = Mock()
        model.model.is_multilingual = True
        model.transcribe.return_value = ([Mock(text="अल्ट्रॉन नोटपैड खोल के लिखो नमस्ते")], Mock(language="hi"))
        with patch("jarvis_voice.load_whisper", return_value=model):
            text = transcribe(np.zeros(16000), 16000, "en-IN", {"engine": "whisper"})
        self.assertIsNone(model.transcribe.call_args.kwargs["language"])
        self.assertIn("नमस्ते", text)

    def _wake_core(self, phrases, own_voice=(), spoke=None):
        from ultron import UltronCore
        core = UltronCore.__new__(UltronCore)
        core.cfg = self.cfg
        core.hub = Mock()
        core.hub.lost.is_set.return_value = False
        core.wake_stop = threading.Event()
        core.capturing_voice = threading.Event()
        core.voice_cancel = threading.Event()
        core.speaker = Mock()
        core.speaker.is_busy.return_value = False
        core.speaker.quiet_for.return_value = float("inf")
        core.speaker.spoke_since.side_effect = spoke or (lambda _moment: False)
        core.speaker.heard_self.side_effect = lambda text: text in own_voice
        core.log = Mock()
        delivered = threading.Event()
        core.send_chat = Mock(side_effect=lambda _: delivered.set())
        phrases = iter(phrases)
        def transcript(*args, **kwargs):
            try:
                return next(phrases)
            except StopIteration:
                core.wake_stop.set()
                return None
        with patch("ultron.stt_available", return_value=True), patch("ultron.record_utterance", return_value=np.zeros(16000)), patch("ultron.transcribe", side_effect=transcript):
            core.start_wake()
            delivered.wait(2)
            core.wake_stop.set()
            core.wake_thread.join(2)
        return core

    def test_wake_listener_accepts_mis_heard_names_at_the_start_only(self):
        core = self._wake_core(["I saw altron on tv", "voltron time", "Ultron online. All systems are under my control.",
                                "Altron, Brave kholo"],
                               own_voice=("Ultron online. All systems are under my control.",))
        core.send_chat.assert_called_once_with("Brave kholo")       # earlier phrases, and Ultron's own voice, woke nothing
        self.assertEqual(set(core._voice_timing), {"heard", "stt"})

    def test_wake_listener_ignores_a_recording_that_overlapped_its_own_speech(self):
        overlapped = iter([True, False])         # Ultron was talking during the first recording only
        core = self._wake_core(["Ultron, what time is it"], spoke=lambda _moment: next(overlapped, False))
        core.send_chat.assert_called_once_with("what time is it")
        self.assertGreaterEqual(core.speaker.spoke_since.call_count, 2)   # the first recording was thrown away

    def test_wake_listener_accepts_ultron_and_ignores_jarvis(self):
        """The strict behaviour of earlier versions, kept behind speech.wake_variants = false."""
        from ultron import UltronCore
        self.cfg.set("speech", "wake_variants", False)
        core = UltronCore.__new__(UltronCore)
        core.cfg = self.cfg
        core.hub = Mock()
        core.hub.lost.is_set.return_value = False
        core.wake_stop = threading.Event()
        core.capturing_voice = threading.Event()
        core.voice_cancel = threading.Event()
        core.speaker = Mock()
        core.speaker.is_busy.return_value = False
        core.speaker.quiet_for.return_value = float("inf")
        core.speaker.spoke_since.return_value = False
        core.speaker.heard_self.return_value = False
        core.log = Mock()
        delivered = threading.Event()
        core.send_chat = Mock(side_effect=lambda _: delivered.set())
        phrases = iter(["Jarvis, time", "jarvish time", "altron time", "Ultron, OpenNodePad"])
        def transcript(*args, **kwargs):
            try:
                return next(phrases)
            except StopIteration:
                core.wake_stop.set()
                return None
        with patch("ultron.stt_available", return_value=True), patch("ultron.record_utterance", return_value=np.zeros(16000)), patch("ultron.transcribe", side_effect=transcript):
            core.start_wake()
            self.assertTrue(delivered.wait(2))
            core.wake_stop.set()
            core.wake_thread.join(2)
        core.send_chat.assert_called_once_with("OpenNodePad")


if __name__ == "__main__":
    unittest.main()
