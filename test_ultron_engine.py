"""Task engine, permissions, document and browser workflows, memory.

Simulated tests only: no real windows, keystrokes, Office, network, model or
microphone. Editors, the model and GitHub are replaced with fakes, and every
database is a temporary file.
"""
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import ultron_policy
import ultron_workflows as wf
from jarvis_brain import Brain, OllamaClient
from jarvis_config import Config
from ultron_editors import EditorError, NotepadDoc, OfficeDoc, clean_filename, parse_slides, parse_table
from ultron_task import Cancelled, TaskRun, classify
from ultron_tasks import PersonalData


class FakeDoc:
    """Stands in for a document Ultron created."""

    def __init__(self, app="Notepad"):
        self.app, self.title, self.text, self.saved_as = app, f"New {app}", "", ""
        self.open, self.writes, self.fail_verify = True, 0, False

    def alive(self):
        return self.open

    def read(self):
        if not self.open:
            raise EditorError("closed")
        return self.text

    def write(self, content, cancel=None, expect=None, **_):
        if cancel is not None and cancel.is_set():
            raise EditorError("Stopped. Nothing more was written.")
        ultron_policy.require("type")
        if expect is not None and expect != self.text:
            raise EditorError("The document changed while I was working, so I left it alone.")
        self.writes += 1
        if isinstance(content, str):
            self.text = content
        else:
            from ultron_editors import slides_text, table_text
            self.text = slides_text(content) if isinstance(content[0], dict) else table_text(content)
        self.content = content
        return not self.fail_verify

    def append(self, addition, cancel=None, **_):
        self.writes += 1
        self.text += addition
        return True

    def save_copy(self, name, overwrite=False):
        if name == "Taken" and not overwrite:
            raise FileExistsError(r"C:\Docs\Taken.txt")
        self.saved_as = rf"C:\Docs\{name}.txt"
        return self.saved_as


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(ultron_policy.uninstall)
        self.data = PersonalData(str(Path(self.tmp.name) / "personal.sqlite3"))
        self.cfg = Config(str(Path(self.tmp.name) / "config.json"))
        self.actions = Mock()
        self.brain = Brain(self.cfg, self.actions, personal=self.data)
        self.llm = self.brain.llm = Mock(spec=["chat_stream", "is_up", "ensure_running", "is_local", "resolve_model"])
        self.llm.is_up.return_value = True
        self.llm.chat_stream.return_value = "Artificial intelligence lets computers learn from data. It powers assistants and search."
        self.tasks = []
        self.brain.on_task = lambda snapshot: self.tasks.append(snapshot)
        self.docs = []
        patcher = patch("ultron_workflows.new_document", side_effect=self._new_doc)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("window_title_has",):
            p = patch(f"ultron_workflows.{name}", return_value=False)
            p.start()
            self.addCleanup(p.stop)

    def _new_doc(self, app, open_app, cancel):
        doc = FakeDoc(app)
        self.docs.append(doc)
        return doc

    def send(self, text):
        self.brain.cancel()
        return self.brain.handle(text, on_start=Mock(), on_token=Mock(), on_done=Mock())

    def last(self):
        return self.tasks[-1]


class DocumentWorkflows(Base):
    def test_visible_tables_without_model(self):
        for prompt in ("write table from 1 to 100", "Notepad mein 1 se 100 tak ke table likho",
                       "open Notepad and write multiplication tables from 1 to 100"):
            self.assertIn("verified", self.send(prompt))
            lines = self.docs[-1].text.splitlines()
            self.assertEqual(len([line for line in lines if " = " in line]), 1000)
            self.assertEqual(lines[-1], "100 x 10 = 1000")
            self.assertLess(len(self.docs[-1].text), 20000)
        self.llm.chat_stream.assert_not_called()
        self.assertIsNone(wf.table_range('write "table from 1 to 100"'))
        self.assertIsNone(wf.table_range('write tables from 1 to 100 in Excel'))

    def test_direct_mode_prepares_before_opening(self):
        self.cfg.set("automation", "style", "direct")
        self.llm.chat_stream.return_value = ""
        self.send("Open Notepad and write a paragraph about tea")
        self.assertEqual(self.docs, [])

    def test_generated_paragraph_is_written_not_explained(self):
        reply = self.send("Open Notepad and write a short paragraph about artificial intelligence.")
        self.assertIn("verified", reply)
        self.assertEqual(len(self.docs), 1)
        self.assertEqual(self.docs[0].text, self.llm.chat_stream.return_value)
        task = self.last()
        self.assertEqual(task["status"], "done")
        self.assertEqual(task["intent"], "document_create")
        self.assertEqual([s["status"] for s in task["steps"]], ["done", "done", "done", "done", "verified"])
        self.assertEqual(self.data.recent_tasks(1)[0]["id"], task["id"])

    def test_how_to_question_is_not_executed(self):
        self.assertIsNone(wf.parse_request("Tell me how to write a paragraph"))
        self.assertIsNone(wf.parse_request("How do I write a paragraph in Notepad?"))
        self.assertIsNone(wf.parse_request("Can you write a poem?"))

    def test_literal_text_is_never_sent_to_the_model(self):
        with patch("ultron_dictation.write", return_value=True) as write:
            reply = self.send("Open Notepad and type Hello from Ultron.")
        self.assertIn("verified", reply)
        self.assertEqual(write.call_args.args[:2], ("Notepad", "Hello from Ultron."))
        self.llm.chat_stream.assert_not_called()
        self.assertIsNone(wf.parse_request('Open Notepad and type "a paragraph about AI"'))

    def test_hindi_and_hinglish_requests(self):
        for text, app in [("Ultron, Notepad kholo aur usmein robotics ke baare mein likho", "Notepad"),
                          ("Ultron, Notepad mein AI ke baare mein ek paragraph likho", "Notepad"),
                          ("Notepad khol ke usmein ek chhota paragraph likho robotics par", "Notepad")]:
            request = wf.parse_request(text)
            self.assertIsNotNone(request, text)
            self.assertEqual((request["app"], request["mode"]), (app, "generate"), text)
        self.assertIn("verified", self.send("Ultron, Notepad kholo aur usmein robotics ke baare mein likho"))
        self.assertEqual(len(self.docs), 1)
        self.assertEqual(wf.parse_edit("Isko thoda short kar do")[0], "rewrite")
        self.assertIn("Hindi", wf.parse_edit("Ab Hindi mein translate karo")[1])
        self.assertEqual(wf.parse_edit("Usi file mein ek aur paragraph add karo")[0], "append")

    def test_follow_up_edits_the_same_document_without_duplicating(self):
        self.send("Open Notepad and write about robotics")
        doc = self.docs[0]
        self.llm.chat_stream.return_value = "Robots do work."
        reply = self.send("Make it shorter.")
        self.assertIn("same Notepad document", reply)
        self.assertEqual(doc.text, "Robots do work.")
        self.assertEqual(len(self.docs), 1)
        self.llm.chat_stream.return_value = "रोबोट काम करते हैं।"
        self.assertIn("verified", self.send("Translate it into Hindi"))
        self.assertEqual(doc.text, "रोबोट काम करते हैं।")
        self.assertEqual(doc.writes, 3)
        self.llm.chat_stream.return_value = "They also explore space."
        self.send("Add another paragraph")
        self.assertEqual(doc.text, "रोबोट काम करते हैं।\n\nThey also explore space.")
        self.assertEqual(self.last()["intent"], "document_edit")

    def test_edit_without_a_document_is_ordinary_conversation(self):
        self.assertIsNone(self.brain.workflows.handle("Make it shorter", TaskRun("x", "conversation")))

    def test_document_changed_underneath_is_left_alone(self):
        self.send("Open Notepad and write about robotics")
        doc = self.docs[0]

        def slow(*args, **kwargs):
            doc.text = "the user typed something else"
            return "Shorter."
        self.llm.chat_stream.side_effect = slow
        reply = self.send("make it shorter")
        self.assertIn("left it alone", reply)
        self.assertEqual(doc.text, "the user typed something else")

    def test_closed_document_is_reported(self):
        self.send("Open Notepad and write about robotics")
        self.docs[0].open = False
        self.assertIn("no longer open", self.send("make it shorter"))

    def test_save_asks_before_overwriting(self):
        self.send("Open Notepad and write about robotics")
        self.assertIn(r"C:\Docs\Robotics.txt", self.send("Save it as Robotics"))
        self.assertIn("already exists", self.send("save it as Taken"))
        self.assertEqual(self.docs[0].saved_as, r"C:\Docs\Robotics.txt")
        self.assertIn("Saved as", self.send("overwrite it"))
        self.assertEqual(self.docs[0].saved_as, r"C:\Docs\Taken.txt")
        self.assertIn("What should I name", self.send("save it"))
        self.assertIn("Saved as", self.send("Notes"))

    def test_unverified_write_is_not_reported_as_success_or_retried(self):
        with patch("ultron_workflows.new_document") as make:
            doc = FakeDoc()
            doc.fail_verify = True
            make.return_value = doc
            reply = self.send("Open Notepad and write a note about tea")
        self.assertIn("could not verify", reply)
        self.assertEqual(doc.writes, 1)
        self.assertEqual(self.last()["status"], "failed")

    def test_word_excel_powerpoint_creation(self):
        self.assertIn("verified", self.send("Create a Word document about machine learning"))
        self.assertEqual(self.docs[-1].app, "Word")
        self.llm.chat_stream.return_value = "Month,Rent,Food\nJan,1000,300\nFeb,1000,320"
        self.assertIn("3 rows and 3 columns", self.send("Create an Excel sheet containing a monthly expense table"))
        self.assertEqual(self.docs[-1].content[1], ["Jan", "1000", "300"])
        self.llm.chat_stream.return_value = "\n".join(f"Slide {i}: Title {i}\n- point a\n- point b" for i in range(1, 6))
        self.assertIn("5 slides", self.send("Create a five-slide presentation about renewable energy"))
        self.assertEqual(len(self.docs[-1].content), 5)
        self.assertEqual(wf.parse_request("Create a five-slide presentation about renewable energy")["slides"], 5)

    def test_bad_model_output_leaves_visible_tab_blank(self):
        self.llm.chat_stream.return_value = "I'm sorry, I can't help with that."
        reply = self.send("Open Notepad and write a paragraph about tea")
        self.assertIn("did not produce usable text", reply)
        self.assertEqual([doc.writes for doc in self.docs], [0])

    def test_cancel_before_writing_leaves_visible_tab_blank(self):
        def cancel_now(messages, on_token, cancel, **_):
            cancel.set()
            return "text"
        self.llm.chat_stream.side_effect = cancel_now
        reply = self.brain.handle("Open Notepad and write a paragraph about tea", on_start=Mock(), on_token=Mock(), on_done=Mock())
        self.assertIn("Stopped", reply)
        self.assertEqual([doc.writes for doc in self.docs], [0])
        self.assertEqual(self.last()["status"], "cancelled")

    def test_research_summary_into_notepad(self):
        results = [{"title": "AI overview", "content": "AI is the simulation of human intelligence.", "source": "https://example.org/ai"}]
        with patch("ultron_retrieval.search_web", return_value=results):
            reply = self.send("Search for artificial intelligence, summarize what you find and write the summary in Notepad.")
        self.assertIn("search snippets", reply)
        self.assertIn("https://example.org/ai", self.docs[0].text)
        self.assertEqual(self.last()["steps"][0]["status"], "verified")

    def test_research_with_no_results_writes_nothing(self):
        with patch("ultron_retrieval.search_web", side_effect=ValueError("Web search returned nothing. Providers tried: a, b")):
            reply = self.send("Search for zzzz, summarize what you find and write the summary in Notepad.")
        self.assertEqual(self.docs, [])
        self.assertIn("returned nothing", reply)


class Permissions(Base):
    def test_levels(self):
        policy = ultron_policy.install(self.cfg)
        self.assertEqual(policy.access(), "advanced")           # existing users keep what they had
        policy.set_access("read")
        self.assertTrue(policy.allows("search") and policy.allows("screen"))
        self.assertFalse(policy.allows("launch") or policy.allows("type"))
        policy.set_access("control")
        self.assertTrue(policy.allows("type") and policy.allows("navigate"))
        self.assertFalse(policy.allows("freefall") or policy.allows("harness"))
        policy.set_access("chat")
        self.assertFalse(self.cfg.get("brain", "allow_actions"))
        self.assertFalse(policy.allows("read"))
        with self.assertRaises(ValueError):
            policy.set_access("root")

    def test_document_request_refused_without_control(self):
        ultron_policy.install(self.cfg).set_access("read")
        reply = self.send("Open Notepad and write a paragraph about tea")
        self.assertIn("Computer control", reply)
        self.assertEqual(self.docs, [])
        self.llm.chat_stream.assert_not_called()

    def test_access_revoked_during_execution_stops_before_writing(self):
        policy = ultron_policy.install(self.cfg)

        def revoke(*args, **kwargs):
            policy.set_access("chat")
            return "Some generated text."
        self.llm.chat_stream.side_effect = revoke
        reply = self.send("Open Notepad and write a paragraph about tea")
        self.assertIn("access level", reply)
        self.assertEqual(sum(d.writes for d in self.docs), 0)

    def test_action_runner_is_gated(self):
        from jarvis_brain import ActionRunner
        ultron_policy.install(self.cfg).set_access("read")
        runner = ActionRunner(self.cfg, log=lambda *a: None)
        runner.apps = Mock()
        with self.assertRaises(ultron_policy.Denied):
            runner.app("Notepad")
        with self.assertRaises(ultron_policy.Denied):
            runner.open_url("https://example.org")
        runner.apps.launch.assert_not_called()

    def test_scheduled_routine_obeys_permissions(self):
        from jarvis_brain import ActionRunner
        self.data.save_routine("morning", ["app:notepad"], lambda name: True)
        ultron_policy.install(self.cfg).set_access("read")
        runner = ActionRunner(self.cfg, log=lambda *a: None)
        runner.apps = Mock()
        result = self.data.run_routine("morning", runner)
        self.assertIn("stopped at step 1", result)
        runner.apps.launch.assert_not_called()

    def test_freefall_and_harness_need_advanced(self):
        ultron_policy.install(self.cfg).set_access("control")
        with patch("ultron_freefall.launch") as launch:
            reply = self.brain.quick_command("use my computer to click the Save button")
        launch.assert_not_called()
        self.assertIn("Advanced automation", reply)


class Modes(Base):
    def test_offline_blocks_network_and_cloud(self):
        policy = ultron_policy.install(self.cfg)
        self.cfg.set("brain", "provider", "gemini")
        self.assertEqual(policy.mode(), "online")               # choosing a cloud brain used to mean online
        self.assertTrue(policy.use_cloud("conversation"))
        policy.set_mode("offline")
        for kind in ("cloud", "web", "tts", "stt"):
            self.assertFalse(policy.network(kind), kind)
        with self.assertRaises(ultron_policy.Denied):
            wf.github_search("pandas")
        from ultron_retrieval import search_web
        with patch("requests.get") as get, patch("requests.post") as post, self.assertRaises(ultron_policy.Denied):
            search_web("anything")
        get.assert_not_called()
        post.assert_not_called()
        self.assertIn("Offline mode", self.brain._wiki("python"))

    def test_auto_keeps_requests_local_unless_opted_in(self):
        policy = ultron_policy.install(self.cfg)
        self.cfg.set("brain", "provider", "gemini")
        policy.set_mode("auto")
        self.assertFalse(policy.use_cloud("web_research"))
        self.cfg.set("routing", "auto_cloud", True)
        self.assertTrue(policy.use_cloud("web_research"))
        self.assertFalse(policy.use_cloud("conversation"))

    def test_privacy_mode_blocks_everything_external(self):
        policy = ultron_policy.install(self.cfg)
        policy.set_privacy(True)
        self.assertFalse(policy.network("web") or policy.network("tts") or policy.network("cloud"))
        with self.assertRaises(ultron_policy.Denied) as denied:
            policy.require_network("web")
        self.assertIn("Privacy mode", str(denied.exception))

    def test_offline_request_uses_local_client_and_restores_selection(self):
        policy = ultron_policy.install(self.cfg)
        self.cfg.set("brain", "provider", "gemini")
        policy.set_mode("offline")
        cloud = self.brain.llm = Mock(name="cloud")
        seen = []
        with patch.object(self.brain, "quick_command", side_effect=lambda *a, **k: seen.append(type(self.brain.llm)) or "ok"):
            self.send("what time is it")
        self.assertEqual(seen, [OllamaClient])
        self.assertIs(self.brain.llm, cloud)
        cloud.chat_stream.assert_not_called()


class Browser(Base):
    REPOS = [{"full_name": "someone/pandas-tutorial", "name": "pandas-tutorial", "url": "https://github.com/someone/pandas-tutorial", "description": "A tutorial", "stars": 5},
             {"full_name": "pandas-dev/pandas", "name": "pandas", "url": "https://github.com/pandas-dev/pandas", "description": "Data analysis library", "stars": 40000}]

    def test_missing_term_then_two_turn_search_and_follow_ups(self):
        self.assertIn("What should I search GitHub for", self.send("Can you open Brave for me and search GitHub?"))
        reply = self.send("pandas")
        self.assertIn("github.com/search?q=pandas", reply)
        self.actions.apps.navigate.assert_called_with("brave", "https://github.com/search?q=pandas")
        reply = self.send("Now search for numpy.")
        self.assertIn("numpy", reply)
        self.assertIn("github.com/search?q=numpy", self.actions.apps.navigate.call_args.args[1])
        self.assertEqual(self.actions.apps.navigate.call_args.args[0], "brave")
        with patch("ultron_workflows.github_search", return_value=self.REPOS) as search:
            reply = self.send("Open the first result")
        search.assert_called_once_with("numpy")
        self.assertIn("someone/pandas-tutorial", reply)
        self.assertIn("not confirmed", reply)
        self.assertEqual(self.actions.apps.navigate.call_args.args[1], "https://github.com/someone/pandas-tutorial")
        self.llm.chat_stream.assert_not_called()

    def test_exact_multi_step_request(self):
        with patch("ultron_workflows.github_search", return_value=self.REPOS), \
                patch("ultron_workflows.github_readme", return_value="pandas is a data analysis toolkit."), \
                patch("ultron_workflows.window_title_has", side_effect=lambda needle, *a: needle == "pandas-dev/pandas"):
            reply = self.send("Open Brave, search GitHub for pandas, open the first relevant repository and explain what it does.")
        self.assertIn("I opened pandas-dev/pandas in Brave.", reply)
        self.assertIn("https://github.com/pandas-dev/pandas", reply)
        urls = [c.args[1] for c in self.actions.apps.navigate.call_args_list]
        self.assertEqual(urls, ["https://github.com/search?q=pandas&type=repositories", "https://github.com/pandas-dev/pandas"])
        statuses = {s["title"]: s["status"] for s in self.last()["steps"]}
        self.assertEqual(statuses["Opened GitHub search for pandas in Brave"], "attempted")
        self.assertEqual(statuses["Fetched the GitHub results"], "verified")
        self.assertEqual(statuses["Opened pandas-dev/pandas"], "verified")
        self.assertEqual(self.brain.workflows.browser["opened"], "pandas-dev/pandas")

    def test_cloud_failure_after_desktop_action_does_not_repeat_it(self):
        from ultron_cloud import CloudUnavailable
        self.llm.chat_stream.side_effect = CloudUnavailable("Gemini is rate limited.")
        local = Mock()
        local.chat_stream.return_value = "It is a data analysis library."
        with patch("ultron_workflows.github_search", return_value=self.REPOS), \
                patch("ultron_workflows.github_readme", return_value="readme"), \
                patch.object(self.brain, "local_client", return_value=local):
            reply = self.send("Open Brave, search GitHub for pandas, open the first relevant repository and explain what it does.")
        self.assertIn("data analysis library", reply)
        self.assertEqual(self.actions.apps.navigate.call_count, 2)     # search page + repository, each once
        local.chat_stream.assert_called_once()

    def test_no_results_opens_nothing(self):
        self.send("Open Brave and search GitHub for qqqzzz")
        self.actions.apps.navigate.reset_mock()
        with patch("ultron_workflows.github_search", return_value=[]):
            reply = self.send("open the first result")
        self.assertIn("no repositories", reply)
        self.actions.apps.navigate.assert_not_called()

    def test_stale_browser_context_expires(self):
        self.brain.workflows.note_browser("brave", "github", "pandas")
        self.brain.workflows.browser["at"] -= wf.BROWSER_FRESH + 1
        self.assertIsNone(self.brain.workflows.handle("open the first result", TaskRun("x", "browser")))

    def test_pending_clarification_expires(self):
        self.send("Open Notepad and write about robotics")
        self.send("save it")
        self.brain.workflows.pending["expires"] = 0
        self.assertIsNone(self.brain.workflows.handle("Notes", TaskRun("x", "follow_up")))


class Engine(unittest.TestCase):
    def tearDown(self):
        ultron_policy.uninstall()

    def test_steps_report_only_what_happened(self):
        seen = []
        run = TaskRun("do it", "desktop", emit=seen.append)
        run.plan("A", "B", "C")
        with run.step("A") as step:
            step.attempted("sent")
        with self.assertRaises(RuntimeError):
            with run.step("B"):
                raise RuntimeError("boom")
        run.finish("partly")
        states = [s.status for s in run.task.steps]
        self.assertEqual(states, ["attempted", "failed", "skipped"])
        self.assertEqual(run.task.status, "failed")
        self.assertEqual(seen[-1]["completed"], ["A"])

    def test_effects_run_once(self):
        run = TaskRun("x", "desktop")
        action = Mock(return_value="opened")
        self.assertEqual(run.once("k", action), "opened")
        self.assertEqual(run.once("k", action), "opened")
        action.assert_called_once()

    def test_cancelled_step_does_not_run(self):
        cancel = threading.Event()
        cancel.set()
        run = TaskRun("x", "desktop", cancel=cancel)
        body = Mock()
        with self.assertRaises(Cancelled):
            with run.step("A"):
                body()
        body.assert_not_called()

    def test_tool_side_effect_is_not_repeated_on_retry(self):
        from ultron_tools import Tools
        actions, effects = Mock(), {}
        actions.app.return_value = True
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        personal = PersonalData(str(Path(tmp.name) / "p.sqlite3"))
        call = {"function": {"name": "open_app", "arguments": {"name": "Notepad"}}}
        Tools(actions, personal, "open notepad", lambda e: None, threading.Event(), effects=effects).execute(call)
        second = Tools(actions, personal, "open notepad", lambda e: None, threading.Event(), effects=effects).execute(call)
        actions.app.assert_called_once()
        self.assertIn("not repeated", second)

    def test_intents(self):
        for text, intent in [("Open Notepad and write a paragraph about AI", "document_create"),
                             ("what time is it", "system"), ("open Brave", "app_launch"),
                             ("latest news about Mars", "web_research"), ("who wrote Dune", "factual"),
                             ("remember that I prefer short answers", "memory"), ("hello there", "conversation"),
                             ("Open Brave, search GitHub for pandas, open the first relevant repository and explain what it does", "multi_step"),
                             ("stop", "stop")]:
            self.assertEqual(classify(text), intent, text)
        self.assertEqual(classify("make it shorter"), "conversation")
        self.assertEqual(classify("make it shorter", {"document": {"app": "Notepad"}}), "document_edit")


class Editors(unittest.TestCase):
    def test_parsers_and_names(self):
        self.assertEqual(parse_table("| A | B |\n|---|---|\n| 1 | 2 |"), [["A", "B"], ["1", "2"]])
        with self.assertRaises(EditorError):
            parse_table("just a sentence")
        slides = parse_slides("Slide 1: Intro\n- a\n- b\nSlide 2: More\n- c", 5)
        self.assertEqual([s["title"] for s in slides], ["Intro", "More"])
        self.assertEqual(clean_filename('Robo:tics?.txt'), "Robotics")
        for bad in ("", "..", "CON", "x" * 90):
            with self.assertRaises(EditorError):
                clean_filename(bad)

    def test_notepad_document_logic_with_a_fake_control(self):
        box = {"text": ""}

        def put(hwnd, text, start, end):
            box["text"] = text if (start, end) == (0, -1) else box["text"] + text
        with patch("ultron_editors._np_valid", return_value=True), patch("ultron_editors._np_read", side_effect=lambda h: box["text"]), \
                patch("ultron_editors._np_put", side_effect=put), patch("ultron_editors._np_send", return_value=0):
            doc = NotepadDoc(1)
            self.assertTrue(doc.write("Line one\nLine two"))
            self.assertTrue(doc.append("\n\nMore"))
            self.assertEqual(doc.read(), "Line one\nLine two\n\nMore")
            with self.assertRaises(EditorError):
                doc.write("new", expect="something the document no longer holds")
            self.assertEqual(box["text"], "Line one\nLine two\n\nMore")
            cancel = threading.Event()
            cancel.set()
            with self.assertRaises(EditorError):
                doc.write("new", cancel)
        with patch("ultron_editors._np_valid", return_value=False):
            with self.assertRaises(EditorError):
                NotepadDoc(1).write("text")

    def test_visible_typing_stops_when_focus_is_lost(self):
        box = {"text": "", "focus": True}

        def put(hwnd, text, start, end):
            box["text"] = text if (start, end) == (0, -1) else box["text"] + text
            if len(box["text"]) > 8:
                box["focus"] = False          # the user clicked another window mid-way
        gui = Mock()
        gui.GetAncestor.return_value = 7
        with patch.dict("sys.modules", {"win32gui": gui}), patch("ultron_editors.time.sleep"), \
                patch("ultron_editors._np_valid", return_value=True), patch("ultron_editors._np_read", side_effect=lambda h: box["text"]), \
                patch("ultron_editors._np_put", side_effect=put), patch("ultron_editors._np_send", return_value=0), \
                patch("ultron_editors._np_foreground_root", side_effect=lambda h: (7 if box["focus"] else 99, 7)), \
                patch("ultron_editors._np_caret", return_value=None):
            doc = NotepadDoc(1)
            self.assertFalse(doc.write("one two three four five six", visible=True))
        self.assertTrue(box["text"].startswith("one two"))
        self.assertNotIn("six", box["text"])

    def test_office_drafts_with_fake_com(self):
        class Range:
            Text = ""

        class Cell:
            Value2, NumberFormat = None, ""

        cells = {}
        sheet = Mock()
        sheet.Cells.side_effect = lambda r, c: cells.setdefault((r, c), Cell())
        book = Mock()
        book.Worksheets.return_value = sheet
        book.Name = "Book1"
        excel = Mock()
        excel.Workbooks.Add.return_value = book
        doc = OfficeDoc("Excel", create=lambda prog: excel, inline=True)
        progress = []
        self.assertTrue(doc.write([["Item", "Cost"], ["=1+1", "20"]], visible=True, progress=progress.append))
        self.assertEqual(progress, ["Excel row 1/2", "Excel row 2/2"])
        self.assertEqual(cells[(2, 1)].NumberFormat, "@")           # text that looks like a formula stays text
        self.assertEqual(cells[(2, 2)].Value2, 20.0)

        word_doc = Mock()
        word_doc.Content = Range()
        word_doc.Name = "Document1"
        word = Mock()
        word.Documents.Add.return_value = word_doc
        doc = OfficeDoc("Word", create=lambda prog: word, inline=True)
        word_doc.Content.End = 1
        def insert(chunk):
            word_doc.Content.Text += chunk
            word_doc.Content.End += len(chunk)
        word_doc.Range.return_value.InsertAfter.side_effect = insert
        self.assertTrue(doc.write("Para one\nPara two", visible=True))
        word_doc.Range.return_value.InsertAfter.assert_called_once()
        self.assertTrue(doc.append("\n\nPara three"))
        self.assertEqual(doc.read(), "Para one\nPara two\n\nPara three")
        word.Documents.Add.assert_called_once()                       # the same file, never a second one
        with self.assertRaises(EditorError):
            OfficeDoc("Paint")


class Memory(Base):
    def test_preference_survives_restart_and_reaches_the_model(self):
        self.assertIn("Remembered", self.send("Remember that I prefer short answers"))
        reborn = Brain(self.cfg, self.actions, personal=PersonalData(self.data.path))
        self.assertEqual(reborn.relevant_facts("How do I prefer your answers?"), ["I prefer short answers"])
        self.assertEqual(reborn.history[-2]["content"], "Remember that I prefer short answers")

    def test_only_relevant_facts_are_sent(self):
        for fact in ("My dog is called Bruno", "The garage code project is Falcon", "I prefer short answers"):
            self.data.remember(fact)
        # a standing preference always applies; unrelated facts stay home
        self.assertEqual(self.brain.relevant_facts("what is the capital of France"), ["I prefer short answers"])
        self.assertEqual(self.brain.relevant_facts("what is my dog called"), ["My dog is called Bruno", "I prefer short answers"])

    def test_credentials_are_not_stored(self):
        reply = self.send("remember that my bank password is hunter2")
        self.assertIn("don't keep passwords", reply)
        self.assertEqual(self.data.snapshot()["facts"], [])

    def test_conversations_archive_search_rename_delete_reopen(self):
        self.data.append_turn("Tell me about Falcon rockets", "They are reusable.")
        ident = self.data.new_conversation()
        self.assertEqual(self.data.load_history(), [])
        self.assertIsNone(self.data.new_conversation())                # nothing to archive
        self.data.append_turn("Second topic", "Answer")
        self.assertEqual([c["id"] for c in self.data.conversations("falcon")], [ident])
        self.assertEqual(self.data.conversations("zebra"), [])
        self.data.rename_conversation(ident, "Rockets")
        self.assertEqual(self.data.conversations()[0]["title"], "Rockets")
        self.assertEqual(self.data.recall(["falcon", "rockets"]), [("Tell me about Falcon rockets", "They are reusable.")])
        messages = self.data.open_conversation(ident)
        self.assertEqual(messages[0]["content"], "Tell me about Falcon rockets")
        self.assertEqual(self.data.load_history()[0]["content"], "Tell me about Falcon rockets")
        other = self.data.conversations()[0]["id"]                     # "Second topic" was archived on reopen
        self.assertTrue(self.data.delete_conversation(other))
        self.assertEqual(self.data.conversations(), [])

    def test_private_conversation_is_not_written(self):
        ultron_policy.install(self.cfg).private_chat = True
        self.send("Remember nothing: what time is it")
        self.send("what time is it")
        self.assertEqual(self.data.load_history(), [])
        self.assertEqual(self.data.recent_tasks(), [])
        self.assertTrue(self.brain.history)                             # still available for follow-ups this session

    def test_old_database_is_upgraded_in_place(self):
        path = str(Path(self.tmp.name) / "old.sqlite3")
        from contextlib import closing
        with closing(sqlite3.connect(path)) as db:
            db.executescript("CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL UNIQUE);"
                             "CREATE TABLE history (id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL, content TEXT NOT NULL);"
                             "INSERT INTO facts(text) VALUES ('kept');"
                             "INSERT INTO history(role,content) VALUES ('user','hello'),('assistant','hi');")
        data = PersonalData(path)
        self.assertEqual(data.snapshot()["facts"][0]["text"], "kept")
        self.assertEqual(len(data.load_history()), 2)
        data.save_task({"id": "t1", "created": 1.0, "request": "r", "intent": "i", "status": "done"})
        self.assertEqual(data.recent_tasks()[0]["id"], "t1")

    def test_existing_settings_are_preserved(self):
        self.cfg.set("voice", "edge_voice", "en-GB-RyanNeural")
        self.cfg.set("brain", "gemini_model", "custom-model")
        policy = ultron_policy.install(self.cfg)
        policy.set_access("control")
        policy.set_mode("auto")
        policy.set_privacy(False)
        again = Config(self.cfg.path)
        self.assertEqual(again.get("voice", "edge_voice"), "en-GB-RyanNeural")
        self.assertEqual(again.get("brain", "gemini_model"), "custom-model")
        self.assertEqual(again.get("brain", "access_level"), "control")


if __name__ == "__main__":
    unittest.main()


class LiveRunRegressions(Base):
    """Cases the real-model run got wrong before they were fixed."""

    def test_translate_follow_up_edits_the_document(self):
        self.send("Open Notepad and write a short paragraph about artificial intelligence.")
        self.llm.chat_stream.return_value = "कृत्रिम बुद्धिमत्ता कंप्यूटर को डेटा से सीखने देती है।"
        reply = self.send("translate it to Hindi")
        self.assertEqual(self.docs[0].text, "कृत्रिम बुद्धिमत्ता कंप्यूटर को डेटा से सीखने देती है।")
        self.assertEqual(self.last()["intent"], "document_edit")
        self.assertIn("verified", reply)

    def test_translate_phrases_parse(self):
        for phrase in ("translate it to Hindi", "translate this into hindi", "isko hindi mein badlo", "convert it to English"):
            self.assertEqual(wf.parse_edit(phrase)[0], "rewrite", phrase)

    def test_unlisted_instruction_about_the_document_is_applied_not_chatted(self):
        self.send("Open Notepad and write a short paragraph about artificial intelligence.")
        self.llm.chat_stream.return_value = "Fixed text."
        self.send("fix the spelling in it")
        self.assertEqual(self.docs[0].text, "Fixed text.")

    def test_questions_about_the_document_are_not_edits(self):
        for phrase in ("what is it about", "make me a sandwich", "is it good"):
            self.assertIsNone(wf.parse_edit(phrase), phrase)

    def test_hinglish_topic_request_generates(self):
        got = wf.parse_request("notepad kholo aur dosti par ek paragraph likho")
        self.assertEqual((got["app"], got["mode"]), ("Notepad", "generate"))

    def test_chat_prompt_forbids_claiming_document_changes(self):
        self.brain._ask_llm("tell me something nice", Mock(), chat_only=True)
        system = self.llm.chat_stream.call_args.args[0][0]["content"]
        self.assertIn("never say that you did", system)
