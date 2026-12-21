"""Email through Gmail in the browser.

Simulated tests only: the browser, the Gmail window and the Send keystroke are mocks.
No email is opened, drafted or sent by this file.
"""
import urllib.parse
from unittest.mock import patch

import ultron_mail as mail
import ultron_policy
from test_ultron_engine import Base


class Addresses(Base):
    def test_spoken_addresses(self):
        for said, address in (("rahul dot sharma at gmail dot com", "rahul.sharma@gmail.com"),
                              ("Rahul at gmail.com.", "rahul@gmail.com"),
                              ("boss underscore 1 at outlook dot com", "boss_1@outlook.com"),
                              ("amit at the rate yahoo dot co dot in", "amit@yahoo.co.in"),
                              ("neha at g mail dot com", "neha@gmail.com"),
                              ("Priya@Example.com", "priya@example.com")):
            self.assertEqual(mail.spoken_address(said), address, said)
        for said in ("Rahul", "my boss", "rahul at gmail", "at gmail dot com", ""):
            self.assertEqual(mail.spoken_address(said), "", said)

    def test_requests(self):
        long = mail.parse("Ultron, open browser search gmail open gmail.com compose a mail to "
                          "rahul dot sharma at gmail dot com saying I will be late tomorrow and send it")
        self.assertEqual((long["to"], long["body"], long["send"]), ("rahul.sharma@gmail.com", "I will be late tomorrow", True))
        about = mail.parse("send an email to priya@example.com about the project deadline")
        self.assertEqual((about["to"], about["topic"], about["body"]), ("priya@example.com", "about the project deadline", ""))
        titled = mail.parse("Send a mail to Rahul at gmail.com with subject Leave request saying I need leave on Friday.")
        self.assertEqual((titled["subject"], titled["body"]), ("Leave request", "I need leave on Friday"))
        self.assertEqual(mail.parse("open brave and compose an email to amit at yahoo dot com")["browser"], "Brave")
        hinglish = mail.parse("rahul at gmail dot com ko mail bhejo ki kal meeting hai")
        self.assertEqual((hinglish["to"], hinglish["body"]), ("rahul@gmail.com", "kal meeting hai"))
        self.assertEqual(mail.parse("gmail kholo aur neha dot k at gmail dot com ko ek mail bhej do project ke baare mein")["to"],
                         "neha.k@gmail.com")
        self.assertEqual(mail.parse("send an email to Rahul saying hi")["to"], "")       # a name is not an address

    def test_things_that_are_not_requests(self):
        for said in ("how do I send an email to rahul@gmail.com", "open gmail", "mail me the report",
                     "open notepad and write an email to rahul about leave", "what is an email", "check my mail"):
            self.assertIsNone(mail.parse(said), said)

    def test_compose_address_carries_the_draft_safely(self):
        url = mail.compose_url("x@y.com", "Tom & Jerry", "line one\nline two?&to=evil@z.com")
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        self.assertTrue(url.startswith("https://mail.google.com/mail/?"))
        self.assertEqual(query["to"], ["x@y.com"])                       # text in the body cannot add a recipient
        self.assertEqual(query["body"], ["line one\nline two?&to=evil@z.com"])
        self.assertEqual(query["su"], ["Tom & Jerry"])
        with self.assertRaises(ValueError):
            mail.compose_url("x@y.com&cc=z@z.com", "s", "b")


class MailBase(Base):
    def setUp(self):
        super().setUp()
        self.seen = patch("ultron_mail.wait_for_compose", return_value=101).start()
        self.window = patch("ultron_mail.compose_window", return_value=101).start()
        self.front = patch("ultron_mail.focus", return_value=True).start()
        self.still = patch("ultron_mail.is_compose", return_value=True).start()
        self.press = patch("ultron_mail.press_send").start()
        self.gone = patch("ultron_mail.closed_after_send", return_value=True).start()
        self.addCleanup(patch.stopall)

    def _opened(self):
        url = self.actions.open_url.call_args.args[0]
        return {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).items()}


class Drafting(MailBase):
    def test_exact_words_open_a_draft_and_nothing_is_sent(self):
        reply = self.send("Ultron, open browser search gmail open gmail.com compose a mail to "
                          "rahul at gmail dot com saying I will be late tomorrow and send it")
        draft = self._opened()
        self.assertEqual((draft["to"], draft["body"], draft["su"]), ("rahul@gmail.com", "I will be late tomorrow", "I will be late tomorrow"))
        self.llm.chat_stream.assert_not_called()                 # the user's words are not rewritten
        self.assertIn("rahul@gmail.com", reply)
        self.assertIn("send it", reply)
        self.press.assert_not_called()                           # "and send it" in the request is not a confirmation
        self.assertEqual(self.last()["intent"], "email")

    def test_yes_sends_once_and_reports_what_was_seen(self):
        self.send("send an email to rahul@gmail.com saying hello")
        reply = self.send("send it")
        self.press.assert_called_once()
        self.assertIn("Sent to rahul@gmail.com", reply)
        self.assertEqual([s["status"] for s in self.last()["steps"]], ["verified", "attempted", "done"])
        self.assertIsNone(self.brain.workflows.pending)
        self.llm.chat_stream.return_value = "Plain answer."
        self.brain.cfg.set("brain", "agent_enabled", False)
        self.send("send it")                                     # a second "send it" has no draft to act on
        self.press.assert_called_once()

    def test_hinglish_yes_and_no(self):
        self.send("rahul at gmail dot com ko mail bhejo ki kal meeting hai")
        self.assertIn("Not sent", self.send("mat bhejo"))
        self.press.assert_not_called()
        self.send("rahul at gmail dot com ko mail bhejo ki kal meeting hai")
        self.assertIn("Sent to", self.send("haan bhej do"))

    def test_a_topic_is_written_by_the_model_without_placeholders(self):
        self.llm.chat_stream.return_value = "Subject: Leave request\n\nHello,\n\nI would like two days of leave.\n\nRegards,\n[Your Name]"
        self.send("write an email to boss@example.com to ask for two days of leave")
        draft = self._opened()
        self.assertEqual(draft["su"], "Leave request")
        self.assertIn("two days of leave", draft["body"])
        self.assertNotIn("[", draft["body"])

    def test_named_browser_is_used(self):
        self.send("open brave and compose an email to amit@yahoo.com saying hi")
        self.assertEqual(self.actions.apps.navigate.call_args.args[0], "brave")
        self.actions.open_url.assert_not_called()

    def test_unclear_address_is_asked_for_and_then_used(self):
        reply = self.send("send an email to Rahul saying the report is ready")
        self.assertIn("not an email address", reply)
        self.actions.open_url.assert_not_called()
        reply = self.send("it's rahul dot verma at gmail dot com")
        self.assertEqual(self._opened()["to"], "rahul.verma@gmail.com")
        self.assertEqual(self._opened()["body"], "The report is ready")

    def test_a_request_with_no_recipient_asks_who(self):
        # the way it was really said to the running app
        reply = self.send("Can you open Brave browser and search gmail.com and compose our leave mail for me?")
        self.assertIn("Who should I send it to", reply)
        self.actions.apps.navigate.assert_not_called()
        self.llm.chat_stream.return_value = "Subject: Leave request\n\nHello,\n\nI request leave.\n\nRegards"
        self.send("manager at example dot com")
        self.assertEqual(self.actions.apps.navigate.call_args.args[0], "brave")
        self.assertIn("leave email", self.llm.chat_stream.call_args.args[0][1]["content"])
        self.assertIn("to=manager%40example.com", self.actions.apps.navigate.call_args.args[1])
        self.assertIn("Who should I send it to", self.send("write a mail"))
        self.assertIn("Cancelled", self.send("cancel"))

    def test_sentences_from_the_second_real_session(self):
        for said in ("Can you open Brave browser for me and write a mail and compose it?",
                     "Can you open Brave browser for me and compose a mail?",
                     "Open Brave browser and compose a mail using hardnessing",
                     "Open Brave browser for me and compose a mail by searching"):
            request = mail.parse(said)
            self.assertEqual((request["to"], request["browser"], request["body"]), ("", "Brave", ""), said)
        fever = mail.parse("Open Brave Browser and search gmail.com and compose a mail that I will not be able "
                           "to come tomorrow due to high fever.")
        self.assertEqual(fever["body"], "I will not be able to come tomorrow due to high fever")
        self.assertIn("Who should I send it to", self.send("Open Brave Browser and search gmail.com and compose a mail that "
                                                            "I will not be able to come tomorrow due to high fever."))
        self.send("teacher at school dot edu")
        url = self.actions.apps.navigate.call_args.args[1]
        self.assertIn("to=teacher%40school.edu", url)
        self.assertIn("body=I%20will%20not%20be%20able%20to%20come%20tomorrow%20due%20to%20high%20fever", url)
        self.llm.chat_stream.assert_not_called()

    def test_a_site_named_with_a_browser_is_opened_not_looked_up(self):
        for said in ("on Brave browser, search gmail.com", "The Brave browser you have opened just now, search gmail.com",
                     "search gmail.com in brave", "in chrome open gmail"):
            self.actions.apps.navigate.reset_mock()
            reply = self.send(said)
            browser, url = self.actions.apps.navigate.call_args.args
            self.assertIn(browser, ("brave", "chrome"), said)
            self.assertIn(url, ("https://gmail.com", "https://mail.google.com"), said)
            self.assertIn("I asked", reply)
        self.assertIsNone(self.brain.workflows._open_site("on brave search best pizza near me", None))

    def test_missing_message_is_asked_for(self):
        self.assertIn("What should the email", self.send("send a mail to x@y.com"))
        self.send("say that the meeting moved to five")
        self.assertEqual(self._opened()["body"], "The meeting moved to five")

    def test_nothing_is_sent_when_the_draft_cannot_be_seen(self):
        self.seen.return_value = None
        reply = self.send("send an email to rahul@gmail.com saying hello")
        self.assertIn("Nothing was sent", reply)
        self.assertIsNone(self.brain.workflows.pending)
        self.seen.return_value = 101
        self.send("send an email to rahul@gmail.com saying hello")
        self.window.return_value = None                          # the tab was closed before "send it"
        self.assertIn("sent nothing", self.send("yes"))
        self.press.assert_not_called()

    def test_nothing_is_sent_when_the_window_is_not_in_front_or_changed(self):
        self.send("send an email to rahul@gmail.com saying hello")
        self.front.return_value = False
        self.assertIn("sent nothing", self.send("send it"))
        self.press.assert_not_called()
        self.front.return_value = True
        self.still.return_value = False                          # another tab took over at the last moment
        self.assertIn("sent nothing", self.send("send it"))
        self.press.assert_not_called()

    def test_an_unconfirmed_result_is_not_called_sent(self):
        self.send("send an email to rahul@gmail.com saying hello")
        self.gone.return_value = False
        reply = self.send("yes")
        self.assertNotIn("Sent to", reply)
        self.assertIn("still looks open", reply)

    def test_access_levels(self):
        policy = ultron_policy.install(self.cfg)
        policy.set_access("read")
        self.assertIn("Computer control", self.send("send an email to rahul@gmail.com saying hello"))
        self.actions.open_url.assert_not_called()
        policy.set_access("control")
        self.send("send an email to rahul@gmail.com saying hello")
        policy.set_access("read")                                # access withdrawn between the draft and "send it"
        self.assertIn("Computer control", self.send("send it"))
        self.press.assert_not_called()


class EveryBrain(MailBase):
    """The email command does not depend on which brain is selected, and a request the
    built-in command does not recognise can still become a draft through the model's tool."""

    def test_built_in_command_runs_before_any_brain(self):
        for provider in ("ollama", "gemini", "openai"):
            self.brain.cfg.set("brain", "provider", provider)
            self.actions.open_url.reset_mock()
            self.llm.chat_stream.reset_mock()
            reply = self.send("send an email to rahul@gmail.com saying hello")
            self.assertIn("draft is open", reply, provider)
            self.assertEqual(self._opened()["to"], "rahul@gmail.com", provider)
            self.llm.chat_stream.assert_not_called()             # no model decided anything
            self.assertIn("Not sent", self.send("cancel"))

    def _tools(self, query="please get a mail ready for my teacher"):
        import threading
        from ultron_tools import Tools
        return Tools(self.actions, self.data, query, lambda event: None, threading.Event(), effects={},
                     workflows=self.brain.workflows)

    def _call(self, tools, **arguments):
        import json
        return json.loads(tools.execute({"function": {"name": "draft_email", "arguments": arguments}}))

    def test_tool_is_offered_only_for_email_requests_and_takes_three_fields(self):
        names = {s["function"]["name"]: s["function"] for s in self._tools().schemas()}
        self.assertEqual(names["draft_email"]["parameters"]["required"], ["to", "subject", "body"])
        self.assertNotIn("draft_email", self._tools("what is the weather").names)
        single = names["web_search"]["parameters"]
        self.assertEqual((single["required"], list(single["properties"])), (["query"], ["query"]))   # other tools unchanged

    def test_tool_opens_a_draft_and_leaves_sending_to_the_user(self):
        tools = self._tools("open brave and get a mail ready for my teacher")
        result = self._call(tools, to="teacher at school dot edu", subject="Absent tomorrow", body="I have a fever.")
        self.assertTrue(result["ok"])
        self.assertIn("NOT been sent", result["result"]["message"])
        browser, url = self.actions.apps.navigate.call_args.args
        self.assertEqual(browser, "brave")
        self.assertIn("to=teacher%40school.edu", url)
        self.press.assert_not_called()
        again = self._call(tools, to="teacher at school dot edu", subject="Absent tomorrow", body="I have a fever.")
        self.assertFalse(again["ok"])                              # an identical repeat is blocked
        self.assertEqual(self.actions.apps.navigate.call_count, 1)
        self.assertIn("Sent to teacher@school.edu", self.send("send it"))   # the user's own confirmation
        self.press.assert_called_once()

    def test_tool_refuses_a_name_and_respects_access(self):
        tools = self._tools()
        result = self._call(tools, to="my teacher", subject="Hi", body="Hello")
        self.assertFalse(result["ok"])
        self.assertIn("not an email address", result["error"])
        ultron_policy.install(self.cfg).set_access("read")
        result = self._call(tools, to="a@b.com", subject="Hi", body="Hello")
        self.assertFalse(result["ok"])
        self.actions.open_url.assert_not_called()
        self.assertFalse(self._call(tools, to="a@b.com", subject="Hi")["ok"])     # a missing field is rejected


class MisheardSpeech(MailBase):
    """Sentences exactly as Whisper wrote them in the third and fourth real sessions. Both were
    then typed into a Google search in Brave, whole, because nothing recognised them as email."""

    SICK = ("Open Brave browser for me, search gmail.com and compose on mail regarding I am sick today "
            "and won't be able to attend the meeting")
    FEVER = "Open Brave browser and search even.com and compose a mail and I will not be able to come tomorrow due to high fever."

    def test_they_are_email_requests(self):
        sick, fever = mail.parse(self.SICK), mail.parse(self.FEVER)
        self.assertEqual((sick["browser"], sick["to"]), ("Brave", ""))
        self.assertIn("I am sick today", sick["topic"])
        self.assertEqual(fever["body"], "I will not be able to come tomorrow due to high fever")
        late = mail.parse("search even.com then write the mail to rahul at gmail dot com that I am late")
        self.assertEqual((late["to"], late["body"]), ("rahul@gmail.com", "I am late"))

    def test_nothing_is_searched_and_the_address_is_asked_for(self):
        for said in (self.SICK, self.FEVER):
            self.assertIn("Who should I send it to", self.send(said), said)
            self.actions.apps.navigate.assert_not_called()       # the instruction is not handed to the browser
            self.actions.open_url.assert_not_called()
            self.actions.search.assert_not_called()
            self.send("cancel")

    def test_questions_and_documents_are_still_not_email(self):
        for said in ("how do I compose a mail in gmail", "did you send the mail", "open word and compose a mail",
                     "open notepad and write an email to rahul about leave", "write a paragraph about mail"):
            self.assertIsNone(mail.parse(said), said)

    def test_browser_command_never_searches_a_whole_instruction(self):
        reply = self.brain._browser_command("brave browser, search gmail.com and type a note for my boss")
        self.assertIn("just the search or website first", reply)
        self.actions.apps.navigate.assert_not_called()
