"""Follow-up edits of Excel and PowerPoint files, and recall of older conversations.

Simulated tests only: Office is a small in-memory stand-in for the COM objects,
the model is a mock and every database is a temporary file.
"""
import threading
import unittest
from unittest.mock import Mock

import ultron_workflows as wf
from test_ultron_engine import Base
from ultron_editors import EditorError, OfficeDoc, slides_text, table_text


# ── in-memory stand-ins for the Office object model ───────────────
class _Cell:
    def __init__(self):
        self.Value2, self.NumberFormat = None, "General"


class _Used:
    def __init__(self, sheet):
        self._sheet = sheet

    @property
    def Value2(self):
        filled = {k: c for k, c in self._sheet.cells.items() if c.Value2 is not None}
        if not filled:
            return None
        rows, cols = max(r for r, _ in filled), max(c for _, c in filled)
        if (rows, cols) == (1, 1):
            return filled[(1, 1)].Value2
        return tuple(tuple(getattr(filled.get((r, c)), "Value2", None) for c in range(1, cols + 1)) for r in range(1, rows + 1))

    def ClearContents(self):
        self._sheet.cells.clear()


class _Sheet:
    def __init__(self):
        self.cells = {}
        self.UsedRange = _Used(self)

    def Cells(self, r, c):
        return self.cells.setdefault((r, c), _Cell())


class _Excel:
    def __init__(self):
        self.sheet, self.added = _Sheet(), 0
        self.Visible = False
        book = Mock()
        book.Name = "Book1"
        book.Worksheets = lambda index: self.sheet
        self.Workbooks = Mock()
        self.Workbooks.Add.side_effect = lambda: (setattr(self, "added", self.added + 1), book)[1]


class _Text:
    def __init__(self):
        self.Text = ""


class _Slide:
    def __init__(self, deck):
        self._deck = deck
        self._shapes = {1: _Text(), 2: _Text()}

    def Shapes(self, index):
        shape = Mock()
        shape.TextFrame.TextRange = self._shapes[index]
        return shape

    def Delete(self):
        self._deck.pages.remove(self)


class _Slides:
    def __init__(self):
        self.pages = []

    @property
    def Count(self):
        return len(self.pages)

    def Add(self, index, layout):
        page = _Slide(self)
        self.pages.insert(index - 1, page)
        return page

    def __call__(self, index):
        return self.pages[index - 1]


class _PowerPoint:
    def __init__(self):
        self.slides = _Slides()
        self.Visible = False
        deck = Mock()
        deck.Name = "Presentation1"
        deck.Slides = self.slides
        self.Presentations = Mock()
        self.Presentations.Add.return_value = deck


class OfficeEditors(unittest.TestCase):
    def test_excel_rewrite_replaces_the_table_in_the_same_workbook(self):
        excel = _Excel()
        doc = OfficeDoc("Excel", create=lambda prog: excel, inline=True)
        self.assertTrue(doc.write([["Item", "Cost"], ["Rent", "1000"], ["Food", "300.50"]]))
        self.assertEqual(doc.read(), "Item,Cost\nRent,1000\nFood,300.5")
        before = doc.read()
        # a shorter table must not leave the old third row behind
        self.assertTrue(doc.write([["Item", "Cost"], ["=SUM(A1)", "20"]], expect=before))
        self.assertEqual(doc.read(), "Item,Cost\n=SUM(A1),20")
        self.assertEqual(excel.sheet.cells[(2, 1)].NumberFormat, "@")       # still text, never a formula
        self.assertNotIn((3, 1), excel.sheet.cells)
        self.assertEqual(excel.added, 1)                                    # same workbook, never a second one

    def test_excel_changed_by_the_user_is_left_alone(self):
        excel = _Excel()
        doc = OfficeDoc("Excel", create=lambda prog: excel, inline=True)
        doc.write([["Item", "Cost"], ["Rent", "1000"]])
        before = doc.read()
        excel.sheet.Cells(3, 1).Value2 = "My own note"                      # the user typed into the sheet
        with self.assertRaises(EditorError):
            doc.write([["Item", "Cost"]] * 2, expect=before)
        self.assertEqual(excel.sheet.cells[(3, 1)].Value2, "My own note")
        self.assertEqual(excel.sheet.cells[(2, 1)].Value2, "Rent")

    def test_powerpoint_rewrite_does_not_pile_slides_on_slides(self):
        app = _PowerPoint()
        doc = OfficeDoc("PowerPoint", create=lambda prog: app, inline=True)
        deck = [{"title": "Solar", "bullets": ["Clean", "Cheap"]}, {"title": "Wind", "bullets": ["Tall"]}]
        self.assertTrue(doc.write(deck))
        self.assertEqual(doc.read(), "Slide 1: Solar\n- Clean\n- Cheap\nSlide 2: Wind\n- Tall")
        before = doc.read()
        self.assertTrue(doc.write(deck + [{"title": "Hydro", "bullets": ["Dams"]}], expect=before))
        self.assertEqual(app.slides.Count, 3)
        app.slides(1).Shapes(1).TextFrame.TextRange.Text = "Edited by hand"
        with self.assertRaises(EditorError):
            doc.write(deck, expect=doc.text)
        self.assertEqual(app.slides.Count, 3)

    def test_cancel_and_closed_file(self):
        excel = _Excel()
        doc = OfficeDoc("Excel", create=lambda prog: excel, inline=True)
        doc.write([["A", "B"], ["1", "2"]])
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(EditorError):
            doc.write([["A", "B"], ["3", "4"]], cancel)
        self.assertEqual(doc.read(), "A,B\n1,2")
        doc._object = Mock()
        doc._object.Worksheets.side_effect = OSError("closed")
        with self.assertRaises(EditorError):
            doc.read()

    def test_text_forms(self):
        self.assertEqual(table_text([["a", "20.0", ""], ["x, y", None, ""], ["", ""]]), 'a,20\n"x, y"')
        self.assertEqual(slides_text([{"title": "T", "bullets": ["a", " "]}]), "Slide 1: T\n- a")


class OfficeFollowUps(Base):
    def _sheet(self):
        self.llm.chat_stream.return_value = "Month,Rent,Food\nJan,1000,300\nFeb,1000,320"
        self.send("Create an Excel sheet containing a monthly expense table")
        return self.docs[-1]

    def _deck(self):
        self.llm.chat_stream.return_value = "\n".join(f"Slide {i}: Title {i}\n- point a\n- point b" for i in range(1, 4))
        self.send("Create a 3-slide presentation about solar energy")
        return self.docs[-1]

    def test_add_a_row_updates_the_same_workbook(self):
        doc = self._sheet()
        self.llm.chat_stream.return_value = "Month,Rent,Food\nJan,1000,300\nFeb,1000,320\nMar,1000,310"
        reply = self.send("add a row for March")
        self.assertIn("verified", reply)
        self.assertEqual(len(self.docs), 1)
        self.assertEqual(doc.content[-1], ["Mar", "1000", "310"])
        self.assertEqual(self.last()["intent"], "document_edit")
        sent = self.llm.chat_stream.call_args.args[0][1]["content"]
        self.assertIn("add a row for March", sent)
        self.assertIn("Jan,1000,300", sent)                  # the model edits what is really in the sheet

    def test_general_follow_ups_reach_a_spreadsheet(self):
        doc = self._sheet()
        self.llm.chat_stream.return_value = "महीना,किराया,खाना\nजनवरी,1000,300"
        self.assertIn("verified", self.send("translate it to Hindi"))
        self.assertEqual(doc.content[0][0], "महीना")
        self.assertIn("no title", self.send("change the title to Budget"))
        self.assertEqual(doc.writes, 2)

    def test_unusable_model_output_leaves_the_sheet_alone(self):
        doc = self._sheet()
        self.llm.chat_stream.return_value = "I have added the row for you."
        reply = self.send("add a row for March")
        self.assertIn("did not produce a new row", reply)
        self.assertEqual(doc.writes, 1)

    def test_slide_follow_ups(self):
        doc = self._deck()
        reply = self.send("change the title to Sunshine")
        self.assertIn("verified", reply)
        self.assertEqual(doc.content[0]["title"], "Sunshine")
        self.assertEqual(len(doc.content), 3)
        self.llm.chat_stream.return_value = "\n".join(f"Slide {i}: Title {i}\n- point a" for i in range(1, 5))
        self.assertIn("4 slides", self.send("add another slide about storage"))
        self.assertEqual(len(self.docs), 1)
        self.llm.chat_stream.return_value = "Slide 1: Only\n- one"
        self.assertIn("1 slides", self.send("delete every slide except the first"))

    def test_sheet_changed_underneath_is_reported(self):
        doc = self._sheet()
        doc.write = Mock(side_effect=EditorError("The document changed while I was working, so I left it alone."))
        self.llm.chat_stream.return_value = "Mar,1000,310"
        self.assertIn("left it alone", self.send("add a row for March"))

    # Found on the real desktop: asked for another slide, the model added bullets to the old
    # slides instead; asked to delete a slide, it also reworded one it was told to keep.
    def test_a_new_slide_is_appended_and_the_old_ones_are_not_touched(self):
        doc = self._deck()
        before = [dict(s) for s in doc.content]
        self.llm.chat_stream.return_value = "Slide 1: Storage\n- Batteries\n- Night use"
        self.assertIn("4 slides", self.send("add another slide about storage"))
        self.assertEqual(doc.content[:3], before)
        self.assertEqual(doc.content[3], {"title": "Storage", "bullets": ["Batteries", "Night use"]})

    def test_bullets_instead_of_a_slide_are_refused(self):
        doc = self._deck()
        self.llm.chat_stream.return_value = "\n".join(f"Slide {i}: Title {i}\n- point a\n- point b\n- batteries" for i in range(1, 4))
        reply = self.send("add another slide about storage")
        self.assertIn("did not produce a new slide", reply)
        self.assertEqual(doc.writes, 1)
        self.assertEqual(len(doc.content), 3)

    def test_deleting_a_slide_needs_no_model_and_keeps_the_rest(self):
        doc = self._deck()
        calls = self.llm.chat_stream.call_count
        self.assertIn("2 slides", self.send("delete the second slide"))
        self.assertEqual(self.llm.chat_stream.call_count, calls)
        self.assertEqual([s["title"] for s in doc.content], ["Title 1", "Title 3"])
        self.assertEqual(doc.content[1]["bullets"], ["point a", "point b"])
        self.assertIn("no slide 5", self.send("remove slide 5"))
        self.send("delete the last slide")
        self.assertEqual([s["title"] for s in doc.content], ["Title 1"])
        self.assertIn("only slide", self.send("delete the first slide"))
        self.assertEqual(len(doc.content), 1)

    def test_a_new_row_goes_at_the_end(self):
        doc = self._sheet()
        self.llm.chat_stream.return_value = "Mar,1000,310"
        self.assertIn("4 rows", self.send("add a row for March"))
        self.assertEqual(doc.content, [["Month", "Rent", "Food"], ["Jan", "1000", "300"], ["Feb", "1000", "320"], ["Mar", "1000", "310"]])

    def test_a_table_has_the_number_of_rows_that_was_asked_for(self):
        self.llm.chat_stream.return_value = "Item,Cost\n" + "\n".join(f"Thing {i},{i}" for i in range(1, 13))
        self.send("Create an Excel sheet with a monthly budget for a student, five rows")
        self.assertEqual(len(self.docs[-1].content), 6)          # header + five
        self.assertEqual(self.docs[-1].content[-1], ["Thing 5", "5"])

    def test_office_phrases(self):
        for phrase in ("add a row for March", "delete the second slide", "rename the Cost column to Price",
                       "sort the table by cost", "ek aur slide add karo", "now add a total row"):
            self.assertEqual(wf.parse_office_edit(phrase)[0], "rewrite", phrase)
        for phrase in ("how many rows are there", "what is on the second slide", "open brave", "thanks"):
            self.assertIsNone(wf.parse_office_edit(phrase), phrase)

    def test_table_words_do_not_touch_a_notepad_document(self):
        self.send("Open Notepad and write about robotics")
        self.llm.chat_stream.return_value = "Plain answer."
        self.brain.cfg.set("brain", "agent_enabled", False)
        self.send("delete the second slide")
        self.assertEqual(self.docs[0].writes, 1)


class EditsKeepTheLanguage(Base):
    """Found with the real model: "isko thoda short kar do" turned a Hinglish paragraph into English."""

    HINGLISH = "Robotics ka field technology aur automation ko ek sath combine karke kaam karta hai."

    def test_language_is_worked_out_without_a_model(self):
        self.assertIn("Hinglish", wf.language_note(self.HINGLISH))
        self.assertIn("Hindi in Devanagari", wf.language_note("रोबोट काम करते हैं और लोगों की मदद करते हैं।"))
        self.assertEqual(wf.language_note("The monsoon brings rain to India every year."), "")
        self.assertEqual(wf.language_note(self.HINGLISH, "Translate it into Hindi."), "")
        self.assertEqual(wf.language_note("12345"), "")

    def test_edit_prompt_names_the_language_and_translation_does_not(self):
        self.llm.chat_stream.return_value = self.HINGLISH
        self.send("Ultron, Notepad kholo aur usmein robotics ke baare mein likho")
        self.llm.chat_stream.return_value = "Robotics technology aur automation ko jodta hai."
        self.send("Isko thoda short kar do")
        system, user = (m["content"] for m in self.llm.chat_stream.call_args.args[0])
        self.assertIn("same language and script", system)
        self.assertIn("Your output must be in Hinglish too", user)
        self.llm.chat_stream.return_value = "रोबोटिक्स तकनीक और स्वचालन को जोड़ता है।"
        self.send("Ab Hindi mein translate karo")
        self.assertNotIn("must be in Hinglish", self.llm.chat_stream.call_args.args[0][1]["content"])


class OlderConversations(Base):
    def _archive(self, *turns):
        for question, answer in turns:
            self.data.append_turn(question, answer)
        return self.data.new_conversation()

    def test_relevant_exchange_from_an_archived_conversation_reaches_the_model(self):
        self._archive(("Which telescope did I buy?", "You bought a Celestron NexStar 8SE telescope."),
                      ("What is the capital of France?", "Paris."))
        self.brain.history.clear()
        self.llm.is_local.return_value = True
        got = self.brain.model_history("remind me which telescope I bought")
        self.assertEqual(len(got), 2)
        self.assertIn("earlier conversation", got[0]["content"])
        self.assertIn("Celestron", got[1]["content"])

    def test_unrelated_request_brings_nothing_back(self):
        self._archive(("Which telescope did I buy?", "You bought a Celestron NexStar 8SE telescope."))
        self.brain.history.clear()
        self.llm.is_local.return_value = True
        self.assertEqual(self.brain.model_history("write a poem about rain"), [])
        self.assertEqual(self.brain.model_history("telescope"), [])          # one shared word is not enough

    def test_archive_stays_home_with_a_cloud_brain_and_in_privacy_recall_off(self):
        self._archive(("Which telescope did I buy?", "You bought a Celestron NexStar 8SE telescope."))
        self.brain.history.clear()
        self.llm.is_local.return_value = False
        self.assertEqual(self.brain.model_history("remind me which telescope I bought"), [])
        self.llm.is_local.return_value = True
        self.cfg.set("brain", "recall_archive", False)
        self.assertEqual(self.brain.model_history("remind me which telescope I bought"), [])

    def test_deleted_conversation_is_never_recalled(self):
        ident = self._archive(("Which telescope did I buy?", "You bought a Celestron NexStar 8SE telescope."))
        self.data.delete_conversation(ident)
        self.brain.history.clear()
        self.llm.is_local.return_value = True
        self.assertEqual(self.brain.model_history("remind me which telescope I bought"), [])

    def test_summary_keeps_questions_and_the_gist_of_answers(self):
        ident = self._archive(("Which telescope did I buy?", "You bought a Celestron NexStar 8SE telescope. It has an 8 inch mirror."),
                              ("open notepad", "Launch requested for notepad."))
        row = next(r for r in self.data.conversations() if r["id"] == ident)
        self.assertIn("Which telescope did I buy?", row["summary"])
        self.assertIn("Celestron NexStar 8SE", row["summary"])
        self.assertLessEqual(len(row["summary"]), 1500)
        self.assertEqual(self.data.conversations("NexStar")[0]["id"], ident)

    def test_long_conversation_gets_a_digest_of_what_fell_out_of_the_window(self):
        self.llm.is_local.return_value = True
        self.cfg.set("brain", "history_turns", 2)
        for i in range(8):
            self.brain.history += [{"role": "user", "content": f"Question {i} about topic{i}"},
                                   {"role": "assistant", "content": f"Answer {i}."}]
        got = self.brain.model_history("and what next")
        self.assertEqual(got[0]["role"], "user")
        self.assertIn("Earlier in this conversation", got[0]["content"])
        self.assertIn("topic0", got[0]["content"])
        self.assertNotIn("topic7", got[0]["content"])        # recent turns are sent in full, not summarised
        self.assertEqual(got[1]["role"], "assistant")
        self.assertEqual(got[-1]["content"], "Answer 7.")


if __name__ == "__main__":
    unittest.main()
