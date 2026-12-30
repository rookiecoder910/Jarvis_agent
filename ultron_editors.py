"""Documents Ultron created and may keep editing: Notepad tabs and Office drafts.

Rules that hold for every editor here:
  - Ultron writes only into a document it created (a blank Notepad tab, a new Office file).
  - Text is addressed to one verified window handle or COM object, never typed
    blindly into whatever has focus, so it cannot land in another window.
  - Every write is read back; the caller is told verified / not verified.
  - Nothing is saved, sent or overwritten unless the user asks.
"""
from __future__ import annotations

import csv
import io
import os
import queue
import re
import threading
import time

import ultron_policy

EXTENSIONS = {"Notepad": ".txt", "Word": ".docx", "Excel": ".xlsx", "PowerPoint": ".pptx"}
MAX_TEXT = 20000


class EditorError(ValueError):
    """A problem the user can be told about verbatim."""


def normal(text: str) -> str:
    """Editors disagree about line endings; compare and store with plain newlines."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def clean_filename(name: str) -> str:
    name = re.sub(r"\.(?:txt|docx?|xlsx?|pptx?)$", "", name.strip().strip("\"'“”"), flags=re.I)
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip(" .")
    if not name or len(name) > 80 or name.upper() in ("CON", "PRN", "AUX", "NUL") or re.fullmatch(r"(?:COM|LPT)\d", name, re.I):
        raise EditorError("Give a file name of 1 to 80 ordinary characters.")
    return name


def documents_folder() -> str:
    try:
        import ctypes
        from ctypes import wintypes
        buffer = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buffer) == 0 and os.path.isdir(buffer.value):
            return buffer.value
    except Exception:
        pass
    return os.path.join(os.path.expanduser("~"), "Documents")


# ── Notepad ──────────────────────────────────────────────────────
def _np_send(hwnd, message, w=0, l=0):
    import win32con as con
    import win32gui as gui
    return gui.SendMessageTimeout(hwnd, message, w, l, con.SMTO_ABORTIFHUNG, 1500)[1]


def _np_valid(hwnd) -> bool:
    """Still the same kind of control, in Notepad, visible and writable."""
    try:
        import win32api
        import win32con as con
        import win32gui as gui
        import win32process
        if not gui.IsWindow(hwnd) or gui.GetClassName(hwnd) not in ("RichEditD2DPT", "Edit"):
            return False
        if not gui.IsWindowEnabled(hwnd) or gui.GetWindowLong(hwnd, con.GWL_STYLE) & (con.ES_READONLY | con.ES_PASSWORD):
            return False
        pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        proc = win32api.OpenProcess(0x410, False, pid)
        try:
            return os.path.basename(win32process.GetModuleFileNameEx(proc, 0)).lower() == "notepad.exe"
        finally:
            proc.Close()
    except Exception:
        return False


def _np_read(hwnd) -> str:
    import ctypes
    import win32con as con
    size = _np_send(hwnd, con.WM_GETTEXTLENGTH)
    buffer = ctypes.create_unicode_buffer(size + 2)
    _np_send(hwnd, con.WM_GETTEXT, size + 1, ctypes.addressof(buffer))
    return normal(buffer.value)


def _np_put(hwnd, text, start, end) -> None:
    """Replace the range [start, end) with text. One undoable edit, no clipboard, no keystrokes."""
    import ctypes
    import win32con as con
    source = ctypes.create_unicode_buffer(text.replace("\n", "\r\n"))
    _np_send(hwnd, con.EM_SETSEL, start, end)
    _np_send(hwnd, con.EM_REPLACESEL, 1, ctypes.addressof(source))


def _np_foreground_root(hwnd):
    import win32gui as gui
    return gui.GetForegroundWindow(), gui.GetAncestor(hwnd, 2)


def _np_caret(hwnd):
    """Screen position near the end of the text, for the pointer halo. None if unknown."""
    try:
        import win32gui as gui
        import ctypes
        from ultron_session_input import _Focus
        info = _Focus()
        info.size = ctypes.sizeof(info)
        if ctypes.windll.user32.GetGUIThreadInfo(0, ctypes.byref(info)) and info.caret_window == hwnd:
            return gui.ClientToScreen(hwnd, (info.caret.left, info.caret.bottom))
        return None
    except Exception:
        return None


class NotepadDoc:
    app = "Notepad"

    def __init__(self, hwnd):
        self.hwnd = hwnd
        self.text = ""          # what Ultron last wrote, with plain newlines
        self.title = "Untitled Notepad tab"
        self.saved_as = ""

    @classmethod
    def create(cls, open_app, cancel):
        from ultron_notepad import blank_editor
        return cls(blank_editor(open_app, cancel))

    def alive(self) -> bool:
        return _np_valid(self.hwnd)

    def read(self) -> str:
        if not self.alive():
            raise EditorError("That Notepad tab is no longer open.")
        return _np_read(self.hwnd)

    def _check(self, cancel):
        if cancel is not None and cancel.is_set():
            raise EditorError("Stopped. Nothing more was written.")
        ultron_policy.require("type")
        if not self.alive():
            raise EditorError("The Notepad tab closed or changed. Nothing more was written.")

    def write(self, text, cancel=None, *, visible=False, expect=None, on_caret=None, by_line=False) -> bool:
        """Replace the whole document with text. `expect` is the content the document
        must currently hold; if it changed underneath us nothing is written."""
        text = normal(text)
        if len(text) > MAX_TEXT:
            raise EditorError(f"That is longer than {MAX_TEXT:,} characters.")
        self._check(cancel)
        current = _np_read(self.hwnd)
        if expect is not None and current != normal(expect):
            raise EditorError(CHANGED)
        if visible:
            written = self._type(text, cancel, replace_from=0, replace_to=len(current.replace("\n", "\r\n")) if current else 0,
                                 on_caret=on_caret, by_line=by_line)
            if not written:
                return False
        else:
            _np_put(self.hwnd, text, 0, -1)
        ok = _np_read(self.hwnd) == text
        if ok:
            self.text = text
        return ok

    def append(self, addition, cancel=None, *, visible=False, on_caret=None) -> bool:
        addition = normal(addition)
        self._check(cancel)
        before = _np_read(self.hwnd)
        if len(before) + len(addition) > MAX_TEXT:
            raise EditorError(f"That would make the document longer than {MAX_TEXT:,} characters.")
        end = _np_send(self.hwnd, 0x000E)  # WM_GETTEXTLENGTH, in the control's own units
        if visible:
            if not self._type(addition, cancel, replace_from=end, replace_to=end, on_caret=on_caret):
                return False
        else:
            _np_put(self.hwnd, addition, end, end)
        after = _np_read(self.hwnd)
        ok = after == before + addition
        if ok:
            self.text = after
        return ok

    def _type(self, text, cancel, *, replace_from, replace_to, on_caret=None, by_line=False) -> bool:
        """Visible mode: word by word into the same handle, stopping the moment the
        window loses focus, closes, the task is cancelled or access is withdrawn."""
        import win32gui as gui
        root = gui.GetAncestor(self.hwnd, 2)
        try:
            gui.SetForegroundWindow(root)
        except Exception:
            pass
        time.sleep(.15)
        pieces = text.splitlines(keepends=True) if by_line else re.findall(r"\S+\s*|\s+", text)
        for index, piece in enumerate(pieces):
            if cancel is not None and cancel.is_set():
                return False
            if not ultron_policy.allows("type") or not self.alive():
                return False
            foreground, mine = _np_foreground_root(self.hwnd)
            if foreground != mine:
                return False   # the user switched windows: stop, never chase focus
            if not gui.IsWindowVisible(self.hwnd):
                return False
            end = _np_send(self.hwnd, 0x000E)
            if index == 0:
                if end != replace_to:
                    return False
                _np_put(self.hwnd, piece, replace_from, replace_to)
            else:
                _np_put(self.hwnd, piece, end, end)
            if by_line:
                _np_send(self.hwnd, 0x00B7)  # EM_SCROLLCARET
            if on_caret:
                spot = _np_caret(self.hwnd)
                if spot:
                    on_caret(*spot)
            time.sleep(.016 if by_line else min(.09, .009 * len(piece)))
        return True

    def save_copy(self, name, overwrite=False) -> str:
        """Notepad's own Save dialog is not automated; write a verified copy of the text instead."""
        ultron_policy.require("write_file")
        path = os.path.join(documents_folder(), clean_filename(name) + ".txt")
        if os.path.exists(path) and not overwrite:
            raise FileExistsError(path)
        text = self.read()
        with open(path, "w", encoding="utf-8", newline="\r\n") as handle:
            handle.write(text)
        with open(path, encoding="utf-8", newline="") as handle:
            if normal(handle.read()) != text:
                raise EditorError("The saved file did not match the document.")
        self.saved_as = path
        return path


# ── Office (one COM thread owns every object it created) ─────────
class _ComWorker:
    def __init__(self):
        self._jobs = queue.Queue()
        self._thread = None
        self._lock = threading.Lock()

    def call(self, function, timeout=60):
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, daemon=True, name="OfficeCOM")
                self._thread.start()
        done = threading.Event()
        box = {}
        self._jobs.put((function, box, done))
        if not done.wait(timeout):
            raise EditorError("The Office application did not respond in time.")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def _loop(self):
        import pythoncom
        pythoncom.CoInitialize()
        try:
            while True:
                function, box, done = self._jobs.get()
                try:
                    box["value"] = function()
                except Exception as problem:
                    box["error"] = problem
                done.set()
        finally:
            pythoncom.CoUninitialize()


_com = _ComWorker()


def _dispatch(prog_id):
    import win32com.client
    return win32com.client.DispatchEx(prog_id)


def parse_table(text: str) -> list[list[str]]:
    """Rows from model output written as comma- or pipe-separated lines."""
    lines = [l.strip() for l in normal(text).split("\n") if l.strip() and not re.fullmatch(r"[|\-:\s]+", l.strip())]
    lines = [l for l in lines if not l.startswith("```")]
    if lines and all("|" in l for l in lines):
        rows = [[c.strip() for c in l.strip("|").split("|")] for l in lines]
    else:
        rows = [[c.strip() for c in row] for row in csv.reader(io.StringIO("\n".join(lines)))]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2 or len(rows) > 60:
        raise EditorError("I could not turn that into a table of 2 to 60 rows.")
    width = max(len(r) for r in rows)
    if width < 2 or width > 12:
        raise EditorError("I could not turn that into a table of 2 to 12 columns.")
    return [r + [""] * (width - len(r)) for r in rows]


def parse_slides(text: str, count: int) -> list[dict]:
    slides, current = [], None
    for line in normal(text).split("\n"):
        line = line.strip().strip("*#").strip()
        if not line or line.startswith("```"):
            continue
        head = re.match(r"slide\s*\d+\s*[:.\-–]\s*(.+)", line, re.I)
        if head:
            current = {"title": head[1].strip(" *")[:120], "bullets": []}
            slides.append(current)
        elif current is not None:
            current["bullets"].append(re.sub(r"^[-•*\d.)\s]+", "", line)[:200])
    slides = [s for s in slides if s["title"]][:max(1, min(20, count))]
    if not slides:
        raise EditorError("I could not turn that into slides.")
    for slide in slides:
        slide["bullets"] = [b for b in slide["bullets"] if b][:6]
    return slides


def _cell_text(value) -> str:
    """One spreadsheet value as text. Numbers compare equal however they were typed (20, 20.0)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, str) and re.fullmatch(r"-?\d+(?:\.\d+)?", value.strip()):
        value = float(value)
    if isinstance(value, (int, float)):
        number = float(value)
        return str(int(number)) if number.is_integer() and abs(number) < 1e15 else repr(number)
    return normal(str(value)).strip()


def table_text(rows) -> str:
    """Rows as comma-separated lines, in one canonical form for comparing and for the model."""
    cleaned = []
    for row in rows or []:
        cells = [_cell_text(c) for c in (row if isinstance(row, (list, tuple)) else [row])]
        while cells and not cells[-1]:
            cells.pop()
        cleaned.append(cells)
    while cleaned and not cleaned[-1]:
        cleaned.pop()
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(cleaned)
    return out.getvalue().rstrip("\n")


def slides_text(slides) -> str:
    return "\n".join(f"Slide {i}: {s['title'].strip()}" + "".join("\n- " + b.strip() for b in s["bullets"] if b.strip())
                     for i, s in enumerate(slides, 1))


CHANGED = "The document changed while I was working, so I left it alone."


class OfficeDoc:
    """A new Word, Excel or PowerPoint file created by Ultron. Unsaved until asked."""

    def __init__(self, app, create=None, inline=False):
        if app not in ("Word", "Excel", "PowerPoint"):
            raise EditorError("Unknown document application.")
        self.app, self.text, self.saved_as = app, "", ""
        self.title = f"New {app} file"
        self._create = create or _dispatch
        self._run = (lambda f, timeout=60: f()) if inline else _com.call
        self._application = self._object = None

    def alive(self) -> bool:
        if self._object is None:
            return False
        try:
            self._run(lambda: self._object.Name, 8)
            return True
        except Exception:
            return False

    def _open(self):
        application = self._create(self.app + ".Application")
        application.Visible = True
        collection = {"Word": "Documents", "Excel": "Workbooks", "PowerPoint": "Presentations"}[self.app]
        self._application, self._object = application, getattr(application, collection).Add()
        try:
            self.title = str(self._object.Name)
        except Exception:
            pass

    def _current(self) -> str:
        """What the file holds right now, as text. Runs on the COM thread."""
        if self.app == "Word":
            return normal(str(self._object.Content.Text)).rstrip("\n")
        if self.app == "Excel":
            values = self._object.Worksheets(1).UsedRange.Value2
            if values is None:
                return ""
            if not isinstance(values, (tuple, list)):
                values = ((values,),)
            return table_text([list(r) if isinstance(r, (tuple, list)) else [r] for r in values])
        slides = []
        for index in range(1, int(self._object.Slides.Count) + 1):
            page, texts = self._object.Slides(index), []
            for shape in (1, 2):
                try:
                    texts.append(normal(str(page.Shapes(shape).TextFrame.TextRange.Text)))
                except Exception:
                    texts.append("")
            slides.append({"title": texts[0], "bullets": [b for b in texts[1].split("\n") if b.strip()]})
        return slides_text(slides)

    def _as_text(self, content) -> str:
        if self.app == "Word":
            return normal(content).rstrip("\n")
        return table_text(content) if self.app == "Excel" else slides_text(content)

    def write(self, content, cancel=None, *, expect=None, visible=False, progress=None, **_) -> bool:
        """content: text (Word), rows (Excel) or slides (PowerPoint). Replaces the draft's content.
        `expect` is the text the file must currently hold (from read()); if someone changed it
        in the meantime nothing is written."""
        ultron_policy.require("type")
        target = self._as_text(content)

        def stopped():
            if cancel is not None and cancel.is_set():
                raise EditorError("Stopped. Check the draft for partial changes.")
            ultron_policy.require("type")

        def advance(label, pause):
            if visible:
                if progress:
                    progress(label)
                time.sleep(pause)
            stopped()

        def work():
            stopped()
            rewrite = self._object is not None
            if not rewrite:
                self._open()
            elif expect is not None and self._current() != normal(expect).rstrip("\n"):
                raise EditorError(CHANGED)
            stopped()
            if self.app == "Word":
                text = normal(content)
                if visible and not rewrite and text:
                    chunks = re.findall(r".{1,36}(?:\s+|$)|.{1,36}", text, re.S)
                    for index, chunk in enumerate(chunks, 1):
                        stopped()
                        # Insert before Word's final paragraph mark.
                        end = self._object.Content.End - 1
                        caret = self._object.Range(end, end)
                        caret.InsertAfter(chunk.replace("\n", "\r"))
                        try:
                            self._object.ActiveWindow.ScrollIntoView(caret)
                        except Exception:
                            pass
                        advance(f"Writing in Word · {index}/{len(chunks)}", .045)
                else:
                    self._object.Content.Text = text.replace("\n", "\r")
                got = normal(str(self._object.Content.Text)).rstrip("\n")
                return got == text.rstrip("\n")
            if self.app == "Excel":
                sheet = self._object.Worksheets(1)
                if rewrite:
                    sheet.UsedRange.ClearContents()      # a shorter table must not leave old rows behind
                for r, row in enumerate(content, 1):
                    stopped()
                    for c, value in enumerate(row, 1):
                        cell = sheet.Cells(r, c)
                        number = re.fullmatch(r"-?\d+(?:\.\d+)?", value or "")
                        if number:
                            cell.NumberFormat = "General"
                            cell.Value2 = float(value)
                        else:
                            cell.NumberFormat = "@"   # plain text: a leading = can never become a formula
                            cell.Value2 = value
                    if visible and not rewrite:
                        try:
                            sheet.Cells(r, 1).Select()
                        except Exception:
                            pass
                    advance(f"Excel row {r}/{len(content)}", .095)
                if rewrite:
                    return self._current() == target
                first, last = sheet.Cells(1, 1).Value2, sheet.Cells(len(content), 1).Value2
                same = lambda got, want: str(got) == want or (isinstance(got, float) and re.fullmatch(r"-?\d+(?:\.\d+)?", want or "") and got == float(want))
                return bool(same(first, content[0][0]) and same(last, content[-1][0]))
            if rewrite:
                for index in range(int(self._object.Slides.Count), 0, -1):
                    self._object.Slides(index).Delete()   # replace, never pile new slides on old ones
            for index, slide in enumerate(content, 1):
                stopped()
                page = self._object.Slides.Add(index, 2)   # ppLayoutText: title + body
                page.Shapes(1).TextFrame.TextRange.Text = slide["title"]
                page.Shapes(2).TextFrame.TextRange.Text = "\r".join(slide["bullets"])
                if visible:
                    try:
                        page.Select()
                    except Exception:
                        pass
                advance(f"Slide {index}/{len(content)}", .32)
            if rewrite:
                return self._current() == target
            return (self._object.Slides.Count == len(content)
                    and str(self._object.Slides(1).Shapes(1).TextFrame.TextRange.Text) == content[0]["title"])

        ok = bool(self._run(work))
        if ok:
            self.text = target
        return ok

    def read(self) -> str:
        if self._object is None:
            return self.text
        try:
            return self._run(self._current, 10)
        except Exception:
            raise EditorError(f"That {self.app} file is no longer open.") from None

    def append(self, addition, cancel=None, **_) -> bool:
        if self.app != "Word":
            raise EditorError(f"Text can only be appended to Notepad and Word documents, not {self.app}.")
        before = self.read()
        return self.write(before + normal(addition), cancel, expect=before)

    def save_copy(self, name, overwrite=False) -> str:
        ultron_policy.require("write_file")
        path = os.path.join(documents_folder(), clean_filename(name) + EXTENSIONS[self.app])
        if os.path.exists(path) and not overwrite:
            raise FileExistsError(path)

        def work():
            if self.app == "Word":
                self._object.SaveAs2(path)
            else:
                self._object.SaveAs(path)
            return os.path.isfile(path)
        try:
            saved = self._run(work, 60)
        except EditorError:
            raise
        except Exception:
            raise EditorError(f"{self.app} could not save the file. It may have been closed.") from None
        if not saved:
            raise EditorError("The file did not appear after saving.")
        self.saved_as = path
        return path


def new_document(app, open_app, cancel):
    if app == "Notepad":
        return NotepadDoc.create(open_app, cancel)
    return OfficeDoc(app)
