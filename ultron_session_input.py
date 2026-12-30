"""Local, literal dictation only. No shell, clipboard, model or general key commands."""
import ctypes
from ctypes import wintypes as wt
import re
import time

import ultron_policy
from ultron_task import Cancelled


def literal(text):
    from ultron_dictation import parse
    from ultron_workflows import parse_request
    text = re.sub(r"^move (?:the |my )?(?:mouse|cursor)(?: pointer)? to (?:the )?"
                  r"(?:blank |empty )?notepad(?: editor)?[,\s]+(?:and |then )?type ",
                  "type in Notepad: ", text.strip(), flags=re.I)
    parsed = parse(text)
    if not parsed or parsed[0] != "Notepad" or not parsed[1] or parse_request(text):
        return None
    value = parsed[1]
    if not value.isprintable() or len(value) > 500 or any(ord(c) > 65535 for c in value):
        return None
    return value


class _Keyboard(ctypes.Structure):
    _fields_ = [("vk", wt.WORD), ("scan", wt.WORD), ("flags", wt.DWORD),
                ("time", wt.DWORD), ("extra", ctypes.c_size_t)]


class _Input(ctypes.Structure):
    # INPUT's union is sized for MOUSEINPUT (five DWORDs plus aligned ULONG_PTR).
    _fields_ = [("kind", wt.DWORD), ("key", _Keyboard), ("padding", wt.DWORD * 2)]


class _Focus(ctypes.Structure):
    _fields_ = [("size", wt.DWORD), ("flags", wt.DWORD), ("active", wt.HWND),
                ("focus", wt.HWND), ("capture", wt.HWND), ("menu", wt.HWND),
                ("move_size", wt.HWND), ("caret_window", wt.HWND), ("caret", wt.RECT)]


def _send(ch):
    events = (_Input * 2)()
    for event, flags in zip(events, (4, 6)):  # KEYEVENTF_UNICODE, then KEYUP
        event.kind = 1
        event.key = _Keyboard(0, ord(ch), flags, 0, 0)
    if ctypes.windll.user32.SendInput(2, events, ctypes.sizeof(_Input)) != 2:
        raise RuntimeError("Keyboard input was interrupted.")


def _type(doc, text, check):
    import win32gui as gui
    import win32process
    from ultron_editors import _np_send
    from ultron_pointer import mouse
    hwnd = doc.hwnd
    root = gui.GetAncestor(hwnd, 2)
    pid = win32process.GetWindowThreadProcessId(hwnd)[1]
    user = ctypes.windll.user32
    def guard():
        check()
        if any(user.GetAsyncKeyState(k) & 0x8000 for k in (1, 2, 16, 17, 18, 27, 91, 92)):
            raise Cancelled("Stopped on user input.")
        info = _Focus()
        info.size = ctypes.sizeof(info)
        if not (doc.alive() and gui.IsWindowVisible(hwnd) and gui.GetForegroundWindow() == root
                and win32process.GetWindowThreadProcessId(hwnd)[1] == pid
                and user.GetGUIThreadInfo(0, ctypes.byref(info)) and info.focus == hwnd):
            raise Cancelled("Stopped because the Notepad editor lost focus.")

    check()
    if doc.read() != "":
        raise Cancelled("The editor is no longer blank.")
    if gui.GetForegroundWindow() != root:
        gui.SetForegroundWindow(root)
    time.sleep(.22)
    guard()
    x, y, right, bottom = gui.GetWindowRect(hwnd)
    point = ((x + right) // 2, (y + bottom) // 2)
    if gui.WindowFromPoint(point) != hwnd:
        raise Cancelled("The Notepad editor is covered.")
    start = gui.GetCursorPos()
    for i in range(1, 17):
        guard()
        t = i / 16
        t = t * t * (3 - 2 * t)
        mouse.move_to(*(round(a + (b - a) * t) for a, b in zip(start, point)))
        time.sleep(.016)
    for i, ch in enumerate(text):
        time.sleep(.12)
        guard()
        if (gui.GetCursorPos() != point or doc.read() != text[:i]
                or _np_send(hwnd, 0xB0) != (i | i << 16)):  # EM_GETSEL
            raise Cancelled("Stopped because the pointer, editor or caret changed.")
        guard()
        _send(ch)
        for _ in range(40):
            time.sleep(.025)
            guard()
            if doc.read() == text[:i + 1]:
                break
        else:
            raise Cancelled("Could not verify the last character. No automatic retry.")
    return doc.read() == text


def run_literal(brain, text, run):
    from ultron_editors import new_document
    policy = ultron_policy.current
    grant = policy.control_grant() if policy else None
    if not grant:
        return None
    value = literal(text)
    if value is None:
        return None

    def check():
        if run.cancel.is_set() or policy is not ultron_policy.current or policy.control_grant() is not grant:
            raise Cancelled("Session control stopped.")

    run.task.intent, run.task.app = "desktop_control", "Notepad"
    try:
        with run.step("Locate a blank Notepad editor", "freefall") as step:
            check()
            doc = new_document("Notepad", brain.actions.app, run.cancel)
            if doc.read() != "":
                raise Cancelled("No blank Notepad editor.")
            step.verified("Blank Notepad editor")
        with run.step("Move pointer and type with the keyboard", "type") as step:
            if not _type(doc, value, check):
                raise RuntimeError("Text did not match.")
            doc.text = value
            brain.workflows.adopt(doc)
            step.verified(f"Read back all {len(value)} characters.")
        return "Typed and verified the text in Notepad. It is unsaved."
    except Cancelled as exc:
        run.cancel.set()
        return f"{exc} Check Notepad before retrying."
    except Exception as exc:
        brain.log(f"Session input stopped ({type(exc).__name__}).", "red")
        return "I couldn't verify the keyboard input. Check Notepad before retrying."
