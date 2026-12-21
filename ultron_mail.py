"""Email through Gmail in the browser.

Ultron opens Gmail's own compose page with the recipient, subject and message filled in,
reads the address back, and presses Send only after the user says so. No password, token
or mail API is used: the browser's existing Gmail sign-in does the sending.
"""
from __future__ import annotations

import re
import time
import urllib.parse

from ultron_task import strip_wake

MAX_BODY = 1500            # the whole draft travels in the address, which has a practical length limit
COMPOSE_TITLE = "compose mail"   # Gmail's compose page titles its tab "Compose Mail - you@gmail.com - Gmail"

ADDRESS = re.compile(r"[a-z0-9][a-z0-9._%+-]*@[a-z0-9-]+(?:\.[a-z0-9-]+)+")
_SPOKEN = (
    (r"\s*\b(?:at the rate of|at the rate|at\s*the\s*rate|at sign|at)\b\s*", "@"),
    (r"\s*\b(?:dot|period|point)\b\s*", "."),
    (r"\s*\bunderscore\b\s*", "_"),
    (r"\s*\b(?:dash|hyphen|minus)\b\s*", "-"),
    (r"\s*\bplus\b\s*", "+"),
)
_BROWSERS = r"brave|chrome|edge|firefox"
# Words that may come before the request itself: "open browser, search gmail, open gmail.com and ..."
_LEAD = re.compile(rf"(?:(?:please|kindly|can you|could you|would you|will you|i need you to|i want you to|for me|for us|you have opened|just now|open|launch|start|go to|goto|search(?: for)?|visit|the|my|a|"
                   rf"browser|web browser|{_BROWSERS}|google|g\s?mail(?:\.\w+| dot com)?|googlemail(?:\.\w+)?|mail\.google\.com|website|site|it|"
                   rf"in|on|and|then|aur|phir|kholo|khol do|kholkar|mein|me|par|pe|jao|ja kar)[\s,.]*)*", re.I)
_MAIL = r"(?:e-?mails?|mails?|gmail)"
_SAY = (r"(?:saying|that says|which says|and (?:say|write|tell (?:him|her|them))|telling (?:him|her|them)|"
        r"with (?:the )?(?:message|body|text)|message|body)\s+(?:that\s+)?")
_TOPIC = r"(?:about|regarding|asking|requesting|inviting|thanking|reminding|informing|to (?:ask|tell|inform|invite|thank|remind|request|say|let)\b)"
_SEND_TAIL = r"(?:[\s,.]*(?:and|then|aur|phir)?\s*(?:send it|send the (?:e-?mail|mail)|send|bhej do|bhejo)[\s.!]*)?"
_END = r"[\s.!?।]*$"
_ENGLISH = re.compile(
    rf"(?:send|write|compose|draft|shoot|drop|create|make)\s+(?:an?\s+|on\s+|one\s+|ek\s+)?(?:new\s+)?{_MAIL}\s+(?:to|for)\s+(?P<to>.+?)"
    rf"(?:[\s,]+(?:with\s+)?(?:the\s+)?subject(?:\s+(?:line|as|is))?\s+(?P<subject>.+?))?"
    rf"(?:[\s,]+{_SAY}(?P<body>.+?)|[\s,]+(?P<topic>{_TOPIC}.+?))?{_SEND_TAIL}{_END}", re.I | re.S)
_VERB = re.compile(      # "email rahul at gmail dot com saying ..."
    rf"(?:e-?mail|mail)\s+(?P<to>.+?)(?:[\s,]+(?:with\s+)?(?:the\s+)?subject(?:\s+(?:line|as|is))?\s+(?P<subject>.+?))?"
    rf"(?:[\s,]+{_SAY}(?P<body>.+?)|[\s,]+(?P<topic>{_TOPIC}.+?)){_SEND_TAIL}{_END}", re.I | re.S)
_HINGLISH = re.compile(  # "rahul at gmail dot com ko mail bhejo ki kal meeting hai"
    rf"(?P<to>.+?)\s+ko\s+(?:ek\s+)?{_MAIL}\s+(?:bhej\w*|kar\w*|likh\w*|send)(?:\s+(?:do|dena|dijiye))?"
    rf"(?:[\s,]+(?:ki|ke|jis\s*m(?:e|ein)\s+likh\w*(?:\s+ho)?(?:\s+ki)?|aur\s+(?:likh\w*|bol\w*|kah\w*)(?:\s+ki)?|saying)\s+(?P<body>.+?)"
    rf"|[\s,]+(?P<topic>.+?\s+ke\s+ba+re\s+m(?:e|ein)\b.*?|about\s+.+?))?{_SEND_TAIL}{_END}", re.I | re.S)

# Filler heard in real requests: "... compose a mail and compose it", "... by searching", "... for me"
_FILLER = (r"(?:[\s,]+(?:and\s+)?(?:(?:compose|write|draft|type|open)\s+it|by\s+searching(?:\s+\w+){0,3}|using\s+\S+|"
           r"in\s+(?:it|gmail)|there|for\s+(?:me|us)))*")
_NO_ADDRESS = re.compile(   # "compose a leave mail for me", "compose a mail that I will not come tomorrow": no recipient yet
    rf"(?:send|write|compose|draft|create|make|prepare)\s+(?:(?:an?|on|our|my|the|one|ek)\s+)?(?:new\s+)?"
    rf"(?P<kind>(?:(?!(?:about|on|regarding|for|to|in|of|with|and|paragraph|essay|note|poem|story|letter|article|report|summary)\b)"
    rf"[\w'-]+\s+){{0,2}}?)"
    rf"(?:e-?mail|mail){_FILLER}"
    rf"(?:[\s,]+(?:that says|which says|saying|that)\s+(?P<body>.+?)"
    rf"|[\s,]+(?P<topic>(?:about|regarding|asking|requesting|to (?:ask|tell|inform|request))\b.+?))?"
    rf"{_SEND_TAIL}{_END}", re.I | re.S)

# Last resort for speech that came through mangled ("search even.com and compose on mail regarding ...").
# Anything that asks to compose a mail is an email request, never a web search for the whole sentence.
_LOOSE = re.compile(r"\b(?:send|write|compose|draft|prepare)\s+(?P<between>(?:[\w'-]+\s+){0,2}?)(?:e-?mail|mail)\b(?P<rest>.*)$", re.I | re.S)
_NOT_A_REQUEST = re.compile(r"\b(?:how|what|why|when|where|who|which|should i|do i|can i|did|does|is it|notepad|word|excel|"
                            r"power\s*point|document|file|slide|sheet|paragraph|essay|letter|story|poem|article|report|about)\b", re.I)

YES = re.compile(r"(?:yes|yeah|yep|ok|okay|sure|haan|ha|ji|ji haan|theek hai|go ahead|do it|confirm|confirmed|"
                 r"(?:yes[,\s]+|haan[,\s]+)?(?:please\s+)?(?:send|send it|send the (?:e-?mail|mail)|bhej do|bhejo|bhej dijiye)(?:\s+now|\s+please)?)", re.I)
NO = re.compile(r"(?:no|nope|nahi|nahin|mat bhejo|mat bhejna|cancel|cancel it|stop|don't send|do not send|don't|"
                r"never mind|nevermind|skip|rehne do|discard)(?:\s+it)?", re.I)


def spoken_address(text: str) -> str:
    """'Rahul dot sharma at gmail dot com' -> 'rahul.sharma@gmail.com'. '' when it is not an address."""
    said = (text or "").strip().lower().strip(" .,!?;:\"'“”<>()")
    said = re.sub(r"\bg\s+mail\b", "gmail", said)
    for pattern, sign in _SPOKEN:
        said = re.sub(pattern, sign, said)
    said = re.sub(r"\s+", "", said).rstrip(".")
    return said if ADDRESS.fullmatch(said) else ""


def parse(text: str):
    """A request to email someone: {to, heard, subject, body, topic, browser, send} or None.
    `to` is '' when the address was not understood; `heard` is what was said in its place."""
    ask = strip_wake(text).strip()
    for pattern in (_ENGLISH, _VERB, _HINGLISH):
        found = pattern.search(ask)
        if not found:
            continue
        lead, heard = ask[:found.start()], found["to"].strip(" ,")
        if pattern is _HINGLISH:
            # the verb comes last, so whatever was said before the address is inside the match
            tail = re.search(r"(\S+(?:\s+(?:dot|at|underscore|dash|hyphen|plus|at the rate(?: of)?)\s+\S+)*)\s*$", heard, re.I)
            if _LEAD.fullmatch(lead + heard[:tail.start()]):
                lead, heard = lead + heard[:tail.start()], tail[1]
        if not _LEAD.fullmatch(lead):
            continue
        if pattern is _VERB and not spoken_address(heard):
            continue                            # "mail me the report" is not this
        browser = re.search(rf"\b({_BROWSERS})\b", lead, re.I)
        groups = found.groupdict()
        return {"to": spoken_address(heard), "heard": heard,
                "subject": (groups.get("subject") or "").strip(" .,\"“”"),
                "body": (groups.get("body") or "").strip(" \"“”"),
                "topic": (groups.get("topic") or "").strip(" .\"“”"),
                "browser": browser[1].capitalize() if browser else "",
                "send": bool(re.search(r"\b(?:send it|send the (?:e-?mail|mail)|send|bhej do|bhejo)[\s.!]*$", found[0], re.I))
                        and bool(groups.get("body") or groups.get("topic"))}
    found = _NO_ADDRESS.search(ask)
    if found and _LEAD.fullmatch(ask[:found.start()]):
        kind = found["kind"].strip()
        topic = " ".join(p for p in ((kind + " email") if kind else "", (found["topic"] or "").strip(" .")) if p)
        browser = re.search(rf"\b({_BROWSERS})\b", ask[:found.start()], re.I)
        return {"to": "", "heard": "", "subject": "", "body": (found["body"] or "").strip(" .\"“”"), "topic": topic,
                "browser": browser[1].capitalize() if browser else "", "send": False}
    found = _LOOSE.search(ask)
    if found and not _NOT_A_REQUEST.search(ask[:found.start()] + " " + found["between"]):
        rest = re.sub("^" + _FILLER, "", found["rest"], flags=re.I).strip(" ,.!?")
        rest = re.sub(r"[\s,.]*(?:and\s+|then\s+)?(?:send it|send the (?:e-?mail|mail))[\s.!]*$", "", rest, flags=re.I)
        to = re.match(r"(?:to|for)\s+(?P<to>.+?)(?=[\s,]+(?:saying|that|regarding|about|with|and)\b|$)", rest, re.I)
        heard = to["to"].strip(" ,") if to and to["to"].lower() not in ("me", "us") else ""
        rest = rest[to.end():].strip(" ,") if to else rest
        said = re.match(r"(?:saying|that says|which says|that|and|,)\s+(?:that\s+)?(?P<body>.+)", rest, re.I | re.S)
        topic = re.match(r"(?:regarding|about|on|for)\s+.+", rest, re.I | re.S)
        browser = re.search(rf"\b({_BROWSERS})\b", ask[:found.start()], re.I)
        return {"to": spoken_address(heard), "heard": heard, "subject": "",
                "body": said["body"].strip(" .\"“”") if said else "",
                "topic": (topic[0] if topic else "" if said else rest).strip(" ."),
                "browser": browser[1].capitalize() if browser else "", "send": False}
    return None


def subject_from(body: str) -> str:
    first = re.split(r"(?<=[.!?।])\s|\n", body.strip(), maxsplit=1)[0].strip(" .!?।")
    words = first.split()
    short = " ".join(words[:8]) + ("…" if len(words) > 8 else "")
    return (short[:1].upper() + short[1:])[:78] or "Hello"


def compose_url(to: str, subject: str, body: str) -> str:
    if not ADDRESS.fullmatch(to):
        raise ValueError("That is not an email address.")
    query = urllib.parse.urlencode({"view": "cm", "fs": "1", "tf": "1", "to": to, "su": subject, "body": body},
                                   quote_via=urllib.parse.quote)
    return "https://mail.google.com/mail/?" + query


# ── the browser window. Tests patch everything below. ─────────────
def compose_window():
    """The visible window whose active tab is Gmail's compose page, or None."""
    try:
        import win32gui as gui
    except Exception:
        return None
    found = []

    def collect(hwnd, _):
        if gui.IsWindowVisible(hwnd) and COMPOSE_TITLE in gui.GetWindowText(hwnd).casefold():
            found.append(hwnd)
        return True
    try:
        gui.EnumWindows(collect, None)
    except Exception:
        return None
    return found[0] if found else None


def wait_for_compose(timeout=12.0, cancel=None):
    deadline = time.monotonic() + timeout
    while True:
        hwnd = compose_window()
        if hwnd or time.monotonic() >= deadline:
            return hwnd
        if cancel is not None:
            if cancel.wait(.3):
                return None
        else:
            time.sleep(.3)


def is_compose(hwnd) -> bool:
    try:
        import win32gui as gui
        return bool(gui.IsWindow(hwnd)) and COMPOSE_TITLE in gui.GetWindowText(hwnd).casefold()
    except Exception:
        return False


def focus(hwnd) -> bool:
    """Bring the compose window to the front. True only if it really is in front afterwards."""
    try:
        import win32con as con
        import win32gui as gui
        if gui.IsIconic(hwnd):
            gui.ShowWindow(hwnd, con.SW_RESTORE)
        try:
            gui.SetForegroundWindow(hwnd)
        except Exception:
            pass
        time.sleep(.4)
        return gui.GetForegroundWindow() == hwnd
    except Exception:
        return False


def press_send() -> None:
    """Ctrl+Enter, Gmail's own Send shortcut, to the window in front."""
    import ctypes
    user32 = ctypes.windll.user32
    control, enter, up = 0x11, 0x0D, 0x2
    user32.keybd_event(control, 0, 0, 0)
    user32.keybd_event(enter, 0, 0, 0)
    user32.keybd_event(enter, 0, up, 0)
    user32.keybd_event(control, 0, up, 0)


def closed_after_send(hwnd, timeout=8.0, cancel=None) -> bool:
    """True once the window stops showing the compose page (Gmail leaves it after sending)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not is_compose(hwnd):
            return True
        if cancel is not None and cancel.wait(.3):
            return False
        if cancel is None:
            time.sleep(.3)
    return False
