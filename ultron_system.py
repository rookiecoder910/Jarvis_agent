"""System controls for Ultron: media keys, exact volume, window switching,
known folders, a bounded file search and read-only machine status.

`command(text)` answers when the text is one of these commands and returns None
otherwise, so the caller can try its other handlers. It never guesses: an
ambiguous request gets a short question back. Every action asks `ultron_policy`
first. Nothing here closes, deletes, moves, locks or shuts down anything.

All operating-system access goes through the small `_functions` in the second
half of the file, so tests patch those and never touch the real machine.
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
import re
import shutil
import subprocess
import threading
import time
from collections import deque

import ultron_policy

try:
    import psutil
except Exception:  # pragma: no cover - psutil is a project dependency
    psutil = None

VK_MEDIA_NEXT, VK_MEDIA_PREV, VK_MEDIA_STOP, VK_MEDIA_PLAY_PAUSE = 0xB0, 0xB1, 0xB2, 0xB3
VK_VOLUME_DOWN, VK_VOLUME_UP = 0xAE, 0xAF

SEARCH_DEPTH = 4          # folders below each search root
SEARCH_SECONDS = 4.0
SEARCH_ENTRIES = 20000
SEARCH_RESULTS = 8
WINDOW_LIST = 15
GPU_TTL = 5.0
VOLUME_STEP = 10

# ── understanding the request ────────────────────────────────────────────────
_LEAD = re.compile(r"^(?:(?:hey|ok|okay|please|kindly|ultron|zara|can you|could you|would you|will you)[\s,]+)+", re.I)
_TAIL = re.compile(r"(?:[\s,]+(?:please|for me|right now|now|zara|thanks|thank you))+$", re.I)

_THING = r"(?:music|song|songs|track|media|playback|audio|video|gaana|gana)"
_MEDIA = (
    ("stop", VK_MEDIA_STOP, (
        rf"stop (?:the |my |this )?{_THING}(?: playing)?",
        r"(?:gaana|gana|music|song) band (?:karo|kar do|kardo)",
    )),
    ("next-track", VK_MEDIA_NEXT, (
        r"(?:play |go to )?(?:the )?next (?:song|track|music|video|gaana|gana)",
        r"skip (?:this |the |that )?(?:song|track|video|gaana|gana)",
        r"skip to (?:the )?next(?: song| track)?",
        r"(?:agla|agli|next) (?:gaana|gana|song|track)(?: (?:chalao|bajao|lagao))?",
        r"(?:gaana|gana|song) (?:badlo|badal do|change karo)",
    )),
    ("previous-track", VK_MEDIA_PREV, (
        r"(?:play |go to |go back to )?(?:the )?(?:previous|prev) (?:song|track|music|video|gaana|gana)",
        r"(?:pichla|pichhla|pichli|previous) (?:gaana|gana|song|track)(?: (?:chalao|bajao|lagao))?",
        r"go back (?:a|one) (?:song|track)",
    )),
    ("play/pause", VK_MEDIA_PLAY_PAUSE, (
        rf"(?:pause|resume|unpause|continue|toggle) (?:the |my |this )?{_THING}",
        r"play[ /]?pause(?: (?:the )?(?:music|media|song))?",
        r"(?:gaana|gana|music|song) (?:roko|rok do|chalao|chalu karo|shuru karo)",
    )),
)

_FOLDERS = {
    "downloads": "Downloads", "download": "Downloads",
    "documents": "Documents", "document": "Documents", "docs": "Documents",
    "desktop": "Desktop",
    "pictures": "Pictures", "photos": "Pictures",
    "music": "Music",
    "videos": "Videos", "video": "Videos",
}
_BARE_FOLDERS = ("downloads", "documents")  # clear without the word "folder"
_FOLDER_NAMES = "|".join(sorted(_FOLDERS, key=len, reverse=True))
_FOLDER_EN = re.compile(
    rf"(?:open|show(?: me)?|go to|take me to|browse)(?: up)? (?P<own>(?:my |the )*)(?P<name>{_FOLDER_NAMES})(?P<word> folder| directory)?")
_FOLDER_HI = re.compile(
    rf"(?P<own>(?:mera |meri |mere )?)(?P<name>{_FOLDER_NAMES})(?P<word> folder)? (?:kholo|khol do|kholiye|dikhao)")
_FOLDER_PATH = re.compile(r"(?:open|show|browse) (?:the )?(?:folder|directory|path) (.+)", re.I)
_OPEN_PATH = re.compile(r"open ([a-z]:[\\/].*)", re.I)
_DRIVE_PATH = re.compile(r"[a-z]:[\\/]", re.I)

_EXT = re.compile(r"\.([a-z0-9]{1,5})$", re.I)
_NOT_FILE_EXT = {"com", "org", "net", "in", "io", "ai", "co", "edu", "gov", "uk", "us", "dev", "app"}
_FILE_WORD = r"(?:file|document|doc)"
_SEARCH = (
    re.compile(rf"(?:find|search for|look for|locate) (?:my |the |a )?{_FILE_WORD}(?: (?:named|called|name))? (?P<name>.+)", re.I),
    re.compile(rf"where(?:'s| is) (?:my |the )?{_FILE_WORD}(?: (?:named|called))? (?P<name>.+)", re.I),
    re.compile(rf"where(?:'s| is) (?:my |the )?(?P<name>.+?) {_FILE_WORD}", re.I),
    re.compile(rf"{_FILE_WORD} (?:dhundo|dhoondo|dhundho|khojo) (?P<name>.+)", re.I),
    re.compile(rf"(?P<name>.+?) (?:naam ki |wali |wala )?{_FILE_WORD} (?:dhundo|dhoondo|dhundho|khojo|kaha hai|kahan hai)", re.I),
)
_SEARCH_EXT = (  # no word "file": only when the name carries a file extension
    re.compile(r"(?:find|locate|search for|look for) (?:my |the )?(?P<name>.+)", re.I),
    re.compile(r"where(?:'s| is) (?:my |the )?(?P<name>.+)", re.I),
    re.compile(r"(?P<name>.+?) (?:dhundo|dhoondo|dhundho|khojo|kaha hai|kahan hai)", re.I),
)
_SEARCH_EMPTY = re.compile(rf"(?:find|search for|look for|locate) (?:my |the |a )?{_FILE_WORD}|{_FILE_WORD} (?:dhundo|dhoondo|khojo)", re.I)

_ASK = r"(?:(?:what(?:'s| is)|show(?: me)?|check|tell me|give me) )?(?:the |my |current )*"
_STATUS = (
    ("all", (
        r"(?:" + _ASK + r")?(?:system|pc|computer|laptop) (?:status|stats|health|report)",
        r"(?:" + _ASK + r")?(?:system resources|resource usage|system usage)",
        r"how(?:'s| is) (?:my |the |this )?(?:pc|computer|laptop|system|machine) (?:doing|running|performing|holding up)",
        r"(?:pc|computer|laptop|system) (?:kaisa|kaisi) (?:hai|chal raha hai|chal rahi hai)",
    )),
    ("cpu", (
        r"cpu",
        _ASK + r"(?:cpu|processor) (?:usage|load|use|utili[sz]ation|status)",
        r"how much cpu (?:am i using|is (?:being )?used|is in use)",
    )),
    ("ram", (
        r"ram",
        _ASK + r"(?:ram|memory) (?:usage|use|load)",
        _ASK + r"ram status",
        r"how much (?:ram|memory) (?:am i using|is (?:being )?used|is in use|is free|is left|do i have(?: left| free)?)",
    )),
    ("gpu", (
        r"gpu|vram",
        _ASK + r"(?:gpu|graphics card|vram|video memory) (?:usage|load|use|utili[sz]ation|status|temperature|temp|memory)",
        r"how much vram (?:am i using|is (?:being )?used|is in use|is free|is left|do i have(?: left| free)?)",
    )),
    ("battery", (
        _ASK + r"battery(?: (?:level|status|percentage|percent|life|charge))?",
        r"how much (?:battery|charge) (?:is left|do i have(?: left)?|remains|is remaining)",
        r"is (?:my |the |this )?(?:laptop|pc|computer|battery) (?:charging|plugged in)",
        r"battery (?:kitni|kitna) (?:hai|bachi hai|bacha hai)",
    )),
    ("disk", (
        _ASK + r"(?:disk|drive|storage) (?:space|usage)",
        _ASK + r"free (?:disk |drive )?space",
        r"how much (?:disk |drive |free )?(?:space|storage) (?:is left|is free|do i have(?: left| free)?)",
    )),
)

_VOLUME_SET = (
    re.compile(r"(?:set|change|turn|put|make|adjust) (?:the |my )?(?:system )?volume (?:to|at) (-?\d{1,4})(?: ?%| percent)?"),
    re.compile(r"(?:the )?volume (?:to |at )?(-?\d{1,4})(?: ?%| percent)?"),
    re.compile(r"(?:volume|awaaz|awaz|aawaz) (-?\d{1,4})(?: ?%| percent)? (?:karo|kar do|kardo|rakho)"),
)
_VOLUME_GET = re.compile(
    r"(?:what(?:'s| is) (?:the |my )?(?:current )?(?:system )?volume(?: level| at| set to)?|"
    r"(?:current )?volume level|current volume|how loud is (?:it|the volume)|"
    r"(?:volume|awaaz|awaz|aawaz) (?:kitna|kitni) hai)")
_VOLUME_HI_UP = re.compile(r"(?:awaaz|awaz|aawaz|volume) (?:badhao|badha do|badhado|tez karo|zyada karo)")
_VOLUME_HI_DOWN = re.compile(r"(?:awaaz|awaz|aawaz|volume) (?:kam karo|kam kar do|ghatao|ghata do|dheere karo|dheema karo)")

_THIS = r"(?:this|it|this window|the window|window|current window|the current window|this one)"
_SHOW_WORDS = {"minimise": "minimise", "minimize": "minimise", "maximise": "maximise", "maximize": "maximise", "restore": "restore"}
_SHOW = re.compile(r"(minimi[sz]e|maximi[sz]e|restore)(?: (.+))?")
_SHOW_HI = (
    (re.compile(r"(?:window|isko|ise|yeh window|ye window) (?:chhota|chota) (?:karo|kar do|kardo)"), "minimise"),
    (re.compile(r"(?:window|isko|ise|yeh window|ye window) (?:bada|badi|full) (?:karo|kar do|kardo)"), "maximise"),
)
_LIST = re.compile(
    r"(?:list|show(?: me)?) (?:all )?(?:the |my )?(?:open |running )?windows|"
    r"(?:what|which) windows (?:are|do i have) open|kaun ?si windows khuli hain")
_SWITCH = (  # (pattern, kind)
    (re.compile(r"(?:switch|change|jump|move)(?: over)? to (.+)"), "switch"),
    (re.compile(r"focus(?: on)? (.+)"), "focus"),
    (re.compile(r"bring (?:up )?(.+?) (?:to (?:the )?(?:front|foreground)|forward|up)"), "front"),
    (re.compile(r"go to (.+)"), "goto"),
    (re.compile(r"(.+?) (?:pe|par) (?:jao|chalo|switch karo)"), "goto"),
)
_WINDOW_WORD = re.compile(r"\b(?:windows?|app|application|program)$")
# what people say -> process name (without .exe)
_ALIASES = {
    "vs code": "code", "vscode": "code", "visual studio code": "code", "code": "code",
    "chrome": "chrome", "google chrome": "chrome",
    "edge": "msedge", "microsoft edge": "msedge",
    "firefox": "firefox", "brave": "brave",
    "explorer": "explorer", "file explorer": "explorer", "files": "explorer",
    "word": "winword", "excel": "excel", "powerpoint": "powerpnt",
    "terminal": "windowsterminal", "windows terminal": "windowsterminal",
    "command prompt": "cmd", "cmd": "cmd", "powershell": "powershell",
    "notepad": "notepad", "spotify": "spotify", "whatsapp": "whatsapp", "discord": "discord",
    "telegram": "telegram", "vlc": "vlc", "teams": "ms-teams", "task manager": "taskmgr",
}


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    for _ in range(2):
        text = text.rstrip("?!., ").strip()
        text = _LEAD.sub("", text)
        text = _TAIL.sub("", text)
    return text.strip()


def _unquote(value: str) -> str:
    return value.strip().strip("\"'`“”‘’").strip()


def _file_name(value: str) -> str:
    value = _unquote(value)
    return re.sub(r"^(?:named|called) ", "", value, flags=re.I).strip()


def _has_file_ext(name: str) -> bool:
    found = _EXT.search(name)
    return bool(found) and found.group(1).lower() not in _NOT_FILE_EXT


def _parse(text: str):
    """Return (kind, ...) for a recognised command, else None. Touches nothing."""
    raw = _clean(text)
    low = raw.lower()
    if not low:
        return None

    for label, key, patterns in _MEDIA:
        if any(re.fullmatch(p, low) for p in patterns):
            return ("media", label, key)

    for pattern in _VOLUME_SET:
        found = pattern.fullmatch(low)
        if found:
            return ("volume_set", int(found.group(1)))
    if _VOLUME_GET.fullmatch(low):
        return ("volume_get",)
    if _VOLUME_HI_UP.fullmatch(low):
        return ("volume_step", VOLUME_STEP)
    if _VOLUME_HI_DOWN.fullmatch(low):
        return ("volume_step", -VOLUME_STEP)

    # folders (before windows, so "go to downloads" is a folder)
    for pattern in (_FOLDER_EN, _FOLDER_HI):
        found = pattern.fullmatch(low)
        if found:
            name = found.group("name")
            if found.group("word") or found.group("own").strip() or name in _BARE_FOLDERS:
                return ("folder", _FOLDERS[name])
    found = _FOLDER_PATH.fullmatch(raw) or _OPEN_PATH.fullmatch(raw)
    if found:
        target = _unquote(found.group(1))
        known = re.sub(r"^(?:my |the )+", "", target.lower())
        if known in _FOLDERS:
            return ("folder", _FOLDERS[known])
        return ("path", target)

    # file search
    for pattern in _SEARCH:
        found = pattern.fullmatch(raw)
        if found and _file_name(found.group("name")):
            return ("search", _file_name(found.group("name")))
    for pattern in _SEARCH_EXT:
        found = pattern.fullmatch(raw)
        if found and _has_file_ext(_file_name(found.group("name"))):
            return ("search", _file_name(found.group("name")))
    if _SEARCH_EMPTY.fullmatch(raw):
        return ("search", "")

    for topic, patterns in _STATUS:
        if any(re.fullmatch(p, low) for p in patterns):
            return ("status", topic)

    # windows
    if _LIST.fullmatch(low):
        return ("list",)
    for pattern, action in _SHOW_HI:
        if pattern.fullmatch(low):
            return ("show", action, None)
    found = _SHOW.fullmatch(low)
    if found:
        action, target = _SHOW_WORDS[found.group(1)], (found.group(2) or "").strip()
        if not target and action != "restore":
            return ("show", action, None)
        if re.fullmatch(_THIS, target):
            return ("show", action, None)
        if target and not target.startswith(("my session", "session", "backup", "from ")):
            query, explicit = _window_query(target)
            if query:
                return ("show", action, query, explicit)
        return None
    for pattern, kind in _SWITCH:
        found = pattern.fullmatch(low)
        if found:
            query, explicit = _window_query(found.group(1))
            if not query:
                return None
            if kind == "goto" and ("." in query or "/" in query):
                return None  # a website, not a window
            return ("switch", query, kind, explicit)
    return None


def _window_query(target: str):
    """'the chrome window' -> ('chrome', True)."""
    target = re.sub(r"^(?:the |my |a )+", "", _unquote(target.lower()))
    explicit = bool(_WINDOW_WORD.search(target))
    target = _WINDOW_WORD.sub("", target).strip()
    target = re.sub(r"\b(?:one|wali|wala)$", "", target).strip()
    return target, explicit


def recognises(text: str) -> bool:
    """True when the text is phrased like one of these commands. Performs
    nothing. `command` can still return None for it, e.g. "switch to offline
    mode" when no window has that name."""
    try:
        return _parse(text) is not None
    except Exception:
        return False


def command(text: str, *, cancel=None) -> str | None:
    """Run a system-control command. None means "not one of mine"."""
    try:
        intent = _parse(text)
    except Exception:
        return None
    if intent is None:
        return None
    try:
        return _run(intent, cancel)
    except ultron_policy.Denied as error:
        return str(error)
    except Exception as error:
        return f"I couldn't do that: {error}"


def _run(intent, cancel):
    kind = intent[0]
    if kind == "media":
        ultron_policy.require("media")
        _send_key(intent[2])
        return f"Sent the {intent[1]} media key."
    if kind == "volume_set":
        return _volume_set(intent[1])
    if kind == "volume_get":
        ultron_policy.require("system")
        level = _get_volume()
        if level is None:
            return "I can't read the exact volume on this PC."
        return f"The volume is at {level[0]}%" + (", and it is muted." if level[1] else ".")
    if kind == "volume_step":
        return _volume_step(intent[1])
    if kind == "folder":
        return _open_known(intent[1])
    if kind == "path":
        return _open_path(intent[1])
    if kind == "search":
        return _search_reply(intent[1], cancel)
    if kind == "status":
        ultron_policy.require("system")
        return status(intent[1])
    if kind == "list":
        ultron_policy.require("system")
        return _list_reply()
    if kind == "show":
        return _show_reply(intent[1], intent[2], len(intent) > 3 and intent[3])
    if kind == "switch":
        return _switch_reply(intent[1], intent[2], intent[3])
    return None


# ── volume ───────────────────────────────────────────────────────────────────
def _volume_set(percent: int) -> str:
    if not 0 <= percent <= 100:
        return "Volume has to be between 0 and 100 percent."
    ultron_policy.require("media")
    if not _set_volume(percent):
        return "I can't set an exact volume on this PC. Try \"volume up\" or \"volume down\"."
    level = _get_volume()
    if level is None:
        return f"Asked Windows to set the volume to {percent}%."
    if abs(level[0] - percent) > 1:
        return f"I asked for {percent}%, but the volume reads {level[0]}%."
    return f"Volume is now {level[0]}%" + (", but it is still muted." if level[1] else ".")


def _volume_step(delta: int) -> str:
    ultron_policy.require("media")
    level = _get_volume()
    if level is not None:
        target = max(0, min(100, level[0] + delta))
        if _set_volume(target):
            after = _get_volume()
            return f"Volume is now {after[0] if after else target}%."
    _send_key(VK_VOLUME_UP if delta > 0 else VK_VOLUME_DOWN, 5)
    return f"Sent the volume {'up' if delta > 0 else 'down'} key."


# ── folders ──────────────────────────────────────────────────────────────────
def _open_known(name: str) -> str:
    ultron_policy.require("files")
    path = _known_folder(name)
    if not path or not os.path.isdir(path):
        return f"I couldn't find your {name} folder."
    _startfile(path)
    return f"Opened your {name} folder ({path})."


def _open_path(target: str) -> str:
    if not _DRIVE_PATH.match(target):
        return "Which folder? Give me its full path, for example C:\\Users\\you\\Projects."
    path = os.path.normpath(target)
    ultron_policy.require("files")
    if os.path.isfile(path):
        return f"{path} is a file, not a folder, so I left it alone."
    if not os.path.isdir(path):
        return f"There is no folder at {path}."
    _startfile(path)
    return f"Opened {path}."


# ── file search ──────────────────────────────────────────────────────────────
_SKIP_DIRS = {"node_modules", "__pycache__", "appdata", "venv", "env", "site-packages", "$recycle.bin",
              "system volume information", "windows", "program files", "program files (x86)", "programdata"}
_HIDDEN = 0x2 | 0x4          # FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM
_REPARSE = 0x400             # junctions and links: never followed


def _cancelled(cancel) -> bool:
    if cancel is None:
        return False
    try:
        if hasattr(cancel, "is_set"):
            return bool(cancel.is_set())
        return bool(cancel()) if callable(cancel) else bool(cancel)
    except Exception:
        return False


def find_files(name: str, *, cancel=None, roots=None, max_depth=None, max_seconds=None,
               max_entries=None, max_results=None):
    """Bounded, read-only search by file name.

    Returns (paths newest first, why) where why is "" for a complete search or
    "time", "entries" or "cancelled" when it stopped early.
    """
    max_depth = SEARCH_DEPTH if max_depth is None else max_depth
    max_seconds = SEARCH_SECONDS if max_seconds is None else max_seconds
    max_entries = SEARCH_ENTRIES if max_entries is None else max_entries
    max_results = SEARCH_RESULTS if max_results is None else max_results
    words = [w for w in _unquote(name).lower().replace("*", " ").replace("?", " ").split() if w]
    if not words:
        return [], ""
    started = time.monotonic()
    queue = deque()
    seen = set()
    for root in (roots if roots is not None else _search_roots()):
        key = os.path.normcase(os.path.abspath(root)) if root else ""
        if key and key not in seen and os.path.isdir(root):
            seen.add(key)
            queue.append((root, 0))
    hits, entries, why = [], 0, ""
    while queue and not why:
        folder, depth = queue.popleft()
        try:
            scan = os.scandir(folder)
        except OSError:
            continue
        with scan:
            for entry in scan:
                entries += 1
                if _cancelled(cancel):
                    why = "cancelled"
                elif entries > max_entries:
                    why = "entries"
                elif time.monotonic() - started > max_seconds:
                    why = "time"
                if why:
                    break
                try:
                    info = entry.stat(follow_symlinks=False)
                    attributes = getattr(info, "st_file_attributes", 0)
                    if entry.is_dir(follow_symlinks=False):
                        lowered = entry.name.lower()
                        if (attributes & (_HIDDEN | _REPARSE) or lowered.startswith((".", "$", "~"))
                                or lowered in _SKIP_DIRS or depth >= max_depth):
                            continue
                        queue.append((entry.path, depth + 1))
                    elif not attributes & _HIDDEN:
                        lowered = entry.name.lower()
                        if all(word in lowered for word in words):
                            hits.append((info.st_mtime, entry.path))
                except OSError:
                    continue
    hits.sort(key=lambda hit: hit[0], reverse=True)
    return [path for _mtime, path in hits[:max_results]], why


def _search_reply(name: str, cancel) -> str:
    if len(name.replace("*", "").strip()) < 2:
        return "Which file should I look for? Give me part of its name."
    ultron_policy.require("files")
    paths, why = find_files(name, cancel=cancel)
    stopped = {"time": " I stopped at the time limit, so there may be more.",
               "entries": " I stopped at the search limit, so there may be more.",
               "cancelled": " The search was cancelled before it finished."}.get(why, "")
    if not paths:
        if why == "cancelled":
            return "Search cancelled."
        return f"I found no file matching \"{name}\" in Documents, Desktop or Downloads.{stopped}"
    count = "1 file" if len(paths) == 1 else f"{len(paths)} files"
    return f"Found {count} matching \"{name}\", newest first:{stopped}\n" + "\n".join(paths)


# ── windows ──────────────────────────────────────────────────────────────────
def _tokens(value: str) -> list:
    return re.findall(r"[a-z0-9]+", value.lower())


def _match(query: str, windows, *, process_only=False):
    """Return the windows that match best (all with the same top score)."""
    tokens = _tokens(query)
    if not tokens:
        return []
    phrase = " ".join(tokens)
    wanted = {_ALIASES.get(phrase, ""), "".join(tokens), phrase} - {""}
    scored = []
    for window in windows:
        process = (window.get("process") or "").lower()
        title = (window.get("title") or "").lower()
        title_tokens = set(_tokens(title))
        if process and process in wanted:
            score = 3
        elif process_only:
            continue
        elif " ".join(_tokens(title)) == phrase:
            score = 3
        elif all(token in title_tokens or token == process for token in tokens):
            score = 2
        elif len(phrase) >= 3 and phrase in title:
            score = 1
        else:
            continue
        scored.append((score, window))
    if not scored:
        return []
    best = max(score for score, _window in scored)
    return [window for score, window in scored if score == best]


def _label(window) -> str:
    title = (window.get("title") or "").strip() or "(untitled)"
    return title if len(title) <= 70 else title[:67] + "..."


def _which(query: str, matches) -> str:
    names = "; ".join(f"{index}. {_label(window)}" for index, window in enumerate(matches[:5], 1))
    more = f" and {len(matches) - 5} more" if len(matches) > 5 else ""
    return f"{len(matches)} windows match \"{query}\": {names}{more}. Which one? Say more of its title."


def _switch_reply(query: str, kind: str, explicit: bool):
    ultron_policy.require("window")
    # "go to X" also means "open a website", so there only an app name counts.
    matches = _match(query, _windows(), process_only=(kind == "goto" and not explicit))
    if not matches:
        if kind == "front" or explicit:
            return f"I can't find an open window matching \"{query}\"."
        # "switch to offline mode", "go to youtube", "focus on your work": not a window, so not mine
        return None
    if len(matches) > 1:
        return _which(query, matches)
    window = matches[0]
    front = _foreground()
    if front and front.get("hwnd") == window["hwnd"] and not window.get("minimized"):
        return f"{_label(window)} is already in front."
    if _activate(window["hwnd"]):
        return f"{_label(window)} is now in front."
    return f"I asked Windows to bring {_label(window)} forward, but it has not come to the front. Its taskbar button may be flashing."


_SHOW_DONE = {"minimise": ("minimized", "Minimised"), "maximise": ("maximized", "Maximised"), "restore": ("normal", "Restored")}


def _show_reply(action: str, query, explicit: bool = False):
    ultron_policy.require("window")
    if query is None:
        window = _foreground()
        if not window:
            return "There is no window in front right now."
    else:
        matches = _match(query, _windows())
        if not matches:
            # "minimise the noise" is conversation, "minimise the chrome window" is not
            return f"I can't find an open window matching \"{query}\"." if explicit else None
        if len(matches) > 1:
            return _which(query, matches)
        window = matches[0]
    state = _show(window["hwnd"], action)
    wanted, done = _SHOW_DONE[action]
    if state == wanted or (action == "restore" and state in ("normal", "maximized")):
        return f"{done} {_label(window)}."
    return f"I asked Windows to {action} {_label(window)}, but it did not change."


def _list_reply() -> str:
    windows = _windows()
    if not windows:
        return "I can't see any open windows."
    lines = []
    for index, window in enumerate(windows[:WINDOW_LIST], 1):
        process = f" [{window['process']}]" if window.get("process") else ""
        lines.append(f"{index}. {_label(window)}{process}{' (minimised)' if window.get('minimized') else ''}")
    more = f"\n...and {len(windows) - WINDOW_LIST} more." if len(windows) > WINDOW_LIST else ""
    return f"Open windows ({len(windows)}):\n" + "\n".join(lines) + more


# ── status ───────────────────────────────────────────────────────────────────
_gpu_state = {"at": 0.0, "value": None, "thread": None}
_gpu_lock = threading.Lock()
_cpu_state = {"at": 0.0, "value": None}


def _gpu_refresh() -> None:
    try:
        value = _gpu()
    except Exception:
        value = None
    with _gpu_lock:
        _gpu_state["value"] = value
        _gpu_state["at"] = time.monotonic()


def _gpu_cached(wait: float = 3.5):
    """nvidia-smi is slow, so one answer serves everybody for GPU_TTL seconds.
    A stale answer is returned when the refresh does not finish within `wait`."""
    with _gpu_lock:
        if _gpu_state["at"] and time.monotonic() - _gpu_state["at"] < GPU_TTL:
            return _gpu_state["value"]
        worker = _gpu_state["thread"]
        if worker is None or not worker.is_alive():
            worker = threading.Thread(target=_gpu_refresh, name="ultron-gpu", daemon=True)
            _gpu_state["thread"] = worker
            worker.start()
    worker.join(wait)
    with _gpu_lock:
        return _gpu_state["value"]


def _cpu_quick():
    """CPU percent without waiting: the load since the previous reading."""
    now = time.monotonic()
    if _cpu_state["value"] is not None and now - _cpu_state["at"] < 0.25:
        return _cpu_state["value"]
    value = _cpu(None)
    if value is not None:
        _cpu_state.update(at=now, value=value)
    return value


def stats() -> dict:
    """Numbers for a status bar. Never raises; missing values are None."""
    out = {"cpu": None, "ram_used_gb": None, "ram_total_gb": None, "ram_percent": None,
           "gpu": None, "gpu_name": None, "vram_used_mb": None, "vram_total_mb": None, "gpu_temp": None,
           "battery": None, "plugged": None}
    try:
        value = _cpu_quick()
        out["cpu"] = None if value is None else round(float(value), 1)
    except Exception:
        pass
    try:
        memory = _memory()
        if memory:
            out["ram_used_gb"], out["ram_total_gb"], out["ram_percent"] = memory
    except Exception:
        pass
    try:
        gpu = _gpu_cached(0.3)
        if gpu:
            out.update(gpu=gpu.get("util"), gpu_name=gpu.get("name"), vram_used_mb=gpu.get("vram_used"),
                       vram_total_mb=gpu.get("vram_total"), gpu_temp=gpu.get("temp"))
    except Exception:
        pass
    try:
        battery = _battery()
        if battery:
            out["battery"], out["plugged"] = battery.get("percent"), battery.get("plugged")
    except Exception:
        pass
    return out


def _cpu_line() -> str:
    value = _cpu(0.3)
    return "CPU usage is unavailable." if value is None else f"CPU is at {value:.0f}%."


def _ram_line() -> str:
    memory = _memory()
    if not memory:
        return "Memory usage is unavailable."
    return f"Memory: {memory[0]:.1f} of {memory[1]:.1f} GB in use ({memory[2]:.0f}%)."


def _gpu_line() -> str:
    gpu = _gpu_cached()
    if not gpu:
        return "GPU information is not available (nvidia-smi gave no answer)."
    parts = []
    if gpu.get("util") is not None:
        parts.append(f"{gpu['util']:.0f}% load")
    if gpu.get("vram_used") is not None and gpu.get("vram_total") is not None:
        parts.append(f"{gpu['vram_used']:.0f} of {gpu['vram_total']:.0f} MB VRAM")
    if gpu.get("temp") is not None:
        parts.append(f"{gpu['temp']:.0f}°C")
    return f"GPU ({gpu.get('name') or 'NVIDIA'}): " + (", ".join(parts) if parts else "no readings") + "."


def _battery_line() -> str:
    battery = _battery()
    if not battery or battery.get("percent") is None:
        return "No battery detected on this PC."
    text = f"Battery is at {battery['percent']:.0f}%"
    if battery.get("plugged"):
        return text + ", plugged in."
    seconds = battery.get("seconds")
    if isinstance(seconds, (int, float)) and 0 < seconds < 48 * 3600:
        hours, minutes = int(seconds // 3600), int(seconds % 3600 // 60)
        return text + f", on battery, about {hours} h {minutes} min left."
    return text + ", on battery."


def _disk_line() -> str:
    disks = _disks()
    if not disks:
        return "Disk space is unavailable."
    return "Disk: " + "; ".join(f"{d['drive']} {d['free_gb']:.1f} GB free of {d['total_gb']:.1f} GB" for d in disks) + "."


_LINES = {"cpu": _cpu_line, "ram": _ram_line, "gpu": _gpu_line, "battery": _battery_line, "disk": _disk_line}


def status(topic: str = "all") -> str:
    """Read-only status text for "all", "cpu", "ram", "gpu", "battery" or "disk"."""
    topics = list(_LINES) if topic == "all" else [topic]
    lines = []
    for name in topics:
        try:
            lines.append(_LINES[name]())
        except Exception:
            lines.append(f"{name.upper() if len(name) <= 3 else name.capitalize()} information is unavailable.")
    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════════
# Operating-system access. Tests patch everything below.
# ═════════════════════════════════════════════════════════════════════════════
def _send_key(vk: int, times: int = 1) -> None:
    user32 = ctypes.windll.user32
    for _ in range(max(1, times)):
        user32.keybd_event(vk, 0, 0x1, 0)          # KEYEVENTF_EXTENDEDKEY
        user32.keybd_event(vk, 0, 0x1 | 0x2, 0)    # ... | KEYEVENTF_KEYUP


# -- Core Audio through comtypes, without pycaw --
_audio = {"types": None}
_com = threading.local()


def _audio_types():
    if _audio["types"] is None:
        if importlib.util.find_spec("comtypes") is None:
            raise RuntimeError("comtypes is not installed")
        from ctypes import POINTER, c_float, c_int, c_uint, c_void_p
        from ctypes.wintypes import BOOL, DWORD
        from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

        class IAudioEndpointVolume(IUnknown):
            _iid_ = GUID("{5CDF2C82-841E-4546-9722-0CF74078229A}")
            _methods_ = [
                COMMETHOD([], HRESULT, "RegisterControlChangeNotify", (["in"], c_void_p, "notify")),
                COMMETHOD([], HRESULT, "UnregisterControlChangeNotify", (["in"], c_void_p, "notify")),
                COMMETHOD([], HRESULT, "GetChannelCount", (["out"], POINTER(c_uint), "count")),
                COMMETHOD([], HRESULT, "SetMasterVolumeLevel", (["in"], c_float, "db"), (["in"], POINTER(GUID), "context")),
                COMMETHOD([], HRESULT, "SetMasterVolumeLevelScalar", (["in"], c_float, "level"), (["in"], POINTER(GUID), "context")),
                COMMETHOD([], HRESULT, "GetMasterVolumeLevel", (["out"], POINTER(c_float), "db")),
                COMMETHOD([], HRESULT, "GetMasterVolumeLevelScalar", (["out"], POINTER(c_float), "level")),
                COMMETHOD([], HRESULT, "SetChannelVolumeLevel", (["in"], c_uint, "channel"), (["in"], c_float, "db"), (["in"], POINTER(GUID), "context")),
                COMMETHOD([], HRESULT, "SetChannelVolumeLevelScalar", (["in"], c_uint, "channel"), (["in"], c_float, "level"), (["in"], POINTER(GUID), "context")),
                COMMETHOD([], HRESULT, "GetChannelVolumeLevel", (["in"], c_uint, "channel"), (["out"], POINTER(c_float), "db")),
                COMMETHOD([], HRESULT, "GetChannelVolumeLevelScalar", (["in"], c_uint, "channel"), (["out"], POINTER(c_float), "level")),
                COMMETHOD([], HRESULT, "SetMute", (["in"], BOOL, "mute"), (["in"], POINTER(GUID), "context")),
                COMMETHOD([], HRESULT, "GetMute", (["out"], POINTER(BOOL), "mute")),
            ]

        class IMMDevice(IUnknown):
            _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
            _methods_ = [
                COMMETHOD([], HRESULT, "Activate", (["in"], POINTER(GUID), "iid"), (["in"], DWORD, "context"),
                          (["in"], c_void_p, "params"), (["out"], POINTER(POINTER(IUnknown)), "interface")),
            ]

        class IMMDeviceEnumerator(IUnknown):
            _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
            _methods_ = [
                COMMETHOD([], HRESULT, "EnumAudioEndpoints", (["in"], c_int, "flow"), (["in"], DWORD, "mask"),
                          (["out"], POINTER(c_void_p), "devices")),
                COMMETHOD([], HRESULT, "GetDefaultAudioEndpoint", (["in"], c_int, "flow"), (["in"], c_int, "role"),
                          (["out"], POINTER(POINTER(IMMDevice)), "device")),
            ]

        _audio["types"] = (IMMDeviceEnumerator, IAudioEndpointVolume, GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}"))
    return _audio["types"]


def _endpoint():
    """The default speaker's volume interface."""
    enumerator_type, volume_type, clsid = _audio_types()
    import comtypes
    if not getattr(_com, "ready", False):
        try:
            comtypes.CoInitialize()
        except OSError:
            pass  # this thread already uses COM in another mode, which is fine
        _com.ready = True
    enumerator = comtypes.CoCreateInstance(clsid, enumerator_type, comtypes.CLSCTX_ALL)
    device = enumerator.GetDefaultAudioEndpoint(0, 1)  # eRender, eMultimedia
    return device.Activate(ctypes.byref(volume_type._iid_), comtypes.CLSCTX_ALL, None).QueryInterface(volume_type)


def _get_volume():
    """(percent, muted) of the default output device, or None when unavailable."""
    try:
        endpoint = _endpoint()
        return int(round(endpoint.GetMasterVolumeLevelScalar() * 100)), bool(endpoint.GetMute())
    except Exception:
        return None


def _set_volume(percent: int) -> bool:
    try:
        _endpoint().SetMasterVolumeLevelScalar(max(0, min(100, int(percent))) / 100.0, None)
        return True
    except Exception:
        return False


# -- windows --
_SHELL_CLASSES = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}


def _process_name(hwnd) -> str:
    try:
        import win32process
        _thread, pid = win32process.GetWindowThreadProcessId(hwnd)
        name = psutil.Process(pid).name()
        return name[:-4] if name.lower().endswith(".exe") else name
    except Exception:
        return ""


def _cloaked(hwnd) -> bool:
    """Hidden-but-"visible" windows (suspended Store apps, other virtual desktops)."""
    try:
        value = ctypes.c_int(0)
        ctypes.windll.dwmapi.DwmGetWindowAttribute(ctypes.c_void_p(hwnd), 14, ctypes.byref(value), ctypes.sizeof(value))
        return bool(value.value)
    except Exception:
        return False


def _windows() -> list:
    """Visible top-level windows, front to back: hwnd, title, process, minimized."""
    import win32con
    import win32gui
    found = []

    def each(hwnd, _extra):
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd).strip()
            if not title or win32gui.GetClassName(hwnd) in _SHELL_CLASSES:
                return True
            style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
            if style & win32con.WS_EX_TOOLWINDOW:
                return True
            if win32gui.GetWindow(hwnd, win32con.GW_OWNER) and not style & win32con.WS_EX_APPWINDOW:
                return True
            if _cloaked(hwnd):
                return True
            found.append({"hwnd": hwnd, "title": title, "process": _process_name(hwnd),
                          "minimized": bool(win32gui.IsIconic(hwnd))})
        except Exception:
            pass
        return True

    win32gui.EnumWindows(each, None)
    return found


def _foreground():
    """The window in front, or None when it is the desktop or taskbar."""
    try:
        import win32gui
        hwnd = win32gui.GetForegroundWindow()
        if not hwnd or win32gui.GetClassName(hwnd) in _SHELL_CLASSES:
            return None
        return {"hwnd": hwnd, "title": win32gui.GetWindowText(hwnd).strip(), "process": _process_name(hwnd),
                "minimized": bool(win32gui.IsIconic(hwnd))}
    except Exception:
        return None


def _activate(hwnd) -> bool:
    """Restore if minimised and ask for the foreground. True only when Windows
    confirms the window is in front afterwards."""
    import win32con
    import win32gui
    import win32process
    try:
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    except Exception:
        pass
    try:
        win32gui.SetForegroundWindow(hwnd)
    except Exception:
        pass
    if _wait_front(hwnd, 0.3):
        return True
    # Windows refuses requests from background processes; sharing input state
    # with the current foreground thread is the documented way to be allowed.
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    attached = 0
    try:
        mine = kernel32.GetCurrentThreadId()
        front = win32gui.GetForegroundWindow()
        attached = win32process.GetWindowThreadProcessId(front)[0] if front else 0
        if attached and attached != mine and user32.AttachThreadInput(mine, attached, True):
            try:
                win32gui.BringWindowToTop(hwnd)
                win32gui.SetForegroundWindow(hwnd)
            finally:
                user32.AttachThreadInput(mine, attached, False)
    except Exception:
        pass
    return _wait_front(hwnd, 0.5)


def _wait_front(hwnd, seconds: float) -> bool:
    import win32gui
    deadline = time.monotonic() + seconds
    while True:
        try:
            if win32gui.GetForegroundWindow() == hwnd:
                return True
        except Exception:
            return False
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def _show(hwnd, action: str) -> str:
    """Minimise, maximise or restore; returns the state Windows reports after."""
    import win32con
    import win32gui
    flag = {"minimise": win32con.SW_MINIMIZE, "maximise": win32con.SW_MAXIMIZE, "restore": win32con.SW_RESTORE}[action]
    win32gui.ShowWindow(hwnd, flag)
    time.sleep(0.15)
    if win32gui.IsIconic(hwnd):
        return "minimized"
    return "maximized" if ctypes.windll.user32.IsZoomed(hwnd) else "normal"


# -- folders --
_KNOWN = {
    "Downloads": "{374DE290-123F-4565-9164-39C4925E467B}",
    "Documents": "{FDD39AD0-238F-46AF-ADB4-6C85480369C7}",
    "Desktop": "{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}",
    "Pictures": "{33E28130-4E1E-4676-824B-D8B25939C6F4}",
    "Music": "{4BD8D571-6D19-48D3-BE97-422220080E43}",
    "Videos": "{18989B1D-99B5-455B-841C-AB7C74E4DDFC}",
}


class _GUID(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]


def _known_folder(name: str) -> str | None:
    """Real path of a known folder (it may be redirected, e.g. into OneDrive)."""
    if name not in _KNOWN:
        return None
    try:
        guid = _GUID()
        ctypes.windll.ole32.CLSIDFromString(ctypes.c_wchar_p(_KNOWN[name]), ctypes.byref(guid))
        pointer = ctypes.c_void_p()
        get = ctypes.windll.shell32.SHGetKnownFolderPath
        get.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        if get(ctypes.byref(guid), 0, None, ctypes.byref(pointer)) == 0 and pointer.value:
            try:
                path = ctypes.wstring_at(pointer.value)
            finally:
                free = ctypes.windll.ole32.CoTaskMemFree
                free.argtypes = [ctypes.c_void_p]
                free(pointer)
            if path:
                return path
    except Exception:
        pass
    home = os.environ.get("USERPROFILE") or os.path.expanduser("~")
    return os.path.join(home, name) if home else None


def _search_roots() -> list:
    return [path for path in (_known_folder(name) for name in ("Documents", "Desktop", "Downloads")) if path]


def _startfile(path: str) -> None:
    os.startfile(path)  # a validated directory: Explorer opens it


# -- status --
def _cpu(interval):
    return None if psutil is None else psutil.cpu_percent(interval=interval)


def _memory():
    """(used GB, total GB, percent)."""
    if psutil is None:
        return None
    memory = psutil.virtual_memory()
    return round((memory.total - memory.available) / 2**30, 1), round(memory.total / 2**30, 1), memory.percent


def _battery():
    if psutil is None:
        return None
    battery = psutil.sensors_battery()
    if battery is None:
        return None
    return {"percent": battery.percent, "plugged": bool(battery.power_plugged), "seconds": battery.secsleft}


def _disks() -> list:
    if psutil is None:
        return []
    out = []
    for part in psutil.disk_partitions(all=False):
        if "fixed" not in (part.opts or "").lower():
            continue
        try:
            usage = psutil.disk_usage(part.mountpoint)
        except OSError:
            continue
        out.append({"drive": part.mountpoint.rstrip("\\/"), "free_gb": usage.free / 2**30, "total_gb": usage.total / 2**30})
    return out


def _number(value: str):
    try:
        return float(value.strip())
    except (ValueError, AttributeError):
        return None  # "[N/A]"


def _gpu():
    """First NVIDIA GPU: name, util %, vram_used/vram_total MB, temp °C. None when unavailable."""
    tool = shutil.which("nvidia-smi") or os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
    if not os.path.isfile(tool):
        return None
    try:
        done = subprocess.run(
            [tool, "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    for line in (done.stdout or "").splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 5:
            return {"name": fields[0], "util": _number(fields[1]), "vram_used": _number(fields[2]),
                    "vram_total": _number(fields[3]), "temp": _number(fields[4])}
    return None


try:  # so the first status-bar reading has something to compare against
    _cpu(None)
except Exception:
    pass
