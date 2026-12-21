"""Explicit Freefall console bridge; it never bypasses Freefall's safety prompts."""
import mmap
import os
import secrets
import struct
import re
import subprocess
import threading
import time
from pathlib import Path

_lock = threading.Lock()
_process = None


_TYPING_ENV = "ULTRON_VERIFIED_TYPING_V1"
_HALO_ENV = "ULTRON_FREEFALL_HALO_V1"
# One latest frame, no commands or input monitoring. Matching timestamps
# bracket the payload so a torn read can be discarded on the next tick.
_FRAME = struct.Struct("<QiiQQ")


def _channel():
    token = secrets.token_hex(24)
    page = mmap.mmap(-1, _FRAME.size, tagname="Local\\UltronHalo_" + token)
    return page, token


def _watch(proc, page):
    from ultron_pointer import halo

    last = pulse = 0
    with page:
        while True:
            ended = proc.poll() is not None
            stamp, x, y, down, end = _FRAME.unpack(page[:])
            # Windows QPC is shared across Python 3.12 and 3.13 processes.
            now = time.perf_counter_ns()
            if (stamp == end and stamp > last and 0 <= now - stamp < 380_000_000
                    and down <= stamp and abs(x) < 100000 and abs(y) < 100000):
                click = down > pulse and now - down < 190_000_000
                last, pulse = stamp, down
                halo.show(x, y, click=click)
            if ended:
                return
            time.sleep(.016)


def launch(task: str, live: bool = False, *, local_desktop=False) -> str:
    global _process
    import ultron_policy
    try:
        ultron_policy.require("freefall")   # model-driven mouse and keyboard: Advanced automation only
    except ultron_policy.Denied as denied:
        return str(denied)
    task = task.strip()
    if not task or len(task) > 2000 or "\x00" in task:
        return "Give a non-empty Freefall task of at most 2000 characters."
    if os.name != "nt":
        return "The Freefall bridge currently supports Windows only."
    exe = Path(os.environ.get("ULTRON_FREEFALL_EXE", r"D:\freefall\.venv\Scripts\freefall.exe")).expanduser()
    if not exe.is_file():
        return "Freefall was not found. Set ULTRON_FREEFALL_EXE to its launcher."
    with _lock:
        if _process is not None and _process.poll() is None:
            return "Freefall is already running. Use its console; Esc twice stops live control."
        args = [str(exe), "run", f"--text={task}"]
        env = os.environ.copy()
        env.pop(_HALO_ENV, None)
        env.pop(_TYPING_ENV, None)
        if local_desktop:
            # Session-only overrides. Do not inherit a remote Ollama URL or
            # change the planner used by ordinary Freefall CLI sessions.
            args.extend(["--provider", "ollama:qwen3.5:4b"])
            env["FREEFALL_OLLAMA_BASE_URL"] = "http://127.0.0.1:11434/v1"
        page = None
        if live:
            args.append("--live")
            env[_TYPING_ENV] = ("blank-notepad" if re.search(r"\b(?:blank|empty) notepad\b", task, re.I)
                                else "native")
            try:
                page, env[_HALO_ENV] = _channel()
            except OSError:
                pass  # Optional feedback must not change Freefall's execution.

        try:
            _process = subprocess.Popen(args, shell=False, env=env, creationflags=subprocess.CREATE_NEW_CONSOLE)
        except OSError as exc:
            if page is not None:
                page.close()
            return f"Freefall could not start: {exc}"
        if page is not None:
            try:
                threading.Thread(target=_watch, args=(_process, page), daemon=True,
                                 name="FreefallHalo").start()
            except RuntimeError:
                page.close()
    if live and local_desktop:
        return ("Requested a Freefall session with local Qwen. Type live in its console to allow screen access, "
                "mouse control and typing. Review its prompts. Press Esc twice to stop. Check the console for results.")
    if live:
        return "Freefall opened in a console. Type live there to authorize control; Esc twice stops it."
    return "Freefall opened in dry-run mode. See its console for the proposed actions."

def handle_request(request: str, allow_actions: bool = False):
    match = re.fullmatch(r"freefall\s+(dry run|live)(?:\s+(.+))?", request.strip(), re.I | re.S)
    if not match:
        return None
    if not allow_actions:
        return "Computer actions are disabled in Jarvis settings."
    return launch(match.group(2) or "", live=match.group(1).lower() == "live")


def desktop_task(request):
    """Match direct desktop instructions only, never model output or saved history."""
    text = re.sub(r"^(?:please\s+)?(?:(?:can|could|would|will) you\s+)?(?:please\s+)?",
                  "", request.strip(), flags=re.I)
    explicit = re.fullmatch(r"(?:use|control|take control of) (?:my |the )?(?:computer|desktop|pc)"
                            r"(?:\s+to\s+|\s+and\s+|:\s*)(.+)", text, re.I | re.S)
    if explicit:
        return explicit[1].strip()
    operation = r"(?:(?:double[- ]|right[- ])?click|move (?:the |my )?(?:mouse|cursor)|drag|scroll|type|press)\s+"
    if re.match(operation, text, re.I) or re.match(
            r"(?:open|launch|start)\s+[^,\n]{1,80}?(?:,\s*|\s+(?:and(?: then)?|then)\s+)" + operation, text, re.I):
        return text
    return None
