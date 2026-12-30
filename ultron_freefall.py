"""Ultron Computer Control. The Windows executor owns consent and input safety."""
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


LOCAL_PLANNER = {"provider": "ollama:qwen3.5:4b", "env": {"FREEFALL_OLLAMA_BASE_URL": "http://127.0.0.1:11434/v1"},
                 "label": "local Qwen", "cloud": ""}


def choose_planner(cfg) -> dict:
    """Which model looks at the screen and plans the clicks for a Freefall session.

    freefall.planner in the settings: "local" always uses the local model; "auto"
    uses the cloud brain only in Online mode; "brain" uses it whenever the network is allowed.
    A cloud planner receives pictures of the screen, so it is never chosen in Offline or
    Privacy mode, and the reply always says where the screen is going."""
    import ultron_policy
    setting = str((cfg.get("freefall") or {}).get("planner", "local")).lower()
    provider = cfg.get("brain", "provider", "ollama")
    policy = ultron_policy.current
    if setting == "local" or provider not in ("gemini", "openai") or policy is None or not policy.network("cloud"):
        return dict(LOCAL_PLANNER)
    if setting != "brain" and policy.mode() != "online":
        return dict(LOCAL_PLANNER)
    try:
        import ultron_cloud
        if provider == "gemini":
            key, spec = ultron_cloud.gemini_key(), "gemini:" + str(cfg.get("brain", "gemini_model", "") or "")
            variable, company, name = "GEMINI_API_KEY", "Google", "Gemini"
        else:
            key, spec = ultron_cloud.api_key(), "openai:" + str(cfg.get("brain", "cloud_model", "") or "")
            variable, company, name = "OPENAI_API_KEY", "OpenAI", "OpenAI"
    except Exception:
        return dict(LOCAL_PLANNER)
    if not key or spec.endswith(":"):
        return dict(LOCAL_PLANNER)
    # The key goes to the child process's environment only. It is never logged or returned in text.
    return {"provider": spec, "env": {variable: key}, "label": name, "cloud": company}


def launch(task: str, live: bool = False, *, local_desktop=False, planner=None, session=None) -> str:
    global _process
    import ultron_policy
    try:
        ultron_policy.require("freefall")   # model-driven mouse and keyboard: Advanced automation only
    except ultron_policy.Denied as denied:
        return str(denied)
    task = task.strip()
    if not task or len(task) > 2000 or "\x00" in task:
        return "Give a non-empty desktop task of at most 2000 characters."
    if os.name != "nt":
        return "Ultron Computer Control currently supports Windows only."
    exe = Path(os.environ.get("ULTRON_FREEFALL_EXE", r"D:\freefall\.venv\Scripts\freefall.exe")).expanduser()
    if not exe.is_file():
        return "The computer control engine was not found. Check ULTRON_FREEFALL_EXE."
    with _lock:
        if _process is not None and _process.poll() is None:
            return "Computer control is already running. Press Stop; Esc twice stops live control."
        args = [str(exe), "run", f"--text={task}"]
        env = os.environ.copy()
        env.pop(_HALO_ENV, None)
        env.pop(_TYPING_ENV, None)
        env.pop("ULTRON_CONTROL_V1", None)
        if planner is None and local_desktop:
            planner = LOCAL_PLANNER
        if planner:
            # Session-only overrides. Do not inherit a remote Ollama URL or
            # change the planner used by ordinary Freefall CLI sessions.
            args.extend(["--provider", planner["provider"]])
            env.update(planner["env"])
        page = None
        if session is not None:
            if session.cancel.is_set():
                return "Computer control cancelled."
            args.append("--ultron-session")
            env["ULTRON_CONTROL_V1"] = session.token
            env["ULTRON_DIALOGS_V1"] = "1"
            if not planner["cloud"]:
                args.extend(["--decider", "local"])
            if not live:
                args.append("--dry-run")
        if live:
            args.append("--live")
            env[_TYPING_ENV] = ("blank-notepad" if re.search(r"\b(?:blank|empty) notepad\b", task, re.I)
                                else "native")
            try:
                page, env[_HALO_ENV] = _channel()
            except OSError:
                pass  # Optional feedback must not change Freefall's execution.

        try:
            if session is None:
                _process = subprocess.Popen(args, shell=False, env=env, creationflags=subprocess.CREATE_NEW_CONSOLE)
            else:
                _process = subprocess.Popen(args, shell=False, env=env, creationflags=subprocess.CREATE_NO_WINDOW,
                                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        except OSError as exc:
            if page is not None:
                page.close()
            return f"Computer control could not start: {exc}"
        if session is not None:
            session.proc = _process
        if page is not None:
            try:
                threading.Thread(target=_watch, args=(_process, page), daemon=True,
                                 name="FreefallHalo").start()
            except RuntimeError:
                page.close()
    if session is not None:
        return "Review the Ultron control dialog. Press Stop or Esc twice to interrupt."
    if live and planner and planner.get("cloud"):
        return (f"Ultron Computer Control uses {planner['label']}. Pictures of your screen will be sent to "
                f"{planner['cloud']} while it runs. Type live in its console to allow it to see the screen, move the mouse and type. "
                "Press Esc twice to stop. The result appears in that console.")
    if live and (local_desktop or planner):
        return ("Ultron Computer Control uses local Qwen. Type live in its console to allow screen access, "
                "mouse control and typing. Review its prompts. Press Esc twice to stop. Check the console for results.")
    if live:
        return "Ultron Computer Control requested. Type live in the console to authorize control; Esc twice stops it."
    return "Ultron requested a dry-run. See the console for the proposed actions."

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
    on_screen = re.fullmatch(r"(?:on|in) (?:my |the |this )?(?:screen|window|page|app)[,:]?\s+(.+)", text, re.I | re.S) \
        or re.fullmatch(r"(.+?)[,\s]+(?:on|in) (?:my |the |this )(?:screen|window|page)(?: for me)?[\s.!?]*", text, re.I | re.S)
    if on_screen and not re.match(r"(?:what|why|how|who|which|where|when|is|are|does|do|don't|never|explain|describe|read|analy[sz]e|tell)\b", on_screen[1], re.I):
        return on_screen[1].strip()
    operation = r"(?:(?:double[- ]|right[- ])?click|move (?:the |my )?(?:mouse|cursor)|drag|scroll|type|press)\s+"
    if re.match(operation, text, re.I) or re.match(
            r"(?:open|launch|start)\s+[^,\n]{1,80}?(?:,\s*|\s+(?:and(?: then)?|then)\s+)" + operation, text, re.I):
        return text
    return None
