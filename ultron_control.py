"""Route direct user instructions to Ultron Computer Control, never model output."""
import mmap
import re
import secrets
import struct
import time

import ultron_freefall as engine
import ultron_policy
import ultron_wake
from ultron_task import Cancelled


_POLITE = re.compile(r"^(?:(?:please|kindly|(?:can|could|will|would) you|i (?:want|need) you to|i'd like you to)\s+)+", re.I)
_EXPLICIT = re.compile(
    r"^(?:(?:use|control|take control of) (?:my |the )?(?:computer|desktop|pc|mouse|cursor)"
    r"(?:\s+to\s+|\s+and\s+|:\s*)|(?:computer control|freefall live)\s*:?\s+)(.+)$", re.I | re.S)
_GESTURE = r"(?:(?:double[- ]|right[- ])?click|move (?:the |my )?(?:mouse|cursor)|drag|scroll|type|press|tap|tick|untick|uncheck|fill(?: out)?)"
_ACTION = (rf"(?:{_GESTURE}|select|choose|pick|check|resize|rename|paste|copy|format|insert|add|"
           r"change|set|switch|filter|sort|apply|adjust|draw|design|create|make|build|edit|export|import|"
           r"update|move|write|enter|close|dismiss|expand|collapse|turn on|turn off|enable|disable|"
           r"zoom|attach|upload|download|play|pause|go to|navigate to|sign in|log in)")
_TARGET = r"(?:button|dropdown|menu|tab|dialog|popup|pop-up|window|slider|checkbox|field|box|form|panel|toolbar|sidebar|canvas|layer|row|column|filter|option)"


def explicit(text):
    match = _EXPLICIT.match(_POLITE.sub("", ultron_wake.strip(text)))
    return match[1].strip() if match else None


def instruction(text, brain):
    """After the verified native workflows, before any partial app launch or LLM rewrite."""
    from ultron_dictation import parse
    ask = _POLITE.sub("", ultron_wake.strip(text))
    if re.match(r"^(?:freefall dry run|harness)\b", ask, re.I):
        return None
    if re.match(r"^(?:(?:on|in) (?:my|the|this) (?:page|screen|app|window)[,:]?\s+)?"
                r"(?:how|why|what|where|which|when|explain|describe|tell|don't|do not|never)\b", ask, re.I):
        return None
    note = brain._pending_document
    if note and time.monotonic() < note[0] and (note[2] or parse(ask, note[1])):
        return None
    if parse(ask):
        return None
    if re.match(rf"^{_GESTURE}\s+", ask, re.I):
        return ask
    # Give a single planner the entire instruction, including the launch.
    if re.match(r"^(?:open|launch|start)\s+(?:google |microsoft )?(?:brave|chrome|edge|firefox)"
                r"(?: browser)?(?: for me)?[,\s]+(?:and\s+)?(?:then\s+)?(?:search|google|find|look up|go to|navigate to|visit)\b",
                ask, re.I):
        # A simple search stays in the browser shortcut. A subsequent UI step
        # must not be swallowed as part of its query.
        return ask if re.search(rf"(?:,\s*|\s+(?:and|then)\s+)(?:then\s+)?{_GESTURE}\b", ask, re.I) else None
    if re.match(rf"^(?:open|launch|start|switch to|go to|navigate to)\s+.{{1,120}}?"
                rf"(?:,\s*|\s+(?:and|then)\s+)(?:and\s+)?(?:then\s+)?(?:{_ACTION}|search|find)\b", ask, re.I):
        return ask
    if re.match(rf"^(?:in|on|using)\s+(?:[\w.-]+\s+){{0,4}}[\w.-]+,?\s+(?:please\s+)?{_ACTION}\s+", ask, re.I):
        return ask
    if re.match(rf"^{_ACTION}\s+", ask, re.I):
        if re.search(rf"\b{_TARGET}s?\b", ask, re.I):
            return ask
        target = re.search(r"\b(?:in|inside|using|on) (?:the |my |this )?([\w.-]+)", ask, re.I)
        if target and not re.match(r"(?:write|create|make|design|build|check|play|download)\b", ask, re.I):
            return ask
        # Do not turn "write a story in Hindi" into screen access. Resolve
        # ambiguous creative requests against the installed app catalogue.
        if target and ultron_policy.allows("freefall"):
            try:
                if brain.actions.apps.resolve(target[1]):
                    return ask
            except ValueError:
                pass  # Ambiguous installed name isn't evidence of desktop intent.
    return engine.desktop_task(ask)


class Session:
    """Random per-child mapping. Parent writes a lease, stop and session consent.

    No instructions, screenshots, credentials or action approvals cross this link.
    """
    def __init__(self, cancel):
        self.cancel = cancel
        self.proc = None
        self.policy = ultron_policy.current
        self.grant = self.policy.control_grant() if self.policy else None
        self.token = secrets.token_hex(24)
        self.page = mmap.mmap(-1, 64, tagname="Local\\UltronControl_" + self.token)
        self.renew()

    def renew(self):
        self.page[:8] = struct.pack("<Q", time.perf_counter_ns())

    def close(self):
        self.page[8] = 1
        self.page.close()

    def state(self):
        return self.page[16:48].rstrip(b"\0").decode("ascii", "replace")

    def wait(self, planner, run, notice, on_token):
        seen = set()
        activity = None
        authorized = self.grant is not None and self.grant[1] == (planner["cloud"] or "Local")
        while self.proc.poll() is None:
            if authorized and (self.policy is not ultron_policy.current or self.policy.control_grant() is not self.grant):
                self.cancel.set()
            if self.cancel.is_set() or not ultron_policy.allows("freefall") or (
                    planner["cloud"] and not ultron_policy.network("cloud")):
                self.cancel.set()
                return "cancelled"
            self.renew()
            state = self.state()
            if state == "consent" and state not in seen:
                self.page[9] = 1 if authorized else 2
                if authorized:
                    run.note("Session access active", "done", self.grant[1])
                else:
                    run.note("Waiting for live consent", "attempted", notice)
                    run.activity("Waiting for approval")
                    on_token(notice + "\n")
            if state == "running" and state not in seen:
                run.note("Live control authorized", "done")
            code = self.page[10]
            if state == "running" and activity != code:
                activity = code
                run.activity({1: "Moving pointer", 2: "Clicking", 3: "Typing", 4: "Scrolling",
                              5: "Dragging", 6: "Pressing keys", 7: "Waiting for approval"}.get(code, "Checking screen"))
            seen.add(state)
            self.cancel.wait(.05)
        if self.cancel.is_set():
            return "cancelled"
        state = self.state()
        if state == "done" and self.proc.returncode != 0:
            return "failed"
        return state


_OUTCOMES = {
    "done": ("done", "Ultron’s desktop engine reported completion. I haven’t independently verified the result."),
    "unverified": ("failed", "I couldn’t verify the desktop result. Check the screen before retrying."),
    "asked": ("needs_input", "Computer control needs more information. Please give me a more specific instruction."),
    "max_turns": ("failed", "Computer control reached its step limit. The task is incomplete."),
    "stuck": ("failed", "Computer control stopped making progress. Check the screen before retrying."),
    "timeout": ("failed", "Computer control timed out. The result is unverified."),
    "consent_timeout": ("failed", "Could not verify session access with Ultron. No desktop actions ran."),
    "declined": ("cancelled", "Live control declined. No desktop actions ran."),
    "stopped": ("cancelled", "Computer control was interrupted. Check the screen for partial changes."),
    "cancelled": ("cancelled", "Stop requested. If a prompt is still open, close it. Esc twice interrupts desktop input."),
}


def execute(brain, task, run, on_token, *, preview=False):
    """Own the request until the executor returns. Never replay a partial run."""
    run.task.intent = "desktop_control"
    status = "failed"
    try:
        with run.step("Ultron Computer Control", "freefall") as step:
            if not brain.cfg.get("brain", "allow_actions", True):
                raise ultron_policy.Denied("Computer actions are disabled.")
            planner = engine.LOCAL_PLANNER if preview else engine.choose_planner(brain.cfg)
            session = Session(run.cancel)
            try:
                notice = engine.launch(task, live=not preview, planner=planner, session=session)
                if session.proc is None:
                    reply = notice
                else:
                    state = session.wait(planner, run, notice, on_token)
                    status, reply = _OUTCOMES.get(state, ("failed",
                        "No confirmed desktop result. Check the engine and model before retrying."))
                    if preview:
                        reply = f"Freefall dry run ({state}). No mouse or keyboard input was sent."
            finally:
                session.close()
            if status == "failed":
                step.fail(reply)
            elif status == "cancelled":
                raise Cancelled(reply)
            elif status == "needs_input":
                step.attempted(reply)
            else:
                step.done(reply)
    except Cancelled as exc:
        status, reply = "cancelled", str(exc)
    except ultron_policy.Denied as exc:
        reply = str(exc)
    run.finish(reply, status=status)
    return reply
