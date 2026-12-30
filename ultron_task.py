"""Structured tasks: what was asked, the plan, and what actually happened.

A step is only ever reported in the state the evidence supports:
  attempted  the request was sent, the outcome could not be checked
  done       the action returned successfully
  verified   the result was read back and matched
  failed / cancelled / skipped
The effects ledger remembers side effects by key for the life of one request, so
a retry (model retry, timeout, switch from cloud to local) never repeats one.
"""
from __future__ import annotations

import re
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field

import ultron_policy
import ultron_wake

FINAL = ("attempted", "done", "verified", "failed", "cancelled", "skipped")


class Cancelled(Exception):
    pass


@dataclass
class Step:
    title: str
    status: str = "pending"
    detail: str = ""
    capability: str = ""
    seconds: float = 0.0


@dataclass
class Task:
    id: str
    request: str
    intent: str
    app: str = ""
    window: str = ""
    document: str = ""
    permissions: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    status: str = "running"          # running | done | failed | cancelled | needs_input
    error: str = ""
    result: str = ""
    created: float = field(default_factory=time.time)

    def snapshot(self) -> dict:
        data = asdict(self)
        data["completed"] = [s.title for s in self.steps if s.status in ("done", "verified", "attempted")]
        data["pending"] = [s.title for s in self.steps if s.status in ("pending", "running")]
        return data


class StepHandle:
    def __init__(self, run, step):
        self._run, self.step = run, step

    def _set(self, status, detail):
        self.step.status = status
        if detail:
            self.step.detail = str(detail)[:300]
        self._run.publish()

    def attempted(self, detail=""):
        self._set("attempted", detail)

    def done(self, detail=""):
        self._set("done", detail)

    def verified(self, detail=""):
        self._set("verified", detail)

    def skipped(self, detail=""):
        self._set("skipped", detail)

    def fail(self, detail=""):
        self._set("failed", detail)


class TaskRun:
    """One request being carried out. Thread-safe enough for one worker plus UI reads."""

    def __init__(self, request, intent, *, cancel=None, emit=None, store=None, effects=None):
        self.task = Task(id=uuid.uuid4().hex[:12], request=request[:2000], intent=intent)
        self.cancel = cancel or threading.Event()
        self._emit = emit or (lambda snapshot: None)
        self._store = store
        self.effects = effects if effects is not None else {}
        self._lock = threading.Lock()

    # ── plan ─────────────────────────────────────────────────────
    def plan(self, *titles) -> None:
        with self._lock:
            for title in titles:
                self.task.steps.append(Step(title))
        self.publish()

    def note(self, title, status="done", detail="") -> None:
        """Record something that already happened (e.g. a tool call reported by the agent)."""
        with self._lock:
            self.task.steps.append(Step(title, status, str(detail)[:300]))
        self.publish()

    @contextmanager
    def step(self, title, capability=None):
        with self._lock:
            step = next((s for s in self.task.steps if s.title == title and s.status == "pending"), None)
            if step is None:
                step = Step(title)
                self.task.steps.append(step)
            step.capability = capability or ""
            if capability and capability not in self.task.permissions:
                self.task.permissions.append(capability)
        handle = StepHandle(self, step)
        if self.cancel.is_set():
            handle._set("cancelled", "Stopped before this step.")
            raise Cancelled("Stopped.")
        started = time.monotonic()
        try:
            if capability:
                ultron_policy.require(capability)   # rechecked immediately before acting
            handle._set("running", "")
            yield handle
        except Cancelled:
            handle._set("cancelled", step.detail or "Stopped.")
            raise
        except Exception as problem:
            step.seconds = round(time.monotonic() - started, 2)
            handle._set("failed", str(problem) or type(problem).__name__)
            raise
        step.seconds = round(time.monotonic() - started, 2)
        if step.status == "running":
            if self.cancel.is_set():
                handle._set("cancelled", "Stopped.")
                raise Cancelled("Stopped.")
            handle._set("done", step.detail)
        else:
            self.publish()

    # ── effects ledger ───────────────────────────────────────────
    def once(self, key, action):
        """Run a side effect at most once per request; replays return the first result."""
        if key in self.effects:
            return self.effects[key]
        result = action()
        self.effects[key] = result
        return result

    # ── finish ───────────────────────────────────────────────────
    def finish(self, result="", status=None, error="") -> None:
        with self._lock:
            task = self.task
            for step in task.steps:
                if step.status in ("pending", "running"):
                    step.status = "cancelled" if self.cancel.is_set() else "skipped"
            task.result, task.error = str(result)[:2000], str(error)[:500]
            if status:
                task.status = status
            elif self.cancel.is_set():
                task.status = "cancelled"
            elif error or any(s.status == "failed" for s in task.steps):
                task.status = "failed"
            else:
                task.status = "done"
        self.publish(final=True)

    def activity(self, label):
        """Send transient feedback without storing extra task steps."""
        snapshot = self.task.snapshot()
        snapshot["activity"] = label
        try:
            self._emit(snapshot)
        except Exception:
            pass

    def publish(self, final=False) -> None:
        snapshot = self.task.snapshot()
        try:
            self._emit(snapshot)
        except Exception:
            pass
        if final and self._store is not None:
            try:
                self._store(snapshot)
            except Exception:
                pass

    def summary(self) -> str:
        """Plain-language account of the steps, for a reply."""
        words = {"attempted": "requested (not confirmed)", "done": "done", "verified": "verified",
                 "failed": "failed", "cancelled": "stopped", "skipped": "skipped"}
        return "; ".join(f"{s.title}: {words.get(s.status, s.status)}" for s in self.task.steps)


# ── intent detection (deterministic, no model call) ──────────────
_APPS = r"(?:note\s*pad|node\s*pad|word|excel|power\s*point|नोट\s*पैड|वर्ड|एक्सेल)"
_INTENTS = [
    ("stop", r"(?:stop|quiet|shut up|cancel|be quiet|silence|ruk(?:o| ja| jao)?|chup|bas)(?: speaking| talking)?"),
    ("reminder", r"(?:remind me|set (?:a |an )?(?:timer|alarm|reminder)|timer\b|(?:list |cancel )?(?:reminders?|timers?)\b|schedule\b)"),
    ("memory", r"(?:remember(?: that)?\b|forget (?:memory )?#?\d+|(?:list )?memories|what do you remember)"),
    ("screen", r"(?:what(?:'s| is) on my screen|explain this error|analy[sz]e (?:my )?screen|(?:take a )?screenshot)"),
    ("system", r"(?:(?:turn )?(?:the )?volume|louder|quieter|mute|unmute|set volume|pause|next (?:song|track)|previous (?:song|track)|"
               r"system status|cpu|ram|memory usage|gpu|vram|battery|disk space|what(?:'s| is) the time|what time|time\b|date\b|what day)"),
    ("document_create", rf"(?:.*\b{_APPS}\b.*\b(?:write|type|likh\w*|enter|लिख\w*|टाइप)\b|(?:write|type|enter)\b.*\b(?:in|into|on)\s+{_APPS}\b|"
                        r"(?:create|make|draft|prepare|bana\w*)\b.*\b(?:document|sheet|spreadsheet|presentation|slides?|table|ppt)\b)"),
    ("document_edit", r"(?:make it (?:shorter|longer|simpler|formal|professional)|shorten (?:it|this)|expand (?:it|this)|rewrite (?:it|this)|"
                      r"translate (?:it|this)|add (?:another|one more|a) (?:paragraph|line|sentence)|continue writing|change the title|"
                      r"save (?:it|this)\b|.*\b(?:short|chhota|lamba) kar\w*|.*\btranslate kar\w*|.*\bparagraph add\b)"),
    ("browser", r"(?:.*\b(?:brave|chrome|edge|firefox)\b.*\b(?:search|open|visit|go to|find)\b|(?:now |then |also )?search github\b|"
                r"open the (?:first|second|third|top|\d+(?:st|nd|rd|th)) (?:relevant )?(?:result|repo|repository|link|one))"),
    ("desktop", r"(?:use|control) (?:my |the )?(?:computer|desktop|pc)\b|(?:double[- ]|right[- ])?click\b|move (?:the |my )?(?:mouse|cursor)|"
                r"scroll\b|drag\b|press\b|freefall\b|switch to\b|minimi[sz]e\b|maximi[sz]e\b"),
    ("files", r"(?:open (?:my |the )?(?:downloads|documents|desktop|pictures|music|videos)(?: folder)?|open folder\b|find (?:my )?file\b|index\b)"),
    ("app_launch", r"(?:please )?(?:open|launch|start|close|quit|exit)\b|.*\b(?:kholo|khol do|band karo|band kar do|खोलो)$"),
    ("web_research", r"(?:.*\b(?:news|headlines|latest|newest|current(?:ly)?|today|right now|this (?:week|month|year)|recent(?:ly)?|price|"
                     r"stock|weather|forecast|score|who won|research|look up|search the web|sources?)\b|search\b|google\b|find\b|wiki(?:pedia)?\b)"),
    ("factual", r"(?:who|what|when|where|which|why|how (?:many|much|long|far|old|big|tall))\b"),
]
_COMPILED = [(name, re.compile(pattern, re.I | re.S)) for name, pattern in _INTENTS]


def strip_wake(text: str) -> str:
    """Drop a leading "Ultron," (or a mis-heard spelling of it) from a request."""
    return ultron_wake.strip(text)


def classify(text: str, context: dict | None = None) -> str:
    ask = strip_wake(text).rstrip("?.! ")
    if not ask:
        return "conversation"
    context = context or {}
    if context.get("pending"):
        return "follow_up"
    steps = len(re.findall(r"(?:,| and| then| aur| फिर| phir)\s+(?:then\s+)?(?:open|search|write|type|summari[sz]e|explain|tell|read|"
                           r"create|save|find|likh\w*|kholo)\b", ask, re.I))
    for name, pattern in _COMPILED:
        if pattern.match(ask):
            if steps >= 2 and name not in ("stop", "reminder", "memory"):
                return "multi_step"
            if name == "document_edit" and not context.get("document"):
                continue
            return name
    if steps >= 2:
        return "multi_step"
    return "conversation"
