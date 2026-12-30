"""One place that decides what Ultron may do: computer access level, operating
mode (offline / auto / online) and privacy mode.

Every executor asks here immediately before it acts, so a native command, a
model tool call, a routine, a gesture and a document workflow all obey the same
rule. With no policy installed (unit tests, standalone scripts) everything is
allowed, which keeps the modules usable on their own.
"""
from __future__ import annotations

import threading

ACCESS = ("chat", "read", "control", "advanced")
MODES = ("offline", "auto", "online")

ACCESS_HELP = {
    "chat": "Chat only. No apps, screen, files or web lookups.",
    "read": "Read only. May look things up, read indexed documents, the screen and system status. Changes nothing.",
    "control": "Computer control. May open apps and websites, write in documents it creates, control media and windows.",
    "advanced": "Advanced automation. Adds Ultron Computer Control with live consent and Harness coding tasks.",
}

# capability -> lowest access level that permits it
NEEDS = {
    "chat": "chat",
    "read": "read", "screen": "read", "search": "read", "documents": "read", "system": "read",
    "launch": "control", "navigate": "control", "close": "control", "type": "control", "media": "control",
    "window": "control", "files": "control", "pointer": "control", "routine": "control", "write_file": "control",
    "send": "control",      # pressing Send on a draft; the workflow always asks first (see CONFIRM)
    "freefall": "advanced", "harness": "advanced",
}
# Things Ultron always asks about first, whatever the access level.
CONFIRM = ("send", "publish", "purchase", "payment", "delete", "overwrite", "install", "system_setting", "credential")

NETWORK = {
    "cloud": "cloud AI",
    "web": "web lookups",
    "tts": "the online voice",
    "stt": "online speech recognition",
}


class Denied(PermissionError):
    """Raised at the point of execution. The message is safe to show the user."""


class Policy:
    def __init__(self, config):
        self.cfg = config
        self._lock = threading.Lock()
        self.private_chat = False  # temporary conversation: nothing is written to history
        self.listeners = []
        self._grant = None  # lives only in this Ultron process

    def _scope(self):
        brain = self.cfg.get("brain") or {}
        return (self.access(), self.mode(), self.privacy(), self.private_chat,
                brain.get("provider"), brain.get("gemini_model"), brain.get("cloud_model"),
                (self.cfg.get("freefall") or {}).get("planner"))

    def grant_control(self, provider):
        with self._lock:
            self.require("freefall")
            if self.privacy():
                raise Denied("Turn off privacy mode before granting screen control.")
            scope = self._scope()
            if self._grant != (scope, provider):
                self._grant = (scope, provider)

    def revoke_control(self):
        with self._lock:
            self._grant = None

    def control_grant(self):
        with self._lock:
            if self._grant is not None and self._grant[0] != self._scope():
                self._grant = None
            return self._grant

    # ── computer access ──────────────────────────────────────────
    def access(self) -> str:
        brain = self.cfg.get("brain") or {}
        if not brain.get("allow_actions", True):
            return "chat"
        level = brain.get("access_level")
        # Before access levels existed, "on" allowed everything; keep that for existing users.
        return level if level in ACCESS else "advanced"

    def set_access(self, level: str) -> str:
        if level not in ACCESS:
            raise ValueError("Access level must be chat, read, control or advanced.")
        with self._lock:
            if level == self.access():
                return level
            self.cfg.set("brain", "access_level", level)
            # The older on/off flag stays truthful for code and tests that read it.
            self.cfg.set("brain", "allow_actions", level != "chat")
        self._changed()
        return level

    def allows(self, capability: str) -> bool:
        need = NEEDS.get(capability, "advanced")
        return ACCESS.index(self.access()) >= ACCESS.index(need)

    def require(self, capability: str) -> None:
        if self.allows(capability):
            return
        need = NEEDS.get(capability, "advanced")
        names = {"chat": "Chat only", "read": "Read only", "control": "Computer control", "advanced": "Advanced automation"}
        raise Denied(f"That needs the {names[need]} access level; Ultron is on {names[self.access()]}. "
                     "Change it under Computer access.")

    # ── operating mode and privacy ───────────────────────────────
    def mode(self) -> str:
        mode = self.cfg.get("mode")
        if mode in MODES:
            return mode
        # Before modes existed, picking a cloud brain meant "use the cloud".
        return "online" if (self.cfg.get("brain") or {}).get("provider", "ollama") != "ollama" else "auto"

    def set_mode(self, mode: str) -> str:
        if mode not in MODES:
            raise ValueError("Mode must be offline, auto or online.")
        if mode == self.mode() and self.cfg.get("mode") == mode:
            return mode
        self.cfg.data["mode"] = mode
        self.cfg.save()
        self._changed()
        return mode

    def privacy(self) -> bool:
        return bool((self.cfg.get("privacy") or {}).get("enabled", False))

    def set_privacy(self, on: bool) -> bool:
        if bool(on) == self.privacy():
            return bool(on)
        self.cfg.set("privacy", "enabled", bool(on))
        self._changed()
        return bool(on)

    def network(self, kind: str) -> bool:
        """May Ultron contact an outside service of this kind right now?"""
        if self.mode() == "offline" or self.privacy():
            return False
        if kind == "cloud":
            return (self.cfg.get("brain") or {}).get("provider", "ollama") != "ollama"
        return True

    def require_network(self, kind: str) -> None:
        if self.network(kind):
            return
        what = NETWORK.get(kind, kind)
        if self.privacy():
            raise Denied(f"Privacy mode is on, so {what} is switched off.")
        if self.mode() == "offline":
            raise Denied(f"Offline mode is on, so {what} is switched off.")
        raise Denied(f"No cloud brain is set up, so {what} is unavailable.")

    def use_cloud(self, intent: str = "conversation") -> bool:
        """Should this request go to the configured cloud brain?"""
        if not self.network("cloud"):
            return False
        if self.mode() == "online":
            return True
        # Auto: stay local unless the user opted in, and then only for work a small model does badly.
        if not (self.cfg.get("routing") or {}).get("auto_cloud", False):
            return False
        return intent in ("web_research", "factual", "multi_step", "document_create", "document_edit")

    def snapshot(self) -> dict:
        return {"access": self.access(), "mode": self.mode(), "privacy": self.privacy(),
                "privateChat": self.private_chat, "autoCloud": bool((self.cfg.get("routing") or {}).get("auto_cloud", False)),
                "accessHelp": ACCESS_HELP}

    def _changed(self) -> None:
        self.revoke_control()
        for listener in list(self.listeners):
            try:
                listener()
            except Exception:
                pass


current: Policy | None = None


def install(config) -> Policy:
    global current
    current = Policy(config)
    return current


def uninstall() -> None:
    global current
    current = None


def require(capability: str) -> None:
    if current is not None:
        current.require(capability)


def allows(capability: str) -> bool:
    return current is None or current.allows(capability)


def require_network(kind: str) -> None:
    if current is not None:
        current.require_network(kind)


def network(kind: str) -> bool:
    return current is None or current.network(kind)
