"""A small always-on-top command bar for when the Ultron window is not in front.

Type or speak a follow-up without going back to the main window. The bar is an
ordinary window that the user clicks into; it installs no keyboard or mouse hook
and never takes focus by itself.
"""
from __future__ import annotations

import json
import threading
import time

TITLE = "Ultron bar"
SIZE = (384, 44)


def wanted(events: list) -> list:
    """Only display status, never the instruction, document text or URL."""
    result = []
    for event in events:
        if event.get("t") == "state":
            result.append(event)
        elif event.get("t") == "tool":
            label = {"web_search": "Searching the web", "news_search": "Checking news",
                     "read_web": "Reading page", "search_documents": "Searching documents",
                     "open_app": "Opening app", "open_url": "Opening page",
                     "find_apps": "Finding apps"}.get(event.get("name"), "Running tool")
            result.append({"t": "activity", "label": label if event.get("status") == "running" else "Working"})
        elif event.get("t") == "task":
            task = event.get("task") or {}
            status = task.get("status")
            if status != "running":
                result.append({"t": "activity", "label": "", "status": status})
                continue
            step = next((s for s in reversed(task.get("steps", [])) if s.get("status") == "running"), {})
            label = {"launch": "Opening app", "type": "Writing", "read": "Reading",
                     "navigate": "Opening page", "send": "Sending", "write_file": "Saving",
                     "freefall": "Starting screen control", "web": "Searching"}.get(step.get("capability"))
            label = task.get("activity") or label or {
                "Prepared the content": "Preparing content", "Prepared the change": "Preparing edits",
                "Verified the result": "Verifying result", "Checked the result": "Checking result",
            }.get(step.get("title")) or {
                "files": "Checking files", "app_launch": "Working with app", "browser": "Browsing",
                "web_research": "Searching", "document_create": "Preparing document",
                "document_edit": "Editing document", "factual": "Preparing answer",
            }.get(task.get("intent"), "Working")
            result.append({"t": "activity", "label": label, "status": status})
    return result


def should_show(foreground, main, bar, *, enabled=True, dismissed=False, main_exists=True) -> bool:
    """Show the bar whenever some other program is in front of Ultron's own window."""
    if not enabled or not main_exists:
        return False
    if foreground == main:
        return False
    if foreground == bar:
        return True                 # the user is typing in it
    return not dismissed


class BarApi:
    """window.pywebview.api.* for the bar. Private attributes stay out of the page."""

    def __init__(self, core, controller):
        self._core, self._controller = core, controller

    def send(self, text):
        text = str(text or "").strip()[:2000]
        if text:
            self._core.send_chat(text)
        return bool(text)

    def voice(self):
        self._core.voice_command()

    def stop(self):
        self._core.stop()

    def dismiss(self):
        self._controller.dismiss()

    def open_main(self):
        self._controller.open_main()


class BarController:
    def __init__(self, cfg, main_title: str):
        self.cfg, self.main_title = cfg, main_title
        self.window = self.main = None
        self.dismissed = False
        self._latest = {}
        self.visible = False
        self._stop = threading.Event()

    def enabled(self) -> bool:
        return bool((self.cfg.get("ui") or {}).get("floating_bar", True))

    # ── pushed from the interface bridge ─────────────────────────
    def push(self, events: list) -> None:
        events = wanted(events)
        for event in events:
            self._latest[event["t"]] = event
            if event.get("state") in ("idle", "offline"):
                self._latest.pop("activity", None)
        self._render(events)

    def _render(self, events):
        if not events or self.window is None or not self.visible:
            return
        try:
            self.window.evaluate_js("window.__ultronBar && window.__ultronBar(" + json.dumps(events) + ")")
        except Exception:
            pass

    # ── from the bar's own buttons ───────────────────────────────
    def dismiss(self) -> None:
        self.dismissed = True
        self._set(False)

    def open_main(self) -> None:
        try:
            self.main.restore()
            self.main.show()
        except Exception:
            pass
        hwnd = self._find(self.main_title)
        if hwnd:
            try:
                import win32gui as gui
                gui.SetForegroundWindow(hwnd)
            except Exception:
                pass

    # ── visibility ───────────────────────────────────────────────
    @staticmethod
    def _find(title):
        try:
            import win32gui as gui
            return gui.FindWindow(None, title) or None
        except Exception:
            return None

    @staticmethod
    def _foreground():
        try:
            import win32gui as gui
            return gui.GetForegroundWindow() or None
        except Exception:
            return None

    @staticmethod
    def _native(hwnd, show: bool) -> None:
        """Show without activating: appearing must never pull the keyboard away from the
        program the user is typing in."""
        import win32con as con
        import win32gui as gui
        if show:
            left, top, right, bottom = gui.GetWindowRect(hwnd)
            w, h = right - left, bottom - top
            if w > h > 0:
                region = gui.CreateRoundRectRgn(0, 0, w + 1, h + 1, h, h)
                gui.SetWindowRgn(hwnd, region, True)
                region.Detach()
        gui.ShowWindow(hwnd, con.SW_SHOWNOACTIVATE if show else con.SW_HIDE)
        if show:
            gui.SetWindowPos(hwnd, con.HWND_TOPMOST, 0, 0, 0, 0, con.SWP_NOMOVE | con.SWP_NOSIZE | con.SWP_NOACTIVATE)

    def _set(self, show: bool) -> None:
        if show == self.visible or self.window is None:
            return
        try:
            hwnd = self._find(TITLE)
            if hwnd:
                self._native(hwnd, show)
            else:
                self.window.show() if show else self.window.hide()
            self.visible = show
            if show:
                self._render(list(self._latest.values()))
        except Exception:
            pass

    def tick(self) -> None:
        main, bar, front = self._find(self.main_title), self._find(TITLE), self._foreground()
        if front is not None and front == main:
            self.dismissed = False        # coming back to Ultron re-arms the bar for next time
        self._set(should_show(front, main, bar, enabled=self.enabled(), dismissed=self.dismissed,
                              main_exists=bool(main)))

    def watch(self) -> None:
        """Check twice a second which window is in front. Reading that is not a hook."""
        while not self._stop.wait(.5):
            self.tick()

    def start(self) -> None:
        threading.Thread(target=self.watch, daemon=True, name="UltronBar").start()

    def stop(self) -> None:
        self._stop.set()


def place() -> tuple[int, int]:
    """Top centre of the primary screen in logical pixels."""
    try:
        import ctypes
        user = ctypes.windll.user32
        width = user.GetSystemMetrics(0)
        if hasattr(user, "GetDpiForSystem"):
            width = round(width * 96 / user.GetDpiForSystem())
    except Exception:
        width = 1920
    return max(0, (width - SIZE[0]) // 2), 8


def create(webview, url: str, core, cfg, main_window, main_title: str):
    """Create the hidden bar window. Returns its controller, or None if this pywebview cannot."""
    controller = BarController(cfg, main_title)
    x, y = place()
    try:
        window = webview.create_window(TITLE, url, js_api=BarApi(core, controller), width=SIZE[0], height=SIZE[1],
                                       x=x, y=y, frameless=True, on_top=True, easy_drag=True, resizable=False,
                                       hidden=True, min_size=SIZE, background_color="#111113", text_select=False)
    except Exception:
        return None
    controller.window, controller.main = window, main_window
    return controller
