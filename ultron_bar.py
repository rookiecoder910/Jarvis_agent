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
SIZE = (480, 156)
# What the bar needs from the stream of interface events. Camera frames, logs and
# settings stay with the main window.
EVENTS = {"state", "msg", "msg_start", "msg_tok", "msg_end", "task", "history_reset"}


def wanted(events: list) -> list:
    return [e for e in events if e.get("t") in EVENTS]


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
        self.visible = False
        self._stop = threading.Event()

    def enabled(self) -> bool:
        return bool((self.cfg.get("ui") or {}).get("floating_bar", True))

    # ── pushed from the interface bridge ─────────────────────────
    def push(self, events: list) -> None:
        events = wanted(events)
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
    """Bottom centre of the primary screen, clear of the taskbar."""
    try:
        import ctypes
        user = ctypes.windll.user32
        width, height = user.GetSystemMetrics(0), user.GetSystemMetrics(1)
    except Exception:
        width, height = 1920, 1080
    return max(0, (width - SIZE[0]) // 2), max(0, height - SIZE[1] - 96)


def create(webview, url: str, core, cfg, main_window, main_title: str):
    """Create the hidden bar window. Returns its controller, or None if this pywebview cannot."""
    controller = BarController(cfg, main_title)
    x, y = place()
    try:
        window = webview.create_window(TITLE, url, js_api=BarApi(core, controller), width=SIZE[0], height=SIZE[1],
                                       x=x, y=y, frameless=True, on_top=True, easy_drag=True, resizable=False,
                                       hidden=True, background_color="#05090d", text_select=False)
    except Exception:
        return None
    controller.window, controller.main = window, main_window
    return controller
