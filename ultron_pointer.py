"""Transient click-through Windows halo for Ultron-generated pointer events."""
import os
import threading
import time


class PointerHalo:
    def __init__(self):
        self.latest = None
        self.pulse_until = 0
        self.started = False
        self._lock = threading.Lock()

    def show(self, x, y, click=False):
        if os.name != "nt":
            return
        with self._lock:
            now = time.monotonic()
            if click:
                self.pulse_until = now + .19
            self.latest = (int(x), int(y), now)
            if not self.started:
                threading.Thread(target=self._run, daemon=True, name="PointerHalo").start()
                self.started = True

    def _run(self):
        try:
            self._display()
        except Exception:
            # Optional pywin32 support must never interrupt gesture control.
            return

    def _display(self, stop=None):
        import ctypes
        import win32gui as gui
        import win32con as c
        # Freefall reports physical pixels. Use the same coordinates only on
        # this dedicated window thread, without changing the UI or OS scaling.
        set_dpi = getattr(ctypes.windll.user32, "SetThreadDpiAwarenessContext", None)
        if set_dpi:
            set_dpi(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2
        wc = gui.WNDCLASS()
        wc.lpszClassName = f"UltronHalo{id(self)}"
        wc.hInstance = gui.GetModuleHandle(None)
        wc.lpfnWndProc = gui.DefWindowProc
        wc.hbrBackground = gui.CreateSolidBrush(0xFFD742)
        gui.RegisterClass(wc)
        flags = c.WS_EX_LAYERED | c.WS_EX_TRANSPARENT | c.WS_EX_TOOLWINDOW | 0x08000000  # NOACTIVATE
        hwnd = gui.CreateWindowEx(flags, wc.lpszClassName, "", c.WS_POPUP,
                                  0, 0, 48, 48, 0, 0, wc.hInstance, None)
        previous = None
        # Loading pywin32 and creating the first window can consume the
        # entire click pulse. Start its visual lifetime when rendering is ready.
        ready = time.monotonic()
        with self._lock:
            if self.pulse_until and self.latest[2] < ready and ready - self.latest[2] < 1:
                x, y, stamp = self.latest
                if self.pulse_until > stamp:
                    self.pulse_until = ready + .19
                    self.latest = (x, y, ready)
        try:
            while stop is None or not stop.is_set():
                gui.PumpWaitingMessages()
                x, y, stamp = self.latest
                now = time.monotonic()
                age = now - stamp
                if age >= .38:
                    if previous is not None:
                        gui.ShowWindow(hwnd, c.SW_HIDE)
                        previous = None
                    time.sleep(.04)
                    continue
                pulse = self.pulse_until - now
                radius = 15 if pulse <= 0 else 23 - int(8 * pulse / .19)
                if radius != previous:
                    outer = gui.CreateEllipticRgnIndirect((24-radius, 24-radius, 24+radius, 24+radius))
                    inner = radius - (3 if pulse > 0 else 2)
                    hole = gui.CreateEllipticRgnIndirect((24-inner, 24-inner, 24+inner, 24+inner))
                    gui.CombineRgn(outer, outer, hole, c.RGN_DIFF)
                    gui.DeleteObject(hole.Detach())
                    # Small cyan arrow points toward the action hotspot while
                    # leaving the actual OS cursor and target center visible.
                    arrow = gui.CreatePolygonRgn(
                        [(20, 20), (6, 15), (10, 13), (4, 7), (7, 4), (13, 10), (15, 6)],
                        c.WINDING)
                    gui.CombineRgn(outer, outer, arrow, c.RGN_OR)
                    gui.DeleteObject(arrow.Detach())
                    gui.SetWindowRgn(hwnd, outer, True)
                    outer.Detach()  # Windows owns the region now.
                    previous = radius
                alpha = int((230 if pulse > 0 else 165) * min(1, (.38-age)/.16))
                gui.SetLayeredWindowAttributes(hwnd, 0, alpha, c.LWA_ALPHA)
                gui.SetWindowPos(hwnd, c.HWND_TOPMOST, x-24, y-24, 48, 48,
                                 c.SWP_NOACTIVATE | c.SWP_SHOWWINDOW)
                time.sleep(.016)
        finally:
            gui.DestroyWindow(hwnd)
            gui.UnregisterClass(wc.lpszClassName, wc.hInstance)


halo = PointerHalo()

class UltronMouse:
    """Only explicit Ultron calls generate visual feedback. Never hook OS input."""

    def __init__(self):
        self._lock = threading.Lock()

    @staticmethod
    def _mark(x, y, click=False):
        try:
            halo.show(x, y, click=click)
        except Exception:
            # A display failure must not cause a successful click to be retried.
            pass

    def move_to(self, x, y):
        import pyautogui
        with self._lock:
            pyautogui.moveTo(x, y, _pause=False)
            self._mark(x, y)

    def click(self, x=None, y=None, *, button="primary"):
        import pyautogui
        if (x is None) != (y is None):
            raise ValueError("Supply both coordinates or neither.")
        if button not in ("primary", "left", "right", "middle"):
            raise ValueError("Unsupported mouse button.")
        with self._lock:
            if x is None:
                x, y = pyautogui.position()
            pyautogui.click(x, y, button=button, _pause=False)
            self._mark(x, y, click=True)


mouse = UltronMouse()
