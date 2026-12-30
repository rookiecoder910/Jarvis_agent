import os
import subprocess
import time


def blank_editor(open_app, cancel):
    """Find one visible blank tab, or use Notepad's Add New Tab UIA control."""
    import win32gui as gui
    import win32con as con
    import win32api, win32process

    def notepad(hwnd):
        pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        proc = win32api.OpenProcess(0x410, False, pid)
        try:
            return os.path.basename(win32process.GetModuleFileNameEx(proc, 0)).lower() == "notepad.exe"
        finally:
            proc.Close()

    def windows():
        result = []
        def collect(hwnd, _):
            if gui.IsWindowVisible(hwnd) and gui.GetClassName(hwnd) == "Notepad" and notepad(hwnd):
                result.append(hwnd)
            return True
        gui.EnumWindows(collect, None)
        return result

    def editor(root):
        items = []
        def collect(hwnd, _):
            if gui.IsWindowVisible(hwnd) and gui.GetClassName(hwnd) in ("RichEditD2DPT", "Edit") and notepad(hwnd):
                items.append(hwnd)
            return True
        gui.EnumChildWindows(root, collect, None)
        return items[0] if len(items) == 1 else None

    def is_blank(hwnd):
        return gui.SendMessageTimeout(hwnd, con.WM_GETTEXTLENGTH, 0, 0, con.SMTO_ABORTIFHUNG, 250)[1] == 0

    if not windows() and not open_app("Notepad"):
        raise ValueError("I couldn't launch Notepad.")
    deadline = time.monotonic() + 6
    created = False
    while time.monotonic() < deadline and not cancel.is_set():
        roots = windows()
        if len(roots) > 1:
            blanks = [hwnd for root in roots if not gui.IsIconic(root)
                      for hwnd in [editor(root)] if hwnd and is_blank(hwnd)]
            if blanks:
                return blanks[0]
            # EnumWindows returns the frontmost window first. Add a new tab there.
        if roots:
            root = roots[0]
            if gui.IsIconic(root):
                gui.ShowWindow(root, con.SW_RESTORE)
            hwnd = editor(root)
            if hwnd:
                if is_blank(hwnd):
                    return hwnd
                if not created and not cancel.is_set():
                    # Only the verified window handle enters this fixed UIA command.
                    script = (
                        "Add-Type -AssemblyName UIAutomationClient; "
                        f"$w=[System.Windows.Automation.AutomationElement]::FromHandle([IntPtr]{root}); "
                        "$b=$w.FindFirst([System.Windows.Automation.TreeScope]::Descendants,"
                        "[System.Windows.Automation.PropertyCondition]::new("
                        "[System.Windows.Automation.AutomationElement]::AutomationIdProperty,'AddButton')); "
                        "if(!$b -or $b.Current.ProcessId -ne $w.Current.ProcessId){exit 1}; "
                        "$b.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()"
                    )
                    exe = os.path.join(os.environ["SystemRoot"], "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
                    subprocess.run([exe, "-NoProfile", "-NonInteractive", "-Command", script],
                                   timeout=5, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
                    created = True
        cancel.wait(.1)
    raise ValueError("I couldn't verify a blank Notepad tab. No typing requested.")

def write_blank(open_app, cancel, text):
    """Insert into an empty native editor, without global input or clipboard."""
    import ctypes
    import win32gui as gui
    import win32con as con

    hwnd = blank_editor(open_app, cancel)
    root = gui.GetAncestor(hwnd, 2)
    try:
        gui.SetForegroundWindow(root)
    except Exception:
        pass  # Focus is optional for a handle-addressed edit.

    def send(message, w=0, l=0):
        return gui.SendMessageTimeout(hwnd, message, w, l, con.SMTO_ABORTIFHUNG, 1000)[1]

    if (not gui.IsWindowVisible(hwnd) or not gui.IsWindowEnabled(hwnd)
            or gui.GetWindowLong(hwnd, con.GWL_STYLE) & (con.ES_READONLY | con.ES_PASSWORD)
            or send(con.WM_GETTEXTLENGTH) or send(con.EM_GETSEL) or cancel.is_set()):
        raise ValueError("The Notepad target changed or was cancelled. Nothing was inserted.")
    source = ctypes.create_unicode_buffer(text)
    send(con.EM_REPLACESEL, 1, ctypes.addressof(source))
    size = len(text.encode("utf-16-le")) // 2
    result = ctypes.create_unicode_buffer(size + 1)
    return (send(con.WM_GETTEXTLENGTH) == size
            and send(con.WM_GETTEXT, size + 1, ctypes.addressof(result)) == size
            and result.value == text)


def visible_editor(preferred=None):
    """Find a single visible Notepad editor without opening or switching tabs."""
    import win32gui as gui
    from ultron_editors import NotepadDoc
    editors = []

    def child(hwnd, _):
        if gui.IsWindowVisible(hwnd) and gui.GetClassName(hwnd) in ("RichEditD2DPT", "Edit"):
            doc = NotepadDoc(hwnd)
            if doc.alive():
                editors.append(doc)
        return True

    def root(hwnd, _):
        if gui.GetClassName(hwnd) == "Notepad" and gui.IsWindowVisible(hwnd) and not gui.IsIconic(hwnd):
            gui.EnumChildWindows(hwnd, child, None)
        return True

    gui.EnumWindows(root, None)
    if len(editors) == 1:
        return editors[0]
    if editors and (editors[0].hwnd == preferred or
                    gui.GetAncestor(editors[0].hwnd, 2) == gui.GetForegroundWindow()):
        return editors[0]
    return None

def wait_for_launch(cancel):
    """Let Windows finish restoring tabs before choosing a blank editor."""
    import win32gui as gui
    deadline = time.monotonic() + 3
    while not cancel.is_set() and time.monotonic() < deadline:
        doc = visible_editor()
        if doc and gui.GetAncestor(doc.hwnd, 2) == gui.GetForegroundWindow() and not doc.read():
            return
        cancel.wait(.1)
