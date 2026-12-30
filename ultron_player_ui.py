"""Named-track search through the verified media player's Windows accessibility tree."""
import re
import time
from ultron_task import Cancelled
import ultron_policy


class PlayerUI:
    def __init__(self, hwnd, cancel):
        import win32gui
        import win32process
        from comtypes.client import GetModule, CreateObject
        self.hwnd, self.cancel = hwnd, cancel
        self.pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        self.gui = win32gui
        self.u = GetModule('UIAutomationCore.dll')
        self.api = CreateObject(self.u.CUIAutomation, interface=self.u.IUIAutomation)
        self.root = self.api.ElementFromHandle(hwnd)

    def guard(self):
        if self.cancel.is_set() or self.gui.GetForegroundWindow() != self.hwnd:
            raise Cancelled("Player lost focus or was stopped.")
        ultron_policy.require("media")
        if self.root.CurrentProcessId != self.pid:
            raise Cancelled("Player changed.")

    def controls(self, kind):
        self.guard()
        condition = self.api.CreatePropertyCondition(self.u.UIA_ControlTypePropertyId, kind)
        items = self.root.FindAll(self.u.TreeScope_Descendants, condition)
        return [items.GetElement(i) for i in range(items.Length)]

    def invoke(self, button):
        self.guard()
        if button.CurrentProcessId != self.pid or button.CurrentIsOffscreen or not button.CurrentIsEnabled:
            raise Cancelled("Player control unavailable.")
        button.GetCurrentPattern(self.u.UIA_InvokePatternId).QueryInterface(self.u.IUIAutomationInvokePattern).Invoke()

    def transport_button(self, action):
        # Restrict to the playback cluster. Other views can also have a Next button.
        controls = self.controls(self.u.UIA_ButtonControlTypeId)
        buttons = [b for b in controls if not b.CurrentIsOffscreen]
        names = [b.CurrentName for b in buttons]
        found = []
        for i, name in enumerate(names):
            if name != action.capitalize() or not buttons[i].CurrentIsEnabled:
                continue
            nearby = names[max(0, i-5):i+6]
            if "Previous" in nearby and "Next" in nearby and ("Pause" in nearby or "Play" in nearby):
                found.append(buttons[i])
        if len(found) != 1:
            return False
        self.invoke(found[0])
        return True

    def open_search(self):
        for attempt in range(16):
            found = [b for b in self.controls(self.u.UIA_ButtonControlTypeId)
                     if b.CurrentName == 'Search' and not b.CurrentIsOffscreen]
            if len(found) == 1:
                self.invoke(found[0])
                return
            self.cancel.wait(.3)
        raise ValueError("Could not identify the music search control.")

    def search(self, query):
        ultron_policy.require("type")
        ultron_policy.require_network("web")
        self.open_search()
        for attempt in range(30):
            self.guard()
            box = self.api.GetFocusedElement()
            if (box.CurrentProcessId == self.pid and box.CurrentControlType in (50003, 50004)
                    and not box.CurrentIsPassword and not box.CurrentIsOffscreen
                    and re.search(r"search|what do you want to play", box.CurrentName or "", re.I)
                    and "address" not in box.CurrentName.lower()):
                break
            self.cancel.wait(.1)
        else:
            raise ValueError("Could not verify the player's search field.")
        value = box.GetCurrentPattern(self.u.UIA_ValuePatternId).QueryInterface(self.u.IUIAutomationValuePattern)
        before = value.CurrentValue
        if not query.startswith(before):
            raise ValueError("The player already has a different query. Clear the search field first.")
        if before == query:
            return
        for i in range(len(before)+1, len(query)+1):
            self.guard()
            ultron_policy.require("type")
            if not box.CurrentHasKeyboardFocus or value.CurrentValue != query[:i-1]:
                raise Cancelled("Music search was interrupted.")
            value.SetValue(query[:i])
            for _ in range(15):
                self.cancel.wait(.07)
                if value.CurrentValue == query[:i]:
                    break
        if value.CurrentValue != query:
            raise ValueError("Could not verify the search query.")

    def play_result(self, title):
        for _ in range(24):
            self.guard()
            for b in self.controls(self.u.UIA_ButtonControlTypeId):
                if ((b.CurrentName or "").casefold() == ("Play " + title).casefold()
                        and not b.CurrentIsOffscreen and b.CurrentIsEnabled):
                    self.invoke(b)
                    return
            self.cancel.wait(.25)
        raise ValueError("No exact playable title was visible in the search results.")
