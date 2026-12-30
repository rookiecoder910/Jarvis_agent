"""Ultron desktop pet. Run separately so Tk and WebView have independent event loops."""
import ctypes
import math
import struct
import sys
import time
import tkinter as tk
import webbrowser
from tkinter import messagebox, simpledialog
from urllib.parse import quote_plus

import win32api
import win32con as wc
import win32gui as gui
from PIL import ImageTk
from ultron_pet_art import frame, sprites
from ultron_gaze import Gaze, HeadPat
from ultron_reactions import Reactions


def reaction(seconds):
    if seconds < .65:
        return "fall", seconds/.65
    if seconds < 2.35:
        return "dizzy", seconds-.65
    if seconds < 4.35:
        return "pout", seconds-2.35
    return "return", min(1, (seconds-4.35)/.55)


def type_text(hwnd, text):
    # Send literal Unicode, never interpret shortcuts or press Enter.
    class Keyboard(ctypes.Structure):
        _fields_ = [("key",ctypes.c_ushort),
                    ("scan",ctypes.c_ushort), ("flags",ctypes.c_ulong),
                    ("time",ctypes.c_ulong), ("extra",ctypes.c_void_p),
                    ("pad",ctypes.c_byte*8)]  # INPUT union includes the larger MOUSEINPUT
    class Input(ctypes.Structure):
        _fields_ = [("kind",ctypes.c_ulong), ("keyboard",Keyboard)]
    raw = text.encode("utf-16-le")
    for unit, in struct.iter_unpack("<H", raw):
        if gui.GetForegroundWindow()!=hwnd:
            raise RuntimeError("Typing stopped because the active window changed.")
        pair = (Input*2)(Input(1,Keyboard(0,unit,4)),Input(1,Keyboard(0,unit,6)))
        if ctypes.windll.user32.SendInput(2,pair,ctypes.sizeof(Input)) != 2:
            raise RuntimeError("Windows blocked typing into this app.")


class Pet:
    def __init__(self, root, catalog):
        self.root, self.catalog = root, catalog
        self.assistant = None
        self.reactions = Reactions()
        self.poses = sprites()
        try:
            self.gaze = Gaze()
        except OSError:
            self.gaze = None
        self.cursor = None
        self.awake_until = 0
        self.target = self.drag = self.fell = None
        self.busy = False
        self.ratio = .72
        self.last = time.monotonic()
        self.x = self.y = 0
        root.overrideredirect(True)
        root.attributes("-topmost", True, "-transparentcolor", "#01fe02")
        self.label = tk.Label(root, bg="#01fe02", bd=0, highlightthickness=0)
        self.label.pack()
        self.label.bind("<Button-1>", self.press)
        self.label.bind("<B1-Motion>", self.move)
        self.label.bind("<ButtonRelease-1>", self.release)
        self.label.bind("<Button-3>", self.menu)
        root.geometry("152x152+0+0")
        root.update_idletasks()
        self.hwnd = gui.GetAncestor(root.winfo_id(), 2)
        gui.SetWindowLong(self.hwnd, wc.GWL_EXSTYLE,
                          gui.GetWindowLong(self.hwnd,wc.GWL_EXSTYLE)|wc.WS_EX_NOACTIVATE|wc.WS_EX_TOOLWINDOW)
        self.tick()

    def press(self, event):
        if self.fell is None:
            self.drag = event.x_root,event.y_root,self.x,self.y

    def move(self, event):
        if self.drag:
            x,y,left,top = self.drag
            self.place(left+event.x_root-x, top+event.y_root-y)

    def release(self, event):
        if not self.drag:
            return
        x,y,_,_ = self.drag
        self.drag = None
        self.last = time.monotonic()
        if event.y_root-y >= 32:
            self.fell = self.last,self.x,min(self.y,self.anchor()[2])
        elif math.hypot(event.x_root-x,event.y_root-y)<6:
            self.menu(event)
        else:
            self.ratio = min(1,max(0,(event.x_root-self.left)/self.width))

    def place(self,x,y):
        self.x,self.y = round(x),round(y)
        gui.SetWindowPos(self.hwnd,wc.HWND_TOPMOST,self.x,self.y,152,152,wc.SWP_NOACTIVATE)

    def anchor(self):
        h = gui.GetForegroundWindow()
        if self.assistant and self.assistant.window is not None:
            if h == gui.GetAncestor(self.assistant.window.winfo_id(), 2):
                h = None
        if (h and h!=self.hwnd and gui.IsWindowVisible(h) and not gui.IsIconic(h)
                and gui.GetClassName(h) not in ("Progman","WorkerW","Shell_TrayWnd","#32768")
                and gui.GetWindowText(h)):
            self.target = h
        if self.target and (not gui.IsWindow(self.target) or gui.IsIconic(self.target)
                            or not gui.IsWindowVisible(self.target)):
            self.target = None
        monitor = win32api.MonitorFromWindow(self.target or 0,2)
        l,t,r,b = win32api.GetMonitorInfo(monitor)["Work"]
        a,c,e,f = gui.GetWindowRect(self.target) if self.target else (l,b-28,r,b)
        self.left,self.width = a,max(1,e-a)
        x = min(r-152,max(l,a+self.width*self.ratio-76))
        # With no space above a maximized app, sit inside its lower edge.
        y = c-122 if c-t>=122 else f-152
        return x,min(b-152,max(t,y)),b-152

    def tick(self):
        started = time.monotonic()
        gaze = None
        try:
            if self.busy or self.drag:
                if self.gaze:
                    self.gaze.pat = HeadPat()
                return
            now = started
            x,y,bottom = self.anchor()
            t = now-self.last
            cursor = win32api.GetCursorPos()
            if cursor!=self.cursor and not self.fell and (self.target or
                    (abs(cursor[0]-x-76)<36 and abs(cursor[1]-y-40)<24)):
                self.awake_until = now+25
            self.cursor = cursor
            if self.gaze and now<self.gaze.speaking_until:
                self.awake_until = now+25
            state = "sleep" if t>25 and now>=self.awake_until else "idle"
            if self.fell:
                start,x0,y0 = self.fell
                state,t = reaction(now-start)
                if state=="return":
                    progress = t*t*(3-2*t)
                    x,y = x0+(x-x0)*progress,bottom+(y-bottom)*progress
                    state = "idle"
                    t = now-start-4.35
                    if progress>=1:
                        self.fell = None
                        self.last = start+4.35
                else:
                    x,y = x0,bottom
                    if state=="fall":
                        y = y0+(bottom-y0)*t*t-90*math.sin(math.pi*t)
            if self.gaze and (self.fell or abs(x-self.x)>3 or abs(y-self.y)>3):
                self.gaze.pat.samples.clear()
            self.place(x,y)
            speaking = self.gaze and now<self.gaze.speaking_until
            mode = self.reactions.select(now,speaking)
            if mode!='idle' and not self.fell:
                state='idle'
                self.awake_until=now+2
            gaze = self.gaze if state=="idle" and not self.fell else None
            if gaze:
                gaze.pat.update(now,cursor[0]-self.x,cursor[1]-self.y)
                direction = (cursor[0]-self.x-76,cursor[1]-self.y-65) if self.target else (0,0)
                gaze.track(now,*direction)
            if mode!='idle' and not self.fell and self.reactions.frames and not (gaze and gaze.pat.amount):
                image = self.reactions.draw(mode,now)
            else:
                image = frame(self.poses,state,t,gaze)
            self.photo = ImageTk.PhotoImage(image)
            self.label.configure(image=self.photo)
        except gui.error:
            self.target = None
        finally:
            sleeping = started-self.last>25 and started>=self.awake_until
            fps = 50 if self.fell else (12 if sleeping else 30)
            if gaze and gaze.moving:
                fps = 60
            elapsed = time.monotonic()-started
            self.root.after(max(1,round(1000*(1/fps-elapsed))),self.tick)

    def menu(self,event):
        if self.busy:
            return
        self.busy = True
        self.last = time.monotonic()
        h = self.target
        menu = tk.Menu(self.root, tearoff=False)
        if self.assistant:
            menu.add_command(label="Ask Luna…", command=self.assistant.show)
            menu.add_separator()
        menu.add_command(label="Open app…", command=lambda:self.action("Open app",h))
        menu.add_command(label="Search web…", command=lambda:self.action("Search web",h))
        if h and gui.IsWindow(h):
            menu.add_separator()
            menu.add_command(label=gui.GetWindowText(h)[:46],state="disabled")
            for name in ("Type here…","Minimize","Close window"):
                menu.add_command(label=name,command=lambda n=name:self.action(n,h))
        menu.add_separator()
        menu.add_command(label="Hide until restart",command=self.root.quit)
        try:
            menu.tk_popup(event.x_root,event.y_root)
        finally:
            menu.grab_release()
            menu.destroy()
            self.busy = False

    def action(self,name,h):
        try:
            if name=="Minimize":
                gui.ShowWindow(h,wc.SW_MINIMIZE)
            elif name=="Close window":
                if messagebox.askyesno(name, "Close "+gui.GetWindowText(h)+"?",parent=self.root):
                    gui.PostMessage(h,wc.WM_CLOSE,0,0)
            else:
                text = simpledialog.askstring("Ultron",name,parent=self.root)
                if not text:
                    return
                if name=="Open app":
                    if not self.catalog.launch(text.strip()):
                        raise ValueError("App not found in Ultron’s catalog.")
                elif name=="Search web":
                    webbrowser.open("https://www.google.com/search?q="+quote_plus(text))
                else:
                    gui.SetForegroundWindow(h)
                    time.sleep(.12)
                    type_text(h,text)
        except Exception as exc:
            messagebox.showerror("Ultron",str(exc),parent=self.root)


if __name__=="__main__":
    from jarvis_config import Config
    from ultron_apps import AppCatalog
    root = tk.Tk()
    pet = Pet(root,AppCatalog(Config()))
    pet.reactions.start()
    if '--assistant' in sys.argv:
        from ultron_luna import LunaPanel
        pet.assistant = LunaPanel(pet)
        if '--meet-luna' in sys.argv:
            root.after(3500,pet.assistant.show)
    if len(sys.argv)>1:
        import psutil
        parent = psutil.Process(int(sys.argv[1]))
        def check_parent():
            if parent.is_running():
                root.after(1000,check_parent)
            else:
                root.quit()
        check_parent()
    root.mainloop()
