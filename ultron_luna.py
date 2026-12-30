"""Luna's private, parent-child connection to the running Ultron session."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
from ultron_coordinator import panel_control

INTRO = ("I’m Luna. Ultron and I share one conversation. Ask me “What’s Ultron working on?” "
         "or say “Ask Ultron to…” to pass him a task. You can switch who replies without starting over.")
ABOUT = ("Luna is my desktop assistant. Click the girl with glasses and choose Ask Luna "
         "to type or speak to me. She can also open apps, search, and manage the window she’s sitting on.")


def encode(message):
    return (json.dumps(message, ensure_ascii=True) + "\n").encode("ascii")


def start(core):
    options = ['--meet-luna'] if '--meet-luna' in sys.argv else []
    child = subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name('ultron_pet.py')), str(os.getpid()), '--assistant', *options],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)
    outgoing = queue.Queue()
    core.coordinator.send = outgoing.put
    core.speaker.on_luna_level = lambda level: outgoing.put(dict(kind='mouth',level=level))

    def write():
        try:
            for event in iter(outgoing.get, None):
                child.stdin.write(encode(event))
                child.stdin.flush()
        except (ValueError, OSError):
            pass

    def read():
        try:
            for line in child.stdout:
                try:
                    request = json.loads(line)
                    if isinstance(request,dict) and isinstance(request.get('id'),int):
                        dispatch(core,request,outgoing.put)
                except ValueError:
                    continue
        finally:
            core.coordinator.send = None
            core.speaker.on_luna_level = None
            outgoing.put(None)

    threading.Thread(target=write, daemon=True, name='LunaReplies').start()
    threading.Thread(target=read, daemon=True, name='LunaCommands').start()
    return child


def dispatch(core, request, send):
    def reply(kind,text=''):
        send(dict(id=request['id'],kind=kind,text=text))
    try:
        action = request.get('action')
        if action in ('status','handoff','handoff_ultron'):
            query = {'status':'task status','handoff':'let Luna handle this',
                     'handoff_ultron':'let Ultron handle this'}[action]
            reply('notice',core.coordinator.control(query))
        elif action=='banter' and panel_control(request.get('text',''))=='banter':
            core.send_chat(request['text'],reply=lambda _,text:reply('notice',text))
        elif action=='stop':
            core.stop()
            reply('done','Stopped.')
        elif action=='voice':
            core.voice_command(reply=reply)
        elif action=='ask':
            text = str(request.get('text','')).strip()
            if text:
                core.send_chat(text,reply=reply)
    except Exception:
        reply('done','I couldn’t reach Ultron. Check the main window and try again.')


class LunaPanel:
    """Tk owns all widgets. Pipe readers never touch the UI directly."""
    def __init__(self,pet):
        self.pet = pet
        self.window = None
        self.seq = 0
        self.pending = False
        self.presenter = 'Ultron'
        self.incoming = queue.Queue()
        threading.Thread(target=self.read,daemon=True,name='LunaInbox').start()
        pet.root.after(16,self.poll)

    def read(self):
        for line in sys.stdin.buffer:
            self.incoming.put(json.loads(line))
        self.incoming.put(None)

    def poll(self):
        while not self.incoming.empty():
            event = self.incoming.get()
            if event is None:
                self.pet.root.quit()
                return
            if event.get('kind')=='mouth':
                if self.pet.gaze:
                    self.pet.gaze.speech_level(event['level'])
                continue
            if event.get('kind')=='activity':
                import time
                self.pet.reactions.receive(event,time.monotonic())
                self.presenter = event.get('presenter','Ultron')
                if self.window is not None:
                    self.status.set(self.pet.reactions.label)
                    self.update_handoff()
                continue
            if self.window is None or event['id']!=self.seq:
                continue
            kind,text = event['kind'],event['text']
            if kind=='notice':
                self.add('Luna',text)
            elif kind=='heard':
                self.add('You',text)
                self.status.set('Ultron is working…')
            elif kind in ('done','ultron_done'):
                self.add('Ultron' if kind=='ultron_done' else 'Luna',text or 'No reply. Check Ultron’s main window.')
                self.pending = False
                self.status.set(self.pet.reactions.label)
        self.pet.root.after(16,self.poll)

    def add(self,who,text):
        self.log.configure(state='normal')
        self.log.insert('end',who+'\n','name')
        self.log.insert('end',text+'\n\n')
        self.log.configure(state='disabled')
        self.log.see('end')

    def update_handoff(self):
        target = 'Ultron' if self.presenter=='Luna' else 'Luna'
        action = 'handoff_ultron' if target=='Ultron' else 'handoff'
        self.handoff.configure(text=f'Let {target} take over',command=lambda:self.submit(action))

    def submit(self,action):
        text = self.entry.get().strip() if action=='ask' else ''
        if action=='ask' and not text:
            return
        if self.pending and action=='ask':
            action = panel_control(text) or action
        side_request = action in ('status','handoff','handoff_ultron','banter')
        if self.pending and action!='stop' and not side_request:
            self.status.set('Wait for Ultron or press Stop')
            return
        if text:
            self.add('You',text)
            self.entry.delete(0,'end')
        if not side_request:
            self.pending = True
            self.seq += 1
            self.status.set({'ask':'Working…','voice':'Listening…','stop':'Stopping…'}[action])
        try:
            sys.stdout.buffer.write(encode(dict(id=self.seq,action=action,text=text)))
            sys.stdout.buffer.flush()
        except OSError:
            self.pending = False
            self.status.set('Disconnected from Ultron')

    def close(self):
        self.window.destroy()
        self.window = None
        self.pending = False
        self.seq += 1

    def show(self):
        import tkinter as tk
        import win32api
        if self.window is not None:
            self.window.lift()
            self.entry.focus_force()
            return
        pet = self.pet
        w = self.window = tk.Toplevel(pet.root)
        w.title('Ask Luna')
        w.attributes('-topmost',True)
        w.protocol('WM_DELETE_WINDOW',self.close)
        bg,ink,rose = '#241e30','#fff3fa','#ffafd1'
        w.configure(bg=bg,padx=14,pady=12)
        self.status = tk.StringVar(w,self.pet.reactions.label)
        tk.Label(w,text='Luna',bg=bg,fg=rose,font=('Segoe UI',16,'bold')).pack(anchor='w')
        tk.Label(w,textvariable=self.status,bg=bg,fg='#d6c6e4',font=('Segoe UI',10)).pack(anchor='w')
        self.log = tk.Text(w,width=42,height=10,wrap='word',font=('Segoe UI',10),bg=bg,
                           fg=ink,bd=0,highlightthickness=0,cursor='arrow')
        self.log.tag_configure('name',foreground=rose,font=('Segoe UI',10,'bold'))
        self.log.pack(fill='both',expand=True,pady=8)
        self.add('Luna',INTRO)
        options=tk.Frame(w,bg=bg)
        options.pack(fill='x',pady=(0,6))
        style=dict(bg=bg,fg=rose,relief='flat',font=('Segoe UI',9))
        tk.Button(options,text='Task status',command=lambda:self.submit('status'),**style).pack(side='left')
        self.handoff=tk.Button(options,**style)
        self.handoff.pack(side='left')
        self.update_handoff()
        self.entry = tk.Entry(w,bg='#42374f',fg=ink,insertbackground=ink,bd=0,font=('Segoe UI',11))
        self.entry.pack(fill='x',ipady=7)
        self.entry.bind('<Return>',lambda e:self.submit('ask'))
        w.bind('<Escape>',lambda e:self.close())
        buttons=tk.Frame(w,bg=bg)
        buttons.pack(fill='x',pady=(10,0))
        for label,action in [('Ask Luna','ask'),('Speak','voice'),('Stop','stop')]:
            tk.Button(buttons,text=label,command=lambda a=action:self.submit(a),
                      font=('Segoe UI',10,'bold'),bg=rose if action=='ask' else '#42374f',
                      fg=bg if action=='ask' else ink,relief='flat',padx=12).pack(side='left',padx=(0,6))
        w.update_idletasks()
        l,t,r,b = win32api.GetMonitorInfo(win32api.MonitorFromWindow(pet.hwnd,2))['Work']
        width,height=w.winfo_reqwidth(),w.winfo_reqheight()
        x=pet.x-width-12 if pet.x-width-12>=l else pet.x+154
        y=max(t+36,min(b-height-12,pet.y+140-height))
        w.geometry(f'+{min(x,r-width-8)}+{y}')
        self.entry.focus_force()
