"""Opt-in Ultron bridge. Only the SSH client forwards this loopback listener."""
import asyncio
import base64
import json
import os
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ultron_coordinator import panel_control
from jarvis_voice import clean_for_speech

PORT = 48762


class Bridge:
    def __init__(self, core, code):
        self.core = core
        self.code = code
        self.until = time.monotonic() + 900
        self.attempts = 0
        self.token = None
        self.lock = threading.RLock()
        self.jobs = {}
        self.audio = threading.Semaphore(1)

    def pair(self, code):
        with self.lock:
            if not self.code or self.attempts >= 6 or time.monotonic() > self.until:
                return None
            self.attempts += 1
            if not secrets.compare_digest(self.code.encode(), str(code).encode()):
                return None
            self.token = secrets.token_urlsafe(32)
            self.code = None
            return self.token

    def state(self, key):
        c = self.core.coordinator
        with c.lock:
            turn = c.current
            event = dict(c.last_event or {}) if turn or c.listening else {}
            mode = event.get('mode', turn.mode if turn else 'idle')
            status = c.control('task status')
            presenter = 'Luna' if turn and turn.luna else 'Ultron'
        with self.lock:
            job = self.jobs.get(key)
        return dict(mode=mode, status=status, presenter=presenter, busy=bool(turn), job=job)

    def ask(self, key, text):
        if not re.fullmatch('[a-zA-Z0-9-]{16,64}', key) or not 0 < len(text) <= 2048:
            return 400, dict(error='Invalid request')
        c = self.core.coordinator
        def reply(kind, answer):
            with self.lock:
                self.jobs[key] = dict(done=kind != 'notice', text=str(answer)[:16000],
                                      luna=kind != 'ultron_done')
        reply.mobile = True
        with c.lock:
            with self.lock:
                if key in self.jobs:
                    return 200, dict(accepted=True)
                if c.current and not panel_control(text):
                    return 409, dict(error='Ultron is busy. Ask for task status or switch who replies.')
                if len(self.jobs) >= 64:
                    del self.jobs[next(iter(self.jobs))]
                self.jobs[key] = dict(done=False, text='Working…')
            try:
                self.core.send_chat(text, reply=reply, luna=True)
            except Exception:
                reply('done','Ultron could not start that request.')
        return 200, dict(accepted=True)

    def voice(self, key):
        with self.lock:
            job = self.jobs.get(key)
        if not job or not job.get('done'):
            return {}
        if not self.audio.acquire(False):
            return {}
        path = None
        try:
            speaker = self.core.speaker
            text = clean_for_speech(job['text'])[:650]
            if not text:
                return {}
            if speaker._use_edge():
                with asyncio.Runner() as runner:
                    path = speaker._edge_synth(runner.get_loop(), text, luna=job['luna'], optional=True)
            if not path and self.core.cfg.get('voice','fallback_to_sapi',True):
                path = speaker._offline_clip(text,job['luna'])
            if not path:
                return {}
            import av
            import numpy as np
            levels = []
            with av.open(path) as stream:
                for frame in stream.decode(audio=0):
                    levels.append(float(np.abs(frame.to_ndarray().astype('float32')).mean()))
            peak = max(levels,default=0) or 1
            return dict(audio=base64.b64encode(Path(path).read_bytes()).decode(),
                        levels=[round(min(1,2*x/peak)**.65,2) for x in levels])
        finally:
            if path:
                Path(path).unlink(missing_ok=True)
            self.audio.release()


def serve(core, code, port=PORT):
    bridge = Bridge(core,code)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def do_POST(self):
            self.connection.settimeout(10)
            try:
                size = int(self.headers.get('Content-Length','0'))
                if self.headers.get('Origin') or self.headers.get_content_type() != 'application/json' or not 0 < size <= 16384:
                    return self.send_error(400)
                data = json.loads(self.rfile.read(size))
                if not isinstance(data,dict):
                    return self.send_error(400)
                key = str(data.get('id',''))
                status = 200
                if self.path == '/pair':
                    token = bridge.pair(data.get('code',''))
                    if not token:
                        return self.send_error(403)
                    result = dict(token=token)
                elif not bridge.token or not secrets.compare_digest(
                        self.headers.get('Authorization','').encode(), ('Bearer '+bridge.token).encode()):
                    return self.send_error(401)
                elif self.path == '/state':
                    result = bridge.state(key)
                elif self.path == '/ask':
                    status,result = bridge.ask(key,str(data.get('text','')).strip())
                elif self.path == '/voice':
                    result = bridge.voice(key)
                else:
                    return self.send_error(404)
                body = json.dumps(result).encode()
                self.send_response(status)
                self.send_header('Content-Type','application/json')
                self.send_header('Cache-Control','no-store')
                self.send_header('Content-Length',str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ValueError,TypeError):
                self.send_error(400)
            except OSError:
                pass
    server = ThreadingHTTPServer(('127.0.0.1',port),Handler)
    threading.Thread(target=server.serve_forever,daemon=True,name='LunaMobile').start()
    return server
