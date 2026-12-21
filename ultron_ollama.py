"""Local model server client: Ollama.

Everything that talks to the Ollama HTTP API lives here: finding and starting the
server, choosing a model that fits the GPU, warm-up, streaming chat with prompt
cancellation, short-lived caches, and giving memory back on exit (only models this
process loaded, only a server this process started).

`jarvis_brain` re-exports these names, so existing imports keep working.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import threading
import time
import urllib.parse
from typing import Callable, Optional

try:
    import requests
except Exception:  # pragma: no cover
    requests = None

# Preference order when brain.model is "" (auto). First match wins.
MODEL_PREFERENCE = [
    "gemma4", "gemma3", "qwen3", "qwen2.5", "llama3.2", "llama3.1", "llama3",
    "gpt-oss", "mistral", "phi4", "phi3", "deepseek-r1", "gemma",
]

SMALL_MODEL_HINT = "gemma4:e2b-it-qat"     # 4.3 GB — fits a 6 GB GPU


class ModelTooLarge(RuntimeError):
    def __init__(self, model: str, detail: str):
        super().__init__(detail)
        self.model = model
        self.detail = detail


def is_memory_error(text: str) -> bool:
    t = (text or "").lower()
    return any(k in t for k in ("more system memory", "out of memory", "insufficient memory",
                                "requires more", "cudamalloc", "memory than is available"))


def _ollama_error(r) -> str:
    try:
        return r.json().get("error") or f"HTTP {r.status_code}"
    except Exception:
        return (r.text or f"HTTP {r.status_code}").strip()[:300]


def _abort_response(r) -> None:
    """Wake a thread blocked reading a streamed response. response.close() from
    another thread waits for that very read, so end the socket itself: shutdown
    wakes the reader on POSIX, closing the handle wakes it on Windows."""
    try:
        raw = getattr(r, "raw", None)
        conn = getattr(raw, "connection", None) or getattr(raw, "_connection", None)
        sock = getattr(conn, "sock", None)
        if isinstance(sock, socket.socket):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            socket.close(sock.detach())
            return
    except Exception:
        pass
    try:
        r.close()
    except Exception:
        pass


class OllamaClient:
    def __init__(self, config):
        self.cfg = config
        self._model_cache: Optional[str] = None
        self._ipv4_until = 0.0

    @property
    def host(self) -> str:
        host = (self.cfg.get("brain", "host") or "http://localhost:11434").rstrip("/")
        # Windows may wait ~2s on ::1 for every request to an IPv4-only Ollama.
        if host == "http://localhost:11434":
            if time.monotonic() >= self._ipv4_until:
                try:
                    with socket.create_connection(("127.0.0.1", 11434), timeout=0.15):
                        self._ipv4_until = time.monotonic() + 30
                except OSError:
                    return host
            return "http://127.0.0.1:11434"
        return host

    # ── short-lived caches (shared by every client in this process) ──
    # /api/tags costs ~30-45 ms and /api/show ~18 ms; the agent asks for both
    # before every request, so remember the answers briefly.
    TAGS_TTL = 5.0            # seconds; also bounds how stale is_up() can be
    SHOW_TTL = 300.0          # capabilities only change when a model is re-pulled
    _cache_lock = threading.Lock()
    _tags_cache: dict = {}    # host -> (expires, [model info])
    _show_cache: dict = {}    # (host, model) -> (expires, [capabilities])

    @classmethod
    def forget_cache(cls, host: Optional[str] = None) -> None:
        """Drop cached model lists/capabilities (all hosts, or one)."""
        with cls._cache_lock:
            if host is None:
                cls._tags_cache.clear()
                cls._show_cache.clear()
            else:
                cls._tags_cache.pop(host, None)
                for key in [k for k in cls._show_cache if k[0] == host]:
                    cls._show_cache.pop(key, None)

    def list_models_info(self, timeout: float = 2.0, fresh: bool = False) -> list[dict]:
        if requests is None:
            return []
        host = self.host
        if not fresh:
            with OllamaClient._cache_lock:
                hit = OllamaClient._tags_cache.get(host)
            if hit and time.monotonic() < hit[0]:
                return [dict(m) for m in hit[1]]
        try:
            r = requests.get(f"{host}/api/tags", timeout=timeout)
            r.raise_for_status()
        except Exception:
            self.forget_cache(host)      # server gone or unhealthy: trust nothing cached
            raise
        out = []
        for m in r.json().get("models", []):
            name = m.get("name") or m.get("model")
            if name:
                out.append({"name": name, "size": int(m.get("size") or 0)})
        with OllamaClient._cache_lock:
            OllamaClient._tags_cache[host] = (time.monotonic() + self.TAGS_TTL, [dict(m) for m in out])
        return out

    def capabilities(self, model: str, timeout: float = 10.0) -> Optional[list[str]]:
        """Capabilities Ollama reports for a model (e.g. "tools", "vision"), cached.
        None means the model is not installed. Other failures raise."""
        host = self.host
        key = (host, model)
        with OllamaClient._cache_lock:
            hit = OllamaClient._show_cache.get(key)
        if hit and time.monotonic() < hit[0]:
            return list(hit[1])
        r = requests.post(f"{host}/api/show", json={"model": model}, timeout=timeout)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        caps = [str(c) for c in (r.json().get("capabilities") or [])]
        with OllamaClient._cache_lock:
            OllamaClient._show_cache[key] = (time.monotonic() + self.SHOW_TTL, caps)
        return list(caps)

    def list_models(self, timeout: float = 2.0) -> list[str]:
        return [m["name"] for m in self.list_models_info(timeout)]

    # ── memory-aware model choice ────────────────────────────────
    _vram_cache: Optional[int] = None

    @classmethod
    def gpu_vram_bytes(cls) -> int:
        """Total VRAM of the first NVIDIA GPU (0 if unknown)."""
        if cls._vram_cache is not None:
            return cls._vram_cache
        cls._vram_cache = 0
        exe = shutil.which("nvidia-smi")
        if exe:
            try:
                kw = {}
                if platform.system() == "Windows":
                    kw["creationflags"] = subprocess.CREATE_NO_WINDOW
                out = subprocess.run([exe, "--query-gpu=memory.total",
                                      "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5, **kw).stdout
                cls._vram_cache = int(float(out.strip().splitlines()[0])) * 1024 * 1024
            except Exception:
                pass
        return cls._vram_cache

    @staticmethod
    def _rank(name: str) -> int:
        low = name.lower()
        for i, pref in enumerate(MODEL_PREFERENCE):
            if low.startswith(pref):
                return i
        return len(MODEL_PREFERENCE)

    def candidates(self) -> list[dict]:
        """Usable chat models, best first: fits-in-GPU, preferred family, then bigger."""
        models = [m for m in self.list_models_info()
                  if "embed" not in m["name"].lower() and "cloud" not in m["name"].lower()]
        vram = self.gpu_vram_bytes()
        budget = vram * 0.9 if vram else 0
        def key(m):
            fits = (not budget) or m["size"] <= budget
            return (0 if fits else 1, self._rank(m["name"]) if fits else 0,
                    -m["size"] if fits else m["size"])
        return sorted(models, key=key)

    def size_of(self, name: str) -> int:
        try:
            return next((m["size"] for m in self.list_models_info() if m["name"] == name), 0)
        except Exception:
            return 0

    # ── load settings and ownership ──────────────────────────────
    _owned_lock = threading.Lock()
    _owned: set = set()                 # (host, model) loaded into memory by THIS process
    _server_proc = None                 # `ollama serve` Popen, only if THIS process started it
    LOADED_BY_US_SECONDS = 0.5          # a warm call reports ~0.01 s load, a real load 10 s+

    def keep_alive(self):
        """How long Ollama keeps the model in memory after a request (brain.keep_alive).
        "30m", "2h", seconds as a number, 0 = unload at once, -1 = never unload."""
        value = self.cfg.get("brain", "keep_alive", "30m")
        return "30m" if value is None or value == "" else value

    def load_options(self) -> dict:
        """Options that decide how the model is loaded. They must be identical on
        every call: Ollama reloads the whole model (10 s+) when num_ctx changes."""
        n = int(self.cfg.get("brain", "num_ctx", 0) or 0)   # 0 = let Ollama size it for your GPU
        return {"num_ctx": n} if n > 0 else {}

    def loaded_models(self, timeout: float = 2.0) -> list[dict]:
        """Models currently in memory on the server (/api/ps)."""
        r = requests.get(f"{self.host}/api/ps", timeout=timeout)
        r.raise_for_status()
        return [m for m in r.json().get("models", []) if isinstance(m, dict)]

    def _own(self, model: str) -> None:
        with OllamaClient._owned_lock:
            OllamaClient._owned.add((self.host, model))

    def owned_models(self) -> list[str]:
        host = self.host
        with OllamaClient._owned_lock:
            return sorted(m for h, m in OllamaClient._owned if h == host)

    def warm(self, model: str) -> Optional[str]:
        """Load a model into memory. Returns None on success, else Ollama's error text."""
        try:
            try:      # already in memory (someone else's, or an earlier run's)? then not ours
                before = {m.get("name") or m.get("model") for m in self.loaded_models(timeout=1.5)}
            except Exception:
                before = None                 # unknown → never claim it
            payload = {"model": model, "prompt": "", "keep_alive": self.keep_alive()}
            options = self.load_options()
            if options:                       # same context as chat_stream, or the first
                payload["options"] = options  # real request reloads the model
            r = requests.post(f"{self.host}/api/generate", json=payload, timeout=(3, 300))
        except Exception as e:
            return str(e)
        if r.ok:
            if before is not None and model not in before:
                self._own(model)
            return None
        return _ollama_error(r)

    def release(self, stop_server: bool = False) -> dict:
        """Give memory back: unload the models THIS process loaded, and stop the
        Ollama server only if THIS process started it and stop_server is true.
        Safe to call repeatedly; never raises."""
        done = {"unloaded": [], "failed": [], "server_stopped": False}
        try:
            with OllamaClient._owned_lock:
                owned = sorted(OllamaClient._owned)
                OllamaClient._owned.clear()
            for host, model in owned:
                try:
                    r = requests.post(f"{host}/api/generate", json={"model": model, "keep_alive": 0},
                                      timeout=(2, 10))
                    (done["unloaded"] if r.ok else done["failed"]).append(model)
                except Exception:
                    done["failed"].append(model)
            if stop_server:
                with OllamaClient._owned_lock:
                    proc, OllamaClient._server_proc = OllamaClient._server_proc, None
                if proc is not None and proc.poll() is None:
                    children = []
                    try:                      # model runners are child processes
                        import psutil
                        children = psutil.Process(proc.pid).children(recursive=True)
                    except Exception:
                        pass
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        proc.kill()
                    for child in children:
                        try:
                            child.kill()
                        except Exception:
                            pass
                    done["server_stopped"] = True
                    self.forget_cache()
        except Exception:
            pass
        return done

    def load_best(self, log: Callable[[str, str], None]) -> Optional[str]:
        """Pick a model that actually loads (falls back to smaller ones). Sets _active."""
        first = self.resolve_model()
        if not first:
            return None
        tried = []
        order = [first] + [m["name"] for m in self.candidates() if m["name"] != first]
        for name in order:
            if tried and self.size_of(name) and self.size_of(tried[-1]) \
                    and self.size_of(name) >= self.size_of(tried[-1]):
                continue      # only fall back to smaller models
            err = self.warm(name)
            if err is None:
                self._active = name
                return name
            tried.append(name)
            log(f"🧠 {name} won't load: {err}", "red")
            if not is_memory_error(err):
                break
        self._active = None
        return None

    def pull(self, name: str, progress: Callable[[str], None]) -> None:
        self.forget_cache()                   # the model list and capabilities change
        r = requests.post(f"{self.host}/api/pull", json={"model": name, "stream": True},
                          stream=True, timeout=(5, 3600))
        if not r.ok:
            raise RuntimeError(_ollama_error(r))
        last, last_digest, last_status = -10, None, None
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("error"):
                raise RuntimeError(obj["error"])
            total, done = obj.get("total"), obj.get("completed")
            if obj.get("digest") and obj["digest"] != last_digest:
                last, last_digest = -10, obj["digest"]
            if total and done is not None:
                pct = int(done * 100 / total)
                if pct >= last + 10:
                    last = pct
                    progress(f"⬇️  {name}: {pct}% of {total / 1e9:.1f} GB")
            elif obj.get("status") and obj["status"] != "pulling manifest" and obj["status"] != last_status:
                last_status = obj["status"]
                progress(f"⬇️  {name}: {obj['status']}")
        self.forget_cache()

    def _port_open(self, host: str) -> bool:
        """Is anything listening at the server address? Answers in well under a millisecond
        on this PC, so it can be asked every time without slowing a request."""
        try:
            url = urllib.parse.urlparse(host)
            port = url.port or (443 if url.scheme == "https" else 80)
            with socket.create_connection((url.hostname, port), timeout=0.3):
                return True
        except (OSError, ValueError):
            return False

    def is_up(self) -> bool:
        host = self.host
        with OllamaClient._cache_lock:
            hit = OllamaClient._tags_cache.get(host)
        if hit and time.monotonic() < hit[0] and not self._port_open(host):
            # The cached model list says "up", but the server has gone since it was fetched.
            self.forget_cache(host)
            return False
        try:
            self.list_models(timeout=1.5)
            return True
        except Exception:
            return False

    # ── auto-start ───────────────────────────────────────────────
    _launch_lock = threading.Lock()
    _launched_at = 0.0

    def is_local(self) -> bool:
        host = (urllib.parse.urlparse(self.host).hostname or "").lower()
        return host in ("localhost", "127.0.0.1", "0.0.0.0", "::1")

    def find_ollama(self) -> Optional[str]:
        p = (self.cfg.get("brain", "ollama_path") or "").strip()
        if p and os.path.exists(p):
            return p
        p = shutil.which("ollama")
        if p:
            return p
        if platform.system() == "Windows":
            for base in (os.environ.get("LOCALAPPDATA", ""), os.environ.get("ProgramFiles", "")):
                cand = os.path.join(base, "Programs", "Ollama", "ollama.exe") if base else ""
                for c in (cand, os.path.join(base, "Ollama", "ollama.exe")):
                    if c and os.path.exists(c):
                        return c
        elif platform.system() == "Darwin":
            c = "/Applications/Ollama.app/Contents/Resources/ollama"
            if os.path.exists(c):
                return c
        return None

    TERMINAL_TITLE = "Ollama Server - started by Ultron"

    @staticmethod
    def server_log_path() -> str:
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, "ollama_serve.log")

    def write_start_script(self, exe: str) -> str:
        """Write start_ollama.bat next to Jarvis (also double-clickable by hand)."""
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "start_ollama.bat")
        lines = [
            "@echo off",
            f"title {self.TERMINAL_TITLE}",
            "echo ============================================",
            "echo   U.L.T.R.O.N.  -  starting local brain",
            "echo ============================================",
            "echo.",
            "echo ^> ollama serve",
            "echo.",
            f'"{exe}" serve',
            "echo.",
            "echo Ollama server stopped (exit code %errorlevel%). Press any key to close.",
            "pause >nul",
        ]
        with open(path, "w", encoding="utf-8", newline="\r\n") as f:
            f.write("\n".join(lines) + "\n")
        return path

    def start_server(self) -> str:
        """Run `ollama serve` in a terminal window. Returns the exe path."""
        exe = self.find_ollama()
        if not exe:
            raise RuntimeError("Ollama is not installed or not on PATH "
                               "(set brain.ollama_path in jarvis_config.json)")
        mode = (self.cfg.get("brain", "ollama_window") or "hidden").lower()
        # Newer Ollama rejects every manifest ("bad manifest … cannot find the path")
        # when its model folder is reached through a junction/symlink, so hand it
        # the resolved location. Inherited by all launch modes below.
        if not os.environ.get("OLLAMA_MODELS"):
            default = os.path.join(os.path.expanduser("~"), ".ollama", "models")
            real = os.path.realpath(default)
            if os.path.isdir(real) and os.path.normcase(real) != os.path.normcase(default):
                os.environ["OLLAMA_MODELS"] = real
        if platform.system() == "Windows":
            if mode == "hidden":
                # Fully in the background: no window, survives Jarvis closing,
                # output goes to logs/ollama_serve.log for troubleshooting.
                logf = open(self.server_log_path(), "ab")
                # Remembered so release(stop_server=True) can stop exactly this server.
                # (Servers opened in a terminal window are left for the user to close.)
                OllamaClient._server_proc = subprocess.Popen(
                                 [exe, "serve"],
                                 creationflags=subprocess.CREATE_NO_WINDOW
                                 | subprocess.CREATE_NEW_PROCESS_GROUP,
                                 stdin=subprocess.DEVNULL, stdout=logf, stderr=logf,
                                 close_fds=True)
                logf.close()
                return exe
            script = self.write_start_script(exe)
            folder, name = os.path.split(script)
            wt = shutil.which("wt")
            if mode == "normal" and wt:
                # Windows Terminal, new window
                subprocess.Popen([wt, "-w", "new", "--title", self.TERMINAL_TITLE,
                                  "-d", folder, "cmd", "/c", name], close_fds=True)
            else:
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                si.wShowWindow = 7 if mode == "minimized" else 1   # SW_SHOWMINNOACTIVE / SW_SHOWNORMAL
                subprocess.Popen(f"cmd /c {name}", cwd=folder, startupinfo=si,
                                 creationflags=subprocess.CREATE_NEW_CONSOLE, close_fds=True)
        elif platform.system() == "Darwin" and mode != "hidden":
            subprocess.Popen(["osascript", "-e",
                              f'tell application "Terminal" to do script "\\"{exe}\\" serve"'])
        else:
            term = shutil.which("x-terminal-emulator") or shutil.which("gnome-terminal")
            if mode != "hidden" and term:
                subprocess.Popen([term, "--", exe, "serve"], start_new_session=True)
            else:
                logf = open(self.server_log_path(), "ab")
                OllamaClient._server_proc = subprocess.Popen(
                    [exe, "serve"], stdout=logf, stderr=logf, start_new_session=True)
                logf.close()
        return exe

    def ensure_running(self, timeout: float = 25.0,
                       log: Optional[Callable[[str, str], None]] = None) -> bool:
        """True if Ollama is (or becomes) reachable. Starts it if allowed."""
        if self.is_up():
            return True
        if not (self.cfg.get("brain", "auto_start_ollama", True) and self.is_local()):
            return False
        with OllamaClient._launch_lock:
            if self.is_up():
                return True
            if time.time() - OllamaClient._launched_at > 30:   # don't spawn twice
                exe = self.start_server()
                OllamaClient._launched_at = time.time()
                if log:
                    log(f"🚀 Starting Ollama server ({os.path.basename(exe)} serve)…", "orange")
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.is_up():
                return True
            time.sleep(0.5)
        return False

    _active: Optional[str] = None      # model that is known to load (may be a fallback)

    def resolve_model(self) -> Optional[str]:
        if self._active:
            return self._active
        wanted = (self.cfg.get("brain", "model") or "").strip()
        if wanted:
            return wanted
        if self._model_cache:
            return self._model_cache
        cands = self.candidates()
        if not cands:
            return None
        self._model_cache = cands[0]["name"]
        return self._model_cache

    def chat_stream(self, messages: list[dict], on_token: Callable[[str], None],
                    cancel: threading.Event, model_override: Optional[str] = None,
                    tools=None, tool_calls=None) -> str:
        model = model_override or self.resolve_model()
        if not model:
            raise RuntimeError("Ollama has no models. Run e.g.  ollama pull gemma3")
        b = self.cfg.get("brain")
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive(),
            "options": {"temperature": b.get("temperature", 0.6), **self.load_options()},
            "think": bool(b.get("think", False)),
        }
        if tools:
            payload["tools"] = tools
        full = ""
        for attempt in range(2):
            if cancel.is_set():
                break
            try:
                r = self._post_chat(payload, cancel)
            except Exception:
                self.forget_cache()               # server may be gone: re-check next time
                raise
            if r is None:                         # cancelled before the model answered
                break
            if r.status_code == 400 and "think" in r.text.lower() and attempt == 0:
                payload.pop("think", None)        # model doesn't support it
                continue
            if r.status_code == 404:
                raise RuntimeError(f"Model '{model}' isn't installed. Type:  pull {model}")
            if not r.ok:
                err = _ollama_error(r)
                if is_memory_error(err):
                    raise ModelTooLarge(model, err)
                raise RuntimeError(err)
            full = self._read_stream(r, model, cancel, on_token, tool_calls)
            break
        return full

    def _post_chat(self, payload: dict, cancel: threading.Event):
        """POST /api/chat, giving up as soon as `cancel` is set (returns None).

        Ollama sends nothing, not even headers, until the first token, so the whole
        model load and prompt read happen inside this call. The request runs on a
        helper thread; if cancelled, its reply is closed when it arrives, which is
        what makes Ollama stop generating."""
        url, model = f"{self.host}/api/chat", payload.get("model")
        box, done, lock = {}, threading.Event(), threading.Lock()
        def work():
            try:
                box["r"] = requests.post(url, json=payload, stream=True, timeout=(3, 300))
            except BaseException as e:
                box["error"] = e
            with lock:
                done.set()
                abandoned = box.get("abandoned")
            if abandoned and "r" in box:
                try:
                    box["r"].close()
                except Exception:
                    pass
        threading.Thread(target=work, daemon=True, name="ollama-request").start()
        while not done.wait(0.05):
            if cancel.is_set() is True:
                with lock:
                    if done.is_set():
                        break
                    box["abandoned"] = True
                def claim():      # a model that is not in memory yet is being loaded for us
                    try:
                        names = {m.get("name") or m.get("model") for m in self.loaded_models(timeout=2)}
                        if model and model not in names:
                            self._own(model)
                    except Exception:
                        pass
                threading.Thread(target=claim, daemon=True, name="ollama-claim").start()
                return None
        if "error" in box:
            raise box["error"]
        return box["r"]

    def _read_stream(self, r, model: str, cancel: threading.Event,
                     on_token: Callable[[str], None], tool_calls) -> str:
        """Read one streamed /api/chat reply, stopping promptly on cancel."""
        # Nothing arrives while the model loads or reads a long prompt, so a check
        # between lines alone would leave Stop waiting for the first token. Closing
        # the connection wakes the reader and makes Ollama stop generating.
        finished = threading.Event()
        def stop_when_cancelled():
            while not finished.wait(0.05):
                if cancel.is_set() is True:
                    _abort_response(r)
                    return
        threading.Thread(target=stop_when_cancelled, daemon=True, name="ollama-cancel").start()
        full = ""
        try:
            lines = iter(r.iter_lines(decode_unicode=True))
            while True:
                try:
                    line = next(lines)
                    if cancel.is_set():
                        break
                    if not line:
                        continue
                    obj = json.loads(line)
                except StopIteration:
                    break
                except Exception:
                    if cancel.is_set():           # we closed the connection ourselves
                        break
                    raise
                if obj.get("error"):
                    if is_memory_error(obj["error"]):
                        raise ModelTooLarge(model, obj["error"])
                    raise RuntimeError(obj["error"])
                tok = (obj.get("message") or {}).get("content", "")
                calls = (obj.get("message") or {}).get("tool_calls", [])
                if tool_calls is not None and calls:
                    if not isinstance(calls, list) or any(not isinstance(c, dict) or not isinstance(c.get("function"), dict) for c in calls):
                        raise RuntimeError("The model returned malformed tool calls; no actions were run.")
                    tool_calls.extend(calls)
                if tok:
                    full += tok
                    on_token(tok)
                if obj.get("done"):
                    load = obj.get("load_duration")
                    if isinstance(load, (int, float)) and load / 1e9 >= self.LOADED_BY_US_SECONDS:
                        self._own(model)          # this request loaded it → ours to unload
                    break
        finally:
            finished.set()
            if cancel.is_set():
                try:
                    r.close()
                except Exception:
                    pass
        return full
