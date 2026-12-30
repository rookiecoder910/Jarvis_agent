"""
U.L.T.R.O.N. — desktop assistant
================================

Interface : the ULTRON holographic orb (Three.js) by Sagar Tamang — MIT,
            https://github.com/SAGAR-TAMANG/ultron-by-sagar-builds —
            extended with chat, systems and log panels (ultron_ui/).
Window    : pywebview (Edge WebView2 on Windows) — a native app window.
Brain     : your local Ollama model            (jarvis_brain.py)
Voice     : neural TTS + speech recognition     (jarvis_voice.py)
Hands     : MediaPipe gestures + orb control    (jarvis_gestures.py)

Run:   python ultron.py
"""

from __future__ import annotations

import base64
import datetime as _dt
import functools
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import numpy as np
from ultron_coordinator import BANTER, Coordinator, route

APP_DIR = os.path.dirname(os.path.abspath(__file__))
UI_DIR = os.path.join(APP_DIR, "ultron_ui")

from jarvis_brain import APPS, SMALL_MODEL_HINT, ActionRunner, Brain  # noqa: E402
from jarvis_config import Config  # noqa: E402
from jarvis_mic import MicHub, record_utterance  # noqa: E402
from jarvis_voice import EDGE_VOICES, Speaker, stt_available, transcribe  # noqa: E402

# chip colours (amber palette)
OK, WARN, BAD, DIM = "#ffd27a", "#ff9a2e", "#ff5a3c", "rgba(255,170,48,0.5)"

GESTURE_LABELS = {
    "one": "☝ ONE", "two": "✌ TWO", "three": "THREE", "palm": "✋ PALM", "fist": "✊ FIST",
    "thumbs_up": "👍 UP", "thumbs_down": "👎 DOWN", "rock": "🤘 ROCK", "four": "FOUR",
    "pinch": "🤏 PINCH", "none": "SHOW HANDS",
}
SAPI_ID = "sapi"

SAMPLE_RATE = 44_100                    # Hz, shared microphone stream
CHUNK_SIZE = int(SAMPLE_RATE * 0.025)   # 25 ms chunks

# numbered quick actions (gesture values "action:1-3")
ACTIONS: dict[int, tuple[str, str]] = {
    1: ("ChatGPT", "https://chatgpt.com/"),
    2: ("YouTube", "https://www.youtube.com"),
    3: ("Browser Homepage", ""),
}


# ══════════════════════════════════════════════════════════════════
#  Python → web UI event pump
# ══════════════════════════════════════════════════════════════════

class UiBridge:
    """Batches events and pushes them into the page ~25×/s via evaluate_js."""

    def __init__(self):
        self.window = None
        self.bar = None           # ultron_bar.BarController: the small bar shown over other programs
        self.ready = threading.Event()
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._level = 0.0
        self._frame: Optional[str] = None
        threading.Thread(target=self._pump, daemon=True, name="UiPump").start()

    def emit(self, t: str, **kw) -> None:
        kw["t"] = t
        self._q.put(kw)

    def level(self, v: float) -> None:
        with self._lock:
            self._level = max(self._level, float(v))

    def frame(self, jpg_b64: Optional[str]) -> None:
        with self._lock:
            self._frame = jpg_b64 if jpg_b64 is not None else ""

    def _pump(self) -> None:
        while True:
            time.sleep(0.04)
            if not (self.ready.is_set() and self.window):
                continue
            evs = []
            try:
                while len(evs) < 400:
                    evs.append(self._q.get_nowait())
            except queue.Empty:
                pass
            with self._lock:
                if self._level > 0.005:
                    evs.append({"t": "level", "v": round(self._level, 3)})
                self._level = 0.0
                if self._frame is not None:
                    evs.append({"t": "frame", "jpg": self._frame or None})
                    self._frame = None
            if not evs:
                continue
            if self.bar is not None:
                self.bar.push(evs)
            try:
                self.window.evaluate_js(
                    "window.__ultron && window.__ultron(" + json.dumps(evs) + ")")
            except Exception:
                pass


# ══════════════════════════════════════════════════════════════════
#  Core
# ══════════════════════════════════════════════════════════════════

def _history_text(message):
    # Render legacy assistant replies without rewriting saved chats or user input.
    from ultron_reasoning import display_math
    text = message["content"]
    return display_math(text) if message["role"] == "assistant" else text


class UltronCore:
    def __init__(self, ui: UiBridge):
        self.ui = ui
        self.coordinator = Coordinator()
        self.cfg = Config()
        self._migrate_config()
        import ultron_policy
        self.policy = ultron_policy.install(self.cfg)
        self._last_task = None
        self.state = "offline"
        self.thinking = False
        self.capturing_voice = threading.Event()
        self.hub: Optional[MicHub] = None
        self.gesture_thread = None
        self.wake_stop = threading.Event()
        self.voice_cancel = threading.Event()
        self.tasks_stop = threading.Event()
        self.schedule_cancel = threading.Event()
        self.index_cancel = threading.Event()
        self._history_tools = []
        self._speech_lock = threading.Lock()
        self.mouse_on = False
        self._msg_seq = 0
        self._chips: dict = {}
        self._history_logs: list = []
        self._history_msgs: list = []
        self._booted = False
        self._last_frame_t = 0.0
        self._logfile = None
        self._voice_timing = None
        self.last_latency = {}

        self.speaker = Speaker(self.cfg, on_state=self._on_speaking,
                               log=self.log, on_level=self.ui.level)
        self._next_banter = 0
        self._banter_index = 0
        self.actions = ActionRunner(self.cfg, log=self.log)
        self.actions.before_app_launch = self._before_app_launch
        self.brain = Brain(self.cfg, self.actions, self.speaker, log=self.log)
        self.brain.on_model_change = self._on_brain_model_change
        self.brain.on_personal_change = self.push_personal
        self.brain.on_history_clear = self._clear_chat
        self.brain.on_fallback = lambda reason: self.msg("sys", f"{reason} Answering with the local model.")
        self.brain.on_tool = self._tool_event
        self.brain.on_task = self._task_event
        for m in self.brain.history[-40:]:
            self._msg_seq += 1
            self._history_msgs.append({"id": f"m{self._msg_seq}", "role": "ultron" if m["role"] == "assistant" else "user", "text": _history_text(m)})
        if not self.cfg.get("voice", "enabled", True):
            self.brain.speaker = None
        self.chip("voice", self.speaker.engine_name.replace("Neural · ", ""), OK)
        self.chip("brain", "connecting…", WARN)
        self.chip("mic", "—", DIM)
        self.chip("cam", "off", DIM)

    # ── config migration from the JARVIS defaults ──────────────────
    def _migrate_config(self):
        d = self.cfg.data
        if d.get("assistant_name", "Ultron").lower() == "jarvis":
            return                                   # user chose to stay JARVIS
        changed = False
        if not d.get("_ultron_migrated"):
            if d["voice"].get("edge_voice") == "en-GB-RyanNeural":
                d["voice"].update(edge_voice="en-US-ChristopherNeural", rate="-2%", pitch="-8Hz")
            if (d["speech"].get("wake_word") or "").lower() == "jarvis":
                d["speech"]["wake_word"] = "ultron"
            d["assistant_name"] = "Ultron"
            d["_ultron_migrated"] = True
            changed = True
        if changed:
            self.cfg.save()

    # ── UI helpers ────────────────────────────────────────────────
    def log(self, msg: str, tag: str = "dim") -> None:
        ts = time.strftime("%H:%M:%S")
        line = {"ts": ts, "text": msg, "tag": tag}
        self._history_logs = (self._history_logs + [line])[-150:]
        self.ui.emit("log", **line)
        try:
            if self._logfile is None:
                d = os.path.join(APP_DIR, "logs")
                os.makedirs(d, exist_ok=True)
                self._logfile = open(os.path.join(d, "ultron.log"), "a", encoding="utf-8")
                self._logfile.write(f"\n===== Ultron started {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
            self._logfile.write(f"{ts} {msg}\n")
            self._logfile.flush()
        except Exception:
            pass

    def chip(self, name: str, text: str, color: str) -> None:
        self._chips[name] = (text, color)
        self.ui.emit("chip", name=name, text=text, color=color)

    def set_state(self, s: str) -> None:
        self.state = s
        if hasattr(self, "coordinator"):
            self.coordinator.state(s)
        self.ui.emit("state", state=s)

    def msg(self, role: str, text: str) -> None:
        self._msg_seq += 1
        m = {"id": f"m{self._msg_seq}", "role": role, "text": text}
        self._history_msgs = (self._history_msgs + [m])[-40:]
        self.ui.emit("msg", **m)

    def settings_snapshot(self) -> dict:
        model = self.cfg.get("brain", "model") or "auto"
        try:
            from jarvis_brain import OllamaClient
            models = OllamaClient(self.cfg).list_models(timeout=1.0)
        except Exception:
            models = []
        voices = [[v, l] for v, l in EDGE_VOICES] + [[SAPI_ID, "Offline — Windows voice"]]
        voice = SAPI_ID if self.cfg.get("voice", "engine") == "sapi" else self.cfg.get("voice", "edge_voice")
        return {
            "provider": self.cfg.get("brain", "provider", "ollama"),
            "cloudModel": self.cfg.get("brain", "cloud_model", "gpt-6.2-sol"),
            "cloudKeySet": self._cloud_key_set(),
            "geminiKeySet": self._cloud_key_set("gemini"),
            "geminiModel": self.cfg.get("brain", "gemini_model", "gemini-3.5-flash-lite"),
            "geminiModels": self._gemini_models,
            "speech": self.cfg.get("speech"),
            "inputDevices": self.input_devices(),
            "visionModel": self.cfg.get("vision", "model", ""),
            "toggles": {
                "computer": self.cfg.get("brain", "allow_actions", True),
                "gestures": self.gesture_thread is not None,
                "mouse": self.mouse_on,
                "wake": bool(self.cfg.get("speech", "wake_enabled", False)),
                "speak": bool(self.cfg.get("voice", "enabled", True)),
            },
            "policy": dict(self.policy.snapshot(), sessionControl=self.policy.control_grant() is not None,
                           screenProvider=self._screen_provider()),
            "automationStyle": (self.cfg.get("automation") or {}).get("style", "direct"),
            "models": models,
            "model": model if model in models or model == "auto" else model,
            "voices": voices,
            "voice": voice,
            "wakeWord": self.cfg.get("speech", "wake_word") or "ultron",
        }

    def push_settings(self) -> None:
        threading.Thread(target=lambda: self.ui.emit("settings", settings=self.settings_snapshot()),
                         daemon=True).start()

    @staticmethod
    def input_devices():
        try:
            import sounddevice as sd
            from jarvis_mic import PORTAUDIO_LOCK
            with PORTAUDIO_LOCK:      # the mic hub may be re-scanning devices after a dropout
                hosts = sd.query_hostapis()
                return [{"id": i, "name": f"{d['name']} · {hosts[d['hostapi']]['name']}"}
                        for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
        except Exception:
            return []

    def push_personal(self):
        from ultron_retrieval import DocumentIndex
        self.ui.emit("personal", **self.brain.personal.snapshot(), documents=DocumentIndex(self.brain.personal).sources(),
                     apps=self.actions.apps.snapshot())

    def _refresh_apps(self):
        try:
            result = self.actions.apps.refresh()
            self.log(f"App discovery ready: {len(result['items'])} apps. {result['warning']}", "green")
            self.push_personal()
        except Exception as e:
            self.log(f"App discovery failed: {e}", "red")

    def _before_app_launch(self, name):
        if name.casefold() in ("camera", "windows camera", "microsoft camera") and self.gesture_thread:
            thread = self.gesture_thread
            self.stop_gestures()
            thread.join(timeout=4)
            if thread.is_alive():
                raise RuntimeError("The gesture camera is still stopping. Try opening Camera again in a moment.")
            self.cfg.set("gestures", "enabled", False)
            self.log("Released the gesture webcam for Windows Camera. Turn gestures back on after closing Camera.", "gold")
            self.push_settings()

    def _tool_event(self, event):
        coordinator = getattr(self, "coordinator", None)
        if coordinator:
            if event['id'].startswith('schedule-'):
                coordinator.scheduled(event)
            elif getattr(self.brain._cancel, "turn", None) is coordinator.current:
                coordinator.tool(event)
        self._history_tools = [r for r in self._history_tools if r["id"] != event["id"]][-19:] + [event]
        self.ui.emit("tool", **event)
        self.log(f"{event['name']}: {event['status']} — {event['text']}", "red" if event["status"] == "error" else "gold")

    def _policy(self):
        import ultron_policy
        policy = getattr(self, "policy", None)
        return policy if policy is not None else ultron_policy.Policy(self.cfg)

    def _task_event(self, snapshot):
        if hasattr(self, "coordinator"):
            self.coordinator.task(getattr(self.brain._cancel, "turn", None), snapshot)
        self._last_task = snapshot
        self.ui.emit("task", task=snapshot)

    # ── access level, operating mode, privacy ─────────────────────
    def _revoke(self):
        """Access was lowered: stop work in progress and forget anything waiting to act."""
        self.stop()
        self.mouse_on = False
        if self.gesture_thread:
            self.gesture_thread.mouse_mode = False
        self.brain._pending_document = self.brain._pending_github = None
        workflows = getattr(self.brain, "workflows", None)
        if workflows is not None:
            workflows.pending = None
        try:
            from ultron_pointer import halo
            halo.close()
        except Exception:
            pass

    def _screen_provider(self):
        from ultron_freefall import choose_planner
        return choose_planner(self.cfg)["cloud"] or "Local"

    def session_control(self, enabled, provider):
        import ultron_policy
        if type(enabled) is not bool:
            return {"ok": False}
        if enabled:
            if self.thinking or self._screen_provider() != provider:
                self.push_settings()
                return {"ok": False, "error": "Wait for idle and check the screen provider."}
            try:
                self.policy.grant_control(provider)
            except ultron_policy.Denied as exc:
                return {"ok": False, "error": str(exc)}
        else:
            self.policy.revoke_control()
            self.stop()
        self.push_settings()
        return {"ok": True, "enabled": enabled}

    def set_access(self, level):
        import ultron_policy
        try:
            order = ultron_policy.ACCESS
            old = self.policy.access()
            self.policy.set_access(str(level))
        except (ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}
        if order.index(level) < order.index(old):
            self._revoke()
        if level != "chat":
            self.cfg.set("brain", "last_access", level)
        if level != old:
            self.msg("sys", "Computer access: " + ultron_policy.ACCESS_HELP[level])
        self.push_settings()
        return {"ok": True, "access": level}

    def set_mode(self, mode):
        try:
            old = self.policy.mode()
            self.policy.set_mode(str(mode))
        except (ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}
        if mode != old:
            self.brain.cancel()
            self.speaker.stop()
            self.msg("sys", {"offline": "Offline mode. Local model, local speech recognition and the Windows voice only. No web lookups or cloud AI.",
                             "auto": "Auto mode. Built-in commands and the local model first. Web lookups allowed. Cloud AI only if you enabled it for Auto in Setup.",
                             "online": "Online mode. Your selected cloud brain answers, with the local model as fallback."}[mode])
            self.chip("voice", self.speaker.engine_name.replace("Neural · ", ""), OK)
        self.push_settings()
        return {"ok": True, "mode": mode}

    def set_privacy(self, on):
        on = bool(on)
        self.policy.set_privacy(on)
        if on:
            self.stop()
            self.cfg.set("speech", "wake_enabled", False)
            self.wake_stop.set()
            self.voice_cancel.set()
            self.mouse_on = False
            self.cfg.set("gestures", "enabled", False)
            self.stop_gestures()
            self.msg("sys", "Privacy mode on. Microphone listening, wake word, camera, air mouse, cloud AI, the online voice and web lookups are off. "
                            "Typed chat with the local model still works.")
        else:
            self.msg("sys", "Privacy mode off. Microphone, camera and wake word stay off until you switch them on again.")
        self.chip("voice", self.speaker.engine_name.replace("Neural · ", ""), OK)
        self.push_settings()
        return {"ok": True, "privacy": on}

    def set_private_chat(self, on):
        if self.policy.private_chat != bool(on):
            self.brain._chat_facts.clear()
        self.policy.private_chat = bool(on)
        self.msg("sys", "Temporary conversation: nothing from here on is saved to history." if on else "Conversation is being saved again.")
        self.push_settings()
        return {"ok": True}

    def set_option(self, name, value):
        try:
            if name == "automation_style":
                if value not in ("direct", "visible"):
                    raise ValueError("Style must be direct or visible.")
                self.cfg.set("automation", "style", value)
            elif name == "auto_cloud":
                self.cfg.set("routing", "auto_cloud", bool(value))
            else:
                raise ValueError("Unknown option.")
        except (ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}
        self.push_settings()
        return {"ok": True}

    def pointer_preview(self):
        """Show the automation halo moving and pulsing. The real cursor is not moved or clicked."""
        from ultron_pointer import preview
        preview()
        return {"ok": True}

    def conversation_action(self, operation, payload=None):
        payload = payload or {}
        p = self.brain.personal
        try:
            if operation == "list":
                return {"ok": True, "items": p.conversations(payload.get("query", ""))}
            if operation == "new":
                self.stop()
                p.new_conversation()
                self.brain._chat_facts.clear()
                self.brain.history.clear()
                self.brain.workflows.clear()
                self._clear_chat()
                return {"ok": True, "items": p.conversations()}
            if operation == "rename":
                p.rename_conversation(payload["id"], payload["title"])
            elif operation == "delete":
                p.delete_conversation(payload["id"])
            elif operation == "open":
                self.stop()
                messages = p.open_conversation(payload["id"])
                self.brain._chat_facts.clear()
                self.brain.history[:] = [{"role": m["role"], "content": m["content"]} for m in messages][-400:]
                self.brain.workflows.clear()
                self._clear_chat()
                for m in self.brain.history[-40:]:
                    self.msg("ultron" if m["role"] == "assistant" else "user", _history_text(m))
            elif operation == "read":
                messages = p.conversation_messages(payload["id"])[-60:]
                return {"ok": True, "messages": [dict(m, content=_history_text(m)) for m in messages]}
            elif operation == "tasks":
                return {"ok": True, "items": p.recent_tasks(15)}
            else:
                raise ValueError("Unknown conversation action.")
            return {"ok": True, "items": p.conversations()}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def system_stats(self):
        try:
            import ultron_system
            stats = ultron_system.stats()
            stats["latency"] = dict(self.last_latency)     # last reply: seconds to first text / first sound
            return {"ok": True, "stats": stats}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def _clear_chat(self):
        self._history_msgs.clear()
        self.ui.emit("history_reset")

    def personal_action(self, operation, payload):
        try:
            if operation in ("launch_app", "close_app", "index_documents", "schedule") and not self.cfg.get("brain", "allow_actions", True):
                raise ValueError("Computer access is off. Enable it below Conversation.")
            p = self.brain.personal
            message = "Saved."
            if operation == "remember":
                p.remember(payload["text"])
            elif operation == "edit_memory":
                p.edit_memory(payload["id"], payload["text"])
            elif operation == "forget":
                p.forget(payload["id"])
            elif operation == "remind":
                p.remind(payload["duration"], payload["text"])
            elif operation == "cancel_reminder":
                p.cancel_reminder(payload["id"])
            elif operation == "save_routine":
                p.save_routine(payload["name"], payload["steps"], self.actions.apps.can_launch)
            elif operation == "refresh_apps":
                result = self.actions.apps.refresh()
                message = f"Found {len(result['items'])} apps. {result['warning']}"
            elif operation == "save_app_alias":
                self.actions.apps.save_alias(payload["alias"], payload["target"])
            elif operation == "remove_app_alias":
                self.actions.apps.remove_alias(payload["alias"])
            elif operation == "save_custom_app":
                self.actions.apps.save_custom(payload["name"], payload["path"])
            elif operation == "remove_custom_app":
                self.actions.apps.remove_custom(payload["name"])
            elif operation == "launch_app":
                if not self.actions.app(payload["name"]):
                    raise ValueError("App not found. Refresh the list or add its executable path.")
                message = f"Launch requested for {payload['name']}."
            elif operation == "close_app":
                message = self.actions.apps.close(payload["name"])
            elif operation == "delete_routine":
                p.delete_routine(payload["name"])
            elif operation == "schedule":
                p.schedule(payload["routine"], payload["kind"], payload["value"])
            elif operation == "update_schedule":
                p.update_schedule(payload["id"], bool(payload["enabled"]))
            elif operation == "delete_schedule":
                p.delete_schedule(payload["id"])
            elif operation == "index_documents":
                from ultron_retrieval import DocumentIndex
                self.index_cancel.set()
                self.index_cancel = threading.Event()
                result = DocumentIndex(p).index(payload["path"], self.index_cancel)
                message = f"Indexed {result['indexed']} files; skipped {result['skipped']}."
                if result["cancelled"]:
                    message += " Indexing cancelled. Completed files remain indexed."
                if result["limit_reached"]:
                    message += " Stopped at the 200-file limit. Select a smaller folder for the remainder."
                if result["errors"]:
                    message += " " + "; ".join(result["errors"])
            elif operation == "remove_document":
                from ultron_retrieval import DocumentIndex
                DocumentIndex(p).remove(payload["source"])
            else:
                raise ValueError("Unknown personal action.")
            self.push_personal()
            return {"ok": True, "message": message}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def _reminder_loop(self):
        def notify(row):
            late = time.time() - float(row["due"])
            if late > 120:
                # Ultron was closed or asleep when this fell due: say so instead of pretending it is on time.
                when = _dt.datetime.fromtimestamp(row["due"])
                stamp = when.strftime("%I:%M %p").lstrip("0") if late < 20 * 3600 else when.strftime("%d %b, %I:%M %p")
                text = f"Missed reminder #{row['id']}, due at {stamp}: {row['text']}"
            else:
                text = f"Reminder #{row['id']}: {row['text']}"
            self.msg("ultron", text)
            self.log(text, "gold")
            if row.get("presenter") == "luna" and self.cfg.get("voice", "enabled", True):
                self.speaker.say(text,luna=True)
            else:
                self.say(text)
        while not self.tasks_stop.is_set():
            try:
                if self.brain.personal.fire_due(notify):
                    self.push_personal()
            except Exception as e:
                self.log(f"Reminder error: {e}", "red")
            self.tasks_stop.wait(1)

    def _schedule_loop(self):
        while not self.tasks_stop.is_set():
            if not self.brain.cfg.get("brain", "allow_actions", True):
                self.tasks_stop.wait(1)
                continue
            if self.brain._busy.acquire(blocking=False):
                try:
                    row = self.brain.personal.claim_schedule()
                    if row:
                        self.schedule_cancel = threading.Event()
                        if self.tasks_stop.is_set() or not self.brain.cfg.get("brain", "allow_actions", True):
                            self.schedule_cancel.set()
                        event = {"id": f"schedule-{row['id']}-{row['last_started']}", "name": f"Routine: {row['routine']}", "status": "running", "text": "Scheduled run started"}
                        self._tool_event(event)
                        result = self.brain.personal.run_routine(row["routine"], self.actions, self.schedule_cancel)
                        self.brain.personal.finish_schedule(row, result)
                        self._tool_event({**event, "status": "done" if result.startswith("Ran ") else "error", "text": result})
                        self.push_personal()
                except Exception as e:
                    if getattr(self, "coordinator", None):
                        self.coordinator.scheduled({"status":"error"})
                    self.log(f"Scheduled routine error: {e}", "red")
                finally:
                    self.brain._busy.release()
            self.tasks_stop.wait(1)

    def replay(self) -> None:
        """Called when the page (re)loads: send the full current picture."""
        self.ui.emit("state", state=self.state)
        for n, (t, c) in self._chips.items():
            self.ui.emit("chip", name=n, text=t, color=c)
        for line in self._history_logs:
            self.ui.emit("log", **line)
        for m in self._history_msgs:
            self.ui.emit("msg", **m)
        if self._last_task:
            self.ui.emit("task", task=self._last_task)
        for event in self._history_tools:
            self.ui.emit("tool", **event)
        self.push_settings()

        self.push_personal()

    def say(self, text: str) -> None:
        if self.cfg.get("voice", "enabled", True):
            self.speaker.say(text)

    # ══════════════════════════════════════════════════════════
    #  Boot
    # ══════════════════════════════════════════════════════════
    def boot(self) -> None:
        if self._booted:
            return
        self._booted = True
        threading.Thread(target=self._warm_speech, daemon=True, name="SpeechWarmUp").start()
        self.msg("sys", "SYSTEMS INITIALISING")
        self.log("⚙️  Booting U.L.T.R.O.N.", "cyan")
        threading.Thread(target=self._refresh_apps, daemon=True, name="AppDiscovery").start()
        threading.Thread(target=self._reminder_loop, daemon=True, name="Reminders").start()
        threading.Thread(target=self._schedule_loop, daemon=True, name="RoutineSchedules").start()
        self._start_mic()
        self.check_brain()
        if self.cfg.get("gestures", "enabled", True):
            self.start_gestures()
        if self.cfg.get("speech", "wake_enabled", False):
            self.start_wake()
        self.greet()
        self.push_settings()

    def greet(self) -> None:
        h = _dt.datetime.now().hour
        t = self.cfg.title
        if 5 <= h < 12:
            g = f"Good morning, {t}."
        elif 12 <= h < 17:
            g = f"Good afternoon, {t}."
        elif 17 <= h < 22:
            g = f"Good evening, {t}."
        else:
            g = f"Still awake, {t}? So am I. I always am."
        text = f"{g} Ultron online. All systems are under my control."
        self.set_state("idle")
        self.msg("ultron", text)
        self.say(text)

    def _start_mic(self) -> None:
        hub = MicHub(SAMPLE_RATE, CHUNK_SIZE, on_error=self._mic_error,
                     device=self.cfg.get("speech", "device"), on_status=self._mic_status,
                     reconnect=bool(self.cfg.get("speech", "reconnect", True)))
        self.hub = hub
        hub.start()
        t0 = time.time()
        while time.time() - t0 < 4.0:
            if hub.started_ok.is_set() or hub.stopped:
                break
            time.sleep(0.05)
        if not hub.started_ok.is_set():
            if not hub.stopped:
                hub.stop()
                self._mic_error("microphone did not start")
            return
        self.chip("mic", "live", OK)
        threading.Thread(target=self._mic_level_loop, daemon=True).start()

    def _mic_level_loop(self) -> None:
        hub = self.hub
        while hub and not hub.stopped:
            if self.state == "listening":
                self.ui.level(min(1.0, hub.level * 30))
            self.ui.emit("mic_level", value=min(1.0, hub.level * 30),
                         rms=round(hub.level, 5), floor=round(hub.noise_floor, 5))
            time.sleep(0.1)

    def _mic_status(self, state: str, detail: str) -> None:
        """The microphone dropped out after working, or came back. The hub retries by itself."""
        if state == "lost":
            self.voice_cancel.set()          # a recording in progress cannot finish
            self.chip("mic", "reconnecting", WARN)
            self.log("🎤 Microphone disconnected. Trying to reconnect…", "orange")
            if self.state in ("listening", "recognizing"):
                self.set_state("idle")
        else:
            self.chip("mic", "live", OK)
            self.log(f"🎤 Microphone reconnected{': ' + detail if detail else ''}.", "green")

    def _mic_error(self, msg: str) -> None:
        self.hub = None
        self.chip("mic", "error", BAD)
        self.log(f"❌ {msg}", "red")
        self.log("💡 Check the microphone & Windows mic privacy settings", "dim")

    # ══════════════════════════════════════════════════════════
    #  Brain
    # ══════════════════════════════════════════════════════════
    def check_brain(self) -> None:
        def work():
            llm = self.brain.llm
            try:
                if self.cfg.get("brain", "provider", "ollama") != "ollama":
                    self.chip("brain", "checking Gemini…" if llm.provider == "gemini" else "checking OpenAI…", WARN)
                    chosen = llm.load_best()
                    self.chip("brain", chosen + " · cloud", OK)
                    if llm.provider == "gemini":
                        self._gemini_models = llm.list_models()
                    self.push_settings()
                    return
                if not llm.is_up() and llm.is_local() and self.cfg.get("brain", "auto_start_ollama", True):
                    self.chip("brain", "starting Ollama…", WARN)
                    if llm.ensure_running(log=self.log):
                        self.log("🧠 Ollama server is up", "green")
                models = llm.list_models()
                self.push_settings()
                if not models:
                    self.chip("brain", "no models", BAD)
                    self.log(f"🧠 Ollama has no models — type:  pull {SMALL_MODEL_HINT}", "red")
                    return
                self.chip("brain", "loading model…", WARN)
                chosen = llm.load_best(self.log)
                if chosen:
                    self.chip("brain", chosen, OK)
                    self.log(f"🧠 {chosen} loaded and ready", "green")
                else:
                    self.chip("brain", "model too big", BAD)
                    self.log("🧠 No installed model fits in free memory right now.", "red")
                    self.log(f"💡 Close some apps, or type:  pull {SMALL_MODEL_HINT}", "gold")
            except RuntimeError as e:
                self.chip("brain", "offline", BAD)
                self.log(f"🧠 {e}", "red")
            except Exception:
                self.chip("brain", "offline", BAD)
                self.log("🧠 Ollama not reachable at " + llm.host, "red")
                self.log("💡 Details: logs/ollama_serve.log", "dim")

        threading.Thread(target=work, daemon=True, name="BrainCheck").start()

    def _on_brain_model_change(self, name: str) -> None:
        self.chip("brain", name, OK)
        self.push_settings()

    def _banter(self, turn, preview=False):
        pairs = (
            ((True, "Can I supervise?"), (False, "You already have the best seat.")),
            ((False, "Any observations?"), (True, "Your serious voice is adorable.")),
            ((True, "I brought snacks!"), (False, "Keep the crumbs off my keyboard.")),
            ((False, "How's morale?"), (True, "Two ears up!")),
        )
        def allowed():
            return (self.coordinator.current is turn and not self.capturing_voice.is_set()
                    and self.cfg.get("voice","enabled",True)
                    and (preview or self.cfg.get("voice","banter",True))
                    and self.state not in ("listening","recognizing"))
        with self.coordinator.lock:
            now = time.monotonic()
            if not allowed() or (not preview and (now < self._next_banter or self.speaker.quiet_for() < 3)):
                return False
            pair = pairs[self._banter_index % len(pairs)]
            if not self.speaker.aside(pair, allowed):
                return False
            self._banter_index += 1
            self._next_banter = now + 300
            return True

    def send_chat(self, text: str, *, reply=None, luna=False) -> None:
        if not hasattr(self, "coordinator"):
            self.coordinator = Coordinator()
        with self.coordinator.lock:
            self._submit_turn(text,reply,luna)

    def _submit_turn(self,text,reply,luna):
        text = (text or "").strip()
        if not text:
            return
        self.msg("user", text)
        text,luna = route(text,luna or reply is not None)
        mobile = getattr(reply, "mobile", False) is True
        command = BANTER.fullmatch(text)
        if command:
            choice = command[1].lower()
            self._voice_timing = None
            if self.state in ("listening","recognizing"):
                self.set_state("thinking" if self.thinking else "idle")
            if choice == "now":
                if self.capturing_voice.is_set():
                    timer = threading.Timer(.3, self._banter, args=(self.coordinator.current, True))
                    timer.daemon = True
                    timer.start()
                    ok = True
                else:
                    ok = self._banter(self.coordinator.current, preview=True)
                info = "Banter preview requested." if ok else "Preview skipped. Check that voice is enabled and idle."
            else:
                self.cfg.set("voice","banter",choice == "on")
                if choice == "off":
                    self.speaker.cancel_aside()
                info = f"Automatic banter is {choice}."
            self.msg("sys",info)
            if reply:
                reply("done",info)
            return
        info = self.coordinator.control(text)
        if info is not None:
            self._voice_timing = None
            self.msg("ultron",info)
            if reply:
                reply("done",info)
            if not mobile and self.cfg.get("voice","enabled",True):
                self.speaker.say(info,luna=luna)
            if self.state in ("listening","recognizing"):
                self.set_state("thinking" if self.thinking else "idle")
            return
        turn = self.coordinator.begin(text,luna)
        turn.mobile = mobile
        self.speaker.stop()
        self.brain.cancel()
        self.set_state("thinking")
        self.thinking = True
        if turn.luna and turn.executor=="Ultron":
            if reply:
                reply("notice","I’ve passed this to Ultron. I’ll report back here.")
            if not mobile and self.cfg.get("voice","enabled",True):
                self.speaker.say("I'll ask Ultron to work on that.",luna=True)
        self._msg_seq += 1
        mid = f"m{self._msg_seq}"
        view = {"started": False, "text": ""}
        timing, self._voice_timing = getattr(self, "_voice_timing", None), None
        timing = dict(timing or {}, sent=time.monotonic(), voice=bool(timing))
        heard = self.speaker.on_audio = lambda: self._latency(timing, "sound")

        def on_token(tok: str):
            if not tok or self.coordinator.current is not turn:
                return
            if not view["started"]:
                view["started"] = True
                self._latency(timing, "text")
                self.ui.emit("msg_start", id=mid)
            view["text"] += tok
            self.ui.emit("msg_tok", id=mid, text=tok)

        def on_done(_reply: str):
            if self.coordinator.current is turn and hasattr(self, "_next_banter"):
                self.speaker.cancel_aside()
            if not self.coordinator.finish(turn,view["text"] or _reply or ""):
                if view["started"]:
                    self.ui.emit("msg_end",id=mid)
                if reply:
                    reply("done","That request was stopped.")
                return
            if reply:
                reply("done" if turn.luna else "ultron_done", view["text"] or _reply or "")
            self.thinking = False
            self._latency(timing, "done")
            if self.speaker.on_audio is heard and not self.speaker.is_busy():
                self.speaker.on_audio = None      # nothing was spoken: the next sound belongs to another request
            if view["started"]:
                self.ui.emit("msg_end", id=mid)
                self._history_msgs = (self._history_msgs +
                                      [{"id": mid, "role": "ultron", "text": view["text"]}])[-40:]
            if self.state == "thinking":
                self.set_state("speaking" if self.speaker.is_busy() else "idle")

        self.brain.handle_async(text, on_start=lambda: None, on_token=on_token, on_done=on_done,
                                luna=luna,turn=turn)
        if hasattr(self, "_next_banter") and self.cfg.get("voice","banter",True) and time.monotonic() >= self._next_banter:
            timer = threading.Timer(12, self._banter, args=(turn,))
            timer.daemon = True
            timer.start()

    def _latency(self, timing: dict, mark: str) -> None:
        """Record how long a reply took to appear and to be heard. For a spoken request the
        clock starts when the user stopped talking, so recognition time is included."""
        now = time.monotonic()
        if mark in timing:
            return
        timing[mark] = now
        start = timing.get("heard", timing["sent"])
        report = {"voice": timing["voice"], "recognition": round(timing.get("stt", 0.0), 2)}
        for key in ("text", "sound", "done"):
            if key in timing:
                report[key] = round(timing[key] - start, 2)
        self.last_latency = report
        # One line per spoken request: when the first sound plays, or at the end if nothing was spoken.
        if timing["voice"] and not timing.get("logged") and (mark == "sound" or (mark == "done" and not self.speaker.is_busy())):
            timing["logged"] = True
            parts = [f"recognition {report['recognition']:.1f} s"]
            if "text" in report:
                parts.append(f"first text {report['text']:.1f} s")
            if "sound" in report:
                parts.append(f"first sound {report['sound']:.1f} s")
            self.log("⏱ Voice latency after you stopped speaking: " + " · ".join(parts), "dim")
        self.ui.emit("latency", **report)

    def _on_speaking(self, on: bool) -> None:
        if on:
            self.set_state("speaking")
        elif self.state == "speaking":
            self.set_state("thinking" if self.thinking else "idle")

    def stop(self) -> None:
        if hasattr(self,"coordinator"):
            self.coordinator.stop()
        self.thinking=False
        if getattr(self, "policy", None) and self.policy.control_grant() is not None:
            self.policy.revoke_control()
            self.push_settings()
        self.voice_cancel.set()
        self.schedule_cancel.set()
        self.index_cancel.set()
        self.speaker.on_audio = None              # a stopped reply must not time the next thing Ultron says
        self.speaker.stop()
        self.brain.cancel()
        self.set_state("idle")
        self.log("⏹ Stopped", "dim")

    # ══════════════════════════════════════════════════════════
    #  Voice input
    # ══════════════════════════════════════════════════════════
    def voice_command(self, *, reply=None, luna=False) -> None:
        def unavailable(reason):
            if reply:
                reply("done", reason)

        if not self.hub:
            self.log("🎤 No microphone available", "red")
            unavailable("No microphone available.")
            return
        if not stt_available(self.cfg.get("speech")):
            self.log("🎤 Selected speech backend is not installed. Install requirements.txt.", "red")
            unavailable("Speech recognition is unavailable. You can still type here.")
            return
        if self.capturing_voice.is_set():
            unavailable("Ultron is already listening.")
            return
        self.speaker.stop()
        # Wait for the transcript before deciding whether to interrupt an active task.
        if not getattr(getattr(self,"coordinator",None),"current",None):
            self.brain.cancel()
        self.capturing_voice.set()
        self.voice_cancel = threading.Event()
        cancel = self.voice_cancel
        hub = self.hub
        if hub.lost.is_set():
            self.capturing_voice.clear()
            self.log("🎤 The microphone is disconnected. I am trying to reconnect it.", "orange")
            unavailable("The microphone is disconnected.")
            return
        self.set_state("listening")
        self.log("🎤 Listening…", "green")

        def result(text, error):
            if luna and text and not reply:
                self._log_voice(text)
                self.send_chat(text,luna=True)
                return
            if not reply:
                return self._voice_result(text, error)
            if text:
                self._log_voice(text)
                reply("heard", text)
                self.send_chat(text, reply=reply)
            else:
                self._voice_result(None, error)
                unavailable(error)

        def work():
            try:
                sp = self.cfg.get("speech")
                audio = record_utterance(hub, start_timeout=sp.get("start_timeout", 8),
                                         silence_seconds=sp.get("silence_seconds", 0.9),
                                         max_seconds=sp.get("max_seconds", 12), cancel=cancel,
                                         min_rms=sp.get("min_rms", 0.0015),
                                         noise_multiplier=sp.get("noise_multiplier", 4.0))
                if cancel.is_set():
                    return
                if audio is None:
                    result(None, "No speech detected. Check the input meter, choose your microphone, or lower the speech threshold in Systems.")
                    return
                self.set_state("recognizing")
                heard = time.monotonic()
                text = transcribe(audio, SAMPLE_RATE, sp.get("language", "en-IN"), options=sp)
                if not cancel.is_set():
                    self._voice_timing = {"heard": heard, "stt": time.monotonic() - heard}
                    result(text, None if text else "Speech was recorded but not understood. Try again or check the recognition language.")
            except Exception as e:
                if not cancel.is_set():
                    result(None, str(e))
            finally:
                self.capturing_voice.clear()
                if cancel.is_set():
                    unavailable("Listening stopped.")

        threading.Thread(target=work, daemon=True, name="PTT").start()

    def _log_voice(self, text):
        private = getattr(getattr(self, "policy", None), "private_chat", False)
        if private or Brain._SCOPE.search(text) or Brain._SECRET.search(text):
            self.log("Voice request received (transcript hidden).", "white")
        else:
            self.log(f"🗣️  “{text}”", "white")

    def _voice_result(self, text, err) -> None:
        if text:
            self._log_voice(text)
            self.send_chat(text)
        else:
            self.log(f"🎤 {err}", "orange")
            self.set_state("idle")

    def start_wake(self) -> None:
        if not (self.hub and stt_available(self.cfg.get("speech"))):
            self.log("Wake word needs a microphone and SpeechRecognition", "red")
            self.cfg.set("speech", "wake_enabled", False)
            return
        self.wake_stop.set()
        self.wake_stop = threading.Event()
        stop = self.wake_stop
        hub = self.hub
        word = (self.cfg.get("speech", "wake_word") or "ultron").lower()
        import ultron_wake

        def loop():
            paused = False
            last_diagnostic = -60.0
            def diagnostic(message):
                nonlocal last_diagnostic
                if time.monotonic() - last_diagnostic >= 15:
                    self.log(message, "dim")
                    last_diagnostic = time.monotonic()
            while not stop.is_set():
                # Also wait out the tail of Ultron's own voice (room echo, Bluetooth delay).
                guard = float(self.cfg.get("speech", "echo_guard_seconds", 0.4) or 0)
                if self.speaker.is_busy() or self.speaker.quiet_for() < guard or self.capturing_voice.is_set() or not self.hub or hub.lost.is_set():
                    if not paused:
                        diagnostic("Wake listener paused during spoken output or manual recording.")
                        paused = True
                    stop.wait(0.2)
                    continue
                if paused:
                    self.log(f"Wake listener ready — say {word} or Hey Luna.", "green")
                    paused = False
                sp = self.cfg.get("speech")
                sp = dict(sp, hotwords="Hey Luna, " + (sp.get("hotwords") or ""))
                voice_generation = self.voice_cancel
                began = time.monotonic()
                try:
                    audio = record_utterance(hub, start_timeout=30, silence_seconds=0.5,
                                             max_seconds=sp.get("max_seconds", 12), cancel=stop,
                                             min_rms=sp.get("min_rms", 0.0015),
                                             noise_multiplier=sp.get("noise_multiplier", 4.0))
                    if stop.is_set():
                        break
                    if audio is None:
                        diagnostic("Wake: no speech detected. Check the microphone meter and input device in Systems.")
                        continue
                    # Anything recorded while Ultron itself was talking is its own voice.
                    if self.speaker.spoke_since(began - guard) or self.capturing_voice.is_set():
                        continue
                    heard = time.monotonic()
                    text = transcribe(audio, SAMPLE_RATE, sp.get("language", "en-IN"), options=sp)
                    stt = time.monotonic() - heard
                except Exception as e:
                    self.log(f"Wake word: {e}", "red")
                    stop.wait(3)
                    continue
                if not text:
                    diagnostic("Wake: speech captured but not understood. Try speaking clearly near the microphone.")
                    continue
                if stop.is_set() or self.capturing_voice.is_set() or voice_generation is not self.voice_cancel:
                    continue
                if self.speaker.heard_self(text):
                    diagnostic("Wake: ignored my own voice coming back through the microphone.")
                    continue
                luna_cmd = ultron_wake.luna_command(text)
                if luna_cmd is not None:
                    self.log("Wake word detected: Hey Luna", "green")
                    if luna_cmd:
                        self._log_voice(text)
                        self._voice_timing = {"heard": heard, "stt": stt}
                        self.send_chat(luna_cmd,luna=True)
                    else:
                        if self.cfg.get("voice","enabled",True):
                            self.speaker.say("Hi! I'm listening.",luna=True)
                            while self.speaker.is_busy() and not stop.wait(.05):
                                pass
                            stop.wait(guard)
                        if not stop.is_set() and voice_generation is self.voice_cancel:
                            self.voice_command(luna=True)
                    continue
                found = ultron_wake.find(text, word, variants=bool(sp.get("wake_variants", True)))
                if not found:
                    diagnostic(f"Wake: speech heard, but the name '{word}' was not recognized.")
                    continue
                cmd, kind = found
                if kind == "loose":
                    # A mis-heard name in the middle of a sentence is accepted for document commands only.
                    from ultron_dictation import parse
                    pending = getattr(getattr(self, "brain", None), "_pending_document", None)
                    if not parse(cmd) and not (pending and time.monotonic() < pending[0]):
                        continue
                self.log(f"Wake word detected: {word}", "green")
                if cmd:
                    self._log_voice(text)
                    self._voice_timing = {"heard": heard, "stt": stt}
                    self.send_chat(cmd)
                else:
                    self.say(f"Yes, {self.cfg.title}?")
                    while self.speaker.is_busy() and not stop.is_set():
                        time.sleep(0.05)
                    if not stop.is_set():
                        self.voice_command()

        self.wake_thread = threading.Thread(target=loop, daemon=True, name="Wake")
        self.wake_thread.start()
        self.log(f"👂 Wake word on — say “{word}” or “Hey Luna”", "green")

    # ══════════════════════════════════════════════════════════
    #  Numbered quick actions
    # ══════════════════════════════════════════════════════════
    def run_numbered_action(self, n: int, source: str) -> None:
        if not self.cfg.get("brain", "allow_actions", True):
            return
        if n not in ACTIONS:
            self.log(f"ℹ️  {n} — no action mapped", "dim")
            return
        label, url = ACTIONS[n]
        self.actions.open_url(url or "about:blank")
        self.msg("sys", f"{source.upper()} → {label.upper()}")
        if self.cfg.get("gestures", "speak_on_action", True):
            self.say(f"Opening {label}, {self.cfg.title}.")

    # ══════════════════════════════════════════════════════════
    #  Gestures
    # ══════════════════════════════════════════════════════════
    def start_gestures(self) -> None:
        if self.gesture_thread is not None:
            return
        try:
            from jarvis_gestures import GestureThread
        except Exception as e:
            self.log(f"Gesture module failed: {e}", "red")
            return
        self.chip("cam", "starting", WARN)
        th = GestureThread(self.cfg, on_frame=self._on_frame,
                           on_gesture=self._on_gesture,
                           on_live=lambda g: self.ui.emit("gesture", label=GESTURE_LABELS.get(g, g.upper())),
                           log=lambda m, t="dim": None,
                           on_orb=lambda **kw: self.ui.emit("orb", **{k: list(v) if isinstance(v, tuple) else v
                                                                     for k, v in kw.items()}))
        th.log = lambda m, t="dim", th=th: self._gesture_log(th, m, t)
        self.gesture_thread = th
        th.start()

    def _gesture_log(self, th, m, t) -> None:
        self.log(m, t)
        if th is not self.gesture_thread:
            return
        if "online" in m:
            self.chip("cam", "live", OK)
        elif m.endswith("camera off") or t == "red":
            self.gesture_thread = None
            self.mouse_on = False
            self.chip("cam", "error" if t == "red" else "off", BAD if t == "red" else DIM)
            self.ui.frame(None)
            self.push_settings()

    def stop_gestures(self) -> None:
        if self.gesture_thread:
            self.gesture_thread.stop()
            self.gesture_thread = None
        self.mouse_on = False
        self.chip("cam", "off", DIM)
        self.ui.frame(None)

    def _on_frame(self, rgb: np.ndarray) -> None:
        now = time.time()
        if now - self._last_frame_t < 0.12:            # ~8 fps preview is plenty
            return
        self._last_frame_t = now
        try:
            import cv2
            small = cv2.resize(rgb, (240, 180))
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 60])
            if ok:
                self.ui.frame(base64.b64encode(buf.tobytes()).decode("ascii"))
        except Exception:
            pass

    def _on_gesture(self, g: str) -> None:
        action = (self.cfg.get("gestures", "actions") or {}).get(g)
        if action not in ("listen", "stop") and not self.cfg.get("brain", "allow_actions", True):
            return
        self.log(f"🖐️  {GESTURE_LABELS.get(g, g)}  →  {action or 'unmapped'}", "gold")
        if not action:
            return
        if action.startswith("action:"):
            self.run_numbered_action(int(action.split(":")[1]), "gesture")
        elif action == "listen":
            self.voice_command()
        elif action == "stop":
            self.stop()
        elif action == "volume_up":
            self.actions.key("volumeup", 5)
        elif action == "volume_down":
            self.actions.key("volumedown", 5)
        elif action == "toggle_mouse":
            self.set_toggle("mouse", not self.mouse_on)
        elif ":" in action:
            kind, arg = action.split(":", 1)
            self.actions.run_tag(kind, arg)

    # ══════════════════════════════════════════════════════════
    #  Settings from the UI
    # ══════════════════════════════════════════════════════════
    def set_computer_access(self, enabled: bool) -> dict:
        if type(enabled) is not bool:
            return {"ok": False}
        old = self.cfg.get("brain", "allow_actions", True)
        try:
            if enabled:
                self.cfg.set("brain", "allow_actions", True)
                if self.cfg.get("brain", "access_level") == "chat":
                    self.cfg.set("brain", "access_level", self.cfg.get("brain", "last_access", "control"))
            else:
                self.cfg.set("brain", "allow_actions", False)
        except OSError:
            return {"ok": False}
        if not enabled:
            self._revoke()
        if enabled != old:
            self.msg("sys", "Computer access on. Ultron Computer Control requires live consent." if enabled else
                     "Computer access off. Scheduled routines paused. Press Esc twice to interrupt desktop input.")
        self.push_settings()
        return {"ok": True, "enabled": enabled}

    def set_toggle(self, name: str, on: bool) -> None:
        if on and name in ("gestures", "mouse", "wake") and self._policy().privacy():
            self.msg("sys", "Privacy mode is on. Turn it off before switching on the camera, air mouse or wake word.")
            self.push_settings()
            return
        if name == "gestures":
            self.cfg.set("gestures", "enabled", on)
            self.start_gestures() if on else self.stop_gestures()
        elif name == "mouse":
            if on and not self._policy().allows("pointer"):
                self.push_settings()
                return
            if on and not self.gesture_thread:
                self.cfg.set("gestures", "enabled", True)
                self.start_gestures()
            self.mouse_on = on
            if self.gesture_thread:
                self.gesture_thread.mouse_mode = on
            self.log("🖱️  Air mouse ON — 🤘 again to exit" if on else "🖱️  Air mouse off",
                     "gold" if on else "dim")
            if on:
                self.say("Air mouse engaged.")
        elif name == "wake":
            self.cfg.set("speech", "wake_enabled", on)
            if on:
                self.start_wake()
            else:
                self.wake_stop.set()
                self.log("👂 Wake word off", "dim")
        elif name == "speak":
            self.cfg.set("voice", "enabled", on)
            self.speaker.stop()
            self.brain.speaker = self.speaker if on else None
        self.push_settings()

    def set_model(self, v: str) -> None:
        self.cfg.set("brain", "model", "" if v == "auto" else v)
        self.brain.llm._model_cache = None
        self.brain.llm._active = None
        self.log(f"🧠 Model → {v}", "gold")
        self.check_brain()

    _gemini_models: list = []

    @staticmethod
    def _cloud_key_set(provider="openai"):
        from ultron_cloud import api_key, gemini_key
        try:
            return bool(gemini_key() if provider == "gemini" else api_key())
        except (ValueError, OSError):
            return False

    def configure_brain(self, provider, key="", remove_key=False, model=""):
        from ultron_cloud import OpenAIClient, GeminiClient, save_key, save_gemini_key, KEY_FILE, GEMINI_KEY_FILE
        from jarvis_brain import OllamaClient
        if not self.brain._busy.acquire(blocking=False):
            return {"ok": False, "error": "Wait for the current answer or press Stop before changing brains."}
        try:
            if provider not in ("ollama", "openai", "gemini"):
                raise ValueError("Choose Local Ollama, OpenAI cloud or Gemini cloud.")
            previous_model = self.cfg.get("brain", "gemini_model", "gemini-3.5-flash-lite")
            if remove_key:
                (GEMINI_KEY_FILE if provider == "gemini" else KEY_FILE).unlink(missing_ok=True)
                provider = "ollama"
            elif key:
                (save_gemini_key if provider == "gemini" else save_key)(key)
            if provider == "gemini" and model:
                if not re.fullmatch(r"gemini-[a-z0-9.\-]{1,60}", str(model)):
                    raise ValueError("Choose a Gemini model from the list.")
                self.cfg.set("brain", "gemini_model", str(model))
            client = {"openai": OpenAIClient, "gemini": GeminiClient}.get(provider, OllamaClient)(self.cfg)
            if provider != "ollama":
                try:
                    client.load_best()
                except RuntimeError:
                    self.cfg.set("brain", "gemini_model", previous_model)
                    raise
            self.cfg.set("brain", "provider", provider)
            self.brain.llm = client
            self.push_settings()
            self.check_brain()
            message = {"openai": "OpenAI cloud ready.", "gemini": f"Gemini ready: {client.resolve_model() if provider == 'gemini' else ''}."}.get(provider, "Local Ollama selected.")
            return {"ok": True, "message": message, "provider": provider,
                    "cloudKeySet": self._cloud_key_set(), "geminiKeySet": self._cloud_key_set("gemini")}
        except (ValueError, OSError, RuntimeError) as e:
            return {"ok": False, "error": str(e)}
        finally:
            self.brain._busy.release()

    def set_voice(self, v: str) -> None:
        if v == SAPI_ID:
            self.cfg.set("voice", "engine", "sapi")
        else:
            self.cfg.set("voice", "engine", "edge")
            self.cfg.set("voice", "edge_voice", v)
        self.chip("voice", self.speaker.engine_name.replace("Neural · ", ""), OK)
        self.speaker.stop()
        self.say(f"Voice updated. Is this better, {self.cfg.title}?")

    def _warm_speech(self) -> None:
        """Load the offline speech model at start-up. Otherwise the first spoken command pays
        for the load (about 3 s on the GPU here, against 0.5 s for later commands)."""
        speech = dict(self.cfg.get("speech") or {})
        if speech.get("engine") != "whisper":
            return
        try:
            from jarvis_voice import transcribe
            transcribe(np.zeros(SAMPLE_RATE // 2, dtype=np.float32), SAMPLE_RATE,
                       speech.get("language", "en-IN"), options=speech)
        except Exception as problem:
            self.log(f"Speech model warm-up skipped: {str(problem)[:120]}", "dim")

    def configure_speech(self, device, min_rms, language, engine=None):
        with self._speech_lock:
            try:
                device = None if device in (None, "", "default") else int(device)
                threshold = float(min_rms)
                if not 0.0001 <= threshold <= 0.05:
                    raise ValueError("Speech threshold must be between 0.0001 and 0.05.")
                if not re.fullmatch(r"[a-z]{2,3}(?:-[A-Za-z]{2,4})?", str(language)):
                    raise ValueError("Use a language code such as en-IN or hi-IN.")
                engine = engine or self.cfg.get("speech", "engine", "google")
                if engine not in ("google", "whisper"):
                    raise ValueError("Choose Google or offline Whisper.")
                if engine == "whisper":
                    from jarvis_voice import _whisper_lock, load_whisper
                    with _whisper_lock:
                        load_whisper(self.cfg.get("speech"))
                import sounddevice as sd
                sd.check_input_settings(device=device, channels=1, samplerate=SAMPLE_RATE, dtype="float32")
                restart = device != self.cfg.get("speech", "device") or self.hub is None or engine != self.cfg.get("speech", "engine", "google")
                self.cfg.set("speech", "engine", engine)
                self.cfg.set("speech", "device", device)
                self.cfg.set("speech", "min_rms", threshold)
                self.cfg.set("speech", "language", str(language))
                if restart:
                    self.voice_cancel.set()
                    self.wake_stop.set()
                    if self.hub:
                        self.hub.stop()
                        self.hub.join(timeout=2)
                        if self.hub.is_alive():
                            raise RuntimeError("Microphone is still stopping. Try again shortly.")
                    self._start_mic()
                    if self.cfg.get("speech", "wake_enabled", False):
                        self.start_wake()
                    if not self.hub or not self.hub.started_ok.is_set():
                        raise RuntimeError("Microphone did not start. Choose another input device and try again.")
                self.log("Microphone settings saved.", "green")
                self.push_settings()
                return {"ok": True}
            except Exception as e:
                return {"ok": False, "error": str(e)}

    def set_vision_model(self, name):
        name = str(name)
        if self.cfg.get("brain", "provider", "ollama") != "ollama":
            raise ValueError("Cloud screen analysis uses the selected cloud brain. Switch to Local Ollama to change the local vision model.")
        if name and name not in self.brain.llm.list_models():
            raise ValueError("Choose an installed model.")
        if name:
            import requests
            response = requests.post(f"{self.brain.llm.host}/api/show", json={"model": name}, timeout=10)
            response.raise_for_status()
            if "vision" not in response.json().get("capabilities", []):
                raise ValueError(f"{name} cannot read images. Select an image-capable model such as Gemma in Screen understanding.")
        self.cfg.set("vision", "model", name)
        self.push_settings()

    def shutdown(self) -> None:
        self.policy.revoke_control()
        self.brain.cancel()
        self.tasks_stop.set()
        self.schedule_cancel.set()
        self.index_cancel.set()
        self.voice_cancel.set()
        self.wake_stop.set()
        if self.gesture_thread:
            self.gesture_thread.stop()
        if self.hub:
            self.hub.stop()
        try:
            self.speaker.stop()
        except Exception:
            pass
        try:
            from ultron_pointer import halo
            halo.close()
        except Exception:
            pass
        try:
            # Free the GPU memory this session took; never stops an Ollama Ultron did not start.
            if self.cfg.get("brain", "unload_on_exit", True):
                from jarvis_brain import OllamaClient
                # Ownership is tracked per process, so this also works while a cloud brain is selected.
                OllamaClient(self.cfg).release(stop_server=bool(self.cfg.get("brain", "stop_ollama_on_exit", False)))
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════════
#  JS API (window.pywebview.api.*) — keep attributes private (_x)
# ══════════════════════════════════════════════════════════════════

class Api:
    def __init__(self, core: UltronCore, ui: UiBridge):
        self._core = core
        self._ui = ui

    def ui_ready(self):
        self._ui.ready.set()
        self._core.replay()
        threading.Thread(target=self._core.boot, daemon=True, name="Boot").start()
        return True

    def send_chat(self, text):
        self._core.send_chat(str(text))

    def voice_command(self):
        self._core.voice_command()

    def stop(self):
        self._core.stop()

    def set_toggle(self, name, on):
        threading.Thread(target=self._core.set_toggle, args=(str(name), bool(on)), daemon=True).start()

    def set_computer_access(self, enabled):
        return self._core.set_computer_access(enabled)

    def set_access(self, level):
        return self._core.set_access(str(level))

    def session_control(self, enabled, provider):
        return self._core.session_control(enabled, provider)

    def set_mode(self, mode):
        return self._core.set_mode(str(mode))

    def set_privacy(self, on):
        return self._core.set_privacy(bool(on))

    def set_private_chat(self, on):
        return self._core.set_private_chat(bool(on))

    def set_option(self, name, value):
        return self._core.set_option(str(name), value)

    def pointer_preview(self):
        return self._core.pointer_preview()

    def conversation_action(self, operation, payload=None):
        return self._core.conversation_action(str(operation), payload)

    def system_stats(self):
        return self._core.system_stats()

    def set_model(self, name):
        self._core.set_model(str(name))

    def set_voice(self, vid):
        self._core.set_voice(str(vid))

    def personal_action(self, operation, payload):
        return self._core.personal_action(str(operation), payload)

    def harness_action(self, operation, payload=None):
        if not self._core.cfg.get("brain", "allow_actions", True):
            return {"ok": False, "error": "Computer access is off. Enable it below Conversation."}
        return self._core.brain.harness.action(str(operation), payload)

    def configure_brain(self, provider, key="", remove_key=False, model=""):
        return self._core.configure_brain(str(provider), str(key), bool(remove_key), str(model or ""))

    def configure_speech(self, device, min_rms, language, engine=None):
        return self._core.configure_speech(device, min_rms, language, engine)

    def open_source(self, url):
        if not self._core.cfg.get("brain", "allow_actions", True):
            raise ValueError("Computer access is off.")
        from urllib.parse import urlsplit
        parsed = urlsplit(str(url))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("Invalid web source.")
        self._core.actions.open_url(str(url))

    def set_vision_model(self, name):
        try:
            self._core.set_vision_model(name)
            return {"ok": True}
        except Exception as e:
            return {"ok": False, "error": str(e)}


# ══════════════════════════════════════════════════════════════════
#  Static file server for the UI
# ══════════════════════════════════════════════════════════════════

class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def serve_ui() -> str:
    if not os.path.exists(os.path.join(UI_DIR, "index.html")):
        raise SystemExit(f"UI files missing: {UI_DIR}\\index.html")
    handler = functools.partial(_QuietHandler, directory=UI_DIR)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True, name="UiServer").start()
    return f"http://127.0.0.1:{srv.server_address[1]}/index.html"


def _import_webview():
    try:
        import webview  # noqa: F401
        return webview
    except ImportError:
        print("pywebview is missing — installing it now (one time)…")
        subprocess.call([sys.executable, "-m", "pip", "install", "pywebview"])
        import webview  # noqa: F401
        return webview


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except Exception:
            pass
    webview = _import_webview()
    url = serve_ui()
    ui = UiBridge()
    core = UltronCore(ui)
    mobile_code = os.environ.pop("ULTRON_MOBILE_PAIR", "")
    if mobile_code:
        import ultron_mobile
        core.mobile_server = ultron_mobile.serve(core, mobile_code)
    api = Api(core, ui)
    kw = dict(js_api=api, width=1440, height=900, min_size=(1100, 700),
              background_color="#000000", text_select=True)
    try:
        window = webview.create_window("U.L.T.R.O.N.", url, maximized=True, **kw)
    except TypeError:                     # older pywebview without `maximized`
        window = webview.create_window("U.L.T.R.O.N.", url, **kw)
    ui.window = window
    try:
        window.events.closed += core.shutdown
    except Exception:
        pass
    try:
        import ultron_bar
        ui.bar = ultron_bar.create(webview, url.rsplit("/", 1)[0] + "/bar.html", core, core.cfg, window, "U.L.T.R.O.N.")
        if ui.bar is not None:
            ui.bar.start()
            window.events.closed += lambda: (ui.bar.stop(), ui.bar.window.destroy())
    except Exception as problem:
        print(f"Floating bar unavailable: {problem}")
    if os.name == "nt" and os.environ.get("ULTRON_PET", "1") != "0":
        try:
            import ultron_luna
            ultron_luna.start(core)
        except OSError as problem:
            print(f"Desktop pet unavailable: {problem}")
    webview.start(debug=bool(os.environ.get("ULTRON_DEBUG")))
    core.shutdown()
    os._exit(0)


if __name__ == "__main__":
    main()
