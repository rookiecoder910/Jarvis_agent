"""
Ultron / Jarvis configuration — loaded from jarvis_config.json next to this file.

The JSON file is created on first run with the defaults below. Edit it (or
use the Settings controls in the GUI) to change the voice, the Ollama model,
camera index, gesture mapping and so on. Unknown keys are kept; missing keys
are filled from the defaults, so upgrading never breaks an old config.
"""

from __future__ import annotations

import copy
import json
import os
import threading

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(APP_DIR, "jarvis_config.json")

DEFAULTS: dict = {
    # "mode" (offline | auto | online) and brain.access_level (chat | read | control | advanced)
    # are deliberately not defaulted here: ultron_policy derives them from older settings.
    "privacy": {"enabled": False},
    "routing": {"auto_cloud": False},       # Auto mode may use the cloud brain for hard requests
    "ui": {"floating_bar": True},           # small always-on-top bar while another program is in front
    "freefall": {"planner": "local"},        # screen agent's model: auto | local | brain (see ultron_freefall.choose_planner)
    "automation": {"style": "visible"},      # direct | visible (word-by-word typing with a pointer halo)
    "assistant_name": "Ultron",
    "user_title": "sir",

    # ── Voice output ─────────────────────────────────────────────
    # engine: "edge"  → Microsoft neural voices (natural, needs internet)
    #         "sapi"  → Windows offline voices via pyttsx3
    # en-GB-RyanNeural is the closest stock voice to the films' JARVIS
    # (calm, British, male). A slightly lowered pitch helps.
    "voice": {
        "banter": True,
        "enabled": True,                 # spoken replies on/off
        "engine": "edge",
        "edge_voice": "en-US-ChristopherNeural",
        "rate": "-2%",
        "pitch": "-8Hz",
        "volume": "+0%",
        "sapi_voice_hint": "George",   # falls back to any en-GB / male voice
        "sapi_rate": 178,
        "fallback_to_sapi": True,
    },

    # ── Voice input (speech-to-text) ─────────────────────────────
    "speech": {
        "engine": "google",           # whisper = offline, with a downloaded local model
        "whisper_model": "small",
        "whisper_device": "cpu",      # "cuda" = NVIDIA GPU (needs cuBLAS + cuDNN; falls back to cpu without them)
        "beam_size": 5,               # 1-10; measured: no speed gain from lowering it
        "hotwords": "Brave, Google Chrome, Camera, Codex, Claude, Visual Studio Code, Calculator, Notepad",
        "device": None,
        "min_rms": 0.0015,
        "noise_multiplier": 4.0,
        "start_timeout": 8,
        "language": "en-IN",
        "wake_word": "ultron",
        "wake_enabled": False,
        # True: a mis-heard name ("Altron", "Ultran", "Jarvis") wakes Ultron when it is the first
        # word. False: only the exact wake word, as in earlier versions.
        "wake_variants": True,
        "echo_guard_seconds": 0.4,    # wait this long after Ultron stops speaking before listening
        "reconnect": True,            # reopen the microphone by itself after a dropout
        "silence_seconds": 0.9,
        "max_seconds": 12,
    },

    # ── Brain: local Ollama model ────────────────────────────────
    # model "" = auto-pick the best installed model from `ollama list`.
    "brain": {
        "agent_enabled": True,
        "max_tool_turns": 4,
        "max_tool_calls": 8,
        "provider": "ollama",
        "cloud_model": "gpt-6.2-sol",
        "gemini_model": "gemini-3.5-flash-lite",
        # When the cloud brain cannot start an answer (quota, outage, offline),
        # answer that question with the local Ollama model instead.
        "cloud_fallback": True,
        "host": "http://localhost:11434",
        "model": "",
        "temperature": 0.6,
        "num_ctx": 0,                  # 0 = let Ollama size the context for your GPU
        # How long Ollama keeps the model in memory after a request: "30m", "2h",
        # 0 = unload straight away, -1 = keep until Ollama stops. This is the idle unload.
        "keep_alive": "30m",
        # On exit, unload the models Ultron itself loaded (frees the GPU memory).
        "unload_on_exit": True,
        # On exit, also stop the Ollama server, but only one Ultron started itself.
        "stop_ollama_on_exit": False,
        "recall_archive": True,       # bring matching exchanges from older conversations (local model only)
        "history_turns": 10,
        "allow_actions": True,
        "think": False,
        "web_fallback": True,
        # Start `ollama serve` automatically if it isn't running (local host only).
        # ollama_window: "hidden" (background, default) | "normal" (visible terminal) | "minimized"
        "auto_start_ollama": True,
        "ollama_window": "hidden",
        "ollama_path": "",              # "" = find ollama on PATH / default install
    },

    "vision": {"model": "", "max_size": 1600},
    "apps": {"aliases": {}, "custom": {}},

    # ── Hand gestures (webcam + MediaPipe) ───────────────────────
    "gestures": {
        "enabled": True,
        "camera_index": 0,
        "hold_seconds": 0.6,
        "cooldown": 1.8,
        "mouse_smoothing": 0.35,
        "show_preview": True,
        "speak_on_action": True,           # announce numbered actions
        "actions": {
            "one":         "action:1",        # ChatGPT
            "two":         "action:2",        # YouTube
            "three":       "action:3",        # browser homepage
            "palm":        "listen",          # start a voice command
            "fist":        "stop",            # stop talking
            "thumbs_up":   "volume_up",
            "thumbs_down": "volume_down",
            "rock":        "toggle_mouse",    # air-mouse on/off
        },
    },

    "web": {
        "search_url": "https://www.google.com/search?q=",
        "youtube_search_url": "https://www.youtube.com/results?search_query=",
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Config:
    """Thread-safe dict-like wrapper that persists to jarvis_config.json."""

    def __init__(self, path: str = CONFIG_PATH):
        self.path = path
        self._lock = threading.RLock()
        self.data = copy.deepcopy(DEFAULTS)
        self.load()

    def load(self) -> None:
        with self._lock:
            if os.path.exists(self.path):
                try:
                    with open(self.path, "r", encoding="utf-8") as f:
                        self.data = _merge(DEFAULTS, json.load(f))
                except Exception as e:  # corrupt file → keep defaults
                    print(f"[config] could not read {self.path}: {e}")
            else:
                self.save()

    def save(self) -> None:
        with self._lock:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
            os.replace(tmp, self.path)

    def get(self, section: str, key: str | None = None, default=None):
        with self._lock:
            sec = self.data.get(section, default)
            if key is None:
                return sec
            if isinstance(sec, dict):
                return sec.get(key, default)
            return default

    def set(self, section: str, key: str, value) -> None:
        with self._lock:
            values = self.data.setdefault(section, {})
            missing = object()
            old = values.get(key, missing)
            values[key] = value
            try:
                self.save()
            except Exception:
                if old is missing:
                    values.pop(key, None)
                else:
                    values[key] = old
                raise

    @property
    def title(self) -> str:
        return self.data.get("user_title", "sir")
