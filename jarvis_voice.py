"""
Jarvis voice — text-to-speech out, speech-to-text in.

Speaking
--------
Primary engine: Microsoft Edge neural TTS (package `edge-tts`). Default voice
for ULTRON is en-US-ChristopherNeural with a lowered pitch (deep, calm,
American); en-GB-RyanNeural is the JARVIS-style alternative. Audio is played with pygame. Sentences are synthesised one
ahead of playback, so streamed replies from the brain start talking after the
first sentence instead of after the whole answer.

Fallback engine: Windows SAPI voices via pyttsx3 (fully offline). It prefers
"Microsoft George" (en-GB male) if installed, then any en-GB voice, then
"David", then whatever exists.

Listening
---------
Audio comes from the shared MicHub, is downsampled to 16 kHz and sent to the
SpeechRecognition Google Web Speech endpoint (free, needs internet).
"""

from __future__ import annotations

import asyncio
import os
import queue
import re
import tempfile
import threading
import time
import uuid
from collections import deque
from typing import Callable, Optional

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

EDGE_VOICES = [
    ("en-US-ChristopherNeural", "Christopher — deep American (ULTRON)"),
    ("en-GB-RyanNeural",    "Ryan — British male (JARVIS)"),
    ("en-GB-ThomasNeural",  "Thomas — British male"),
    ("en-GB-SoniaNeural",   "Sonia — British female (FRIDAY-ish)"),
    ("en-US-GuyNeural",     "Guy — American male"),
    ("en-AU-WilliamNeural", "William — Australian male"),
    ("en-IN-PrabhatNeural", "Prabhat — Indian male"),
    ("en-IN-NeerjaNeural",  "Neerja — Indian female"),
]


def clean_for_speech(text: str) -> str:
    """Strip markdown/code/URLs so the voice doesn't read symbols aloud."""
    text = re.sub(r"```.*?```", " (code shown on screen) ", text, flags=re.S)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"https?://\S+", "the link", text)
    from ultron_reasoning import spoken_math
    text = spoken_math(text)
    text = re.sub(r"[*_#>|~]+", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ══════════════════════════════════════════════════════════════════
#  Speaker
# ══════════════════════════════════════════════════════════════════

class Speaker:
    """
    Two-stage pipeline:  text queue → synth thread → play queue → player thread
    stop() cancels everything queued and cuts the current sentence.
    """

    def __init__(self, config, on_state: Optional[Callable[[bool], None]] = None,
                 log: Optional[Callable[[str, str], None]] = None,
                 on_level: Optional[Callable[[float], None]] = None):
        self.cfg = config
        self.on_level = on_level        # 0..1 loudness while speaking (drives the orb)
        self.on_luna_level = None
        self._playing_luna = False
        self._aside = None
        self._aside_playing = threading.Event()
        self.on_state = on_state or (lambda s: None)
        self.log = log or (lambda m, t="dim": print(m))
        self._text_q: queue.Queue = queue.Queue()
        self._play_q: queue.Queue = queue.Queue(maxsize=4)
        self._gen = 0                    # bumped on stop(); stale items dropped
        self._interrupt = threading.Event()
        self.speaking = threading.Event()
        self._pending = 0
        self._pending_lock = threading.Lock()
        self._spoken: deque = deque(maxlen=16)   # (when, sentence) recently sent to the voice
        self._last_active = 0.0                  # monotonic time speech last started or ended
        self.on_audio: Optional[Callable[[], None]] = None   # one-shot: next sentence starts playing
        self._tmpdir = os.path.join(tempfile.gettempdir(), "jarvis_tts")
        os.makedirs(self._tmpdir, exist_ok=True)

        self._edge_ok = self._check_edge()
        self._pygame_ok = self._init_pygame()
        self._sapi = None                # created lazily inside player thread
        self._sapi_failed = False
        self._edge_down_until = 0.0

        threading.Thread(target=self._synth_loop, daemon=True, name="TTS-synth").start()
        threading.Thread(target=self._play_loop, daemon=True, name="TTS-play").start()

    # ── capability checks ────────────────────────────────────────
    @staticmethod
    def _check_edge() -> bool:
        try:
            import edge_tts  # noqa: F401
            return True
        except Exception:
            return False

    def _init_pygame(self) -> bool:
        try:
            import pygame
            pygame.mixer.init()
            return True
        except Exception as e:
            self.log(f"pygame audio unavailable ({e}) — using offline voice", "orange")
            return False

    @property
    def engine_name(self) -> str:
        if self.cfg.get("voice", "engine") == "edge" and self._edge_ok and self._pygame_ok:
            return f"Neural · {self.cfg.get('voice', 'edge_voice')}"
        return "Offline SAPI"

    # ── public API ───────────────────────────────────────────────
    def say(self, text: str, *, luna=False) -> None:
        text = clean_for_speech(text)
        if not text:
            return
        with self._pending_lock:
            self._pending += 1
            self.cancel_aside()
        self._spoken.append((time.monotonic(), text))
        self._set_speaking(True)
        self._text_q.put((self._gen, text, luna))

    def stop(self) -> None:
        self.cancel_aside()
        if self._playing_luna and self.on_luna_level:
            self.on_luna_level(None)
        self._gen += 1
        self._interrupt.set()
        for q in (self._text_q, self._play_q):
            try:
                while True:
                    queued = q.get_nowait()
                    if q is self._play_q and queued[1][0] == "aside":
                        self._discard_aside(*queued[1][1:3])
            except queue.Empty:
                pass
        with self._pending_lock:
            self._pending = 0
        try:
            import pygame
            if self._pygame_ok:
                pygame.mixer.music.stop()
                pygame.mixer.stop()
        except Exception:
            pass
        try:
            if self._sapi is not None:
                self._sapi.stop()
        except Exception:
            pass
        self._set_speaking(False)

    def is_busy(self) -> bool:
        return self.speaking.is_set() or self._aside_playing.is_set()

    def cancel_aside(self):
        self._aside = None
        if self._aside_playing.is_set():
            self._interrupt.set()

    def aside(self, lines, allowed):
        """Prepare both voices away from the reply synthesizer. Never queue behind work."""
        token = object()
        with self._pending_lock:
            if self._pending or self.is_busy() or self._aside or not self._pygame_ok:
                return False
            self._aside = token

        def prepare():
            clips = []
            loop = asyncio.new_event_loop()
            try:
                for luna, text in lines:
                    if self._aside is not token or not allowed():
                        return
                    path = self._edge_synth(loop, text, luna=luna, optional=True) if self._use_edge() else None
                    if not path and self.cfg.get("voice", "fallback_to_sapi", True):
                        path = self._offline_clip(text, luna)
                    if not path:
                        return
                    clips.append((luna, text, path))
                if self._aside is token and allowed():
                    self._play_q.put_nowait((self._gen, ("aside", clips, token, allowed)))
                    clips = None
            except Exception as exc:
                self.log(f"Banter skipped ({type(exc).__name__})", "dim")
            finally:
                loop.close()
                if clips is not None:
                    self._discard_aside(clips, token)

        threading.Thread(target=prepare, daemon=True, name="Banter").start()
        return True

    def _discard_aside(self, clips, token):
        for _, _, path in clips:
            self._safe_remove(path)
        with self._pending_lock:
            if self._aside is token:
                self._aside = None

    def _play_aside(self, clips, token, allowed):
        try:
            with self._pending_lock:
                if self._aside is not token or self._pending:
                    return
                self._interrupt.clear()
                self._aside_playing.set()
            for luna, text, path in clips:
                if self._aside is not token or not allowed():
                    break
                self._playing_luna = luna
                self._spoken.append((time.monotonic(), text))
                self._play_file(path)
                if luna and self.on_luna_level:
                    self.on_luna_level(None)
                self._playing_luna = False
        except Exception as exc:
            self.log(f"Banter playback skipped ({type(exc).__name__})", "dim")
        finally:
            self._playing_luna = False
            if self._aside_playing.is_set():
                self._last_active = time.monotonic()
                self._aside_playing.clear()
            self._discard_aside(clips, token)

    # ── what the microphone needs to know to ignore Ultron's own voice ──
    def spoke_since(self, moment: float) -> bool:
        """True if any speech was playing at or after `moment` (time.monotonic())."""
        return self.is_busy() or self._last_active >= moment

    def quiet_for(self) -> float:
        """Seconds since the voice last stopped; 0 while speaking."""
        if self.is_busy():
            return 0.0
        return float("inf") if not self._last_active else time.monotonic() - self._last_active

    def recent_speech(self, window: float = 20.0) -> list:
        cutoff = time.monotonic() - window
        return [text for when, text in list(self._spoken) if when >= cutoff]

    def heard_self(self, text: str, window: float = 20.0) -> bool:
        """True when recognised speech is just Ultron's own recent words coming back in."""
        from ultron_wake import is_echo
        return is_echo(text, self.recent_speech(window))

    # ── internals ────────────────────────────────────────────────
    def _set_speaking(self, on: bool) -> None:
        if on and not self.speaking.is_set():
            self._last_active = time.monotonic()
            self.speaking.set()
            self.on_state(True)
        elif not on and self.speaking.is_set():
            self._last_active = time.monotonic()
            self.speaking.clear()
            self.on_state(False)

    def _done_one(self) -> None:
        with self._pending_lock:
            self._pending = max(0, self._pending - 1)
            idle = self._pending == 0
        if idle:
            self._set_speaking(False)

    def _use_edge(self) -> bool:
        import ultron_policy
        if not ultron_policy.network("tts"):
            return False   # offline or privacy mode: the Windows voice speaks instead
        return (self.cfg.get("voice", "engine") == "edge"
                and self._edge_ok and self._pygame_ok
                and time.time() >= self._edge_down_until)

    def _synth_loop(self) -> None:
        loop = asyncio.new_event_loop()
        while True:
            gen, text, luna = self._text_q.get()
            if gen != self._gen:
                continue
            item = ("sapi", text)
            if self._use_edge():
                path = self._edge_synth(loop, text, luna=luna)
                if path:
                    item = ("file", path)
                elif not self.cfg.get("voice", "fallback_to_sapi", True):
                    self._done_one()
                    continue
            if luna and item[0] == "sapi" and self._pygame_ok:
                path = self._luna_offline(text)
                if path:
                    item = ("file", path)
            if gen != self._gen:
                if item[0] == "file":
                    self._safe_remove(item[1])
                continue
            self._play_q.put((gen, (*item,luna)))

    def _luna_offline(self, text):
        return self._offline_clip(text, True)

    def _offline_clip(self, text, luna):
        """Render installed female speech locally so the same audio meter works offline."""
        try:
            import pythoncom
            import win32com.client
        except ImportError:
            return None
        path = os.path.join(self._tmpdir, f"{uuid.uuid4().hex}.wav")
        pythoncom.CoInitialize()
        try:
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            gender = "Female" if luna else "Male"
            hint = "Zira" if luna else self.cfg.get("voice","sapi_voice_hint","George")
            choices = [v for v in voice.GetVoices() if v.GetAttribute("Gender")==gender]
            voice.Voice = max(choices,key=lambda v: hint in v.GetDescription())
            voice.Rate = 1 if luna else 0
            stream = win32com.client.Dispatch("SAPI.SpFileStream")
            stream.Open(path,3,False)
            try:
                voice.AudioOutputStream = stream
                voice.Speak(text,16)  # SVSFIsNotXML
            finally:
                stream.Close()
            return path
        except Exception as exc:
            self.log(f"Offline synthesis unavailable ({type(exc).__name__})","orange")
            self._safe_remove(path)
            return None
        finally:
            pythoncom.CoUninitialize()

    def _edge_synth(self, loop, text: str, *, luna=False, optional=False) -> Optional[str]:
        import edge_tts
        v = self.cfg.get("voice")
        if luna:
            v = dict(v, edge_voice=v.get("luna_voice","en-US-AnaNeural"),
                     rate="+5%", pitch="+5Hz")
        path = os.path.join(self._tmpdir, f"{uuid.uuid4().hex}.mp3")
        try:
            comm = edge_tts.Communicate(text, v.get("edge_voice", "en-GB-RyanNeural"),
                                        rate=v.get("rate", "+0%"),
                                        pitch=v.get("pitch", "+0Hz"),
                                        volume=v.get("volume", "+0%"))
            loop.run_until_complete(asyncio.wait_for(comm.save(path), timeout=20))
            if os.path.getsize(path) > 0:
                return path
        except Exception as e:
            if optional:
                self._safe_remove(path)
                return None
            self._edge_down_until = time.time() + 60   # retry neural voice in a minute
            self.log(f"Neural voice unreachable ({type(e).__name__}) — "
                     "offline voice for the next minute", "orange")
        self._safe_remove(path)
        return None

    def _play_loop(self) -> None:
        while True:
            gen, item = self._play_q.get()
            kind, payload, *profile = item
            if kind == "aside":
                self._play_aside(payload, *profile)
                continue
            if gen != self._gen:
                if kind == "file":
                    self._safe_remove(payload)
                continue
            self._interrupt.clear()
            self._playing_luna = bool(profile and profile[0])
            hook, self.on_audio = self.on_audio, None
            if hook is not None:
                try:
                    hook()           # first sound of a reply: used to time voice latency
                except Exception:
                    pass
            try:
                if kind == "file":
                    self._play_file(payload)
                else:
                    self._sapi_say(payload)
            except Exception as e:
                self.log(f"Voice playback error: {e}", "red")
            finally:
                if self._playing_luna and self.on_luna_level:
                    self.on_luna_level(None)
                self._playing_luna = False
                if kind == "file":
                    self._safe_remove(payload)
                if gen == self._gen:
                    self._done_one()

    def _play_file(self, path: str) -> None:
        import pygame
        if self.on_level is not None:
            try:
                self._play_with_envelope(pygame, path)
                return
            except Exception:
                pass                     # fall back to plain streaming playback
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            if self._interrupt.is_set():
                pygame.mixer.music.stop()
                break
            time.sleep(0.03)
        try:
            pygame.mixer.music.unload()
        except Exception:
            pass

    def _play_with_envelope(self, pygame, path: str) -> None:
        """Play via mixer.Sound so we know the loudness of every 30 ms frame."""
        snd = pygame.mixer.Sound(path)
        arr = pygame.sndarray.array(snd).astype(np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        freq = (pygame.mixer.get_init() or (44100,))[0]
        hop = max(1, int(freq * 0.03))
        n = len(arr) // hop
        env = np.sqrt(np.mean(arr[: n * hop].reshape(n, hop) ** 2, axis=1)) if n else np.zeros(1)
        env = np.clip(env / max(float(np.percentile(env, 95)), 1e-6), 0, 1) if n else env
        ch = snd.play()
        t0 = time.time()
        while ch is not None and ch.get_busy():
            if self._interrupt.is_set():
                ch.stop()
                break
            i = int((time.time() - t0) / 0.03)
            if 0 <= i < len(env):
                self.on_level(float(env[i]))
                if self._playing_luna and self.on_luna_level:
                    self.on_luna_level(float(env[i]))
            time.sleep(0.03)
        self.on_level(0.0)

    def _sapi_say(self, text: str) -> None:
        if self._sapi_failed:
            self.log(f"(voice unavailable) {text}", "dim")
            return
        if self._sapi is None:
            try:
                import pyttsx3
                eng = pyttsx3.init()
                eng.setProperty("rate", int(self.cfg.get("voice", "sapi_rate", 178)))
                self._sapi = eng
            except Exception as e:
                self._sapi_failed = True
                self.log(f"Offline voice unavailable: {e}", "red")
                return
        if getattr(self, "_sapi_luna", None) != self._playing_luna:
            self._pick_sapi_voice(self._sapi)
            self._sapi_luna = self._playing_luna
        self._sapi.say(text)
        self._sapi.runAndWait()

    def _pick_sapi_voice(self, eng) -> None:
        voices = eng.getProperty("voices") or []
        hint = (self.cfg.get("voice", "sapi_voice_hint") or "").lower()
        if self._playing_luna:
            hint = "zira"

        def score(v) -> int:
            name = (getattr(v, "name", "") or "").lower()
            vid = (getattr(v, "id", "") or "").lower()
            langs = " ".join(str(x) for x in (getattr(v, "languages", []) or [])).lower()
            s = 0
            if hint and hint in name:
                s += 100
            if "en-gb" in vid or "en_gb" in vid or "en-gb" in langs or "uk" in name:
                s += 40
            if any(m in name for m in ("george", "ryan", "david", "mark", "male")):
                s += 20
            if "english" in name or "en" in vid:
                s += 5
            return s

        if voices:
            best = max(voices, key=score)
            eng.setProperty("voice", best.id)
            self.log(f"Offline voice: {getattr(best, 'name', best.id)}", "dim")

    def _safe_remove(self, path: str) -> None:
        for _ in range(3):
            try:
                if os.path.exists(path):
                    os.remove(path)
                return
            except OSError:
                time.sleep(0.05)


# ══════════════════════════════════════════════════════════════════
#  Speech recognition
# ══════════════════════════════════════════════════════════════════

def stt_available(options=None) -> bool:
    try:
        if (options or {}).get("engine") == "whisper":
            import importlib.util
            return importlib.util.find_spec("faster_whisper") is not None
        import speech_recognition  # noqa: F401
        return True
    except Exception:
        return False


_whisper_lock = threading.Lock()
_whisper_model = None
_whisper_key = None


_gpu_unusable = False      # set once the GPU libraries turn out to be missing; CPU from then on


def whisper_device(options=None) -> str:
    """The device recognition will really run on ("cpu" or "cuda")."""
    wanted = str((options or {}).get("whisper_device", "cpu") or "cpu").lower()
    return "cpu" if _gpu_unusable or wanted not in ("cuda", "gpu") else "cuda"


_gpu_paths_added = False


def _add_gpu_libraries() -> None:
    """NVIDIA's pip packages (nvidia-cublas-cu12, nvidia-cudnn-cu12) put their DLLs in
    site-packages\\nvidia\\*\\bin, where Windows does not look. Make them findable, once."""
    global _gpu_paths_added
    if _gpu_paths_added or os.name != "nt":
        return
    _gpu_paths_added = True
    import glob
    import site
    roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    for folder in sorted({d for root in roots for d in glob.glob(os.path.join(root, "nvidia", "*", "bin"))}):
        try:
            os.add_dll_directory(folder)
        except OSError:
            continue
        os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")


def load_whisper(options=None, local_only=True):
    """Use CPU int8 by default, sharing one model between wake and voice capture.
    speech.whisper_device "cuda" runs on the NVIDIA GPU when its CUDA libraries are installed."""
    global _whisper_model, _whisper_key
    from faster_whisper import WhisperModel
    options = options or {}
    device = whisper_device(options)
    key = (options.get("whisper_model", "base"), device)
    if _whisper_model is None or _whisper_key != key:
        if device == "cuda":
            _add_gpu_libraries()
        _whisper_model = WhisperModel(key[0], device=device, compute_type="int8" if device == "cpu" else "int8_float16",
                                      cpu_threads=4, local_files_only=local_only)
        _whisper_key = key
    return _whisper_model


def _gpu_problem(error: Exception) -> bool:
    text = str(error).lower()
    return any(k in text for k in ("cublas", "cudnn", "cuda", "cudart", "gpu", "out of memory"))


def transcribe(audio: np.ndarray, sample_rate: int, language: str = "en-IN", options=None) -> Optional[str]:
    """float32 mono → text; offline Whisper never silently calls a cloud service."""
    target = 16000
    if sample_rate != target:
        try:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(target, sample_rate)
            audio = resample_poly(audio, target // g, sample_rate // g)
            sample_rate = target
        except Exception:
            if (options or {}).get("engine") == "whisper":
                raise RuntimeError("Could not resample audio for offline recognition.")
    import ultron_policy
    if (options or {}).get("engine") != "whisper":
        ultron_policy.require_network("stt")   # Google recognition is an online service
    if (options or {}).get("engine") == "whisper":
        global _gpu_unusable
        try:
            return _whisper_transcribe(audio, language, options)
        except Exception as e:
            if whisper_device(options) == "cpu" or not _gpu_problem(e):
                raise RuntimeError(f"Offline recognition failed: {e}. Download the Whisper model first or select Google in Systems.") from e
            # The GPU path needs NVIDIA's cuBLAS and cuDNN libraries. Without them, say so once
            # and recognise on the CPU for the rest of this session instead of failing every time.
            _gpu_unusable = True
            print(f"Speech recognition on the GPU is unavailable ({str(e)[:120]}). Using the CPU.")
        try:
            return _whisper_transcribe(audio, language, options)
        except Exception as e:
            raise RuntimeError(f"Offline recognition failed: {e}. Download the Whisper model first or select Google in Systems.") from e
    import speech_recognition as sr
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    data = sr.AudioData(pcm, sample_rate, 2)
    rec = sr.Recognizer()
    rec.operation_timeout = 12
    try:
        return rec.recognize_google(data, language=language)
    except sr.UnknownValueError:
        return None
    except sr.RequestError as e:
        raise RuntimeError(f"Speech service unreachable: {e}") from e


def _whisper_transcribe(audio, language, options) -> Optional[str]:
    """One offline recognition pass on the selected device. Raises on failure."""
    with _whisper_lock:
        model = load_whisper(options)
        # Indian English speakers also dictate Hindi and mixed commands.
        # Leave persisted settings and English-only models unchanged.
        bilingual = (language.lower() == "en-in" and
                     getattr(getattr(model, "model", None), "is_multilingual", False) is True)
        samples = np.asarray(audio, dtype=np.float32).ravel()
        decode = dict(
            # speech.beam_size: measured on this PC, 5 and 1 take the same time (the fixed cost is
        # Whisper's 30-second encoder pass), so the more accurate 5 stays the default.
            beam_size=max(1, min(10, int(options.get("beam_size", 5) or 5))),
            hotwords=", ".join(filter(None, [str(options.get("wake_word") or "ultron"),
                                            str(options.get("hotwords", ""))])),
            condition_on_previous_text=False, vad_filter=True,
            vad_parameters={"min_speech_duration_ms": 100, "speech_pad_ms": 300},
        )
        segments, info = model.transcribe(samples, language=None if bilingual else language.split("-")[0], **decode)
        if bilingual and info.language not in ("en", "hi"):
            segments, _ = model.transcribe(samples, language="en", **decode)
        # Drop segments Whisper itself rates as non-speech or low-confidence;
        # on background noise it otherwise invents words (often the hotwords).
        def confident(seg):
            scores = [getattr(seg, k, None) for k in ("no_speech_prob", "avg_logprob", "compression_ratio")]
            if not all(isinstance(v, (int, float)) for v in scores):
                return True
            return scores[0] < 0.6 and scores[1] > -1.0 and scores[2] < 2.4
        kept = [s.text.strip() for s in segments if confident(s)]
        return " ".join(kept).strip() or None
