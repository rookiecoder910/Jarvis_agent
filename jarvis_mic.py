"""
MicHub — one shared microphone stream for the whole app.

Push-to-talk voice commands, the wake-word listener and the level meter
all need the microphone at the same time. Opening several PortAudio streams
on one device is unreliable on Windows, so a single thread owns the stream
and fans every 25 ms chunk out to subscriber queues.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from typing import Callable, Optional

import numpy as np


class HighPass:
    """Streaming 100 Hz high-pass. Removes hum/rumble, which on quiet headset
    mics is most of the background energy and defeats level-based detection."""

    def __init__(self, sample_rate: int, cutoff: float = 100.0):
        try:
            from scipy.signal import butter, sosfilt, sosfilt_zi
            self._sos = butter(2, cutoff, "highpass", fs=sample_rate, output="sos")
            self._zi = sosfilt_zi(self._sos) * 0.0
            self._run = sosfilt
        except Exception:
            self._sos = None

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        if self._sos is None:
            return audio
        flat, self._zi = self._run(self._sos, audio.ravel(), zi=self._zi)
        return flat.astype(np.float32).reshape(audio.shape)


PORTAUDIO_LOCK = threading.Lock()   # device re-enumeration must not overlap a device query


class MicHub(threading.Thread):
    """Owns the microphone. If the device disappears after it was working (headset
    switched off, USB mic unplugged, Bluetooth dropout) the hub keeps its subscribers
    and reopens the stream with a growing delay, so the wake word and push-to-talk
    resume by themselves once a microphone is back."""

    RETRY_FIRST, RETRY_MAX = 1.0, 8.0
    SAME_DEVICE_TRIES = 3        # then fall back to the Windows default microphone

    def __init__(self, sample_rate: int, chunk: int,
                 on_error: Optional[Callable[[str], None]] = None,
                 device=None,
                 on_status: Optional[Callable[[str, str], None]] = None,
                 reconnect: bool = True):
        super().__init__(daemon=True, name="MicHub")
        self.sr = sample_rate
        self.chunk = chunk
        self.device = device
        self.on_error = on_error
        self.on_status = on_status      # ("lost" | "live", detail), only after the first start
        self.reconnect = reconnect
        self.device_name = ""           # name of the device in use, once known
        self.lost = threading.Event()   # set while the microphone is gone and being retried
        self.reconnects = 0
        self._subs: list[queue.Queue] = []
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self.started_ok = threading.Event()
        self.level = 0.0  # latest RMS, read by the GUI meter
        self._levels = deque(maxlen=max(1, int(5 * sample_rate / chunk)))

    @property
    def noise_floor(self):
        with self._lock:
            values = list(self._levels)
        # Headsets with a noise gate send stretches of digital silence; ignore those,
        # or the floor collapses to zero and ordinary hiss looks like speech.
        live = [v for v in values if v > 1e-4]
        if len(live) >= 20:
            return float(np.percentile(live, 20))
        return float(np.percentile(values, 20)) if values else 0.0005

    # ── subscriptions ────────────────────────────────────────────
    def subscribe(self, maxsize: int = 400) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=maxsize)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def stop(self) -> None:
        self._stop_evt.set()

    @property
    def stopped(self) -> bool:
        return self._stop_evt.is_set()

    # ── device handling (overridden in tests) ────────────────────
    def _backend(self):
        import sounddevice as sd
        return sd

    def _open(self, sd, device):
        return sd.InputStream(samplerate=self.sr, channels=1, dtype="float32",
                              blocksize=self.chunk, device=device)

    def _name_of(self, sd, device) -> str:
        try:
            with PORTAUDIO_LOCK:
                info = sd.query_devices(device, "input") if device is None else sd.query_devices(device)
            return str(info.get("name", ""))
        except Exception:
            return ""

    def _rescan(self, sd) -> None:
        """PortAudio lists devices once, at start-up. Re-initialise it so a headset
        that reconnected (often under a new index) can be found again."""
        try:
            with PORTAUDIO_LOCK:
                sd._terminate()
                sd._initialize()
        except Exception:
            pass

    def _find(self, sd, name: str):
        """Index of the input device with this name, or None if it is not present."""
        if not name:
            return None
        try:
            with PORTAUDIO_LOCK:
                devices = list(sd.query_devices())
            for index, info in enumerate(devices):
                if info.get("max_input_channels", 0) > 0 and str(info.get("name", "")) == name:
                    return index
        except Exception:
            pass
        return None

    def _tell(self, state: str, detail: str = "") -> None:
        if self.on_status:
            try:
                self.on_status(state, detail)
            except Exception:
                pass

    # ── capture loop ─────────────────────────────────────────────
    def _pump(self, stream) -> None:
        clean = HighPass(self.sr)
        while not self._stop_evt.is_set():
            audio, overflowed = stream.read(self.chunk)
            if overflowed:
                continue
            audio = clean(audio)
            self.level = float(np.sqrt(np.mean(audio ** 2)))
            with self._lock:
                self._levels.append(self.level)
                subs = list(self._subs)
            for q in subs:
                try:
                    q.put_nowait(audio.copy())
                except queue.Full:
                    try:
                        q.get_nowait()
                        q.put_nowait(audio.copy())
                    except (queue.Empty, queue.Full):
                        pass

    def run(self) -> None:
        try:
            sd = self._backend()
        except Exception as e:  # pragma: no cover - import guard
            if self.on_error:
                self.on_error(f"sounddevice not available: {e}")
            self._stop_evt.set()
            return
        device, wanted, delay, failures = self.device, "", self.RETRY_FIRST, 0
        try:
            while not self._stop_evt.is_set():
                try:
                    with self._open(sd, device) as stream:
                        self.device_name = self._name_of(sd, device) or self.device_name
                        if not wanted:
                            wanted = self.device_name      # the microphone the user chose
                        delay, failures = self.RETRY_FIRST, 0
                        if self.lost.is_set():
                            self.lost.clear()
                            self.reconnects += 1
                            self._tell("live", self.device_name)
                        self.started_ok.set()
                        self._pump(stream)
                except Exception as e:
                    if self._stop_evt.is_set():
                        break
                    if not self.started_ok.is_set() or not self.reconnect:
                        # Never worked (wrong device, privacy setting): report, do not loop.
                        if self.on_error:
                            self.on_error(f"Microphone error: {e}")
                        break
                    self.level = 0.0
                    if not self.lost.is_set():
                        self.lost.set()
                        self._tell("lost", str(e))
                    failures += 1
                    if self._stop_evt.wait(delay):
                        break
                    delay = min(delay * 2, self.RETRY_MAX)
                    self._rescan(sd)
                    found = self._find(sd, wanted)
                    if found is not None:
                        device = found                      # same microphone, possibly a new index
                    elif failures >= self.SAME_DEVICE_TRIES:
                        device = None                       # it is not coming back soon: Windows default
        finally:
            self._stop_evt.set()


def record_utterance(hub: MicHub, *, start_timeout: float = 6.0,
                     silence_seconds: float = 0.9, max_seconds: float = 12.0,
                     cancel: Optional[threading.Event] = None,
                     on_level: Optional[Callable[[float], None]] = None,
                     min_rms: float = 0.0015, noise_multiplier: float = 4.0
                     ) -> Optional[np.ndarray]:
    """
    Energy-VAD recording from the shared mic. Returns float32 mono audio at
    hub.sr, or None if nobody spoke before start_timeout.

    Speech must stay above the start level for ~75 ms, so single noisy chunks
    do not start a recording, and the end is judged on a 250 ms average, so
    ordinary background fluctuation still counts as silence.
    """
    q = hub.subscribe(maxsize=2000)
    try:
        chunk_s = hub.chunk / hub.sr
        # Use the hub's quiet history: calibrating here discarded immediate speech.
        floor = getattr(hub, "noise_floor", 0.0005)
        start_thr = max(floor * max(noise_multiplier, 3.0), min_rms)
        end_thr = max(floor * 2.0, start_thr * 0.45)

        pre_roll: list[np.ndarray] = []
        pre_max = int(0.4 / chunk_s)
        frames: list[np.ndarray] = []
        onset: deque = deque(maxlen=max(3, int(0.15 / chunk_s)))
        smooth: deque = deque(maxlen=max(4, int(0.25 / chunk_s)))
        speaking = False
        silent_for = 0.0
        peak = 0.0
        last_voice = 0
        t_start = time.monotonic()
        while True:
            if hub.stopped or (cancel is not None and cancel.is_set()):
                return None
            try:
                a = q.get(timeout=0.5)
            except queue.Empty:
                if hub.stopped or time.monotonic() - t_start > start_timeout + max_seconds:
                    return None
                continue
            rms = float(np.sqrt(np.mean(a ** 2)))
            if on_level:
                on_level(rms)
            if not speaking:
                pre_roll.append(a)
                if len(pre_roll) > pre_max:
                    pre_roll.pop(0)
                onset.append(rms > start_thr)
                if sum(onset) >= 3 or rms > start_thr * 4:
                    speaking = True
                    frames.extend(pre_roll)
                    last_voice = len(frames)
                    smooth.extend([rms] * smooth.maxlen)
                elif time.monotonic() - t_start > start_timeout:
                    return None
                continue
            frames.append(a)
            smooth.append(rms)
            level = sum(smooth) / len(smooth)
            peak = max(peak, level)
            # Relative to the loudest part of this utterance, so an underestimated
            # noise floor cannot keep the recording open until max_seconds.
            quiet = max(end_thr, peak * 0.12)
            if level >= quiet and rms >= quiet:
                last_voice = len(frames)        # a lone spike in a quiet stretch does not count
            silent_for = (len(frames) - last_voice) * chunk_s if level < quiet else 0.0
            dur = len(frames) * chunk_s
            if silent_for >= silence_seconds or dur >= max_seconds or time.monotonic() - t_start > start_timeout + max_seconds:
                break
        if len(frames) * chunk_s < 0.35:
            return None
        return np.concatenate(frames).ravel().astype(np.float32)
    finally:
        hub.unsubscribe(q)
