"""
Jarvis hand gestures — webcam + MediaPipe Hand Landmarker (Tasks API).

MediaPipe ≥ 0.10.30 removed the old `mp.solutions.hands` API, so this uses
the current Tasks API. The 7.8 MB model `hand_landmarker.task` is downloaded
to ./models/ on first use.

Orb control (ULTRON UI): pinch thumb+index and move = spin the orb,
pinch with both hands and spread / close = zoom. Pinching never fires a command.

Recognised gestures (hold ~0.6 s to fire):

    ☝  one          index finger up
    ✌  two          index + middle
    🤟 three        index + middle + ring
    ✋ palm         all five open
    ✊ fist         all closed
    👍 thumbs_up    only thumb, pointing up
    👎 thumbs_down  only thumb, pointing down
    🤘 rock         index + pinky

Air-mouse mode (toggle with 🤘): the index fingertip moves the cursor,
pinching thumb + index clicks, pinching thumb + middle right-clicks.
"""

from __future__ import annotations

import math
import os
import platform
import threading
import time
import urllib.request
from typing import Callable, Optional

import numpy as np

from ultron_pointer import mouse

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "hand_landmarker.task")

GESTURE_ICONS = {
    "one": "☝", "two": "✌", "three": "🤟", "palm": "✋", "fist": "✊",
    "thumbs_up": "👍", "thumbs_down": "👎", "rock": "🤘", "none": "·",
}

# 21-point hand topology (same as HandLandmarksConnections.HAND_CONNECTIONS)
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def ensure_model(log: Callable[[str, str], None] = lambda m, t="dim": None) -> str:
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        return MODEL_PATH
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    log("⬇️  Downloading hand model (7.8 MB, first run only)…", "orange")
    tmp = MODEL_PATH + ".part"
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, MODEL_PATH)
    log("✅ Hand model ready", "green")
    return MODEL_PATH


# ══════════════════════════════════════════════════════════════════
#  Geometry → gesture
# ══════════════════════════════════════════════════════════════════

def _d(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def fingers_up(lm: list[tuple[float, float]]) -> list[bool]:
    """[thumb, index, middle, ring, pinky] — rotation-tolerant."""
    wrist = lm[0]
    up = []
    # thumb: tip far from the pinky base compared with the thumb's own MCP
    up.append(_d(lm[4], lm[17]) > _d(lm[2], lm[17]) * 1.25
              and _d(lm[4], lm[5]) > _d(lm[0], lm[5]) * 0.35)
    # other fingers: tip further from wrist than the PIP joint
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        up.append(_d(lm[tip], wrist) > _d(lm[pip], wrist) * 1.12)
    return up


def classify(lm: list[tuple[float, float]]) -> str:
    t, i, m, r, p = fingers_up(lm)
    hand = _d(lm[0], lm[9]) or 1e-6
    if not any((i, m, r, p)):
        if t:
            dy = (lm[4][1] - lm[2][1]) / hand
            if dy < -0.45:
                return "thumbs_up"
            if dy > 0.45:
                return "thumbs_down"
        return "fist"
    if i and m and r and p:
        return "palm" if t else "four"
    if i and not m and not r and p:
        return "rock"
    if i and m and r and not p:
        return "three"
    if i and m and not r and not p:
        return "two"
    if i and not m and not r and not p:
        return "one"
    return "none"


# ══════════════════════════════════════════════════════════════════
#  Worker thread
# ══════════════════════════════════════════════════════════════════

class GestureThread(threading.Thread):
    def __init__(self, config, *,
                 on_frame: Callable[[np.ndarray], None],
                 on_gesture: Callable[[str], None],
                 on_live: Callable[[str], None],
                 log: Callable[[str, str], None],
                 on_orb: Optional[Callable[..., None]] = None):
        super().__init__(daemon=True, name="Gestures")
        self.cfg = config
        self.on_frame = on_frame
        self.on_gesture = on_gesture
        self.on_live = on_live
        self.log = log
        self.on_orb = on_orb
        self._stop_evt = threading.Event()
        # orb pinch control (ported from ultron-by-sagar-builds handTracker.ts)
        self._pinch: dict = {}
        self._orb_mode = "idle"
        self._prev_grab = None
        self._prev_zoom = None
        self.mouse_mode = False
        self.paused = False
        # gesture debounce state
        self._cand = "none"
        self._cand_since = 0.0
        self._last_fire = 0.0
        self._fired = "none"
        # mouse state
        self._mx = self._my = None
        self._click_down = False
        self._rclick_down = False
        self._screen = None

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions
        except Exception as e:
            self.log(f"Gestures need: pip install opencv-python mediapipe  ({e})", "red")
            return
        try:
            model = ensure_model(self.log)
        except Exception as e:
            self.log(f"Could not download hand model: {e}", "red")
            return

        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        idx = int(self.cfg.get("gestures", "camera_index", 0))
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            self.log(f"❌ Camera {idx} not available", "red")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.log("🖐️  Gesture camera online", "green")

        t0 = time.monotonic()
        last_ts = -1
        try:
            with vision.HandLandmarker.create_from_options(opts) as lmk:
                while not self._stop_evt.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        time.sleep(0.02)
                        continue
                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    ts = int((time.monotonic() - t0) * 1000)
                    if ts <= last_ts:
                        ts = last_ts + 1
                    last_ts = ts
                    res = lmk.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                    gesture = "none"
                    hands = [[(p.x, p.y) for p in h] for h in (res.hand_landmarks or [])]
                    labels = []
                    for i in range(len(hands)):
                        try:
                            labels.append(res.handedness[i][0].category_name)
                        except Exception:
                            labels.append(str(i))
                    pinching = self._orb_control(hands, labels) if not self.mouse_mode else set()
                    if hands:
                        pts = hands[0]
                        gesture = "pinch" if labels[0] in pinching else classify(pts)
                        for h in hands:
                            self._draw(cv2, rgb, h, gesture)
                        if self.mouse_mode and not self.paused:
                            self._mouse(pts)
                    self._debounce(gesture)
                    self.on_live(gesture)
                    self.on_frame(rgb)
        except Exception as e:
            self.log(f"Gesture engine stopped: {e}", "red")
        finally:
            cap.release()
            self.log("🖐️  Gesture camera off", "dim")

    # ── helpers ──────────────────────────────────────────────────
    def _debounce(self, g: str) -> None:
        now = time.time()
        hold = float(self.cfg.get("gestures", "hold_seconds", 0.6))
        cool = float(self.cfg.get("gestures", "cooldown", 1.8))
        if g != self._cand:
            self._cand, self._cand_since = g, now
            if g == "none":
                self._fired = "none"
            return
        if g in ("none", "four", "pinch") or self.paused:
            return
        if self.mouse_mode and g != "rock":
            return
        if g == self._fired:          # must release before repeating
            return
        if now - self._cand_since >= hold and now - self._last_fire >= cool:
            self._last_fire = now
            self._fired = g
            self.on_gesture(g)

    PINCH_ON, PINCH_OFF, ROTATE_SPEED, SMOOTHING = 0.32, 0.45, 5.0, 0.4

    def _orb_control(self, hands, labels) -> set:
        """Pinch one hand + move = spin the orb; pinch both hands + spread = zoom."""
        grabs, pinching, seen = [], set(), set()
        for pts, label in zip(hands, labels):
            seen.add(label)
            scale = _d(pts[0], pts[9])
            if scale < 1e-6:
                continue
            ratio = _d(pts[4], pts[8]) / scale
            raw = ((pts[4][0] + pts[8][0]) / 2, (pts[4][1] + pts[8][1]) / 2)
            st = self._pinch.setdefault(label, {"on": False, "grab": raw})
            if st["on"] and ratio > self.PINCH_OFF:
                st["on"] = False
            elif not st["on"] and ratio < self.PINCH_ON:
                st["on"] = True
            g = st["grab"]
            st["grab"] = (g[0] + (raw[0] - g[0]) * self.SMOOTHING,
                          g[1] + (raw[1] - g[1]) * self.SMOOTHING)
            if st["on"]:
                grabs.append(st["grab"])
                pinching.add(label)
        for k in list(self._pinch):
            if k not in seen:
                del self._pinch[k]
        mode = "zoom" if len(grabs) >= 2 else "spin" if grabs else "idle"
        if mode != self._orb_mode:
            self._prev_grab = self._prev_zoom = None
            self._orb_mode = mode
        if self.on_orb is None:
            return pinching
        if mode == "spin":
            g = grabs[0]
            if self._prev_grab:
                dx, dy = g[0] - self._prev_grab[0], g[1] - self._prev_grab[1]
                if abs(dx) > 1e-4 or abs(dy) > 1e-4:
                    self.on_orb(rotate=(dx * self.ROTATE_SPEED, dy * self.ROTATE_SPEED))
            self._prev_grab = g
        elif mode == "zoom":
            d = math.hypot(grabs[0][0] - grabs[1][0], grabs[0][1] - grabs[1][1])
            if self._prev_zoom and d > 1e-4:
                self.on_orb(zoom=min(1.18, max(0.85, self._prev_zoom / d)))
            self._prev_zoom = d
        return pinching

    def _draw(self, cv2, img, pts, gesture) -> None:
        h, w = img.shape[:2]
        P = [(int(x * w), int(y * h)) for x, y in pts]
        for a, b in HAND_EDGES:
            cv2.line(img, P[a], P[b], (255, 170, 48), 2, cv2.LINE_AA)
        for i, p in enumerate(P):
            cv2.circle(img, p, 5 if i in (4, 8, 12, 16, 20) else 3,
                       (255, 220, 120) if i in (4, 8, 12, 16, 20) else (255, 240, 220),
                       -1, cv2.LINE_AA)
        if self.mouse_mode:
            m = 0.18
            cv2.rectangle(img, (int(m * w), int(m * h)), (int((1 - m) * w), int((1 - m) * h)),
                          (255, 140, 0), 1)

    def _mouse(self, pts) -> None:
        try:
            import pyautogui
        except Exception:
            self.log("Air-mouse needs: pip install pyautogui", "red")
            self.mouse_mode = False
            return
        if self._screen is None:
            self._screen = pyautogui.size()
        sw, sh = self._screen
        m = 0.18
        x = min(max((pts[8][0] - m) / (1 - 2 * m), 0), 1) * sw
        y = min(max((pts[8][1] - m) / (1 - 2 * m), 0), 1) * sh
        a = float(self.cfg.get("gestures", "mouse_smoothing", 0.35))
        if self._mx is None:
            self._mx, self._my = x, y
        self._mx += (x - self._mx) * (1 - a)
        self._my += (y - self._my) * (1 - a)
        try:
            point = min(self._mx, sw - 2), min(self._my, sh - 2)
            mouse.move_to(*point)
            hand = _d(pts[0], pts[9]) or 1e-6
            pinch = _d(pts[4], pts[8]) / hand
            rpinch = _d(pts[4], pts[12]) / hand
            if pinch < 0.28 and not self._click_down:
                self._click_down = True
                mouse.click(*point)
            elif pinch > 0.40:
                self._click_down = False
            if rpinch < 0.28 and not self._rclick_down and pinch > 0.40:
                self._rclick_down = True
                mouse.click(*point, button="right")
            elif rpinch > 0.40:
                self._rclick_down = False
        except Exception:
            pass
