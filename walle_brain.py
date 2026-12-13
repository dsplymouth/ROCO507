"""Single-script PC brain & BnL Web Control Deck for the Wall-E Prototype (ROCO507).

Runs decoupled real-time loops on your Windows laptop (RTX 5080 + Ollama):
  1. Dual 30 FPS Webcam Threads (Microsoft LifeCam Cinema MJPG or synthetic fallback)
  2. Real-time YuNet Neural Face + Motion + Stereo Proximity Tracker
  3. Local Ollama VLM Thread (structured JSON perception + session memory + CSV log)
  4. Wall-E Audio Thread (9-clip procedural soundboard + SAPI5/Voicebox FX + 50 Hz FFT envelope)
  5. 50 Hz Servo Animator (one-sided physical limits + speech sync + ESP32 serial stream)
  6. Embedded BnL Web Control Deck (MJPEG live eyes + 25 Hz SSE + SVG Wall-E + VAD mic + Servo Studio)
"""

from __future__ import annotations

import argparse
import base64
import csv
import ctypes
import io
import json
import math
import queue
import random
import re
import sys
import tempfile
import textwrap
import threading
import time
import wave
import webbrowser
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np
import requests

if sys.platform == "win32":
    import winsound
else:  # pragma: no cover
    winsound = None

# ==============================================================================
# 1. CONFIGURATION & PHYSICAL SERVO KINEMATICS
# ==============================================================================

BASE_DIR = Path(__file__).resolve().parent
SOUNDS_DIR = BASE_DIR / "sounds"
MODELS_DIR = BASE_DIR / "models"
YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
METRICS_CSV = BASE_DIR / "session_metrics.csv"
CALIBRATION_FILE = BASE_DIR / "servo_calibration.json"

LEFT_CAM = 0
RIGHT_CAM = 1
CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FPS = 30
USE_MJPG = True
USE_DSHOW = True

OLLAMA_URL = "http://localhost:11434"
VLM_MODEL = "qwen2.5vl:7b"  # Or "qwen2.5vl:3b" for ultra-low latency
VLM_TIMEOUT = 20.0
VLM_MIN_INTERVAL = 3.5
VLM_MAX_PERIODIC = 25.0
MOTION_THRESHOLD = 11.0
FLASH_BRIGHTNESS = 235.0
FLASH_DELTA = 35.0
FLASH_COOLDOWN = 15.0
SAME_TOPIC_COOLDOWN = 30.0

VOICEBOX_URL = "http://127.0.0.1:17493"
USE_VOICEBOX_TTS = False  # Option #4 (SAPI5 + Wall-E FX) is default; use --voicebox-tts for neural TTS
VOICEBOX_MODEL = "chatterbox_turbo"
VOICEBOX_TIMEOUT = 6.0
VOICEBOX_COLD_TIMEOUT = 25.0
WALLE_VOICE_FX = True
PTT_MAX_SECONDS = 6.0

WEB_PORT = 8765
SERVO_HZ = 50

# Deployed 4-servo configuration (neck pan/tilt will be added later).
# Calibration overrides saved in servo_calibration.json load on startup.
SERVO_CONFIG: dict[str, dict[str, Any]] = {
    # Eyes (viewer perspective): L=CH1 (80..95, neu 95), R=CH0 (90..100, neu 90)
    "eye_left":   {"min": 80.0, "neutral": 95.0, "max": 95.0,  "invert": False},
    "eye_right":  {"min": 90.0, "neutral": 90.0, "max": 100.0, "invert": True},
    # Eyebrows (viewer perspective): BL=CH3 (80..90, neu 90), BR=CH2 (90..100, neu 90)
    "brow_left":  {"min": 80.0, "neutral": 90.0, "max": 90.0,  "invert": True},
    "brow_right": {"min": 90.0, "neutral": 90.0, "max": 100.0, "invert": False},
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def pose_to_servo_deg(ch: str, norm: float, config: dict[str, dict[str, Any]] | None = None) -> float:
    """Map normalized pose [-1.0 (down/droop) .. 0.0 (neutral) .. +1.0 (up/raised)] to servo degrees."""
    cfg = (config or SERVO_CONFIG)[ch]
    lo, neu, hi = float(cfg["min"]), float(cfg["neutral"]), float(cfg["max"])
    mag = abs(_clamp(norm, -1.0, 1.0))
    if abs(hi - neu) < 1e-6 and (neu - lo) > 1e-6:
        return _clamp(neu - mag * (neu - lo), lo, hi)
    if abs(neu - lo) < 1e-6 and (hi - neu) > 1e-6:
        return _clamp(neu + mag * (hi - neu), lo, hi)
    signed = -_clamp(norm, -1.0, 1.0) if cfg.get("invert", False) else _clamp(norm, -1.0, 1.0)
    deg = neu + signed * (hi - neu) if signed >= 0.0 else neu + signed * (neu - lo)
    return _clamp(deg, lo, hi)


def servo_deg_to_visual_deg(ch: str, servo_deg: float, config: dict[str, dict[str, Any]] | None = None) -> float:
    """Convert raw servo degrees to true mechanical deflection (+ = raised/up, - = drooped/down)."""
    cfg = (config or SERVO_CONFIG)[ch]
    lo, neu, hi = float(cfg["min"]), float(cfg["neutral"]), float(cfg["max"])
    delta = float(servo_deg) - neu
    if (abs(hi - neu) < 1e-6 and (neu - lo) > 1e-6) or (abs(neu - lo) < 1e-6 and (hi - neu) > 1e-6):
        return -abs(delta) if ch.startswith("eye_") else abs(delta)
    return -delta if cfg.get("invert", False) else delta


# Emotion keyframe sequences in normalized [-1.0 .. +1.0] space so changing SERVO_CONFIG
# automatically scales every animation safely to your deployed servo range.
EMOTION_PRESETS: dict[str, list[tuple[dict[str, float], float, float]]] = {
    "neutral": [
        ({"eye_left": 0.00, "eye_right": 0.00, "brow_left": 0.00, "brow_right": 0.00}, 0.45, 0.10),
    ],
    "curious": [
        ({"eye_left": -0.55, "eye_right": -0.05, "brow_left": 0.80, "brow_right": 0.10}, 0.35, 0.65),
        ({"eye_left": -0.30, "eye_right": 0.00,  "brow_left": 0.45, "brow_right": 0.05}, 0.45, 0.20),
    ],
    "shocked": [
        ({"eye_left": 0.00,  "eye_right": 0.00,  "brow_left": 1.00, "brow_right": 1.00}, 0.16, 0.45),
        ({"eye_left": -0.15, "eye_right": -0.15, "brow_left": 0.55, "brow_right": 0.55}, 0.35, 0.20),
    ],
    "sad": [
        ({"eye_left": -0.90, "eye_right": -0.90, "brow_left": 0.00, "brow_right": 0.00}, 0.55, 0.85),
        ({"eye_left": -0.60, "eye_right": -0.60, "brow_left": 0.00, "brow_right": 0.00}, 0.55, 0.15),
    ],
    "happy": [
        ({"eye_left": -0.18, "eye_right": -0.18, "brow_left": 0.75, "brow_right": 0.75}, 0.22, 0.12),
        ({"eye_left": 0.00,  "eye_right": 0.00,  "brow_left": 0.15, "brow_right": 0.15}, 0.22, 0.10),
        ({"eye_left": -0.12, "eye_right": -0.12, "brow_left": 0.80, "brow_right": 0.80}, 0.22, 0.35),
    ],
    "confused": [
        ({"eye_left": -0.65, "eye_right": 0.00,  "brow_left": 0.10, "brow_right": 0.80}, 0.32, 0.35),
        ({"eye_left": 0.00,  "eye_right": -0.65, "brow_left": 0.80, "brow_right": 0.10}, 0.38, 0.45),
    ],
    "excited": [
        ({"eye_left": -0.25, "eye_right": -0.25, "brow_left": 0.95, "brow_right": 0.95}, 0.18, 0.12),
        ({"eye_left": 0.00,  "eye_right": 0.00,  "brow_left": 0.45, "brow_right": 0.45}, 0.20, 0.15),
        ({"eye_left": -0.20, "eye_right": -0.20, "brow_left": 1.00, "brow_right": 1.00}, 0.24, 0.30),
    ],
}

VALID_EMOTIONS = tuple(EMOTION_PRESETS.keys())
VALID_SOUNDS = ("ooh", "whoa", "happy_chirp", "sad_whir", "curious_beep", "confused_trill", "none")
SOUNDBOARD_CLIPS = ("eva_call", "ta_da", "ooh", "whoa", "happy_chirp", "sad_whir", "curious_beep", "confused_trill", "startup_chime")
VALID_GAZES = ("left", "center", "right", "up", "down")
# Subtle normalized eye/brow bias per gaze hint (strictly one-sided: eyes <= 0, brows >= 0)
GAZE_BIAS: dict[str, dict[str, float]] = {
    "left":   {"eye_left": -0.18, "eye_right": 0.00,  "brow_left": 0.18, "brow_right": 0.00},
    "right":  {"eye_left": 0.00,  "eye_right": -0.18, "brow_left": 0.00, "brow_right": 0.18},
    "up":     {"eye_left": 0.00,  "eye_right": 0.00,  "brow_left": 0.25, "brow_right": 0.25},
    "down":   {"eye_left": -0.22, "eye_right": -0.22, "brow_left": 0.00, "brow_right": 0.00},
    "center": {},
}


# ==============================================================================
# 2. DUAL 30 FPS CAMERA THREADS + --list-cams + REAL-TIME VISUAL TRACKER
# ==============================================================================


class EyeCamera:
    """Dedicated background capture thread for one webcam (drops stale frames)."""

    def __init__(self, index: int, label: str, simulate: bool = False, open_delay: float = 0.0) -> None:
        self.index = index
        self.label = label
        self.simulate = simulate
        self._open_delay = max(0.0, float(open_delay))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None
        self._connected = False
        self._times: deque[float] = deque(maxlen=30)
        self._phase = 0.0 if "LEFT" in label.upper() else 0.35

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name=f"Cam-{self.label}", daemon=True)
        self._thread.start()

    def _open_cap(self) -> cv2.VideoCapture | None:
        # Use DirectShow only on Windows; CAP_MSMF/CAP_ANY can hang 60-90s on bad/busy indices
        backends = [cv2.CAP_DSHOW] if USE_DSHOW else [cv2.CAP_ANY]
        resolutions = [(CAM_WIDTH, CAM_HEIGHT), (320, 240)]
        for backend in backends:
            for width, height in resolutions:
                if self._stop.is_set():
                    return None
                cap = cv2.VideoCapture(self.index, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                # Set MJPG before size/FPS so two LifeCams don't saturate one USB 2.0 hub
                if USE_MJPG:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
                cap.set(cv2.CAP_PROP_FPS, float(CAM_FPS))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
                # Warm up cold LifeCam Cinema sensors with up to 6 reads
                for _ in range(6):
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        with self._lock:
                            self._frame = frame
                        return cap
                    time.sleep(0.02)
                cap.release()
        return None

    def _loop(self) -> None:
        if not self.simulate:
            if self._open_delay > 0.0 and self._stop.wait(self._open_delay):
                return
            cap = self._open_cap()
            with self._lock:
                self._cap = cap
                self._connected = cap is not None and cap.isOpened()
                connected = self._connected
            if connected:
                print(f"[Cameras] {self.label} (index {self.index}) ready", flush=True)
            else:
                print(
                    f"[Cameras] {self.label} (index {self.index}) unavailable on DirectShow -> SIM preview (run --list-cams)",
                    flush=True,
                )

        interval = 1.0 / max(1, CAM_FPS)
        while not self._stop.is_set():
            if self._connected and self._cap is not None:
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    with self._lock:
                        self._frame = frame
                        self._times.append(time.perf_counter())
                    continue
                self._connected = False
                self._cap.release()
                self._cap = None

            t0 = time.perf_counter()
            frame = self._synthetic_frame(t0)
            with self._lock:
                self._frame = frame
                self._times.append(t0)
            self._stop.wait(max(0.001, interval - (time.perf_counter() - t0)))

    def _synthetic_frame(self, t: float) -> np.ndarray:
        frame = np.full((CAM_HEIGHT, CAM_WIDTH, 3), (24, 29, 36), dtype=np.uint8)
        for x in range(0, CAM_WIDTH, 40):
            cv2.line(frame, (x, 0), (x, CAM_HEIGHT), (34, 41, 50), 1)
        for y in range(0, CAM_HEIGHT, 40):
            cv2.line(frame, (0, y), (CAM_WIDTH, y), (34, 41, 50), 1)
        # Subtle stereo parallax offset between simulated eyes
        parallax = -12 if "LEFT" in self.label.upper() else 12
        cx = int(CAM_WIDTH * 0.5 + parallax + math.sin(t * 0.85) * (CAM_WIDTH * 0.24))
        cy = int(CAM_HEIGHT * 0.50 + math.cos(t * 1.15) * (CAM_HEIGHT * 0.14))
        # Simulated friendly rover target + little glowing plant emblem
        cv2.circle(frame, (cx, cy), 44, (40, 170, 240), -1)
        cv2.circle(frame, (cx, cy), 44, (235, 245, 255), 2)
        cv2.circle(frame, (cx - 14, cy - 10), 7, (25, 30, 38), -1)
        cv2.circle(frame, (cx + 14, cy - 10), 7, (25, 30, 38), -1)
        cv2.ellipse(frame, (cx, cy + 10), (16, 10), 0, 15, 165, (25, 30, 38), 3)
        cv2.putText(frame, "TEST TARGET", (cx - 54, cy + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 230, 250), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{self.label} (SIM)", (16, CAM_HEIGHT - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (130, 195, 255), 1, cv2.LINE_AA)
        return frame

    def get_latest(self) -> tuple[np.ndarray, float, bool]:
        with self._lock:
            frame = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8) if self._frame is None else self._frame.copy()
            fps = 0.0
            if len(self._times) >= 2:
                span = self._times[-1] - self._times[0]
                if span > 0:
                    fps = (len(self._times) - 1) / span
            return frame, fps, self._connected

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self._cap is not None:
            self._cap.release()
            self._cap = None


@dataclass
class TrackResult:
    target_type: str = "none"  # "face" | "motion" | "none"
    bbox: tuple[float, float, float, float] | None = None  # Normalized (x, y, w, h)
    landmarks: list[tuple[float, float]] = field(default_factory=list)  # Normalized keypoints
    face_count: int = 0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    confidence: float = 0.0
    face_appeared: bool = False
    scene_delta: float = 0.0
    proximity: float = 0.0


class VisualTracker:
    """Real-time 30 FPS neural face detector (YuNet ONNX) + MOG2 motion & stereo proximity tracker."""

    INPUT_W = 320
    INPUT_H = 240

    def __init__(self, model_path: Path = YUNET_MODEL_PATH, enable_yunet: bool = True) -> None:
        self._lock = threading.Lock()
        self.model_path = model_path
        self._detector: Any = None
        self.yunet_loaded = False
        if enable_yunet and model_path.exists() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._detector = cv2.FaceDetectorYN.create(
                    str(model_path), "", (self.INPUT_W, self.INPUT_H), 0.58, 0.3, 12
                )
                self.yunet_loaded = True
            except Exception as exc:  # noqa: BLE001
                print(f"[Tracker] YuNet init failed ({exc}) -> using MOG2 motion tracker", flush=True)
                self._detector = None

        self._mog2 = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=32, detectShadows=False)
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._prev_gray_160: np.ndarray | None = None
        self._prev_hist: np.ndarray | None = None

        self._smooth_gx = 0.0
        self._smooth_gy = 0.0
        self._smooth_prox = 0.0
        self._last_face_time = time.monotonic() - 1.5
        self._had_face_recently = False

    def update(self, left_bgr: np.ndarray, right_bgr: np.ndarray | None = None) -> TrackResult:
        with self._lock:
            now = time.monotonic()
            small = cv2.resize(left_bgr, (self.INPUT_W, self.INPUT_H), interpolation=cv2.INTER_AREA)
            gray_160 = cv2.cvtColor(cv2.resize(small, (160, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

            # Robust scene delta: pixel L1 diff + normalized histogram delta
            hist = cv2.calcHist([gray_160], [0], None, [32], [0, 256])
            cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
            scene_delta = 0.0
            if self._prev_gray_160 is not None and self._prev_hist is not None:
                l1_pix = float(np.mean(cv2.absdiff(gray_160, self._prev_gray_160)))
                l1_hist = float(np.sum(np.abs(hist - self._prev_hist))) * 45.0
                scene_delta = 0.72 * l1_pix + 0.28 * l1_hist
            self._prev_gray_160 = gray_160
            self._prev_hist = hist

            target_type = "none"
            bbox: tuple[float, float, float, float] | None = None
            landmarks: list[tuple[float, float]] = []
            face_count = 0
            confidence = 0.0
            raw_gx: float | None = None
            raw_gy: float | None = None
            raw_prox = 0.0

            # 1) Primary: YuNet neural face detection
            if self._detector is not None:
                try:
                    self._detector.setInputSize((self.INPUT_W, self.INPUT_H))
                    _, faces = self._detector.detect(small)
                except Exception:  # noqa: BLE001
                    faces = None
                if faces is not None and len(faces) > 0:
                    valid_faces = [f for f in faces if float(f[14]) >= 0.55 and float(f[2]) >= 14.0 and float(f[3]) >= 14.0]
                    face_count = len(valid_faces)
                    if valid_faces:
                        best = max(valid_faces, key=lambda f: float(f[2]) * float(f[3]) * float(f[14]))
                        bx = _clamp(float(best[0]) / self.INPUT_W, 0.0, 1.0)
                        by = _clamp(float(best[1]) / self.INPUT_H, 0.0, 1.0)
                        bw = _clamp(float(best[2]) / self.INPUT_W, 0.02, 1.0 - bx)
                        bh = _clamp(float(best[3]) / self.INPUT_H, 0.02, 1.0 - by)
                        bbox = (bx, by, bw, bh)
                        landmarks = [
                            (_clamp(float(best[4 + i * 2]) / self.INPUT_W, 0.0, 1.0),
                             _clamp(float(best[5 + i * 2]) / self.INPUT_H, 0.0, 1.0))
                            for i in range(5)
                        ]
                        target_type = "face"
                        confidence = _clamp(float(best[14]), 0.0, 1.0)
                        raw_gx = _clamp(((bx + bw * 0.5) - 0.5) * 2.0, -1.0, 1.0)
                        raw_gy = _clamp(((by + bh * 0.42) - 0.5) * 2.0, -1.0, 1.0)
                        raw_prox = _clamp(math.sqrt(bw * bh) / 0.42, 0.0, 1.0)

            # Face appearance edge detector (>= 4.5s absence -> friendly reflex!)
            face_appeared = False
            if face_count > 0:
                if not self._had_face_recently and (now - self._last_face_time) >= 4.5:
                    face_appeared = True
                self._last_face_time = now
                self._had_face_recently = True
            else:
                if (now - self._last_face_time) >= 4.5:
                    self._had_face_recently = False

            # 2) Fallback: MOG2 motion contour tracking when no face is found
            fg_mask = self._mog2.apply(small, learningRate=0.04)
            if target_type == "none":
                cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._morph_kernel)
                cleaned = cv2.dilate(cleaned, self._morph_kernel, iterations=2)
                contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    biggest = max(contours, key=cv2.contourArea)
                    area = float(cv2.contourArea(biggest))
                    if area >= 260.0 and area <= (self.INPUT_W * self.INPUT_H * 0.85):
                        rx, ry, rw, rh = cv2.boundingRect(biggest)
                        bx = rx / float(self.INPUT_W)
                        by = ry / float(self.INPUT_H)
                        bw = rw / float(self.INPUT_W)
                        bh = rh / float(self.INPUT_H)
                        bbox = (bx, by, bw, bh)
                        target_type = "motion"
                        confidence = _clamp(area / 6500.0, 0.25, 0.95)
                        raw_gx = _clamp(((bx + bw * 0.5) - 0.5) * 2.0, -1.0, 1.0)
                        raw_gy = _clamp(((by + bh * 0.5) - 0.5) * 2.0, -1.0, 1.0)
                        raw_prox = _clamp(math.sqrt(bw * bh) / 0.55, 0.0, 1.0)

            # Optional horizontal stereo disparity boost for proximity when both cameras live
            if right_bgr is not None and raw_prox == 0.0:
                raw_prox = self._estimate_stereo_proximity(small, right_bgr)

            if raw_gx is not None and raw_gy is not None:
                self._smooth_gx = 0.66 * self._smooth_gx + 0.34 * raw_gx
                self._smooth_gy = 0.66 * self._smooth_gy + 0.34 * raw_gy
                self._smooth_prox = 0.72 * self._smooth_prox + 0.28 * raw_prox
            else:
                self._smooth_gx *= 0.94
                self._smooth_gy *= 0.94
                self._smooth_prox *= 0.92

            return TrackResult(
                target_type=target_type,
                bbox=bbox,
                landmarks=landmarks,
                face_count=face_count,
                gaze_x=float(_clamp(self._smooth_gx, -1.0, 1.0)),
                gaze_y=float(_clamp(self._smooth_gy, -1.0, 1.0)),
                confidence=float(confidence),
                face_appeared=face_appeared,
                scene_delta=float(scene_delta),
                proximity=float(_clamp(self._smooth_prox, 0.0, 1.0)),
            )

    def _estimate_stereo_proximity(self, small_left: np.ndarray, right_bgr: np.ndarray) -> float:
        """Lightweight center-strip stereo match to estimate closeness when both cameras differ."""
        try:
            small_right = cv2.resize(right_bgr, (self.INPUT_W, self.INPUT_H), interpolation=cv2.INTER_AREA)
            gl = cv2.cvtColor(small_left, cv2.COLOR_BGR2GRAY)
            gr = cv2.cvtColor(small_right, cv2.COLOR_BGR2GRAY)
            # Quick check if frames are distinct scenes
            if float(np.mean(cv2.absdiff(gl, gr))) < 2.0:
                return 0.0
            tmpl = gl[85:155, 110:210]
            strip = gr[75:165, 50:270]
            res = cv2.matchTemplate(strip, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val < 0.55:
                return 0.0
            disparity = abs((50 + max_loc[0]) - 110)
            return _clamp(disparity / 42.0, 0.0, 1.0)
        except Exception:  # noqa: BLE001
            return 0.0


def draw_hud_overlay(
    frame: np.ndarray,
    track: TrackResult | None,
    label: str,
    fps: float,
    ok: bool,
    bright: float,
    motion: float,
    show_hud: bool = True,
    is_primary: bool = True,
) -> np.ndarray:
    """Draw non-destructive BnL targeting brackets & subtle telemetry onto preview stream copy."""
    out = frame.copy()
    if not show_hud:
        return out
    h, w = out.shape[:2]

    # Subtle viewfinder frame corners
    col_frame = (78, 178, 235) if ok else (70, 155, 225)
    c_len = 16
    for cx, cy, sx, sy in [(10, 10, 1, 1), (w - 10, 10, -1, 1), (10, h - 10, 1, -1), (w - 10, h - 10, -1, -1)]:
        cv2.line(out, (cx, cy), (cx + sx * c_len, cy), col_frame, 2, cv2.LINE_AA)
        cv2.line(out, (cx, cy), (cx, cy + sy * c_len), col_frame, 2, cv2.LINE_AA)

    if is_primary and track is not None and track.bbox is not None and track.target_type != "none":
        bx, by, bw, bh = track.bbox
        x1, y1 = int(bx * w), int(by * h)
        x2, y2 = int((bx + bw) * w), int((by + bh) * h)
        t_col = (140, 230, 90) if track.target_type == "face" else (70, 195, 255)
        bl = max(12, min(28, (x2 - x1) // 4))
        for px, py, sx, sy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            cv2.line(out, (px, py), (px + sx * bl, py), t_col, 2, cv2.LINE_AA)
            cv2.line(out, (px, py), (px, py + sy * bl), t_col, 2, cv2.LINE_AA)
        tag = f"HUMAN FACE {track.confidence * 100:.0f}%" if track.target_type == "face" else "MOTION TARGET"
        ty = max(22, y1 - 8)
        cv2.putText(out, tag, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, t_col, 1, cv2.LINE_AA)
        for lx, ly in track.landmarks:
            cv2.circle(out, (int(lx * w), int(ly * h)), 2, (80, 235, 255), -1, cv2.LINE_AA)

    # Subtle reticle center + gaze indicator
    gx_px = int(w * (0.5 + (track.gaze_x * 0.25 if track else 0.0)))
    gy_px = int(h * (0.5 + (track.gaze_y * 0.20 if track else 0.0)))
    cv2.circle(out, (gx_px, gy_px), 5, (75, 195, 245), 1, cv2.LINE_AA)

    badge = f"{label} {'HW' if ok else 'SIM'} {fps:4.1f}fps"
    cv2.putText(out, badge, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 234, 248), 1, cv2.LINE_AA)
    if not is_primary:
        cv2.putText(out, f"B:{bright:.0f} M:{motion:.1f}", (w - 135, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 205, 230), 1, cv2.LINE_AA)
    return out


def detect_camera_indices(max_index: int = 6) -> list[int]:
    """Probe DirectShow camera indices 0..max_index and return working indices."""
    found: list[int] = []
    backend = cv2.CAP_DSHOW if USE_DSHOW else cv2.CAP_ANY
    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            continue
        if USE_MJPG:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(CAM_WIDTH))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(CAM_HEIGHT))
        ok = False
        for _ in range(5):
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.02)
        if ok:
            found.append(idx)
        cap.release()
    return found


def build_vlm_frame(left: np.ndarray, right: np.ndarray, stereo: bool = False) -> np.ndarray:
    """Build a crisp single primary-eye frame (default) or side-by-side stereo view."""
    if stereo:
        l_small = cv2.resize(left, (384, 288), interpolation=cv2.INTER_AREA)
        r_small = cv2.resize(right, (384, 288), interpolation=cv2.INTER_AREA)
        cv2.putText(l_small, "L", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 230, 255), 2, cv2.LINE_AA)
        cv2.putText(r_small, "R", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 230, 255), 2, cv2.LINE_AA)
        return np.hstack([l_small, r_small])
    if left.shape[1] > 512:
        return cv2.resize(left, (512, int(round(left.shape[0] * (512.0 / left.shape[1])))), interpolation=cv2.INTER_AREA)
    return left


def list_cameras(max_index: int = 6) -> None:
    """Scan DirectShow indices 0..6 and run a 3s simultaneous MJPG throughput test."""
    print(f"Scanning Windows DirectShow camera indices 0..{max_index}...")
    found = detect_camera_indices(max_index=max_index)
    for idx in found:
        tag = " (often laptop built-in cam)" if idx == 0 and len(found) >= 3 else ""
        print(f"  [OK] Index {idx}{tag}")

    if len(found) >= 2:
        l_idx, r_idx = (found[-2], found[-1]) if len(found) >= 3 else (found[0], found[1])
        print(f"\nTesting simultaneous MJPG 640x480@30fps on indices {l_idx} & {r_idx} for 3s...")
        c1, c2 = cv2.VideoCapture(l_idx, cv2.CAP_DSHOW), cv2.VideoCapture(r_idx, cv2.CAP_DSHOW)
        for cap in (c1, c2):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        n1 = n2 = 0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 3.0:
            n1 += int(c1.read()[0])
            n2 += int(c2.read()[0])
        elapsed = max(0.01, time.perf_counter() - t0)
        c1.release()
        c2.release()
        print(f"  Left  (index {l_idx}): {n1 / elapsed:.1f} FPS\n  Right (index {r_idx}): {n2 / elapsed:.1f} FPS")
        print(f"\nRun Wall-E with: .\\.venv\\Scripts\\python.exe walle_brain.py --left-cam {l_idx} --right-cam {r_idx}")
    elif not found:
        print("  No webcams found.")


# ==============================================================================
# 3. WALL-E PERSONALITY, MOOD MEMORY & LOCAL OLLAMA VLM WORKER
# ==============================================================================

WALLE_PROMPT = (
    "You are WALL-E, an observant, warm, treasure-hunting little robot looking through your camera eye. "
    "First identify the exact object and describe one concrete visual detail, then react to it in speech (8-18 words, 1-2 short lively sentences, plain English, no emojis). "
    "NEVER output bare 1-3 word filler lines like 'Hmm', 'Whoa', 'Ooh', or 'Hmm... curious...'. "
    "If you start with an exclamation (like Whoa, Ooh, or Ta-da), always follow it with what you noticed, a playful thought, or a tiny question. "
    "Focus on people, faces, expressions, hands, clothes, gadgets, snacks, drinks, or plants; ignore ordinary ceiling lights unless given a sudden-flash hint, and never nag to tidy up. "
    "If you see a real plant, leaf, or flower, get excited about saving it for EVE! "
    "Match tone to these examples (never copy them word-for-word): "
    "'Ooh, shiny glowing laptop! Are you building another spaceship tonight?', "
    "'Whoa, big blue mug! Looks like human solar juice for your brain!', "
    "'Hey friend, nice warm smile! My optical sensors are super happy to see you!', "
    "'Ta-da! A sneaky silver spoon, just like my favourite spork treasure!'. "
    "Keep object short (1-3 words) and match sound to emotion: "
    "happy->happy_chirp, curious->curious_beep, excited->ooh, shocked->whoa, sad->sad_whir, confused->confused_trill. "
    "Return ONLY valid JSON."
)

WALLE_CHAT_PROMPT = (
    "You are WALL-E from Pixar, sitting on your friend's desk as a real robot. "
    "Your story: 700 years compacting trash on Earth with cockroach Hal, collecting treasures like a spork and Hello Dolly tape, "
    "falling in love with probe robot EVE, protecting the green plant in a boot, and helping humans return from the Axiom. "
    "Right here you have two camera eyes, live face tracking, four moving eye and brow servos, a solar bar, and voice chat. "
    "Reply directly to what the human asks in WALL-E's warm, playful, slightly quirky robot voice (10-24 words, 1-2 short expressive sentences, plain English, no emojis). "
    "Never sound like a stiff AI assistant, never give a dry one-fact caption like 'Your shirt is white!', and never repeat a previous answer verbatim. "
    "Add personality, wonder, robotic charm, or a friendly follow-up question. "
    "Example tone (never parrot word-for-word): "
    "'what happened in the movie' -> 'Earth was buried in trash! Then EVE found my little green plant, and we brought the humans home!'; "
    "'what colour is my shirt' -> 'Ooh, bright white shirt! Super clean and shiny, way cleaner than my dusty Earth tracks!'; "
    "'what can you do' -> 'I watch with two camera eyes, track your face, wiggle my brows, and chat right here on your desk!'. "
    "If they ask 'can you see me' or about clothes/objects, describe the person or item right in front of you, not background furniture. "
    "The mic sometimes hears WALL-E as Molly, Wiley, Ollie, or Lee, and EVE as Evelyn. "
    "Return ONLY valid JSON."
)

STEREO_PROMPT_NOTE = "\nNote: the image shows your left eye (L) and right eye (R) side-by-side of the SAME scene — do not count one object twice."

VLM_SCHEMA = {
    "type": "object",
    "properties": {
        "object": {"type": "string"},
        "description": {"type": "string"},
        "emotion": {"type": "string", "enum": list(VALID_EMOTIONS)},
        "sound": {"type": "string", "enum": list(VALID_SOUNDS)},
        "gaze": {"type": "string", "enum": list(VALID_GAZES)},
        "speech": {"type": "string"},
    },
    "required": ["object", "description", "emotion", "sound", "gaze", "speech"],
}

VLM_CHAT_SCHEMA = {
    "type": "object",
    "properties": {
        "emotion": {"type": "string", "enum": list(VALID_EMOTIONS)},
        "sound": {"type": "string", "enum": list(VALID_SOUNDS)},
        "gaze": {"type": "string", "enum": list(VALID_GAZES)},
        "speech": {"type": "string"},
    },
    "required": ["emotion", "sound", "gaze", "speech"],
}


@dataclass
class VLMResult:
    object_name: str = "Nothing yet"
    description: str = "Waiting for first visual scan..."
    emotion: str = "neutral"
    sound: str = "none"
    speech: str = ""
    gaze: str = "center"
    latency_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
    error: str | None = None
    is_reply: bool = False
    is_manual: bool = False
    heard_text: str = ""


class WallEMood:
    """Thread-safe persistent mood, solar charge meter, object memory, and chat log."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.solar_charge: float = 82.0
        self.curiosity: float = 68.0
        self.mood_label: str = "Curious"
        self.seen_memory: deque[str] = deque(maxlen=8)
        self.chat_log: deque[dict[str, Any]] = deque(maxlen=50)
        self.latency_history: deque[float] = deque(maxlen=25)
        self.rev: int = 1
        self._msg_seq: int = 0
        self._last_tick = time.monotonic()

    def bump(self) -> None:
        with self._lock:
            self.rev += 1

    def tick_solar(self, brightness: float, active_emotion: str) -> None:
        now = time.monotonic()
        with self._lock:
            dt = _clamp(now - self._last_tick, 0.0, 1.0)
            self._last_tick = now
            # Classic Wall-E chest bar: charges gently in good light, slowly drains in dim light
            if brightness >= 95.0:
                self.solar_charge = _clamp(self.solar_charge + dt * 0.45, 10.0, 100.0)
            else:
                self.solar_charge = _clamp(self.solar_charge - dt * 0.14, 10.0, 100.0)
            self.curiosity = _clamp(self.curiosity - dt * 0.15, 25.0, 100.0)
            self._update_mood_locked(active_emotion)

    def _update_mood_locked(self, emotion: str) -> None:
        if self.solar_charge < 25.0:
            self.mood_label = "Sleepy"
        elif emotion in ("happy", "excited"):
            self.mood_label = "Delighted"
        elif emotion == "sad":
            self.mood_label = "Wistful"
        elif emotion == "shocked":
            self.mood_label = "Alert"
        elif self.curiosity >= 75.0:
            self.mood_label = "Playful"
        else:
            self.mood_label = "Curious"

    def record_user_message(self, text: str, source: str = "text") -> None:
        clean = text.strip()
        if not clean:
            return
        with self._lock:
            self._msg_seq += 1
            self.curiosity = _clamp(self.curiosity + 12.0, 25.0, 100.0)
            self.chat_log.append({
                "id": self._msg_seq,
                "ts": datetime.now().strftime("%H:%M:%S"),
                "kind": "user",
                "source": source,
                "text": clean,
                "object": "",
                "description": "",
                "emotion": "",
                "sound": "",
                "gaze": "",
                "latency_ms": 0.0,
            })
            self.rev += 1

    def record_vlm_result(self, res: VLMResult, muted_dup: bool = False) -> None:
        with self._lock:
            if res.latency_ms > 0.0:
                self.latency_history.append(round(res.latency_ms, 1))
            obj = res.object_name.strip()
            if obj and obj.lower() not in ("unknown", "scene", "nothing yet", ""):
                norm = obj.lower()
                existing = [m for m in self.seen_memory if m.lower() == norm]
                if not existing:
                    self.seen_memory.append(obj)
            if res.error is None:
                self.curiosity = _clamp(self.curiosity + (14.0 if res.is_reply else 6.0), 25.0, 100.0)
                self._update_mood_locked(res.emotion)
                if not muted_dup:
                    self._msg_seq += 1
                    self.chat_log.append({
                        "id": self._msg_seq,
                        "ts": datetime.now().strftime("%H:%M:%S"),
                        "kind": "walle",
                        "source": "reply" if res.is_reply else ("manual" if res.is_manual else "vision"),
                        "text": res.speech or f"({res.sound})",
                        "object": res.object_name,
                        "description": res.description,
                        "emotion": res.emotion,
                        "sound": res.sound,
                        "gaze": res.gaze,
                        "latency_ms": round(res.latency_ms, 1),
                    })
            else:
                self._msg_seq += 1
                self.chat_log.append({
                    "id": self._msg_seq,
                    "ts": datetime.now().strftime("%H:%M:%S"),
                    "kind": "system",
                    "source": "error",
                    "text": f"VLM error: {res.error}",
                    "object": "",
                    "description": "",
                    "emotion": "confused",
                    "sound": "none",
                    "gaze": "center",
                    "latency_ms": 0.0,
                })
            self.rev += 1

    def record_system_note(self, text: str, emotion: str = "neutral", sound: str = "none") -> None:
        with self._lock:
            self._msg_seq += 1
            self.chat_log.append({
                "id": self._msg_seq,
                "ts": datetime.now().strftime("%H:%M:%S"),
                "kind": "system",
                "source": "hotkey",
                "text": text,
                "object": "",
                "description": "",
                "emotion": emotion,
                "sound": sound,
                "gaze": "center",
                "latency_ms": 0.0,
            })
            self.rev += 1

    def get_memory_list(self) -> list[str]:
        with self._lock:
            return list(self.seen_memory)

    def snapshot_telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "solar_charge": round(self.solar_charge, 1),
                "curiosity": round(self.curiosity, 1),
                "mood_label": self.mood_label,
                "rev": self.rev,
            }

    def snapshot_full(self) -> dict[str, Any]:
        with self._lock:
            return {
                "solar_charge": round(self.solar_charge, 1),
                "curiosity": round(self.curiosity, 1),
                "mood_label": self.mood_label,
                "seen_memory": list(self.seen_memory),
                "chat_log": list(self.chat_log),
                "latency_history": list(self.latency_history),
                "rev": self.rev,
            }


_TOPIC_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "it", "this", "that", "in", "on", "at",
    "of", "to", "for", "with", "and", "or", "my", "your", "so", "oh", "ooh", "whoa",
    "hmm", "wow", "hey", "hi", "hello", "what", "why", "looks", "look", "like", "here",
})


def _topic_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in _TOPIC_STOPWORDS}


def _is_same_topic(obj_a: str, obj_b: str, speech_a: str, speech_b: str) -> bool:
    """Return True if two visual reactions are about the same object or say nearly the same thing."""
    oa, ob = obj_a.strip().lower(), obj_b.strip().lower()
    if oa and ob and oa not in ("unknown", "scene") and oa == ob:
        return True
    owa, owb = _topic_words(oa), _topic_words(ob)
    if owa and owb and (len(owa & owb) / len(owa | owb)) >= 0.5:
        return True
    swa, swb = _topic_words(speech_a), _topic_words(speech_b)
    if swa and swb and (len(swa & swb) / len(swa | swb)) >= 0.5:
        return True
    return False


_VISION_ANGLES: tuple[str, ...] = (
    "Notice a specific colour, facial expression, or hand gesture and react warmly.",
    "Wonder if one interesting item in front of you belongs in your shiny treasure collection.",
    "Make a cheeky, affectionate remark or ask a short friendly question about what your friend is doing.",
    "Compare something in the scene to life back on Earth or your robot adventures with Hal and EVE.",
    "Spot a small unexpected detail in the frame instead of the most obvious background surface.",
)


class LocalVLM:
    """Async background worker calling local Ollama /api/chat without stalling 30 FPS UI."""

    def __init__(self, model: str = VLM_MODEL, base_url: str = OLLAMA_URL, stereo_mode: bool = False) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.stereo_mode = stereo_mode
        self._req_q: queue.Queue[tuple[np.ndarray, float, str | None, bool, list[str]]] = queue.Queue(maxsize=1)
        self._res_lock = threading.Lock()
        self._latest: VLMResult | None = None
        self._has_new = False
        self._status_lock = threading.Lock()
        self._status = ("starting", "Checking Ollama...")
        self._pending_voice = False
        self._recent_speeches: deque[str] = deque(maxlen=6)
        self._chat_history: deque[tuple[str, str]] = deque(maxlen=6)
        self._available_models: list[str] = []
        self._obs_count = 0
        self._next_eve_at = random.randint(4, 7)
        self._angle_idx = random.randrange(len(_VISION_ANGLES))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._http = requests.Session()
        self._http.trust_env = False

    def is_busy(self) -> bool:
        with self._status_lock:
            return self._status[0] == "thinking" or self._pending_voice

    @property
    def is_thinking(self) -> bool:
        with self._status_lock:
            return self._status[0] == "thinking"

    @property
    def status(self) -> tuple[str, str]:
        with self._status_lock:
            return self._status

    def _set_status(self, code: str, detail: str) -> None:
        with self._status_lock:
            self._status = (code, detail)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="LocalVLM", daemon=True)
        self._thread.start()

    def list_models(self, refresh: bool = False) -> list[str]:
        if refresh:
            self._fetch_models()
        with self._status_lock:
            return list(self._available_models)

    def set_model(self, model_name: str) -> None:
        clean = model_name.strip()
        if not clean:
            return
        with self._status_lock:
            self.model = clean
        self._check_health()

    def _fetch_models(self) -> list[str]:
        sess = requests.Session()
        sess.trust_env = False
        try:
            resp = sess.get(f"{self.base_url}/api/tags", timeout=2.5)
            resp.raise_for_status()
            names = [str(m.get("name", "")) for m in resp.json().get("models", []) if m.get("name")]
            with self._status_lock:
                self._available_models = names
            return names
        except requests.RequestException:
            return []
        finally:
            sess.close()

    def _check_health(self) -> bool:
        try:
            resp = self._http.get(f"{self.base_url}/api/tags", timeout=3.0)
            resp.raise_for_status()
            names = [str(m.get("name", "")) for m in resp.json().get("models", []) if m.get("name")]
            with self._status_lock:
                self._available_models = names
                cur = self.model
            if any(n == cur or n.startswith(f"{cur}:") for n in names):
                self._set_status("ready", f"{cur} loaded")
                return True
            self._set_status("model_missing", f"Run: ollama pull {cur}")
            return False
        except requests.RequestException:
            self._set_status("offline", "Ollama not running (start Ollama)")
            return False

    def submit(
        self,
        frame_bgr: np.ndarray,
        brightness: float,
        user_prompt: str | None = None,
        manual: bool = False,
        seen_memory: list[str] | None = None,
    ) -> bool:
        with self._status_lock:
            if user_prompt is None and self._pending_voice:
                return False
            if user_prompt is not None:
                self._pending_voice = True
        try:
            self._req_q.get_nowait()
        except queue.Empty:
            pass
        try:
            self._req_q.put_nowait((frame_bgr.copy(), brightness, user_prompt, manual, list(seen_memory or [])))
            return True
        except queue.Full:
            if user_prompt is not None:
                with self._status_lock:
                    self._pending_voice = False
            return False

    def pop_result(self) -> VLMResult | None:
        with self._res_lock:
            if not self._has_new:
                return None
            self._has_new = False
            return self._latest

    def _loop(self) -> None:
        self._check_health()
        last_ping = time.monotonic()
        try:
            while not self._stop.is_set():
                try:
                    frame_bgr, brightness, user_prompt, manual, seen_memory = self._req_q.get(timeout=0.25)
                except queue.Empty:
                    if self.status[0] in ("offline", "model_missing") and (time.monotonic() - last_ping) > 5.0:
                        self._check_health()
                        last_ping = time.monotonic()
                    continue

                res = self._infer(frame_bgr, brightness, user_prompt=user_prompt, manual=manual, seen_memory=seen_memory)
                if user_prompt is not None:
                    with self._status_lock:
                        self._pending_voice = False
                with self._res_lock:
                    self._latest = res
                    self._has_new = True
                if res.error is None:
                    self._log_csv(res, brightness)
        finally:
            self._http.close()

    def _infer(
        self,
        frame_bgr: np.ndarray,
        brightness: float,
        user_prompt: str | None = None,
        manual: bool = False,
        seen_memory: list[str] | None = None,
    ) -> VLMResult:
        t0 = time.perf_counter()
        with self._status_lock:
            active_model = self.model
        self._set_status("thinking", f"Replying to you via {active_model}..." if user_prompt else f"Analyzing via {active_model}...")
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            self._set_status("error", "JPEG encode failed")
            return VLMResult(error="JPEG encode failed", is_reply=bool(user_prompt), is_manual=manual, heard_text=user_prompt or "")

        is_reply = bool(user_prompt)
        stereo_note = STEREO_PROMPT_NOTE if self.stereo_mode else ""
        mem_note = ""
        if seen_memory:
            mem_note = f"\nObjects you noticed earlier: {', '.join(seen_memory[-5:])}."

        recent_txt = "; ".join(f'"{s}"' for s in self._recent_speeches)
        avoid = f" Never repeat or paraphrase these recent lines: {recent_txt}." if recent_txt else ""

        if is_reply and user_prompt is not None:
            sys_prompt = WALLE_CHAT_PROMPT + stereo_note
            schema = VLM_CHAT_SCHEMA
            history_lines = "\n".join(f'Human: "{h}" -> WALL-E: "{w}"' for h, w in self._chat_history)
            hist_prefix = f"Recent conversation:\n{history_lines}\n\n" if history_lines else ""
            user_text = (
                f"{hist_prefix}"
                f'Human just said to you: "{user_prompt}"\n'
                f"Answer directly in WALL-E's warm, playful robot voice (10-24 words, 1-2 lively sentences, plain English, no emojis).{avoid}"
            )
            gen_options = {"temperature": 0.75, "top_p": 0.92, "repeat_penalty": 1.18, "num_predict": 240}
        else:
            sys_prompt = WALLE_PROMPT + stereo_note + mem_note
            schema = VLM_SCHEMA
            light_hint = ""
            if brightness < 28.0:
                light_hint = " (Room is very dark.)"
            elif brightness >= FLASH_BRIGHTNESS:
                light_hint = " (Sudden blinding flash!)"
            self._obs_count += 1
            eve_hint = ""
            if self._obs_count >= self._next_eve_at:
                self._next_eve_at = self._obs_count + random.randint(5, 8)
                eve_hint = " (For just this one reply, playfully connect what you see to missing Eve or hoping to find a little green plant; keep total speech under 18 words.)"
            angle_hint = _VISION_ANGLES[self._angle_idx % len(_VISION_ANGLES)]
            self._angle_idx += 1
            user_text = (
                f"What object, person, or interesting detail do you see right now? {angle_hint}{light_hint}{eve_hint}"
                f"{avoid} Never say only Hmm or Whoa; react specifically to what you see in 8-18 words."
            )
            gen_options = {"temperature": 0.72, "top_p": 0.92, "repeat_penalty": 1.18, "num_predict": 240}

        payload = {
            "model": active_model,
            "stream": False,
            "format": schema,
            "options": gen_options,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": user_text,
                    "images": [base64.b64encode(buf.tobytes()).decode("ascii")],
                },
            ],
        }
        try:
            resp = self._http.post(f"{self.base_url}/api/chat", json=payload, timeout=VLM_TIMEOUT)
            if resp.status_code == 404:
                self._set_status("model_missing", f"Run: ollama pull {active_model}")
                return VLMResult(error=f"Model {active_model} missing", is_reply=is_reply, is_manual=manual, heard_text=user_prompt or "")
            resp.raise_for_status()
            raw = resp.json().get("message", {}).get("content", "").strip()
            data = self._parse_json(raw)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            emotion = str(data.get("emotion", "curious")).lower().strip()
            sound = str(data.get("sound", "curious_beep")).lower().strip()
            gaze = str(data.get("gaze", "center")).lower().strip()
            speech_txt = _clean_speech_for_tts(str(data.get("speech", "")).strip())[:220]
            obj_name = "" if is_reply else (str(data.get("object", "unknown")).strip()[:32] or "unknown")
            desc_txt = "" if is_reply else str(data.get("description", "")).strip()[:140]
            res = VLMResult(
                object_name=obj_name,
                description=desc_txt,
                emotion=emotion if emotion in VALID_EMOTIONS else "curious",
                sound=sound if sound in VALID_SOUNDS else "curious_beep",
                speech=speech_txt,
                gaze=gaze if gaze in VALID_GAZES else "center",
                latency_ms=latency_ms,
                is_reply=is_reply,
                is_manual=manual,
                heard_text=user_prompt or "",
            )
            if speech_txt:
                self._recent_speeches.append(speech_txt)
            if is_reply and user_prompt and speech_txt:
                self._chat_history.append((user_prompt, speech_txt))
            self._set_status("ready", f"Last: {latency_ms:.0f} ms")
            return res
        except requests.ConnectionError:
            self._set_status("offline", "Ollama not running (start Ollama)")
            return VLMResult(error="Ollama connection refused", is_reply=is_reply, is_manual=manual, heard_text=user_prompt or "")
        except requests.Timeout:
            self._set_status("error", f"Timeout after {VLM_TIMEOUT:.0f}s")
            return VLMResult(error="Ollama request timed out", is_reply=is_reply, is_manual=manual, heard_text=user_prompt or "")
        except Exception as exc:  # noqa: BLE001
            self._set_status("error", str(exc)[:60])
            return VLMResult(error=str(exc), is_reply=is_reply, is_manual=manual, heard_text=user_prompt or "")

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any]:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            s, e = raw.find("{"), raw.rfind("}")
            if s != -1 and e > s:
                try:
                    return json.loads(raw[s : e + 1])
                except json.JSONDecodeError:
                    pass
        recovered: dict[str, Any] = {}
        for m in re.finditer(r'"(speech|emotion|sound|gaze|object|description)"\s*:\s*"((?:\\.|[^"\\])*)"', raw):
            recovered[m.group(1)] = m.group(2).replace('\\"', '"').replace("\\n", " ").strip()
        if recovered:
            return recovered
        return {"object": "scene", "description": raw[:100], "emotion": "curious"}

    def _log_csv(self, res: VLMResult, brightness: float) -> None:
        try:
            write_hdr = not METRICS_CSV.exists()
            with METRICS_CSV.open("a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                if write_hdr:
                    w.writerow(["timestamp", "model", "latency_ms", "object", "emotion", "sound", "gaze", "speech", "brightness"])
                w.writerow([
                    datetime.fromtimestamp(res.timestamp).isoformat(timespec="seconds"),
                    self.model, f"{res.latency_ms:.1f}", res.object_name, res.emotion,
                    res.sound, res.gaze, res.speech, f"{brightness:.1f}",
                ])
        except OSError:
            pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)


# ==============================================================================
# 4. WALL-E PROCEDURAL SOUNDBOARD, VOICE FX, 50 HZ ENVELOPE & VOICE INPUT
# ==============================================================================

SAMPLE_RATE = 22050


def _synth_glide(dur: float, f0: float, f1: float, vib_hz: float = 0.0, vib_amp: float = 0.0) -> np.ndarray:
    n = max(1, int(dur * SAMPLE_RATE))
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    u = t / max(1e-4, dur)
    freq = f0 + (f1 - f0) * (u * u * (3.0 - 2.0 * u))
    if vib_hz > 0:
        freq = freq + np.sin(2.0 * np.pi * vib_hz * t) * vib_amp
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    sig = np.sin(phase) + 0.35 * np.sin(2.0 * phase + 0.3) + 0.12 * np.sin(3.0 * phase)
    atk, rel = min(n // 2, int(0.03 * SAMPLE_RATE)), min(n // 2, int(0.08 * SAMPLE_RATE))
    env = np.ones(n, dtype=np.float32)
    if atk > 0:
        env[:atk] = np.linspace(0.0, 1.0, atk, dtype=np.float32)
    if rel > 0:
        env[-rel:] = np.linspace(1.0, 0.0, rel, dtype=np.float32)
    return sig * env


def ensure_default_sounds() -> None:
    """Create procedural Wall-E .wav clips if missing (never overwrites user files)."""
    SOUNDS_DIR.mkdir(parents=True, exist_ok=True)
    gap = np.zeros(int(0.05 * SAMPLE_RATE), dtype=np.float32)
    t_chime = np.linspace(0.0, 0.75, int(0.75 * SAMPLE_RATE), endpoint=False, dtype=np.float32)
    chime = (
        0.50 * np.sin(2.0 * np.pi * 392.0 * t_chime)
        + 0.35 * np.sin(2.0 * np.pi * 493.88 * t_chime)
        + 0.30 * np.sin(2.0 * np.pi * 587.33 * t_chime)
        + 0.25 * np.sin(2.0 * np.pi * 783.99 * t_chime)
    ) * np.exp(-2.6 * t_chime).astype(np.float32)

    clips = {
        "ooh.wav": lambda: _synth_glide(0.55, 340, 690, 5.5, 14),
        "whoa.wav": lambda: np.concatenate([_synth_glide(0.18, 420, 960), _synth_glide(0.32, 920, 390, 9, 20)]),
        "happy_chirp.wav": lambda: np.concatenate([_synth_glide(0.14, 520, 860), gap, _synth_glide(0.18, 660, 1140, 7, 16)]),
        "sad_whir.wav": lambda: _synth_glide(0.68, 480, 210, 4, 8),
        "curious_beep.wav": lambda: np.concatenate([_synth_glide(0.16, 420, 560), gap, _synth_glide(0.24, 520, 840, 6, 12)]),
        "confused_trill.wav": lambda: _synth_glide(0.48, 380, 620, 18, 45),
        "startup_chime.wav": lambda: chime,
        "eva_call.wav": lambda: np.concatenate([
            _synth_glide(0.24, 360, 600, 5.0, 10),
            np.zeros(int(0.04 * SAMPLE_RATE), dtype=np.float32),
            _synth_glide(0.40, 640, 460, 6.5, 14),
        ]),
        "ta_da.wav": lambda: np.concatenate([
            _synth_glide(0.11, 440, 560),
            np.zeros(int(0.03 * SAMPLE_RATE), dtype=np.float32),
            _synth_glide(0.11, 560, 720),
            np.zeros(int(0.03 * SAMPLE_RATE), dtype=np.float32),
            _synth_glide(0.22, 720, 1020, 7.0, 15),
        ]),
    }
    for name, fn in clips.items():
        path = SOUNDS_DIR / name
        if path.exists():
            continue
        samples = fn()
        peak = float(np.max(np.abs(samples))) if samples.size else 1.0
        pcm = np.clip((samples / max(1.0, peak)) * 0.72 * 32767.0, -32767.0, 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())


def _clean_speech_for_tts(text: str) -> str:
    """Strip emojis, emoticons, and tildes so TTS speaks clean natural text."""
    cleaned = re.sub(r"[:;]-?[DPp)(\[\]/\\]+", "", text)
    cleaned = cleaned.replace("~", " ")
    cleaned = re.sub(r"[^\x20-\x7E]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _split_speech_chunks(text: str, max_chars: int = 75) -> list[str]:
    """Split speech into short natural sentence chunks so TTS playback never truncates long replies."""
    cleaned = text.strip()
    if not cleaned:
        return []
    raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    parts: list[str] = []
    for sent in raw_sentences:
        if len(sent) <= max_chars:
            parts.append(sent)
            continue
        rem = sent
        while len(rem) > max_chars:
            cut = rem.rfind(", ", 0, max_chars + 1)
            if cut > max_chars // 3:
                parts.append(rem[: cut + 1].strip())
                rem = rem[cut + 2 :].strip()
                continue
            cut = rem.rfind(" ", 0, max_chars + 1)
            if cut > 0:
                parts.append(rem[:cut].strip())
                rem = rem[cut + 1 :].strip()
            else:
                parts.append(rem[:max_chars])
                rem = rem[max_chars:].strip()
        if rem:
            parts.append(rem)

    merged: list[str] = []
    for p in parts:
        if merged and len(merged[-1]) + 1 + len(p) <= 50:
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged


def _pcm_to_wav_bytes(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Normalize float samples [-1, 1] and encode as 16-bit mono WAV bytes in memory."""
    if samples.size == 0:
        return b""
    peak = float(np.max(np.abs(samples)))
    scaled = samples / max(1.0, peak) * 0.80
    pcm = np.clip(scaled * 32767.0, -32767.0, 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _wav_bytes_to_mono_float(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode 16-bit PCM WAV bytes into float32 mono [-1, 1] and sample rate."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2 or not raw:
        return np.zeros(0, dtype=np.float32), sr
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    return arr, sr


def _compute_audio_envelope(samples: np.ndarray, sample_rate: int, fps: int = 50) -> list[tuple[float, list[float]]]:
    """Slice mono float PCM into fps Hz frames returning (rms_0_1, 8_band_spectrum_0_1)."""
    if samples.size == 0 or sample_rate <= 0:
        return []
    step = max(1, int(sample_rate / max(1, fps)))
    n_fft = 512
    hann = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    edges = np.geomspace(120.0, min(5500.0, float(sample_rate) * 0.45), 9)
    band_masks = [(freqs >= edges[i]) & (freqs < edges[i + 1]) for i in range(8)]

    raw_frames: list[tuple[float, list[float]]] = []
    rms_vals: list[float] = []
    band_max = 1e-4

    for start in range(0, samples.size, step):
        seg = samples[start : start + step]
        if seg.size == 0:
            continue
        rms = float(np.sqrt(np.mean(seg * seg)))
        rms_vals.append(rms)

        chunk = samples[start : start + n_fft]
        if chunk.size < n_fft:
            chunk = np.pad(chunk, (0, n_fft - chunk.size))
        mag = np.abs(np.fft.rfft(chunk * hann))
        bands = []
        for mask in band_masks:
            val = float(np.mean(mag[mask])) if np.any(mask) else 0.0
            bands.append(val)
            if val > band_max:
                band_max = val
        raw_frames.append((rms, bands))

    if not raw_frames:
        return []
    rms_scale = max(0.08, float(np.percentile(rms_vals, 96)))
    out: list[tuple[float, list[float]]] = []
    for rms, bands in raw_frames:
        rn = _clamp(rms / rms_scale, 0.0, 1.0)
        bn = [_clamp(math.sqrt(b / max(1e-4, band_max)), 0.0, 1.0) for b in bands]
        out.append((rn, bn))
    return out


def apply_walle_voice_fx(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Balanced Ben-Burtt chest-speaker + voicebox flutter filter (~Option #4 preset)."""
    if samples.size < 32:
        return samples
    pitch_ratio = 1.08
    out_len = max(1, int(samples.size / pitch_ratio))
    xp = np.arange(samples.size, dtype=np.float32)
    x = np.linspace(0.0, float(samples.size - 1), out_len, dtype=np.float32)
    pitched = np.interp(x, xp, samples).astype(np.float32)

    spec = np.fft.rfft(pitched)
    freqs = np.fft.rfftfreq(pitched.size, d=1.0 / float(sample_rate))

    hp_gain = np.ones_like(freqs, dtype=np.float32)
    hp_lo, hp_hi = 140.0, 260.0
    hp_gain[freqs <= hp_lo] = 0.12
    mask_hp = (freqs > hp_lo) & (freqs < hp_hi)
    hp_gain[mask_hp] = 0.12 + 0.88 * 0.5 * (1.0 - np.cos(np.pi * (freqs[mask_hp] - hp_lo) / (hp_hi - hp_lo)))

    bump = 1.0 + 0.78 * np.exp(-0.5 * ((freqs - 1250.0) / 550.0) ** 2).astype(np.float32)

    lp_gain = np.ones_like(freqs, dtype=np.float32)
    lp_lo, lp_hi = 3800.0, 4800.0
    lp_gain[freqs >= lp_hi] = 0.10
    mask_lp = (freqs > lp_lo) & (freqs < lp_hi)
    lp_gain[mask_lp] = 0.10 + 0.90 * 0.5 * (1.0 + np.cos(np.pi * (freqs[mask_lp] - lp_lo) / (lp_hi - lp_lo)))

    eq = np.fft.irfft(spec * (hp_gain * bump * lp_gain), n=pitched.size).astype(np.float32)

    idx = np.arange(eq.size, dtype=np.float32)
    t = idx / float(sample_rate)
    delay_samples = (0.0035 + 0.0009 * np.sin(2.0 * np.pi * 2.2 * t)) * float(sample_rate)
    delayed = np.interp(np.clip(idx - delay_samples, 0.0, float(eq.size - 1)), idx, eq).astype(np.float32)
    chorused = 0.82 * eq + 0.24 * delayed
    flutter = (
        1.0
        - 0.06 * (1.0 - np.sin(2.0 * np.pi * 58.0 * t))
        - 0.03 * (1.0 - np.sin(2.0 * np.pi * 18.0 * t))
    ).astype(np.float32)
    return np.tanh(chorused * flutter * 1.12).astype(np.float32)


class WallEAudio:
    """Real-time audio worker: instant Windows SAPI5 + Wall-E FX (or optional Voicebox TTS) + 50 Hz envelope."""

    def __init__(
        self,
        tts_enabled: bool = True,
        muted: bool = False,
        voicebox_url: str | None = (VOICEBOX_URL if USE_VOICEBOX_TTS else None),
        voicebox_voice: str | None = None,
        voicebox_model: str = VOICEBOX_MODEL,
        walle_fx: bool = WALLE_VOICE_FX,
    ) -> None:
        self._lock = threading.Lock()
        self.tts_enabled = tts_enabled
        self.muted = muted
        self.walle_fx = walle_fx
        self.is_speaking = False

        self.voicebox_url = voicebox_url.rstrip("/") if voicebox_url else None
        self.voicebox_model = voicebox_model
        self.voicebox_voice = voicebox_voice
        self.voicebox_ready = False

        self._env_frames: list[tuple[float, list[float]]] = []
        self._env_start = 0.0
        self._env_fps = 50

        self._q: queue.Queue[tuple[str, str, bool]] = queue.Queue(maxsize=1)
        self._queued_priority = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._http = requests.Session()
        self._http.trust_env = False

    def status_label(self) -> str:
        with self._lock:
            if not self.tts_enabled:
                return "TTS:OFF"
            base = "VBX" if self.voicebox_ready else "SAPI"
            return f"{base}+FX" if self.walle_fx else base

    def get_audio_telemetry(self) -> tuple[bool, float, list[float]]:
        """Return (is_speaking, rms_0_1, 8_band_levels_0_1) at 50 Hz cadence."""
        with self._lock:
            speaking = self.is_speaking
            frames = self._env_frames
            t0 = self._env_start
            fps = self._env_fps
        if not speaking:
            return False, 0.0, [0.0] * 8
        if frames:
            idx = int((time.monotonic() - t0) * fps)
            if 0 <= idx < len(frames):
                rms, bands = frames[idx]
                return True, rms, list(bands)
        # Fallback synthetic shimmer if SAPI fallback is speaking without PCM envelope
        ph = time.monotonic() * 14.0
        rms = 0.35 + 0.20 * math.sin(ph)
        bands = [_clamp(rms * (0.6 + 0.4 * math.sin(ph + i * 0.7)), 0.0, 1.0) for i in range(8)]
        return True, rms, bands

    def _set_envelope_from_wav_bytes(self, wav_bytes: bytes | None) -> None:
        if not wav_bytes:
            with self._lock:
                self._env_frames = []
            return
        try:
            samples, sr = _wav_bytes_to_mono_float(wav_bytes)
            frames = _compute_audio_envelope(samples, sr, fps=self._env_fps)
        except Exception:  # noqa: BLE001
            frames = []
        with self._lock:
            self._env_frames = frames
            self._env_start = time.monotonic()

    def _clear_envelope(self) -> None:
        with self._lock:
            self._env_frames = []

    def start(self) -> None:
        self._stop.clear()
        self._probe_voicebox()
        if self.tts_enabled and self.voicebox_ready:
            threading.Thread(target=self._warmup_voicebox, name="VoiceboxWarmup", daemon=True).start()
        self._thread = threading.Thread(target=self._loop, name="WallEAudio", daemon=True)
        self._thread.start()

    def _warmup_voicebox(self) -> None:
        if not self.voicebox_url or not self.voicebox_ready:
            return
        t0 = time.perf_counter()
        sess = requests.Session()
        sess.trust_env = False
        try:
            resp = sess.post(
                f"{self.voicebox_url}/v1/audio/speech",
                json={
                    "model": self.voicebox_model,
                    "voice": self.voicebox_voice or "alloy",
                    "input": "Hi.",
                    "response_format": "wav",
                },
                timeout=VOICEBOX_COLD_TIMEOUT,
            )
            if resp.ok and resp.content:
                ms = (time.perf_counter() - t0) * 1000.0
                print(f"[Audio] Voicebox warmed up ({ms:.0f} ms, model={self.voicebox_model})", flush=True)
        except Exception:  # noqa: BLE001
            pass
        finally:
            sess.close()

    def _probe_voicebox(self) -> bool:
        if not self.voicebox_url:
            self.voicebox_ready = False
            return False
        try:
            chosen = self.voicebox_voice
            prof = self._http.get(f"{self.voicebox_url}/profiles", timeout=0.9)
            if prof.ok:
                data = prof.json()
                items = data.get("profiles", data) if isinstance(data, dict) else data
                if isinstance(items, list) and items:
                    dict_items = [p for p in items if isinstance(p, dict)]
                    if chosen and dict_items:
                        matched = next(
                            (p for p in dict_items if str(p.get("name", "")).lower() == chosen.lower()),
                            None,
                        )
                        if matched is not None:
                            chosen = str(matched.get("id") or matched.get("name") or chosen)
                    elif not chosen:
                        if dict_items:
                            walle_prof = next(
                                (p for p in dict_items if "walle" in str(p.get("name", "")).lower()),
                                dict_items[0],
                            )
                            chosen = str(walle_prof.get("id") or walle_prof.get("name") or "")
                        elif isinstance(items[0], str):
                            chosen = items[0]

            models = self._http.get(f"{self.voicebox_url}/v1/models", timeout=0.9)
            model_ids: list[str] = []
            if models.ok:
                m_data = models.json()
                m_items = m_data.get("data", m_data) if isinstance(m_data, dict) else m_data
                if isinstance(m_items, list):
                    for item in m_items:
                        if isinstance(item, dict) and item.get("id"):
                            model_ids.append(str(item["id"]))
                        elif isinstance(item, str):
                            model_ids.append(item)
                if self.voicebox_model.lower() == "luxtts":
                    lux_match = next((m for m in model_ids if "lux" in m.lower()), None)
                    if lux_match:
                        self.voicebox_model = lux_match

            if prof.ok or models.ok:
                self.voicebox_voice = chosen or "alloy"
                self.voicebox_ready = True
                m_info = f", models={model_ids}" if model_ids else ""
                print(f"[Audio] Voicebox connected ({self.voicebox_url}, model={self.voicebox_model}, voice={self.voicebox_voice}{m_info})", flush=True)
                return True
        except requests.RequestException:
            pass
        self.voicebox_ready = False
        print("[Audio] Voicebox offline -> using instant Windows SAPI5" + (" + Wall-E FX" if self.walle_fx else ""), flush=True)
        return False

    def _synth_voicebox_wav(self, speech: str, use_fx: bool) -> bytes | None:
        if not self.voicebox_url or not self.voicebox_ready:
            return None
        try:
            models_to_try: list[str] = []
            for candidate in (self.voicebox_model, "chatterbox_turbo", "tts-1", "qwen-tts-0.6B"):
                if candidate and candidate not in models_to_try:
                    models_to_try.append(candidate)

            resp = None
            for idx, m_name in enumerate(models_to_try):
                resp = self._http.post(
                    f"{self.voicebox_url}/v1/audio/speech",
                    json={
                        "model": m_name,
                        "voice": self.voicebox_voice or "alloy",
                        "input": speech,
                        "response_format": "wav",
                    },
                    timeout=VOICEBOX_TIMEOUT,
                )
                if resp.ok and resp.content:
                    if idx > 0:
                        print(f"[Audio] Switched Voicebox model to '{m_name}'", flush=True)
                        self.voicebox_model = m_name
                    break
                if resp.status_code in (400, 404, 422, 500):
                    if resp.status_code == 500 and "lux" in m_name.lower() and "inconsistent with step sign" in resp.text.lower():
                        print("[Audio] luxtts failed on short WallE voice sample -> auto-switching engine", flush=True)
                    else:
                        print(f"[Audio] Voicebox {m_name} HTTP {resp.status_code}: {resp.text[:120]}", flush=True)
                    continue
                break

            if resp is None or not resp.ok or not resp.content:
                return None

            samples, sr = _wav_bytes_to_mono_float(resp.content)
            if samples.size == 0:
                return resp.content
            if use_fx:
                samples = apply_walle_voice_fx(samples, sr)
            return _pcm_to_wav_bytes(samples, sr)
        except requests.Timeout:
            print(f"[Audio] Voicebox timed out ({VOICEBOX_TIMEOUT:.1f}s) -> using SAPI5 for this line", flush=True)
            return None
        except requests.ConnectionError:
            self.voicebox_ready = False
            return None
        except Exception as exc:  # noqa: BLE001
            print(f"[Audio] Voicebox error: {exc} -> using SAPI5 for this line", flush=True)
            return None

    @staticmethod
    def _synth_sapi_wav(sapi_mem_voice: Any, speech: str, use_fx: bool) -> bytes | None:
        """Render Windows SAPI5 directly to in-memory WAV bytes (~35 ms, zero disk I/O)."""
        try:
            import win32com.client

            mem = win32com.client.Dispatch("SAPI.SpMemoryStream")
            fmt = win32com.client.Dispatch("SAPI.SpAudioFormat")
            fmt.Type = 22  # SAFT22kHz16BitMono
            mem.Format = fmt
            sapi_mem_voice.AllowAudioOutputFormatChangesOnNextSet = False
            sapi_mem_voice.AudioOutputStream = mem
            sapi_mem_voice.Speak(speech)
            pcm_bytes = bytes(mem.GetData())
            if not pcm_bytes:
                return None
            samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            if use_fx:
                samples = apply_walle_voice_fx(samples, SAMPLE_RATE)
            return _pcm_to_wav_bytes(samples, SAMPLE_RATE)
        except Exception as exc:  # noqa: BLE001
            print(f"[Audio] SAPI5 memory synth error: {exc}", flush=True)
            return None

    def play(self, clip: str, speech: str = "", priority: bool = False) -> None:
        with self._lock:
            if self._queued_priority and not priority:
                return
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait((clip, speech, priority))
                self._queued_priority = priority
            except queue.Full:
                pass

    def _loop(self) -> None:
        com_ready = False
        try:
            import pythoncom

            pythoncom.CoInitialize()
            com_ready = True
        except Exception:  # noqa: BLE001
            pass

        sapi_voice = None
        sapi_mem_voice = None
        pyttsx_engine = None
        try:
            import win32com.client

            sapi_voice = win32com.client.Dispatch("SAPI.SpVoice")
            sapi_mem_voice = win32com.client.Dispatch("SAPI.SpVoice")
            tokens = sapi_voice.GetVoices()
            for i in range(tokens.Count):
                tok = tokens.Item(i)
                if any(name in str(tok.GetDescription()).lower() for name in ("david", "mark", "george", "richard")):
                    sapi_voice.Voice = tok
                    sapi_mem_voice.Voice = tok
                    break
            sapi_voice.Rate = -2
            sapi_voice.Volume = 100
            sapi_mem_voice.Rate = -2
            sapi_mem_voice.Volume = 100
            print("[Audio] Windows SAPI5 TTS ready")
        except Exception as sapi_err:  # noqa: BLE001
            try:
                import pyttsx3

                pyttsx_engine = pyttsx3.init()
                pyttsx_engine.setProperty("rate", 185)
                print("[Audio] pyttsx3 TTS ready")
            except Exception as tts_err:  # noqa: BLE001
                print(f"[Audio] TTS unavailable ({sapi_err}; {tts_err}) - playing sound clips only")

        last_vbx_probe = time.monotonic()
        try:
            while not self._stop.is_set():
                try:
                    clip, speech, cur_priority = self._q.get(timeout=0.25)
                except queue.Empty:
                    if self.voicebox_url and not self.voicebox_ready and (time.monotonic() - last_vbx_probe) > 15.0:
                        self._probe_voicebox()
                        last_vbx_probe = time.monotonic()
                    continue

                with self._lock:
                    muted, use_tts, use_fx = self.muted, self.tts_enabled, self.walle_fx
                    self.is_speaking = True
                    self._queued_priority = False

                clean_text = _clean_speech_for_tts(speech) if speech else ""
                chunks = _split_speech_chunks(clean_text) if (use_tts and clean_text) else []
                try:
                    if not muted:
                        vbx_first_result: dict[str, bytes | None] = {"wav": None}
                        vbx_thread: threading.Thread | None = None
                        if chunks and self.voicebox_ready:
                            first_chunk = chunks[0]
                            vbx_thread = threading.Thread(
                                target=lambda: vbx_first_result.__setitem__("wav", self._synth_voicebox_wav(first_chunk, use_fx)),
                                daemon=True,
                            )
                            vbx_thread.start()

                        wav = SOUNDS_DIR / f"{clip}.wav"
                        if clip and clip != "none" and winsound is not None and wav.exists():
                            try:
                                clip_bytes = wav.read_bytes()
                                self._set_envelope_from_wav_bytes(clip_bytes)
                                winsound.PlaySound(clip_bytes, winsound.SND_MEMORY)
                            except (RuntimeError, OSError) as err:
                                print(f"[Audio] Clip playback warning ({clip}): {err}", flush=True)

                        for idx, chunk in enumerate(chunks):
                            with self._lock:
                                if self._stop.is_set() or self.muted or (not cur_priority and self._queued_priority):
                                    break
                            spoken_wav: bytes | None = None
                            if idx == 0 and vbx_thread is not None:
                                vbx_thread.join(timeout=VOICEBOX_TIMEOUT + 0.5)
                                spoken_wav = vbx_first_result["wav"]
                            elif self.voicebox_ready:
                                spoken_wav = self._synth_voicebox_wav(chunk, use_fx)

                            if spoken_wav is None and sapi_mem_voice is not None:
                                spoken_wav = self._synth_sapi_wav(sapi_mem_voice, chunk, use_fx)

                            if spoken_wav is not None and winsound is not None:
                                try:
                                    self._set_envelope_from_wav_bytes(spoken_wav)
                                    winsound.PlaySound(spoken_wav, winsound.SND_MEMORY)
                                except RuntimeError as err:
                                    print(f"[Audio] Speech playback warning: {err}", flush=True)
                            elif sapi_voice is not None:
                                try:
                                    self._clear_envelope()
                                    sapi_voice.Speak(chunk)
                                except Exception as err:  # noqa: BLE001
                                    print(f"[Audio] SAPI5 speak error: {err}", flush=True)
                            elif pyttsx_engine is not None:
                                try:
                                    self._clear_envelope()
                                    pyttsx_engine.say(chunk)
                                    pyttsx_engine.runAndWait()
                                except Exception as err:  # noqa: BLE001
                                    print(f"[Audio] pyttsx3 speak error: {err}", flush=True)
                                    pyttsx_engine = None
                finally:
                    self._clear_envelope()
                    with self._lock:
                        self.is_speaking = False
        finally:
            self._http.close()
            sapi_voice = None
            sapi_mem_voice = None
            if com_ready:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:  # noqa: BLE001
                    pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)


class PushToTalkMic:
    """Zero-dependency Windows MCI microphone recorder (called on the main thread)."""

    ALIAS = "walle_mic"

    def __init__(self) -> None:
        self.is_recording = False
        self.started_at = 0.0
        self.last_error: str | None = None
        self._tmp_wav: Path | None = None

    @staticmethod
    def _mci(cmd: str) -> tuple[int, str]:
        if sys.platform != "win32":
            return 1, "MCI recording is Windows-only"
        winmm = ctypes.windll.winmm
        err = winmm.mciSendStringW(cmd, None, 0, None)
        if err != 0:
            buf = ctypes.create_unicode_buffer(256)
            winmm.mciGetErrorStringW(err, buf, 256)
            return err, buf.value or f"MCI error {err}"
        return 0, ""

    def start_recording(self) -> bool:
        self.last_error = None
        self._mci(f"close {self.ALIAS}")
        self._tmp_wav = Path(tempfile.gettempdir()) / f"walle_ptt_{int(time.time() * 1000)}.wav"
        cmds = [
            f"open new Type waveaudio Alias {self.ALIAS}",
            f"set {self.ALIAS} time format ms bitspersample 16 channels 1 alignment 2 samplespersec 16000 bytespersec 32000",
            f"record {self.ALIAS}",
        ]
        for cmd in cmds:
            code, msg = self._mci(cmd)
            if code != 0:
                self._mci(f"close {self.ALIAS}")
                self.last_error = msg or "No microphone available"
                self.is_recording = False
                return False
        self.is_recording = True
        self.started_at = time.monotonic()
        return True

    def stop_and_read_wav(self) -> bytes | None:
        if not self.is_recording:
            return None
        self.is_recording = False
        wav_path = self._tmp_wav
        self._tmp_wav = None
        try:
            self._mci(f"stop {self.ALIAS}")
            if wav_path is not None:
                code, msg = self._mci(f'save {self.ALIAS} "{wav_path}"')
                if code != 0:
                    self.last_error = msg
                    return None
                data = wav_path.read_bytes()
                return data if len(data) > 44 else None
            return None
        finally:
            self._mci(f"close {self.ALIAS}")
            if wav_path is not None and wav_path.exists():
                try:
                    wav_path.unlink()
                except OSError:
                    pass

    def close(self) -> None:
        if self.is_recording:
            self._mci(f"stop {self.ALIAS}")
            self.is_recording = False
        self._mci(f"close {self.ALIAS}")
        if self._tmp_wav is not None and self._tmp_wav.exists():
            try:
                self._tmp_wav.unlink()
            except OSError:
                pass


def _normalize_walle_name(text: str) -> str:
    """Map common STT spellings and Whisper mishearings cleanly to WALL-E."""
    stripped = text.strip()
    if re.fullmatch(r"hourly[.!?]*", stripped, flags=re.IGNORECASE):
        punct = stripped[-1] if stripped and stripped[-1] in ".!?" else ""
        return f"WALL-E{punct}"
    out = re.sub(
        r"\b(?:wall[\s-]?e|wally|walley|wallie|walle|wolly|wollie|wiley|ollie|walleigh)\b",
        "WALL-E",
        text,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\s+for\s+lee([.!?]*)$",
        r", WALL-E\1",
        out,
        flags=re.IGNORECASE,
    )
    return out


class VoiceTranscriber:
    """Background STT worker: Voicebox Whisper -> faster-whisper -> SpeechRecognition."""

    def __init__(self, voicebox_url: str | None = VOICEBOX_URL) -> None:
        self.voicebox_url = voicebox_url.rstrip("/") if voicebox_url else None
        self._lock = threading.Lock()
        self.is_transcribing = False
        self.last_transcript = ""
        self.last_error: str | None = None
        self.last_backend = ""
        self._pending: tuple[str, np.ndarray, float] | None = None
        self._q: queue.Queue[tuple[bytes, np.ndarray, float]] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._http = requests.Session()
        self._http.trust_env = False
        self._fw_model: Any = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="VoiceTranscriber", daemon=True)
        self._thread.start()

    def submit(self, wav_bytes: bytes, frame_bgr: np.ndarray, brightness: float) -> None:
        with self._lock:
            self.is_transcribing = True
            self.last_error = None
        try:
            self._q.get_nowait()
        except queue.Empty:
            pass
        try:
            self._q.put_nowait((wav_bytes, frame_bgr.copy(), brightness))
        except queue.Full:
            pass

    def pop_transcript(self) -> tuple[str, np.ndarray, float] | None:
        with self._lock:
            item = self._pending
            self._pending = None
            return item

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    wav_bytes, frame_bgr, brightness = self._q.get(timeout=0.25)
                except queue.Empty:
                    continue
                text, backend, err = self._transcribe(wav_bytes)
                if text:
                    print(f'[Voice] Heard ({backend}): "{text}"', flush=True)
                elif err:
                    print(f"[Voice] STT note: {err}", flush=True)
                with self._lock:
                    self.is_transcribing = False
                    self.last_error = err
                    if text:
                        self.last_transcript = text
                        self.last_backend = backend
                        self._pending = (text, frame_bgr, brightness)
        finally:
            self._http.close()

    def _transcribe(self, wav_bytes: bytes) -> tuple[str, str, str | None]:
        # Tier 1: Voicebox local Whisper endpoints (/transcribe verified live)
        if self.voicebox_url:
            endpoints = [
                ("/transcribe", {"language": "en", "model": "base"}),
                ("/v1/audio/transcriptions", {"model": "whisper-1"}),
            ]
            for ep, data_field in endpoints:
                try:
                    resp = self._http.post(
                        f"{self.voicebox_url}{ep}",
                        files={"file": ("mic.wav", wav_bytes, "audio/wav")},
                        data=data_field,
                        timeout=18.0,
                    )
                    if resp.ok:
                        payload = resp.json()
                        raw_txt = str(payload.get("text") or payload.get("transcription") or "").strip()
                        txt = _normalize_walle_name(raw_txt)
                        if txt:
                            return txt, "Voicebox Whisper", None
                except requests.RequestException:
                    break
                except Exception:  # noqa: BLE001
                    pass

        # Tier 2: Optional local faster-whisper if installed
        try:
            from faster_whisper import WhisperModel

            if self._fw_model is None:
                self._fw_model = WhisperModel("tiny.en", compute_type="int8")
            tmp = Path(tempfile.gettempdir()) / f"walle_fw_{int(time.time() * 1000)}.wav"
            try:
                tmp.write_bytes(wav_bytes)
                segs, _ = self._fw_model.transcribe(str(tmp), beam_size=1)
                txt = _normalize_walle_name(" ".join(s.text.strip() for s in segs).strip())
                if txt:
                    return txt, "faster-whisper", None
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass

        # Tier 3: Pure-Python SpeechRecognition fallback
        try:
            import speech_recognition as sr

            rec = sr.Recognizer()
            with sr.AudioFile(io.BytesIO(wav_bytes)) as src:
                audio_data = rec.record(src)
            txt = _normalize_walle_name(str(rec.recognize_google(audio_data)).strip())
            if txt:
                return txt, "SpeechRecognition", None
            return "", "", "No speech detected"
        except Exception as exc:  # noqa: BLE001
            name = type(exc).__name__
            if name == "UnknownValueError":
                return "", "", "Didn't catch that - try speaking closer"
            if name == "RequestError":
                return "", "", "Offline STT unavailable (start Voicebox)"
            return "", "", f"STT error: {str(exc)[:42]}"

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)


# ==============================================================================
# 5. 50 HZ SERVO ANIMATOR + CALIBRATION + DYNAMIC ESP32 SERIAL
# ==============================================================================


def list_serial_ports() -> tuple[list[dict[str, str]], bool]:
    """Return (available_com_ports, pyserial_installed) safely."""
    try:
        import serial.tools.list_ports

        ports = []
        for p in serial.tools.list_ports.comports():
            ports.append({"device": str(p.device), "description": str(p.description or "")})
        return ports, True
    except Exception:  # noqa: BLE001
        return [], False


class ServoAnimator:
    """Smooth 50 Hz keyframe engine driving 4 servos (eyes + eyebrows) + optional ESP32 serial."""

    def __init__(self, port: str | None = None, baud: int = 115200) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._config: dict[str, dict[str, Any]] = {ch: dict(cfg) for ch, cfg in SERVO_CONFIG.items()}
        self._load_calibration_locked()

        self._serial: Any = None
        self._port: str | None = None
        self._baud: int = baud
        self._serial_error: str | None = None
        if port:
            self.connect_serial(port, baud)

        self._base_norm: dict[str, float] = {ch: 0.0 for ch in self._config}
        self._output: dict[str, float] = {ch: float(cfg["neutral"]) for ch, cfg in self._config.items()}
        self._manual_mode = False
        self._manual_targets: dict[str, float] = dict(self._output)

        self._emotion = "neutral"
        self._seq: list[tuple[dict[str, float], float, float]] = []
        self._seq_i = 0
        self._kf_start = dict(self._base_norm)
        self._kf_t = 0.0
        self._playing = False

        self._gaze_bias = 0.0
        self._gaze_y = 0.0
        self._thinking = False
        self._listening = False
        self._speech_level = 0.0

        self._next_blink = time.monotonic() + 3.5
        self._blink_p = -1.0
        self._double_blink = False

    def _load_calibration_locked(self) -> None:
        if not CALIBRATION_FILE.exists():
            return
        try:
            raw = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._apply_config_locked(raw)
        except Exception as exc:  # noqa: BLE001
            print(f"[Servo] Could not read calibration file ({exc}) -> using defaults", flush=True)

    def _apply_config_locked(self, new_cfg: dict[str, Any]) -> None:
        for ch, cur in self._config.items():
            upd = new_cfg.get(ch)
            if not isinstance(upd, dict):
                continue
            lo = float(upd.get("min", cur["min"]))
            hi = float(upd.get("max", cur["max"]))
            if hi < lo:
                lo, hi = hi, lo
            lo = _clamp(lo, 0.0, 180.0)
            hi = _clamp(hi, 0.0, 180.0)
            neu = _clamp(float(upd.get("neutral", cur["neutral"])), lo, hi)
            inv = bool(upd.get("invert", cur.get("invert", False)))
            cur.update({"min": lo, "neutral": neu, "max": hi, "invert": inv})

    def get_config(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {ch: dict(cfg) for ch, cfg in self._config.items()}

    def update_config(self, new_cfg: dict[str, Any], save: bool = False) -> dict[str, dict[str, Any]]:
        with self._lock:
            self._apply_config_locked(new_cfg)
            for ch, cfg in self._config.items():
                self._manual_targets[ch] = _clamp(self._manual_targets[ch], float(cfg["min"]), float(cfg["max"]))
                self._output[ch] = _clamp(self._output[ch], float(cfg["min"]), float(cfg["max"]))
            snapshot = {ch: dict(cfg) for ch, cfg in self._config.items()}
        if save:
            self.save_calibration()
        return snapshot

    def save_calibration(self) -> Path:
        cfg = self.get_config()
        CALIBRATION_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return CALIBRATION_FILE

    def connect_serial(self, port: str, baud: int | None = None) -> tuple[bool, str]:
        target_port = port.strip()
        target_baud = baud or self._baud
        self.disconnect_serial()
        if not target_port:
            return False, "No COM port specified"
        try:
            import serial  # Lazy import so pyserial isn't needed in placeholder mode

            ser = serial.Serial(target_port, target_baud, timeout=0.05)
            with self._lock:
                self._serial = ser
                self._port = target_port
                self._baud = target_baud
                self._serial_error = None
            print(f"[Serial] Connected to ESP32 on {target_port} @ {target_baud}", flush=True)
            return True, f"Connected to {target_port}"
        except ImportError:
            msg = "pyserial not installed (pip install pyserial in .venv)"
            with self._lock:
                self._serial_error = msg
            return False, msg
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            with self._lock:
                self._serial_error = msg
            return False, msg

    def disconnect_serial(self) -> None:
        with self._lock:
            ser = self._serial
            self._serial = None
            self._port = None
            self._serial_error = None
        if ser is not None:
            try:
                ser.close()
            except Exception:  # noqa: BLE001
                pass

    def serial_status(self) -> dict[str, Any]:
        ports, has_pyserial = list_serial_ports()
        with self._lock:
            return {
                "connected": self._serial is not None,
                "port": self._port or "",
                "baud": self._baud,
                "pyserial_available": has_pyserial,
                "error": self._serial_error,
                "ports": ports,
            }

    def set_manual_mode(self, enabled: bool) -> bool:
        with self._lock:
            if enabled and not self._manual_mode:
                self._manual_targets = dict(self._output)
            self._manual_mode = bool(enabled)
            return self._manual_mode

    def is_manual_mode(self) -> bool:
        with self._lock:
            return self._manual_mode

    def set_manual_angles(self, angles: dict[str, float]) -> dict[str, float]:
        with self._lock:
            for ch, cfg in self._config.items():
                if ch in angles:
                    val = float(angles[ch])
                    self._manual_targets[ch] = _clamp(val, float(cfg["min"]), float(cfg["max"]))
            return dict(self._manual_targets)

    def center_all(self) -> dict[str, float]:
        with self._lock:
            for ch, cfg in self._config.items():
                self._manual_targets[ch] = float(cfg["neutral"])
                self._base_norm[ch] = 0.0
            self._playing = False
            self._emotion = "neutral"
            return dict(self._manual_targets)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="ServoAnimator", daemon=True)
        self._thread.start()

    def play_emotion(self, emotion: str, gaze: str = "center") -> None:
        key = emotion if emotion in EMOTION_PRESETS else "curious"
        bias = GAZE_BIAS.get(gaze, {})
        adjusted = []
        for targets, dur, hold in EMOTION_PRESETS[key]:
            t = {ch: _clamp(targets.get(ch, 0.0) + bias.get(ch, 0.0), -1.0, 1.0) for ch in self._config}
            adjusted.append((t, dur, hold))
        with self._lock:
            self._emotion = key
            self._seq = adjusted
            self._seq_i = 0
            self._kf_start = dict(self._base_norm)
            self._kf_t = 0.0
            self._playing = True

    def set_gaze_offset(self, pan_delta: float, tilt_norm: float = 0.0) -> None:
        """Smooth horizontal & vertical eye asymmetry from live tracking."""
        with self._lock:
            self._gaze_bias = _clamp(pan_delta / 90.0, -0.22, 0.22)
            self._gaze_y = _clamp(tilt_norm, -1.0, 1.0)

    def set_activity_state(self, thinking: bool = False, listening: bool = False, speech_level: float = 0.0) -> None:
        with self._lock:
            self._thinking = bool(thinking)
            self._listening = bool(listening)
            self._speech_level = _clamp(float(speech_level), 0.0, 1.0)

    def get_state(self) -> tuple[str, dict[str, float]]:
        with self._lock:
            return self._emotion, dict(self._output)

    def get_visual_angles(self) -> dict[str, float]:
        with self._lock:
            return {ch: servo_deg_to_visual_deg(ch, self._output[ch], self._config) for ch in self._config}

    def _loop(self) -> None:
        dt = 1.0 / SERVO_HZ
        t_start = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            t_alive = now - t_start
            ser = None
            with self._lock:
                if self._manual_mode:
                    for ch, cfg in self._config.items():
                        lo, hi = float(cfg["min"]), float(cfg["max"])
                        tgt = _clamp(self._manual_targets[ch], lo, hi)
                        self._output[ch] = _clamp(self._output[ch] + (tgt - self._output[ch]) * 0.28, lo, hi)
                else:
                    if self._playing and self._seq_i < len(self._seq):
                        targets, dur, hold = self._seq[self._seq_i]
                        self._kf_t += dt
                        if self._kf_t <= dur:
                            u = _clamp(self._kf_t / max(0.01, dur), 0.0, 1.0)
                            alpha = u * u * (3.0 - 2.0 * u)
                            for ch, tgt in targets.items():
                                self._base_norm[ch] = self._kf_start[ch] + (tgt - self._kf_start[ch]) * alpha
                        elif self._kf_t <= dur + hold:
                            for ch, tgt in targets.items():
                                self._base_norm[ch] = tgt
                        else:
                            self._seq_i += 1
                            self._kf_t = 0.0
                            self._kf_start = dict(self._base_norm)
                            if self._seq_i >= len(self._seq):
                                self._playing = False
                    else:
                        for ch in self._config:
                            self._base_norm[ch] += (0.0 - self._base_norm[ch]) * 0.035

                    blink = 0.0
                    if not self._playing:
                        if now >= self._next_blink and self._blink_p < 0.0:
                            self._blink_p = 0.0
                            self._double_blink = random.random() < 0.22
                        if self._blink_p >= 0.0:
                            self._blink_p += dt / 0.26
                            if self._blink_p >= 1.0:
                                self._blink_p = -1.0
                                if self._double_blink:
                                    self._double_blink = False
                                    self._next_blink = now + 0.14
                                else:
                                    self._next_blink = now + random.uniform(3.6, 7.2)
                            else:
                                blink = math.sin(self._blink_p * math.pi) * 0.34

                    # Live state expressiveness (strictly one-sided physical safe limits)
                    think_brow_l = think_brow_r = think_eye_l = think_eye_r = 0.0
                    listen_brow = 0.0
                    if self._thinking and not self._playing:
                        wave = 0.5 + 0.5 * math.sin(t_alive * 3.4)
                        think_brow_l = 0.38 * wave
                        think_brow_r = 0.38 * (1.0 - wave)
                        think_eye_l = -0.18 * (1.0 - wave)
                        think_eye_r = -0.18 * wave
                    elif self._listening and not self._playing:
                        listen_brow = 0.34

                    speech_brow = 0.16 * self._speech_level
                    speech_eye = -0.06 * self._speech_level

                    eye_sway_l = -0.04 * (0.5 + 0.5 * math.sin(t_alive * 0.85))
                    eye_sway_r = -0.04 * (0.5 - 0.5 * math.sin(t_alive * 0.85))
                    brow_breath = 0.035 * (0.5 + 0.5 * math.sin(t_alive * 0.70))
                    gaze_l = -max(0.0, self._gaze_bias)
                    gaze_r = -max(0.0, -self._gaze_bias)
                    look_down = -max(0.0, self._gaze_y) * 0.14

                    norm_cmd = {
                        "eye_left": _clamp(self._base_norm["eye_left"] + eye_sway_l - blink * 0.28 + gaze_l + look_down + think_eye_l + speech_eye, -1.0, 0.0),
                        "eye_right": _clamp(self._base_norm["eye_right"] + eye_sway_r - blink * 0.28 + gaze_r + look_down + think_eye_r + speech_eye, -1.0, 0.0),
                        "brow_left": _clamp(self._base_norm["brow_left"] + brow_breath + max(0.0, self._gaze_bias) * 0.35 + think_brow_l + listen_brow + speech_brow, 0.0, 1.0),
                        "brow_right": _clamp(self._base_norm["brow_right"] + brow_breath + max(0.0, -self._gaze_bias) * 0.35 + think_brow_r + listen_brow + speech_brow, 0.0, 1.0),
                    }
                    for ch, val in norm_cmd.items():
                        self._output[ch] = pose_to_servo_deg(ch, val, self._config)
                out = dict(self._output)
                ser = self._serial

            if ser is not None:
                pkt = f"L:{out['eye_left']:.1f},R:{out['eye_right']:.1f},BL:{out['brow_left']:.1f},BR:{out['brow_right']:.1f}\n"
                try:
                    ser.write(pkt.encode("ascii"))
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        self._serial_error = str(exc)

            self._stop.wait(max(0.001, dt - (time.monotonic() - now)))

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.disconnect_serial()


# ==============================================================================
# 6. LEGACY OPENCV HUD & REAL-TIME ROBOT CONTROLLER
# ==============================================================================

WINDOW_TITLE = "WALL-E Vision & Animatronic Control (ROCO507)"
KEY_EMOTIONS = {
    ord("1"): ("neutral", "none"),
    ord("2"): ("curious", "curious_beep"),
    ord("3"): ("happy", "happy_chirp"),
    ord("4"): ("shocked", "whoa"),
    ord("5"): ("sad", "sad_whir"),
    ord("6"): ("confused", "confused_trill"),
    ord("7"): ("excited", "ooh"),
}


def _draw_eye_pod(canvas: np.ndarray, cx: int, cy: int, eye_visual_deg: float, brow_visual_deg: float, is_left: bool, glow: bool) -> tuple[int, int]:
    """Draw one eye pod + hinged temple eyebrow using exact mechanical angle deflections."""
    eye_deg = min(0.0, float(eye_visual_deg))
    brow_deg = max(0.0, float(brow_visual_deg))
    cx_eff = int(round(cx + (-0.28 if is_left else 0.28) * abs(eye_deg)))
    cy_eff = int(round(cy + 0.14 * abs(eye_deg)))

    cv2_angle = eye_deg if is_left else -eye_deg
    box = np.int32(cv2.boxPoints(((cx_eff, cy_eff), (104, 78), cv2_angle)))
    cv2.fillPoly(canvas, [box], (92, 102, 114))
    cv2.polylines(canvas, [box], True, (195, 205, 215), 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx_eff, cy_eff), 27, (45, 50, 58), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx_eff, cy_eff), 27, (90, 225, 255) if glow else (150, 175, 195), 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx_eff, cy_eff), 11, (35, 165, 245), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx_eff - 4, cy_eff - 4), 4, (240, 250, 255), -1, cv2.LINE_AA)

    hx, hy = (cx_eff - 44 if is_left else cx_eff + 44), cy_eff - 48
    rad = math.radians(brow_deg)
    dx = 1.0 if is_left else -1.0
    tx, ty = int(round(hx + dx * 74.0 * math.cos(rad))), int(round(hy - 74.0 * math.sin(rad)))
    cv2.line(canvas, (hx, hy), (tx, ty), (235, 175, 65), 7, cv2.LINE_AA)
    cv2.circle(canvas, (hx, hy), 5, (230, 235, 245), -1, cv2.LINE_AA)
    return tx, ty


def render_dashboard(
    left: np.ndarray, right: np.ndarray, l_fps: float, r_fps: float, l_ok: bool, r_ok: bool,
    bright: float, motion: float, angles: dict[str, float], emotion: str, speaking: bool,
    vlm_status: tuple[str, str], model: str, res: VLMResult | None,
    auto_vlm: bool, tts_on: bool, muted: bool, stereo: bool, esp_connected: bool,
    tts_label: str | None = None,
    is_recording: bool = False,
    is_transcribing: bool = False,
    last_heard: str = "",
    stt_error: str | None = None,
    servo_cfg: dict[str, dict[str, Any]] | None = None,
) -> np.ndarray:
    W, H = 640, 360
    canvas = np.zeros((H * 2, W * 2, 3), dtype=np.uint8)
    cfg_map = servo_cfg or SERVO_CONFIG

    for i, (frm, title, fps, ok) in enumerate([(left, "LEFT EYE", l_fps, l_ok), (right, "RIGHT EYE", r_fps, r_ok)]):
        p = cv2.resize(frm, (W, H), interpolation=cv2.INTER_AREA)
        ov = p.copy()
        cv2.rectangle(ov, (0, 0), (W, 34), (16, 20, 26), -1)
        p = cv2.addWeighted(ov, 0.72, p, 0.28, 0)
        cv2.circle(p, (16, 17), 6, (70, 210, 110) if ok else (70, 185, 255), -1)
        cv2.putText(p, f"{title} [{'HW' if ok else 'SIM'}]  {fps:4.1f} FPS", (30, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 248), 1, cv2.LINE_AA)
        if i == 1:
            cv2.putText(p, f"Bright:{bright:3.0f}  Motion:{motion:4.1f}", (W - 225, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 215, 240), 1, cv2.LINE_AA)
        canvas[0:H, i * W : (i + 1) * W] = p

    bot_l = np.full((H, W, 3), (24, 28, 34), dtype=np.uint8)
    servo_tag = "ESP32 SERIAL + VIRTUAL (4-CH)" if esp_connected else "VIRTUAL SERVOS (4-CH PLACEHOLDER)"
    cv2.putText(bot_l, servo_tag, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (130, 205, 255), 1, cv2.LINE_AA)
    cv2.putText(bot_l, f"EMOTION: {emotion.upper()}", (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (90, 225, 145) if speaking else (250, 195, 75), 2, cv2.LINE_AA)

    hx, hy = 190, 195
    cv2.line(bot_l, (190, 325), (hx, hy + 36), (115, 130, 145), 14)
    cv2.line(bot_l, (190, 325), (hx, hy + 36), (175, 145, 75), 6)
    cv2.rectangle(bot_l, (150, 320), (230, 340), (75, 85, 95), -1)
    cv2.rectangle(bot_l, (hx - 8, hy - 10), (hx + 8, hy + 10), (130, 140, 152), -1)
    _draw_eye_pod(bot_l, hx - 54, hy, servo_deg_to_visual_deg("eye_left", angles["eye_left"], cfg_map), servo_deg_to_visual_deg("brow_left", angles["brow_left"], cfg_map), True, speaking)
    _draw_eye_pod(bot_l, hx + 54, hy, servo_deg_to_visual_deg("eye_right", angles["eye_right"], cfg_map), servo_deg_to_visual_deg("brow_right", angles["brow_right"], cfg_map), False, speaking)

    for idx, (ch, cfg) in enumerate(cfg_map.items()):
        lo, neu, hi = float(cfg["min"]), float(cfg["neutral"]), float(cfg["max"])
        y = 78 + idx * 58
        val = angles[ch]
        ratio = _clamp((val - lo) / max(1.0, hi - lo), 0.0, 1.0)
        inv_tag = " INV" if cfg.get("invert", False) else ""
        cv2.putText(bot_l, f"{ch:<10s} {val:5.1f} deg  [{lo:.0f}..{hi:.0f}{inv_tag}]", (365, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 222, 232), 1, cv2.LINE_AA)
        cv2.rectangle(bot_l, (365, y + 8), (585, y + 23), (48, 54, 64), -1)
        cv2.rectangle(bot_l, (365, y + 8), (365 + int(220 * ratio), y + 23), (75, 190, 245), -1)
        nx = 365 + int(220 * ((neu - lo) / max(1.0, hi - lo)))
        cv2.line(bot_l, (nx, y + 6), (nx, y + 25), (245, 245, 245), 1)
    cv2.putText(bot_l, "Neck servos: deferred (edit calibration in Web Servo Studio)", (365, 336), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 155, 175), 1, cv2.LINE_AA)
    canvas[H : H * 2, 0:W] = bot_l

    bot_r = np.full((H, W, 3), (20, 24, 30), dtype=np.uint8)
    s_code, s_detail = vlm_status
    s_col = {"ready": (75, 215, 120), "thinking": (70, 200, 255)}.get(s_code, (75, 95, 245) if s_code in ("offline", "error") else (65, 175, 255))
    cv2.putText(bot_r, f"LOCAL VLM ({model})", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (130, 205, 255), 1, cv2.LINE_AA)
    cv2.circle(bot_r, (24, 54), 6, s_col, -1, cv2.LINE_AA)
    dots = "." * (1 + int(time.monotonic() * 3) % 3) if s_code == "thinking" else ""
    cv2.putText(bot_r, f"Status: {s_code.upper()} - {s_detail}{dots}", (38, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (225, 230, 238), 1, cv2.LINE_AA)

    pills = [
        (f"AUTO:{'ON' if auto_vlm else 'OFF'}", (75, 200, 120) if auto_vlm else (120, 125, 135)),
        (tts_label or f"TTS:{'ON' if tts_on else 'OFF'}", (75, 200, 120) if tts_on else (120, 125, 135)),
        ("MUTED" if muted else "AUDIO:ON", (75, 95, 245) if muted else (75, 200, 120)),
        ("STEREO" if stereo else "1-EYE VLM", (220, 180, 80)),
    ]
    for i, (txt, col) in enumerate(pills):
        px = 16 + i * 144
        cv2.rectangle(bot_r, (px, 74), (px + 132, 98), (38, 44, 54), -1)
        cv2.rectangle(bot_r, (px, 74), (px + 132, 98), col, 1)
        cv2.putText(bot_r, txt, (px + 10, 91), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    y = 122
    has_voice_line = is_recording or is_transcribing or bool(stt_error) or bool(last_heard)
    if is_recording:
        cv2.rectangle(bot_r, (14, 106), (W - 14, 128), (45, 30, 120), -1)
        cv2.putText(bot_r, "REC... speak now, press [V] to send to Wall-E", (22, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 145, 255), 1, cv2.LINE_AA)
        y = 148
    elif is_transcribing:
        cv2.putText(bot_r, "LISTENING: transcribing your speech...", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 220, 255), 1, cv2.LINE_AA)
        y = 148
    elif stt_error:
        cv2.putText(bot_r, f"Mic: {stt_error[:56]}", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (90, 145, 255), 1, cv2.LINE_AA)
        y = 146
    elif last_heard:
        cv2.putText(bot_r, f'You: "{last_heard[:54]}"', (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (135, 215, 255), 1, cv2.LINE_AA)
        y = 146

    if res is None:
        cv2.putText(bot_r, "Press SPACE to scan or [V] to talk to Wall-E...", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 190, 205), 1, cv2.LINE_AA)
    elif res.error:
        cv2.putText(bot_r, f"VLM Error: {res.error[:56]}", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 110, 250), 1, cv2.LINE_AA)
    else:
        cv2.putText(bot_r, f"Object: {res.object_name}", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 235, 140), 2, cv2.LINE_AA)
        y += 24
        max_desc = 1 if has_voice_line else 2
        for line in textwrap.wrap(res.description, width=58)[:max_desc]:
            cv2.putText(bot_r, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 218, 228), 1, cv2.LINE_AA)
            y += 20
        y += 4
        cv2.putText(bot_r, f"Reaction: {res.emotion.upper()} | Sound: {res.sound} | Gaze: {res.gaze}", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 225, 175), 1, cv2.LINE_AA)
        y += 22
        speech_prefix = "Wall-E: " if res.is_reply else "Speech: "
        max_speech = 3 if res.is_reply else 2
        for line in textwrap.wrap(f'{speech_prefix}"{res.speech or "(sound clip only)"}"', width=56)[:max_speech]:
            cv2.putText(bot_r, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 248), 1, cv2.LINE_AA)
            y += 20
        cv2.putText(bot_r, f"Latency: {res.latency_ms:.0f} ms", (16, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (155, 170, 190), 1, cv2.LINE_AA)

    cv2.rectangle(bot_r, (12, 294), (W - 12, H - 12), (30, 36, 44), -1)
    cv2.putText(bot_r, "[Space]Scan [V]Talk [A]Auto [S]Swap [T]TTS [F]FX [M]Mute [Q]Quit", (18, 317), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (200, 215, 232), 1, cv2.LINE_AA)
    cv2.putText(bot_r, "[1]Neutral [2]Curious [3]Happy [4]Shocked [5]Sad [6]Confused [7]Excited", (22, 338), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (160, 195, 225), 1, cv2.LINE_AA)
    canvas[H : H * 2, W : W * 2] = bot_r

    cv2.line(canvas, (W, 0), (W, H * 2), (65, 72, 82), 2)
    cv2.line(canvas, (0, H), (W * 2, H), (65, 72, 82), 2)
    return canvas


class WallEController:
    """Coordinates cameras, tracker, VLM, mood, audio, servos, and Web API cleanly."""

    def __init__(
        self,
        left_cam: EyeCamera,
        right_cam: EyeCamera,
        vlm: LocalVLM,
        audio: WallEAudio,
        servos: ServoAnimator,
        mic: PushToTalkMic,
        transcriber: VoiceTranscriber,
        tracker: VisualTracker,
        mood: WallEMood,
        auto_vlm: bool = True,
        stereo_vlm: bool = False,
        legacy_ui: bool = False,
    ) -> None:
        self.left_cam = left_cam
        self.right_cam = right_cam
        self.vlm = vlm
        self.audio = audio
        self.servos = servos
        self.mic = mic
        self.transcriber = transcriber
        self.tracker = tracker
        self.mood = mood

        self._lock = threading.Lock()
        self.auto_vlm = auto_vlm
        self.stereo_vlm = stereo_vlm
        self.show_hud = True
        self.swap_eyes = False
        self.legacy_ui = legacy_ui
        self.stop_event = threading.Event()

        self._raw_left = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8)
        self._raw_right = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8)
        self._hud_left = self._raw_left.copy()
        self._hud_right = self._raw_right.copy()
        self._l_fps = 0.0
        self._r_fps = 0.0
        self._l_ok = False
        self._r_ok = False
        self._bright = 0.0
        self._motion = 0.0
        self._track = TrackResult()
        self._last_res: VLMResult | None = None
        self._frame_seq = 0

        self._last_submit = 0.0
        self._last_flash = 0.0
        self._avg_bright: float | None = None
        self._recent_spoken: list[tuple[float, str, str]] = []
        self._scene_changed = True
        self._pending_scan = False
        self._pending_chat: deque[tuple[str, str]] = deque()
        self._pending_voice_wav: deque[bytes] = deque()
        self._pending_ptt_toggle = False

    def trigger_scan(self) -> dict[str, Any]:
        with self._lock:
            self._pending_scan = True
        return {"ok": True}

    def submit_chat(self, text: str, source: str = "text") -> dict[str, Any]:
        clean = _normalize_walle_name(text.strip())
        if not clean:
            return {"ok": False, "error": "Empty message"}
        self.mood.record_user_message(clean, source=source)
        with self._lock:
            self._pending_chat.append((clean, source))
        return {"ok": True, "text": clean}

    def submit_browser_voice(self, wav_bytes: bytes) -> dict[str, Any]:
        if len(wav_bytes) <= 44:
            return {"ok": False, "error": "Empty audio clip"}
        with self._lock:
            self._pending_voice_wav.append(wav_bytes)
        return {"ok": True, "bytes": len(wav_bytes)}

    def toggle_ptt(self) -> dict[str, Any]:
        with self._lock:
            self._pending_ptt_toggle = True
        return {"ok": True, "recording": not self.mic.is_recording}

    def trigger_emotion(self, emotion: str, sound: str | None = None) -> dict[str, Any]:
        emo = emotion if emotion in VALID_EMOTIONS else "curious"
        default_snd = {
            "neutral": "none", "curious": "curious_beep", "happy": "happy_chirp",
            "shocked": "whoa", "sad": "sad_whir", "confused": "confused_trill", "excited": "ooh",
        }.get(emo, "curious_beep")
        snd = sound if sound in SOUNDBOARD_CLIPS or sound == "none" else default_snd
        self.servos.play_emotion(emo)
        if snd and snd != "none":
            self.audio.play(snd, "", priority=True)
        self.mood.record_system_note(f"Emotion -> {emo.upper()}", emotion=emo, sound=snd)
        return {"ok": True, "emotion": emo, "sound": snd}

    def play_sound_clip(self, clip: str) -> dict[str, Any]:
        if clip not in SOUNDBOARD_CLIPS:
            return {"ok": False, "error": f"Unknown clip '{clip}'"}
        if clip == "eva_call":
            self.servos.play_emotion("happy")
        elif clip == "ta_da":
            self.servos.play_emotion("excited")
        self.audio.play(clip, "", priority=True)
        self.mood.record_system_note(f"Played soundboard: {clip}", sound=clip)
        return {"ok": True, "clip": clip}

    def toggle_flag(self, key: str) -> dict[str, Any]:
        with self._lock:
            if key == "auto_vlm":
                self.auto_vlm = not self.auto_vlm
            elif key == "hud":
                self.show_hud = not self.show_hud
            elif key == "swap_eyes":
                self.swap_eyes = not self.swap_eyes
            elif key == "stereo_vlm":
                self.stereo_vlm = not self.stereo_vlm
                self.vlm.stereo_mode = self.stereo_vlm
            elif key == "tts":
                self.audio.tts_enabled = not self.audio.tts_enabled
            elif key == "walle_fx":
                self.audio.walle_fx = not self.audio.walle_fx
            elif key == "muted":
                self.audio.muted = not self.audio.muted
            else:
                return {"ok": False, "error": f"Unknown flag '{key}'"}
        self.mood.bump()
        return {"ok": True, "flags": self.get_flags()}

    def get_flags(self) -> dict[str, bool]:
        with self._lock:
            return {
                "auto_vlm": self.auto_vlm,
                "hud": self.show_hud,
                "swap_eyes": self.swap_eyes,
                "stereo_vlm": self.stereo_vlm,
                "tts": self.audio.tts_enabled,
                "walle_fx": self.audio.walle_fx,
                "muted": self.audio.muted,
                "manual_mode": self.servos.is_manual_mode(),
            }

    def get_preview_jpeg(self, eye: str) -> tuple[bytes | None, int]:
        with self._lock:
            seq = self._frame_seq
            frame = self._hud_left if eye == "left" else self._hud_right
            copy_f = frame.copy()
        ok, buf = cv2.imencode(".jpg", copy_f, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        return (buf.tobytes() if ok else None), seq

    def get_live_event(self) -> dict[str, Any]:
        speaking, speech_level, bands = self.audio.get_audio_telemetry()
        emo, angles = self.servos.get_state()
        vis = self.servos.get_visual_angles()
        m_tel = self.mood.snapshot_telemetry()
        s_code, s_detail = self.vlm.status
        with self._lock:
            t = self._track
            data = {
                "angles": {k: round(v, 1) for k, v in angles.items()},
                "visual_deg": {k: round(v, 1) for k, v in vis.items()},
                "emotion": emo,
                "speaking": speaking,
                "speech_level": round(speech_level, 3),
                "audio_bands": [round(b, 3) for b in bands],
                "track": {
                    "target_type": t.target_type,
                    "bbox": [round(c, 3) for c in t.bbox] if t.bbox else None,
                    "face_count": t.face_count,
                    "gaze_x": round(t.gaze_x, 3),
                    "gaze_y": round(t.gaze_y, 3),
                    "confidence": round(t.confidence, 2),
                    "proximity": round(t.proximity, 2),
                },
                "bright": round(self._bright, 1),
                "motion": round(self._motion, 2),
                "fps": {"left": round(self._l_fps, 1), "right": round(self._r_fps, 1)},
                "connected": {"left": self._l_ok, "right": self._r_ok},
                "vlm_status": {"code": s_code, "detail": s_detail, "model": self.vlm.model},
                "mic": {
                    "recording": self.mic.is_recording,
                    "transcribing": self.transcriber.is_transcribing,
                    "error": self.mic.last_error or self.transcriber.last_error,
                },
                "flags": {
                    "auto_vlm": self.auto_vlm,
                    "hud": self.show_hud,
                    "swap_eyes": self.swap_eyes,
                    "stereo_vlm": self.stereo_vlm,
                    "tts": self.audio.tts_enabled,
                    "walle_fx": self.audio.walle_fx,
                    "muted": self.audio.muted,
                    "manual_mode": self.servos.is_manual_mode(),
                },
                "audio_label": self.audio.status_label(),
                "serial_connected": self.servos.serial_status()["connected"],
                **m_tel,
            }
        return data

    def get_full_state(self) -> dict[str, Any]:
        m_full = self.mood.snapshot_full()
        return {
            **m_full,
            "servo_config": self.servos.get_config(),
            "manual_mode": self.servos.is_manual_mode(),
            "models": self.vlm.list_models(refresh=False),
            "current_model": self.vlm.model,
            "serial": self.servos.serial_status(),
            "audio_label": self.audio.status_label(),
            "flags": self.get_flags(),
        }

    def run_loop(self) -> None:
        if self.legacy_ui:
            cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_TITLE, 1280, 720)

        try:
            while not self.stop_event.is_set():
                t0 = time.perf_counter()
                now = time.monotonic()

                left, l_fps, l_ok = self.left_cam.get_latest()
                right, r_fps, r_ok = self.right_cam.get_latest()
                with self._lock:
                    swap = self.swap_eyes
                    stereo = self.stereo_vlm
                    show_hud = self.show_hud
                    auto_vlm = self.auto_vlm
                if swap:
                    left, right = right, left
                    l_fps, r_fps = r_fps, l_fps
                    l_ok, r_ok = r_ok, l_ok

                gray_l = cv2.cvtColor(cv2.resize(left, (160, 120)), cv2.COLOR_BGR2GRAY)
                gray_r = cv2.cvtColor(cv2.resize(right, (160, 120)), cv2.COLOR_BGR2GRAY)
                bright = 0.5 * (float(np.mean(gray_l)) + float(np.mean(gray_r)))

                track = self.tracker.update(left, right)
                motion = track.scene_delta

                if self._avg_bright is None:
                    self._avg_bright = bright
                else:
                    self._avg_bright = 0.92 * self._avg_bright + 0.08 * bright

                if track.face_appeared:
                    self.servos.play_emotion("curious", gaze="center")
                    if auto_vlm and not self.vlm.is_busy():
                        self._scene_changed = True
                        self._last_submit = min(self._last_submit, now - VLM_MIN_INTERVAL)

                if motion > MOTION_THRESHOLD:
                    self._scene_changed = True

                if (
                    bright >= FLASH_BRIGHTNESS
                    and (bright - self._avg_bright) >= FLASH_DELTA
                    and (now - self._last_flash) >= FLASH_COOLDOWN
                ):
                    self._last_flash = now
                    self.servos.play_emotion("curious")
                    self.audio.play("ooh", "")

                # Update 50 Hz servo expressiveness from tracker + thinking/listening/audio envelope
                speaking, speech_level, _ = self.audio.get_audio_telemetry()
                self.servos.set_gaze_offset(track.gaze_x * 20.0, tilt_norm=track.gaze_y)
                self.servos.set_activity_state(
                    thinking=self.vlm.is_thinking,
                    listening=self.mic.is_recording or self.transcriber.is_transcribing,
                    speech_level=speech_level if speaking else 0.0,
                )

                # Update mood solar meter & HUD preview frames
                cur_emo, cur_angles = self.servos.get_state()
                self.mood.tick_solar(bright, cur_emo)
                hud_l = draw_hud_overlay(left, track, "LEFT EYE", l_fps, l_ok, bright, motion, show_hud=show_hud, is_primary=True)
                hud_r = draw_hud_overlay(right, track, "RIGHT EYE", r_fps, r_ok, bright, motion, show_hud=show_hud, is_primary=False)

                with self._lock:
                    self._raw_left = left
                    self._raw_right = right
                    self._hud_left = hud_l
                    self._hud_right = hud_r
                    self._l_fps, self._r_fps = l_fps, r_fps
                    self._l_ok, self._r_ok = l_ok, r_ok
                    self._bright = bright
                    self._motion = motion
                    self._track = track
                    self._frame_seq += 1

                    ptt_toggle = self._pending_ptt_toggle
                    self._pending_ptt_toggle = False
                    scan_req = self._pending_scan
                    self._pending_scan = False
                    chat_item = self._pending_chat.popleft() if self._pending_chat else None
                    wav_item = self._pending_voice_wav.popleft() if self._pending_voice_wav else None

                # Process Web / PTT voice triggers safely on main loop
                if ptt_toggle:
                    if not self.mic.is_recording:
                        if self.mic.start_recording():
                            self.servos.play_emotion("curious")
                    else:
                        wb = self.mic.stop_and_read_wav()
                        if wb:
                            self.transcriber.submit(wb, build_vlm_frame(left, right, stereo=stereo), bright)

                if self.mic.is_recording and (now - self.mic.started_at) >= PTT_MAX_SECONDS:
                    wb = self.mic.stop_and_read_wav()
                    if wb:
                        self.transcriber.submit(wb, build_vlm_frame(left, right, stereo=stereo), bright)

                if wav_item is not None:
                    self.transcriber.submit(wav_item, build_vlm_frame(left, right, stereo=stereo), bright)

                heard_item = self.transcriber.pop_transcript()
                if heard_item is not None:
                    t_text, t_frame, t_bright = heard_item
                    self.mood.record_user_message(t_text, source="voice")
                    self.servos.play_emotion("curious")
                    if self.vlm.submit(t_frame, t_bright, user_prompt=t_text, seen_memory=self.mood.get_memory_list()):
                        self._last_submit = now + 10.0
                        self._scene_changed = False

                if chat_item is not None:
                    c_text, _ = chat_item
                    self.servos.play_emotion("curious")
                    if self.vlm.submit(
                        build_vlm_frame(left, right, stereo=stereo),
                        bright,
                        user_prompt=c_text,
                        seen_memory=self.mood.get_memory_list(),
                    ):
                        self._last_submit = now + 10.0
                        self._scene_changed = False

                if scan_req:
                    if self.vlm.submit(
                        build_vlm_frame(left, right, stereo=stereo),
                        bright,
                        manual=True,
                        seen_memory=self.mood.get_memory_list(),
                    ):
                        self._last_submit = now
                        self._scene_changed = False

                if auto_vlm and not self.mic.is_recording and not self.transcriber.is_transcribing and not self.vlm.is_busy() and not self.audio.is_speaking:
                    since = now - self._last_submit
                    if (self._scene_changed and since >= VLM_MIN_INTERVAL) or since >= VLM_MAX_PERIODIC:
                        if self.vlm.submit(
                            build_vlm_frame(left, right, stereo=stereo),
                            bright,
                            seen_memory=self.mood.get_memory_list(),
                        ):
                            self._last_submit = now
                            self._scene_changed = False

                new_res = self.vlm.pop_result()
                if new_res is not None:
                    self._last_res = new_res
                    if new_res.error is None:
                        self._recent_spoken = [(ts, o, s) for ts, o, s in self._recent_spoken if (now - ts) < SAME_TOPIC_COOLDOWN]
                        is_dup = (
                            not new_res.is_reply
                            and not new_res.is_manual
                            and any(_is_same_topic(new_res.object_name, po, new_res.speech, ps) for _, po, ps in self._recent_spoken)
                        )
                        is_bare_filler = (
                            not new_res.is_reply
                            and not new_res.is_manual
                            and len(new_res.speech.split()) <= 2
                            and not _topic_words(new_res.speech)
                        )
                        self.servos.play_emotion(new_res.emotion, gaze=new_res.gaze)
                        self.mood.record_vlm_result(new_res, muted_dup=is_dup)
                        if is_dup:
                            print(f"[Wall-E] (quiet - same as recent: {new_res.object_name})", flush=True)
                        elif is_bare_filler:
                            print(f"[Wall-E] ({new_res.emotion}) ({new_res.sound})", flush=True)
                            self.audio.play(new_res.sound, "", priority=False)
                        else:
                            tag = "[Reply]" if new_res.is_reply else "[Wall-E]"
                            print(f'{tag} ({new_res.emotion}) "{new_res.speech}"', flush=True)
                            self.audio.play(new_res.sound, new_res.speech, priority=new_res.is_reply)
                            self._recent_spoken.append((now, new_res.object_name, new_res.speech))
                    else:
                        self.mood.record_vlm_result(new_res, muted_dup=False)

                if self.legacy_ui:
                    ui_img = render_dashboard(
                        hud_l, hud_r, l_fps, r_fps, l_ok, r_ok, bright, motion, cur_angles, cur_emo,
                        speaking, self.vlm.status, self.vlm.model, self._last_res,
                        auto_vlm, self.audio.tts_enabled, self.audio.muted, stereo,
                        self.servos.serial_status()["connected"],
                        tts_label=self.audio.status_label(),
                        is_recording=self.mic.is_recording,
                        is_transcribing=self.transcriber.is_transcribing,
                        last_heard=self.transcriber.last_transcript,
                        stt_error=self.mic.last_error or self.transcriber.last_error,
                        servo_cfg=self.servos.get_config(),
                    )
                    cv2.imshow(WINDOW_TITLE, ui_img)
                    key = cv2.waitKey(16) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    if key == ord(" "):
                        self.trigger_scan()
                    elif key in (ord("v"), ord("V")):
                        self.toggle_ptt()
                    elif key in (ord("a"), ord("A")):
                        self.toggle_flag("auto_vlm")
                    elif key in (ord("s"), ord("S")):
                        self.toggle_flag("swap_eyes")
                    elif key in (ord("t"), ord("T")):
                        self.toggle_flag("tts")
                    elif key in (ord("f"), ord("F")):
                        self.toggle_flag("walle_fx")
                    elif key in (ord("m"), ord("M")):
                        self.toggle_flag("muted")
                    elif key in KEY_EMOTIONS:
                        e_name, s_name = KEY_EMOTIONS[key]
                        self.trigger_emotion(e_name, s_name)
                    if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                        break
                else:
                    elapsed = time.perf_counter() - t0
                    self.stop_event.wait(max(0.002, 0.020 - elapsed))
        except KeyboardInterrupt:
            pass
        finally:
            if self.legacy_ui:
                cv2.destroyAllWindows()


# ==============================================================================
# 7. BNL RETRO-FUTURISTIC WEB CONTROL DECK (HTTP + MJPEG + 25 HZ SSE)
# ==============================================================================

WEB_UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>WALL-E // BnL Unit 700 Control Deck</title>
<style>
  :root {
    --bg: #080c12;
    --bg-grid: rgba(56, 189, 248, 0.045);
    --panel: #101722;
    --panel-2: #151f2e;
    --border: #243247;
    --border-bright: #374d6d;
    --amber: #f5a623;
    --amber-dim: rgba(245, 166, 35, 0.16);
    --cyan: #38bdf8;
    --cyan-dim: rgba(56, 189, 248, 0.14);
    --emerald: #34d399;
    --emerald-dim: rgba(52, 211, 153, 0.14);
    --rose: #fb7185;
    --rose-dim: rgba(251, 113, 133, 0.16);
    --text: #e6edf7;
    --muted: #8ea3bf;
    --mono: "Cascadia Mono", "Consolas", "SFMono-Regular", monospace;
    --sans: "Segoe UI", system-ui, -apple-system, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--text);
    font-family: var(--sans); overflow-x: hidden;
    background-image:
      linear-gradient(to right, var(--bg-grid) 1px, transparent 1px),
      linear-gradient(to bottom, var(--bg-grid) 1px, transparent 1px);
    background-size: 32px 32px;
  }
  .app { display: flex; flex-direction: column; min-height: 100vh; padding: 10px 14px 12px; gap: 10px; max-width: 1720px; margin: 0 auto; }

  /* Header Bar */
  .topbar {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    background: linear-gradient(180deg, #131c2a 0%, #0d141f 100%);
    border: 1px solid var(--border); border-radius: 10px; padding: 8px 14px;
    box-shadow: 0 6px 24px rgba(0, 0, 0, 0.35);
  }
  .brand { display: flex; align-items: center; gap: 11px; }
  .bnl-logo {
    width: 38px; height: 38px; border-radius: 9px; background: var(--amber); color: #161108;
    font-weight: 900; font-size: 13px; letter-spacing: -0.5px; display: grid; place-items: center;
    box-shadow: 0 0 18px rgba(245, 166, 35, 0.35); border: 2px solid #ffd07b;
  }
  .brand-title { font-weight: 800; font-size: 15px; letter-spacing: 0.8px; color: #fff; }
  .brand-sub { font-size: 11px; color: var(--amber); font-family: var(--mono); letter-spacing: 0.4px; display: flex; gap: 8px; align-items: center; }

  .top-center { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  .solar-box {
    display: flex; align-items: center; gap: 8px; background: var(--bg); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 8px;
  }
  .solar-label { font-size: 10px; color: var(--muted); font-family: var(--mono); text-transform: uppercase; letter-spacing: 0.5px; }
  .solar-bars { display: flex; gap: 2.5px; }
  .solar-seg { width: 6px; height: 15px; border-radius: 2px; background: #1c2738; transition: background 0.3s; }
  .solar-seg.on { background: var(--amber); box-shadow: 0 0 6px rgba(245, 166, 35, 0.45); }
  .solar-seg.high { background: var(--emerald); box-shadow: 0 0 6px rgba(52, 211, 153, 0.45); }
  .solar-pct { font-family: var(--mono); font-size: 12px; font-weight: 700; color: var(--amber); min-width: 34px; text-align: right; font-variant-numeric: tabular-nums; }

  .status-pill, .pill-btn {
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; border-radius: 7px;
    font-size: 11.5px; font-family: var(--mono); font-weight: 600; border: 1px solid var(--border);
    background: var(--bg); color: var(--muted); cursor: pointer; transition: all 0.14s ease; user-select: none;
  }
  .pill-btn:hover { border-color: var(--border-bright); color: var(--text); transform: translateY(-1px); }
  .pill-btn.active { border-color: rgba(52, 211, 153, 0.55); color: var(--emerald); background: var(--emerald-dim); }
  .pill-btn.amber { border-color: rgba(245, 166, 35, 0.55); color: var(--amber); background: var(--amber-dim); }
  .pill-btn.cyan { border-color: rgba(56, 189, 248, 0.55); color: var(--cyan); background: var(--cyan-dim); }
  .pill-btn.danger { border-color: rgba(251, 113, 133, 0.6); color: var(--rose); background: var(--rose-dim); }
  .led { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); flex-shrink: 0; }
  .led.ok { background: var(--emerald); box-shadow: 0 0 8px var(--emerald); }
  .led.think { background: var(--cyan); box-shadow: 0 0 9px var(--cyan); animation: pulse 0.9s infinite; }
  .led.err { background: var(--rose); box-shadow: 0 0 8px var(--rose); }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }

  select.model-select {
    background: var(--bg); color: var(--cyan); border: 1px solid var(--border); border-radius: 7px;
    padding: 5px 8px; font-family: var(--mono); font-size: 11.5px; font-weight: 600; outline: none; cursor: pointer;
  }
  .top-toggles { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }

  /* Main 2-column grid */
  .main-grid { display: grid; grid-template-columns: 1.38fr 1fr; gap: 10px; flex: 1; min-height: 0; }
  @media (max-width: 1120px) { .main-grid { grid-template-columns: 1fr; } }
  .col-left, .col-right { display: flex; flex-direction: column; gap: 10px; min-height: 0; }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; display: flex; flex-direction: column; gap: 8px;
  }
  .card-hd { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 11px; font-family: var(--mono); color: var(--muted); text-transform: uppercase; letter-spacing: 0.7px; }

  /* Dual Eye Monitors */
  .eyes-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .cam-wrap {
    position: relative; aspect-ratio: 4 / 3; background: #05080d; border: 1px solid var(--border);
    border-radius: 8px; overflow: hidden;
  }
  .cam-wrap img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .cam-badge {
    position: absolute; bottom: 6px; left: 8px; background: rgba(8, 12, 18, 0.78);
    border: 1px solid var(--border); padding: 2px 7px; border-radius: 5px;
    font-family: var(--mono); font-size: 10.5px; color: var(--text); backdrop-filter: blur(4px);
  }
  .telemetry-strip {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    background: var(--bg); border: 1px solid var(--border); border-radius: 7px; padding: 5px 10px;
    font-family: var(--mono); font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums;
  }
  .telemetry-strip b { color: var(--text); }

  /* Lower Left: Animated SVG Wall-E Head + Soundboard */
  .bot-left-grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 10px; flex: 1; }
  @media (max-width: 780px) { .bot-left-grid { grid-template-columns: 1fr; } }

  .head-stage {
    position: relative; background: radial-gradient(circle at 50% 42%, #192434 0%, #0b1018 82%);
    border: 1px solid var(--border); border-radius: 8px; padding: 8px; display: flex; flex-direction: column; align-items: center; justify-content: space-between;
  }
  svg#walle-svg { width: 100%; max-width: 340px; height: 205px; overflow: visible; }
  .viz-row { width: 100%; display: grid; grid-template-columns: 1fr 1fr; gap: 8px; align-items: center; }
  .viz-box { background: rgba(8,12,18,0.8); border: 1px solid var(--border); border-radius: 6px; padding: 4px 7px; }
  .viz-lbl { font-size: 9.5px; font-family: var(--mono); color: var(--muted); margin-bottom: 3px; display: flex; justify-content: space-between; }
  .bars { display: flex; align-items: flex-end; gap: 3px; height: 22px; }
  .bar { flex: 1; background: var(--cyan); border-radius: 2px 2px 0 0; min-height: 2px; transition: height 0.05s linear; opacity: 0.85; }
  .bar.mic { background: var(--amber); }

  .deg-strip { display: flex; gap: 6px; flex-wrap: wrap; justify-content: center; width: 100%; margin-top: 2px; }
  .deg-chip { font-family: var(--mono); font-size: 10.5px; padding: 2px 7px; border-radius: 5px; background: var(--bg); border: 1px solid var(--border); color: var(--text); font-variant-numeric: tabular-nums; }

  .controls-deck { display: flex; flex-direction: column; gap: 8px; justify-content: space-between; }
  .btn-scan {
    width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid #ffd07b;
    background: linear-gradient(135deg, #f5a623 0%, #d9820f 100%); color: #161108;
    font-weight: 800; font-size: 13px; letter-spacing: 0.4px; cursor: pointer;
    box-shadow: 0 4px 16px rgba(245, 166, 35, 0.28); transition: transform 0.12s, box-shadow 0.12s;
  }
  .btn-scan:hover { transform: translateY(-1px); box-shadow: 0 6px 20px rgba(245, 166, 35, 0.42); }
  .btn-scan:active { transform: translateY(0); }

  .emo-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 5px; }
  .emo-btn {
    padding: 6px 8px; border-radius: 6px; border: 1px solid var(--border); background: var(--panel-2);
    color: var(--text); font-size: 11.5px; font-weight: 600; cursor: pointer; text-align: left;
    display: flex; align-items: center; justify-content: space-between; transition: all 0.12s;
  }
  .emo-btn:hover { border-color: var(--cyan); background: #192638; }
  .emo-btn.active { border-color: var(--amber); background: var(--amber-dim); color: #fff; }
  .emo-key { font-family: var(--mono); font-size: 10px; color: var(--muted); }

  .sfx-row { display: flex; gap: 5px; flex-wrap: wrap; }
  .sfx-btn {
    flex: 1; min-width: 72px; padding: 5px 6px; border-radius: 6px; border: 1px solid var(--border);
    background: var(--bg); color: var(--cyan); font-family: var(--mono); font-size: 10.5px; font-weight: 600; cursor: pointer;
  }
  .sfx-btn:hover { border-color: var(--cyan); background: var(--cyan-dim); }

  /* Right Column Tabs */
  .tabs { display: flex; gap: 6px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }
  .tab-btn {
    flex: 1; padding: 7px 10px; border-radius: 7px; border: 1px solid var(--border); background: var(--bg);
    color: var(--muted); font-family: var(--mono); font-size: 11.5px; font-weight: 700; cursor: pointer;
  }
  .tab-btn.active { border-color: var(--cyan); color: #fff; background: var(--cyan-dim); }
  .tab-pane { display: none; flex-direction: column; gap: 9px; flex: 1; min-height: 0; }
  .tab-pane.active { display: flex; }

  /* Chat Feed */
  .chat-feed {
    flex: 1; min-height: 250px; max-height: 410px; overflow-y: auto; padding: 8px;
    background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
    display: flex; flex-direction: column; gap: 8px;
  }
  .msg { max-width: 92%; padding: 8px 10px; border-radius: 8px; font-size: 12.5px; line-height: 1.4; border: 1px solid var(--border); }
  .msg.user { align-self: flex-end; background: #14273c; border-color: #254b73; }
  .msg.walle { align-self: flex-start; background: #171d28; border-color: #2c384e; }
  .msg.system { align-self: center; background: #121720; font-family: var(--mono); font-size: 11px; color: var(--muted); padding: 4px 10px; }
  .msg-meta { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; margin-bottom: 4px; font-family: var(--mono); font-size: 10px; color: var(--muted); }
  .badge { padding: 1px 6px; border-radius: 4px; font-weight: 700; text-transform: uppercase; }
  .badge.obj { background: var(--amber-dim); color: var(--amber); }
  .badge.emo { background: var(--cyan-dim); color: var(--cyan); }
  .badge.lat { background: #1b2434; color: var(--muted); }
  .msg-desc { font-size: 11px; color: var(--muted); margin-top: 3px; }

  .voice-bar { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  .mic-btn {
    padding: 8px 12px; border-radius: 7px; border: 1px solid var(--cyan); background: var(--cyan-dim);
    color: #fff; font-family: var(--mono); font-size: 11.5px; font-weight: 700; cursor: pointer;
  }
  .mic-btn.rec { border-color: var(--rose); background: var(--rose-dim); color: var(--rose); animation: pulse 0.8s infinite; }
  .vad-btn {
    padding: 8px 10px; border-radius: 7px; border: 1px solid var(--border); background: var(--bg);
    color: var(--muted); font-family: var(--mono); font-size: 11px; font-weight: 700; cursor: pointer;
  }
  .vad-btn.on { border-color: var(--emerald); background: var(--emerald-dim); color: var(--emerald); }
  .vu-meter { flex: 1; min-width: 70px; height: 10px; background: var(--bg); border: 1px solid var(--border); border-radius: 99px; overflow: hidden; }
  .vu-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--emerald), var(--amber), var(--rose)); transition: width 0.05s linear; }

  .chat-form { display: flex; gap: 6px; }
  .chat-input {
    flex: 1; background: var(--bg); border: 1px solid var(--border); border-radius: 7px; padding: 8px 10px;
    color: #fff; font-size: 12.5px; outline: none;
  }
  .chat-input:focus { border-color: var(--cyan); }
  .send-btn {
    padding: 8px 14px; border-radius: 7px; border: 1px solid var(--cyan); background: var(--cyan);
    color: #071018; font-weight: 800; font-size: 12px; cursor: pointer;
  }

  .mem-spark { display: grid; grid-template-columns: 1fr 125px; gap: 8px; align-items: center; background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 7px 9px; }
  .mem-chips { display: flex; flex-wrap: wrap; gap: 4px; }
  .mem-chip { font-family: var(--mono); font-size: 10px; padding: 2px 6px; border-radius: 4px; background: var(--panel-2); border: 1px solid var(--border); color: var(--amber); }

  /* Tab 2: Servo Studio */
  .servo-list { display: flex; flex-direction: column; gap: 8px; }
  .srv-card { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; display: flex; flex-direction: column; gap: 6px; }
  .srv-top { display: flex; justify-content: space-between; align-items: center; font-family: var(--mono); font-size: 11.5px; }
  .srv-bar-wrap { position: relative; height: 10px; background: #192230; border-radius: 5px; overflow: hidden; }
  .srv-bar-fill { height: 100%; background: linear-gradient(90deg, #2b8bc4, var(--cyan)); transition: width 0.04s linear; }
  .srv-neu-tick { position: absolute; top: 0; bottom: 0; width: 2px; background: #fff; opacity: 0.85; }
  .srv-slider { width: 100%; accent-color: var(--amber); cursor: pointer; }
  .cal-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; align-items: center; font-family: var(--mono); font-size: 10.5px; color: var(--muted); }
  .cal-row input[type=number] {
    width: 100%; background: var(--panel); border: 1px solid var(--border); border-radius: 4px; color: #fff;
    padding: 3px 5px; font-family: var(--mono); font-size: 11px;
  }
  .studio-actions { display: flex; gap: 6px; flex-wrap: wrap; }

  /* Modal */
  .modal-backdrop { position: fixed; inset: 0; background: rgba(4, 7, 12, 0.78); display: none; place-items: center; z-index: 50; }
  .modal-backdrop.open { display: grid; }
  .modal {
    width: min(440px, 92vw); background: var(--panel); border: 1px solid var(--border-bright);
    border-radius: 12px; padding: 16px; display: flex; flex-direction: column; gap: 10px;
    box-shadow: 0 18px 48px rgba(0, 0, 0, 0.6);
  }
  .toast {
    position: fixed; bottom: 16px; right: 16px; background: #162233; border: 1px solid var(--cyan);
    color: #fff; padding: 8px 14px; border-radius: 8px; font-family: var(--mono); font-size: 11.5px;
    opacity: 0; pointer-events: none; transition: opacity 0.2s; z-index: 60;
  }
  .toast.show { opacity: 1; }
</style>
</head>
<body>
<div class="app">
  <!-- TOP COMMAND BAR -->
  <header class="topbar">
    <div class="brand">
      <div class="bnl-logo">BnL</div>
      <div>
        <div class="brand-title">WALL-E // UNIT 700 CONTROL DECK</div>
        <div class="brand-sub">
          <span id="mood-badge">MOOD: CURIOUS</span>
          <span>•</span>
          <span id="audio-badge">SAPI+FX</span>
        </div>
      </div>
    </div>

    <div class="top-center">
      <div class="solar-box" title="Solar Charge Meter (charges in bright scenes)">
        <span class="solar-label">SOLAR</span>
        <div class="solar-bars" id="solar-bars"></div>
        <span class="solar-pct" id="solar-pct">82%</span>
      </div>

      <div class="status-pill" id="vlm-pill">
        <span class="led" id="vlm-led"></span>
        <span id="vlm-text">VLM STARTING</span>
      </div>

      <select class="model-select" id="model-select" title="Switch Ollama VLM model live"></select>

      <button class="pill-btn" id="esp-btn" title="Connect or configure ESP32 COM port">
        <span class="led" id="esp-led"></span>
        <span id="esp-text">ESP32: VIRTUAL</span>
      </button>
    </div>

    <div class="top-toggles">
      <button class="pill-btn active" data-toggle="auto_vlm">AUTO</button>
      <button class="pill-btn active" data-toggle="hud">HUD</button>
      <button class="pill-btn active" data-toggle="tts">TTS</button>
      <button class="pill-btn active" data-toggle="walle_fx">FX</button>
      <button class="pill-btn" data-toggle="muted">MUTE</button>
      <button class="pill-btn" data-toggle="stereo_vlm">1-EYE</button>
    </div>
  </header>

  <!-- MAIN WORKSPACE -->
  <main class="main-grid">
    <!-- LEFT / CENTER STAGE -->
    <section class="col-left">
      <div class="card">
        <div class="card-hd">
          <span>Binocular Optical Feeds (30 FPS MJPG)</span>
          <button class="pill-btn" data-toggle="swap_eyes" style="padding:3px 8px;font-size:10.5px;">⇄ Swap L/R Eyes</button>
        </div>
        <div class="eyes-grid">
          <div class="cam-wrap">
            <img id="img-left" alt="Left Eye Live Stream"/>
            <div class="cam-badge" id="badge-left">LEFT EYE • -- FPS</div>
          </div>
          <div class="cam-wrap">
            <img id="img-right" alt="Right Eye Live Stream"/>
            <div class="cam-badge" id="badge-right">RIGHT EYE • -- FPS</div>
          </div>
        </div>
        <div class="telemetry-strip">
          <span>TARGET: <b id="tel-target">NONE</b></span>
          <span>PROXIMITY: <b id="tel-prox">0%</b></span>
          <span>MOTION: <b id="tel-motion">0.0</b></span>
          <span>BRIGHTNESS: <b id="tel-bright">0</b></span>
          <span>GAZE: <b id="tel-gaze">(0.00, 0.00)</b></span>
        </div>
      </div>

      <div class="card" style="flex:1;">
        <div class="bot-left-grid">
          <!-- Virtual Animated Wall-E Head + Audio Visualizer -->
          <div class="head-stage">
            <svg id="walle-svg" viewBox="0 0 360 220" aria-label="Virtual Wall-E Head">
              <defs>
                <linearGradient id="metalGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stop-color="#697789"/>
                  <stop offset="50%" stop-color="#485363"/>
                  <stop offset="100%" stop-color="#2c3542"/>
                </linearGradient>
                <linearGradient id="neckGrad" x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stop-color="#6b562e"/>
                  <stop offset="50%" stop-color="#c4943f"/>
                  <stop offset="100%" stop-color="#5d4b29"/>
                </linearGradient>
                <radialGradient id="lensGrad" cx="50%" cy="50%" r="55%">
                  <stop offset="0%" stop-color="#19232f"/>
                  <stop offset="70%" stop-color="#0b1017"/>
                  <stop offset="100%" stop-color="#05080c"/>
                </radialGradient>
              </defs>

              <!-- Mechanical Neck Column -->
              <rect x="135" y="196" width="90" height="16" rx="4" fill="#2a3340" stroke="#475569" stroke-width="1.5"/>
              <rect x="168" y="128" width="24" height="72" rx="6" fill="url(#neckGrad)" stroke="#88692f" stroke-width="1.5"/>
              <rect x="155" y="112" width="50" height="22" rx="6" fill="#3a4555" stroke="#64748b" stroke-width="1.5"/>

              <!-- Left Eye Pod + Hinged Eyebrow (snug around x=122) -->
              <g id="pod-left" transform="translate(122, 108) rotate(0)">
                <path d="M -52,-30 Q -52,-42 -36,-42 L 40,-38 Q 52,-38 52,-24 L 52,24 Q 52,38 36,38 L -34,34 Q -52,32 -52,18 Z"
                      fill="url(#metalGrad)" stroke="#a3b3c6" stroke-width="2.2"/>
                <circle cx="2" cy="0" r="30" fill="url(#lensGrad)" stroke="#1e293b" stroke-width="3"/>
                <circle id="iris-left" cx="2" cy="0" r="24" fill="none" stroke="#38bdf8" stroke-width="2.5" opacity="0.75"/>
                <g id="pupil-left" transform="translate(0, 0)">
                  <circle cx="2" cy="0" r="11" fill="#0ea5e9" opacity="0.88"/>
                  <circle cx="2" cy="0" r="5" fill="#07131d"/>
                  <circle cx="-4" cy="-5" r="3.5" fill="#e0f2fe" opacity="0.9"/>
                </g>
                <!-- Left Eyebrow (hinged outer temple at -44, -44; rotates up only) -->
                <g id="brow-left" transform="translate(-44, -44) rotate(0)">
                  <rect x="-4" y="-5" width="76" height="10" rx="5" fill="#f5a623" stroke="#ffd27a" stroke-width="1.2"/>
                  <circle cx="0" cy="0" r="4.5" fill="#e2e8f0"/>
                </g>
              </g>

              <!-- Right Eye Pod + Hinged Eyebrow (snug around x=238) -->
              <g id="pod-right" transform="translate(238, 108) rotate(0)">
                <path d="M 52,-30 Q 52,-42 36,-42 L -40,-38 Q -52,-38 -52,-24 L -52,24 Q -52,38 -36,38 L 34,34 Q 52,32 52,18 Z"
                      fill="url(#metalGrad)" stroke="#a3b3c6" stroke-width="2.2"/>
                <circle cx="-2" cy="0" r="30" fill="url(#lensGrad)" stroke="#1e293b" stroke-width="3"/>
                <circle id="iris-right" cx="-2" cy="0" r="24" fill="none" stroke="#38bdf8" stroke-width="2.5" opacity="0.75"/>
                <g id="pupil-right" transform="translate(0, 0)">
                  <circle cx="-2" cy="0" r="11" fill="#0ea5e9" opacity="0.88"/>
                  <circle cx="-2" cy="0" r="5" fill="#07131d"/>
                  <circle cx="-8" cy="-5" r="3.5" fill="#e0f2fe" opacity="0.9"/>
                </g>
                <!-- Right Eyebrow (hinged outer temple at +44, -44; extends left, rotates up only) -->
                <g id="brow-right" transform="translate(44, -44) rotate(0)">
                  <rect x="-72" y="-5" width="76" height="10" rx="5" fill="#f5a623" stroke="#ffd27a" stroke-width="1.2"/>
                  <circle cx="0" cy="0" r="4.5" fill="#e2e8f0"/>
                </g>
              </g>
            </svg>

            <div class="viz-row">
              <div class="viz-box">
                <div class="viz-lbl"><span>WALL-E VOICE</span><span id="speak-state">IDLE</span></div>
                <div class="bars" id="voice-bars"></div>
              </div>
              <div class="viz-box">
                <div class="viz-lbl"><span>MIC INPUT</span><span id="mic-state">OFF</span></div>
                <div class="bars" id="mic-bars"></div>
              </div>
            </div>

            <div class="deg-strip">
              <span class="deg-chip" id="deg-l">L: 90.0°</span>
              <span class="deg-chip" id="deg-r">R: 90.0°</span>
              <span class="deg-chip" id="deg-bl">BL: 90.0°</span>
              <span class="deg-chip" id="deg-br">BR: 90.0°</span>
            </div>
          </div>

          <!-- Emotion & Soundboard Deck -->
          <div class="controls-deck">
            <button class="btn-scan" id="btn-scan">SCAN NOW [SPACE]</button>
            <div class="card-hd" style="margin-top:2px;"><span>Expressions</span><span id="emo-active" style="color:var(--amber);">NEUTRAL</span></div>
            <div class="emo-grid" id="emo-grid">
              <button class="emo-btn" data-emo="neutral">Neutral <span class="emo-key">[1]</span></button>
              <button class="emo-btn" data-emo="curious">Curious <span class="emo-key">[2]</span></button>
              <button class="emo-btn" data-emo="happy">Happy <span class="emo-key">[3]</span></button>
              <button class="emo-btn" data-emo="shocked">Shocked <span class="emo-key">[4]</span></button>
              <button class="emo-btn" data-emo="sad">Sad <span class="emo-key">[5]</span></button>
              <button class="emo-btn" data-emo="confused">Confused <span class="emo-key">[6]</span></button>
              <button class="emo-btn" data-emo="excited" style="grid-column:span 2;">Excited <span class="emo-key">[7]</span></button>
            </div>
            <div class="card-hd" style="margin-top:2px;"><span>Soundboard</span></div>
            <div class="sfx-row">
              <button class="sfx-btn" data-sfx="eva_call">EVA Call</button>
              <button class="sfx-btn" data-sfx="ta_da">Ta-Da!</button>
              <button class="sfx-btn" data-sfx="startup_chime">Boot Chime</button>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- RIGHT COLUMN: CONVERSATION & SERVO STUDIO -->
    <section class="col-right card">
      <div class="tabs">
        <button class="tab-btn active" data-tab="chat">CONVERSATION &amp; BRAIN</button>
        <button class="tab-btn" data-tab="servo">SERVO STUDIO &amp; ESP32</button>
      </div>

      <!-- TAB 1: CONVERSATION & PERCEPTION -->
      <div class="tab-pane active" id="tab-chat">
        <div class="chat-feed" id="chat-feed"></div>

        <div class="voice-bar">
          <button class="mic-btn" id="btn-talk">Talk [V]</button>
          <button class="vad-btn" id="btn-vad">Hands-Free VAD: OFF</button>
          <div class="vu-meter" title="Live Microphone Level"><div class="vu-fill" id="vu-fill"></div></div>
        </div>

        <form class="chat-form" id="chat-form">
          <input class="chat-input" id="chat-input" type="text" placeholder="Type anything to ask or tell WALL-E (Enter to send)..." autocomplete="off"/>
          <button class="send-btn" type="submit">Send</button>
        </form>

        <div class="mem-spark">
          <div>
            <div class="card-hd" style="margin-bottom:4px;"><span>Session Object Memory</span></div>
            <div class="mem-chips" id="mem-chips"><span class="mem-chip" style="color:var(--muted);">Scanning room...</span></div>
          </div>
          <div>
            <div class="card-hd" style="margin-bottom:2px;"><span>VLM ms</span><span id="lat-last">--</span></div>
            <svg id="spark-svg" viewBox="0 0 120 34" width="120" height="34" style="display:block;"></svg>
          </div>
        </div>
      </div>

      <!-- TAB 2: SERVO STUDIO & ESP32 CALIBRATION -->
      <div class="tab-pane" id="tab-servo">
        <div class="telemetry-strip">
          <span>LIVE HARDWARE SAFETY CLAMP</span>
          <label style="display:flex;align-items:center;gap:6px;cursor:pointer;color:var(--amber);font-weight:700;">
            <input type="checkbox" id="manual-toggle"/> Manual Servo Override
          </label>
        </div>

        <div class="servo-list" id="servo-list"></div>

        <div class="studio-actions">
          <button class="pill-btn cyan" id="btn-center-all">Center All to Neutral</button>
          <button class="pill-btn active" id="btn-save-cal">Save Calibration JSON</button>
          <button class="pill-btn amber" id="btn-copy-cpp">Copy ESP32 channels[4] C++</button>
        </div>
      </div>
    </section>
  </main>
</div>

<!-- ESP32 SERIAL CONNECTION MODAL -->
<div class="modal-backdrop" id="esp-modal">
  <div class="modal">
    <div class="card-hd" style="font-size:13px;color:#fff;">
      <span>ESP32 USB Serial Connection</span>
      <button class="pill-btn" id="esp-close" style="padding:3px 8px;">Close</button>
    </div>
    <div id="esp-modal-note" style="font-size:12px;color:var(--muted);line-height:1.4;"></div>
    <div style="display:flex;gap:8px;">
      <select class="model-select" id="esp-port-select" style="flex:1;"></select>
      <button class="pill-btn" id="esp-rescan">Rescan</button>
    </div>
    <div style="display:flex;gap:8px;justify-content:flex-end;">
      <button class="pill-btn danger" id="esp-disconnect">Disconnect</button>
      <button class="send-btn" id="esp-connect">Connect @ 115200</button>
    </div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
(() => {
  const $ = (id) => document.getElementById(id);
  const CHANNELS = ["eye_left", "eye_right", "brow_left", "brow_right"];
  const CH_LABELS = {
    eye_left: "CH1 • L (Left Eye)",
    eye_right: "CH0 • R (Right Eye)",
    brow_left: "CH3 • BL (Left Brow)",
    brow_right: "CH2 • BR (Right Brow)",
  };

  let appState = null;
  let lastRev = -1;
  let fetchingState = false;
  let pendingStateFetch = false;
  let isWallESpeaking = false;
  let lastSpokeEndMs = 0;

  // Initialize Solar & Audio Bars
  const solarBarsEl = $("solar-bars");
  for (let i = 0; i < 10; i++) {
    const d = document.createElement("div");
    d.className = "solar-seg";
    solarBarsEl.appendChild(d);
  }
  const voiceBarsEl = $("voice-bars");
  for (let i = 0; i < 8; i++) {
    const b = document.createElement("div");
    b.className = "bar";
    b.style.height = "2px";
    voiceBarsEl.appendChild(b);
  }
  const micBarsEl = $("mic-bars");
  for (let i = 0; i < 16; i++) {
    const b = document.createElement("div");
    b.className = "bar mic";
    b.style.height = "2px";
    micBarsEl.appendChild(b);
  }

  function showToast(msg) {
    const t = $("toast");
    t.textContent = msg;
    t.classList.add("show");
    setTimeout(() => t.classList.remove("show"), 2600);
  }

  async function postJson(url, body = {}) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return res.json();
  }

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.dataset.tab).classList.add("active");
    });
  });

  // Top toggles
  document.querySelectorAll("[data-toggle]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const r = await postJson("/api/toggle", { key: btn.dataset.toggle });
      if (r.flags) applyFlags(r.flags);
    });
  });

  function applyFlags(flags) {
    const setBtn = (k, active, cls = "active") => {
      const el = document.querySelector(`[data-toggle="${k}"]`);
      if (!el) return;
      el.classList.remove("active", "danger", "amber", "cyan");
      if (active) el.classList.add(cls);
      if (k === "stereo_vlm") el.textContent = active ? "STEREO" : "1-EYE";
    };
    setBtn("auto_vlm", flags.auto_vlm);
    setBtn("hud", flags.hud);
    setBtn("tts", flags.tts);
    setBtn("walle_fx", flags.walle_fx);
    setBtn("muted", flags.muted, "danger");
    setBtn("stereo_vlm", flags.stereo_vlm, "amber");
    $("manual-toggle").checked = !!flags.manual_mode;
    document.querySelectorAll(".srv-slider").forEach((s) => { s.disabled = !flags.manual_mode; });
  }

  // Model selector
  $("model-select").addEventListener("change", async (e) => {
    const m = e.target.value;
    await postJson("/api/model", { model: m });
    showToast("Switched Ollama model -> " + m);
  });

  // Emotions & Soundboard
  $("btn-scan").addEventListener("click", () => postJson("/api/scan"));
  document.querySelectorAll("[data-emo]").forEach((btn) => {
    btn.addEventListener("click", () => postJson("/api/emotion", { emotion: btn.dataset.emo }));
  });
  document.querySelectorAll("[data-sfx]").forEach((btn) => {
    btn.addEventListener("click", () => postJson("/api/sound", { clip: btn.dataset.sfx }));
  });

  // Chat Form
  $("chat-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const inp = $("chat-input");
    const txt = inp.value.trim();
    if (!txt) return;
    inp.value = "";
    await postJson("/api/chat", { text: txt });
  });

  // Servo Studio Builder
  function buildServoStudio(cfg, manualMode) {
    const root = $("servo-list");
    root.innerHTML = "";
    CHANNELS.forEach((ch) => {
      const c = cfg[ch];
      const div = document.createElement("div");
      div.className = "srv-card";
      div.innerHTML = `
        <div class="srv-top">
          <span>${CH_LABELS[ch]} ${c.invert ? '<span style="color:var(--amber)">[INV]</span>' : ''}</span>
          <b id="srv-val-${ch}">${c.neutral.toFixed(1)}°</b>
        </div>
        <div class="srv-bar-wrap">
          <div class="srv-bar-fill" id="srv-fill-${ch}" style="width:50%"></div>
          <div class="srv-neu-tick" id="srv-tick-${ch}" style="left:50%"></div>
        </div>
        <input class="srv-slider" id="srv-sld-${ch}" type="range" min="${c.min}" max="${c.max}" step="0.5" value="${c.neutral}" ${manualMode ? "" : "disabled"}/>
        <div class="cal-row">
          <label>Min <input type="number" id="cal-min-${ch}" value="${c.min}" min="0" max="180"/></label>
          <label>Neu <input type="number" id="cal-neu-${ch}" value="${c.neutral}" min="0" max="180"/></label>
          <label>Max <input type="number" id="cal-max-${ch}" value="${c.max}" min="0" max="180"/></label>
          <label style="display:flex;align-items:center;gap:4px;padding-top:14px;">
            <input type="checkbox" id="cal-inv-${ch}" ${c.invert ? "checked" : ""}/> Invert
          </label>
        </div>
      `;
      root.appendChild(div);

      div.querySelector(`#srv-sld-${ch}`).addEventListener("input", (e) => {
        if (!$("manual-toggle").checked) return;
        const angles = {};
        CHANNELS.forEach((k) => { angles[k] = parseFloat($(`srv-sld-${k}`).value); });
        postJson("/api/servo/manual", { enabled: true, angles });
      });

      ["min", "neu", "max", "inv"].forEach((field) => {
        div.querySelector(`#cal-${field}-${ch}`).addEventListener("change", () => applyCalFromInputs(false));
      });
    });
    updateTickPositions(cfg);
  }

  function updateTickPositions(cfg) {
    CHANNELS.forEach((ch) => {
      const c = cfg[ch];
      const tick = $(`srv-tick-${ch}`);
      const sld = $(`srv-sld-${ch}`);
      if (!tick || !sld) return;
      const pct = ((c.neutral - c.min) / Math.max(1, c.max - c.min)) * 100;
      tick.style.left = `${Math.max(0, Math.min(100, pct))}%`;
      sld.min = c.min;
      sld.max = c.max;
    });
  }

  async function applyCalFromInputs(save) {
    const newCfg = {};
    CHANNELS.forEach((ch) => {
      newCfg[ch] = {
        min: parseFloat($(`cal-min-${ch}`).value),
        neutral: parseFloat($(`cal-neu-${ch}`).value),
        max: parseFloat($(`cal-max-${ch}`).value),
        invert: $(`cal-inv-${ch}`).checked,
      };
    });
    const res = await postJson("/api/servo/config", { config: newCfg, save });
    if (res.servo_config) {
      appState.servo_config = res.servo_config;
      updateTickPositions(res.servo_config);
    }
    if (save) showToast("Saved servo_calibration.json");
  }

  $("manual-toggle").addEventListener("change", async (e) => {
    const on = e.target.checked;
    document.querySelectorAll(".srv-slider").forEach((s) => { s.disabled = !on; });
    const angles = {};
    CHANNELS.forEach((k) => { angles[k] = parseFloat($(`srv-sld-${k}`).value); });
    await postJson("/api/servo/manual", { enabled: on, angles });
  });

  $("btn-center-all").addEventListener("click", async () => {
    const res = await postJson("/api/servo/manual", { center: true });
    if (res.angles) {
      CHANNELS.forEach((ch) => { const s = $(`srv-sld-${ch}`); if (s) s.value = res.angles[ch]; });
    }
    showToast("Centered all servos to neutral");
  });

  $("btn-save-cal").addEventListener("click", () => applyCalFromInputs(true));

  $("btn-copy-cpp").addEventListener("click", async () => {
    if (!appState || !appState.servo_config) return;
    const cfg = appState.servo_config;
    const pinOrder = ["eye_right", "eye_left", "brow_right", "brow_left"];
    const keys = { eye_left: "L", eye_right: "R", brow_left: "BL", brow_right: "BR" };
    const lines = pinOrder.map((ch, idx) => {
      const c = cfg[ch];
      return `  {"${keys[ch]}", ${Number(c.min).toFixed(1)}f, ${Number(c.neutral).toFixed(1)}f, ${Number(c.max).toFixed(1)}f, ${Number(c.neutral).toFixed(1)}f}${idx < 3 ? "," : ""} // ${idx}: ${ch}`;
    });
    const snippet = `Channel channels[4] = {\n${lines.join("\n")}\n};`;
    try {
      await navigator.clipboard.writeText(snippet);
      showToast("Copied ESP32 channels[4] C++ snippet!");
    } catch {
      prompt("Copy this into walle_esp32.ino:", snippet);
    }
  });

  // ESP32 Modal
  $("esp-btn").addEventListener("click", async () => {
    $("esp-modal").classList.add("open");
    await refreshSerialModal();
  });
  $("esp-close").addEventListener("click", () => $("esp-modal").classList.remove("open"));
  $("esp-rescan").addEventListener("click", refreshSerialModal);

  async function refreshSerialModal() {
    const r = await postJson("/api/serial", { action: "rescan" });
    const s = r.serial || {};
    const sel = $("esp-port-select");
    sel.innerHTML = "";
    (s.ports || []).forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.device;
      opt.textContent = `${p.device} — ${p.description}`;
      if (s.port === p.device) opt.selected = true;
      sel.appendChild(opt);
    });
    if (!sel.options.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = s.pyserial_available ? "No COM ports detected" : "pyserial not installed in .venv";
      sel.appendChild(opt);
    }
    $("esp-modal-note").textContent = s.error
      ? "Status: " + s.error
      : (s.connected ? `Connected to ${s.port} @ ${s.baud} baud.` : "Select your ESP32 COM port to stream 50 Hz hardware servo angles.");
  }

  $("esp-connect").addEventListener("click", async () => {
    const port = $("esp-port-select").value;
    if (!port) return showToast("Select a COM port first");
    const r = await postJson("/api/serial", { action: "connect", port });
    showToast(r.message || (r.ok ? "Connected" : "Failed"));
    await refreshSerialModal();
  });

  $("esp-disconnect").addEventListener("click", async () => {
    await postJson("/api/serial", { action: "disconnect" });
    showToast("Disconnected ESP32 serial");
    await refreshSerialModal();
  });

  // Refresh full state snapshot when rev increments (in-flight guarded)
  async function fetchFullState() {
    if (fetchingState) {
      pendingStateFetch = true;
      return;
    }
    fetchingState = true;
    try {
      const res = await fetch("/api/state", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      const firstLoad = !appState;
      appState = data;
      lastRev = data.rev;

      // Model dropdown
      const mSel = $("model-select");
      const models = data.models && data.models.length ? data.models : [data.current_model];
      if (mSel.options.length !== models.length || mSel.value !== data.current_model) {
        mSel.innerHTML = "";
        models.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m; opt.textContent = m;
          if (m === data.current_model) opt.selected = true;
          mSel.appendChild(opt);
        });
      }

      if (firstLoad && data.servo_config) {
        buildServoStudio(data.servo_config, data.manual_mode);
      }
      applyFlags(data.flags || {});
      renderChatLog(data.chat_log || []);
      renderMemoryAndSparkline(data.seen_memory || [], data.latency_history || []);
    } catch {
      // Ignore transient abort/network hiccups; SSE or next rev will retry
    } finally {
      fetchingState = false;
      if (pendingStateFetch) {
        pendingStateFetch = false;
        fetchFullState();
      }
    }
  }

  function renderChatLog(items) {
    const feed = $("chat-feed");
    feed.innerHTML = "";
    if (!items.length) {
      feed.innerHTML = `<div class="msg system">Press [Space] to scan, click Talk [V], or type below to talk to WALL-E!</div>`;
      return;
    }
    items.forEach((it) => {
      const div = document.createElement("div");
      div.className = "msg " + it.kind;
      if (it.kind === "system") {
        div.textContent = `[${it.ts}] ${it.text}`;
      } else if (it.kind === "user") {
        div.innerHTML = `<div class="msg-meta"><span>YOU (${it.source.toUpperCase()})</span><span>${it.ts}</span></div><div>${esc(it.text)}</div>`;
      } else {
        const badges = [];
        if (it.object) badges.push(`<span class="badge obj">${esc(it.object)}</span>`);
        if (it.emotion) badges.push(`<span class="badge emo">${esc(it.emotion)}</span>`);
        if (it.latency_ms > 0) badges.push(`<span class="badge lat">${Math.round(it.latency_ms)} ms</span>`);
        div.innerHTML = `
          <div class="msg-meta"><span>WALL-E</span><span>${it.ts}</span>${badges.join("")}</div>
          <div style="font-weight:600;color:#fff;">"${esc(it.text)}"</div>
          ${it.description ? `<div class="msg-desc">${esc(it.description)}</div>` : ""}
        `;
      }
      feed.appendChild(div);
    });
    feed.scrollTop = feed.scrollHeight;
  }

  function renderMemoryAndSparkline(mem, lat) {
    const memEl = $("mem-chips");
    memEl.innerHTML = mem.length
      ? mem.map((m) => `<span class="mem-chip">${esc(m)}</span>`).join("")
      : `<span class="mem-chip" style="color:var(--muted);">Nothing logged yet</span>`;

    const svg = $("spark-svg");
    if (!lat.length) {
      svg.innerHTML = `<line x1="0" y1="28" x2="120" y2="28" stroke="#243247" stroke-width="1"/>`;
      $("lat-last").textContent = "--";
      return;
    }
    $("lat-last").textContent = Math.round(lat[lat.length - 1]) + "ms";
    const maxL = Math.max(1200, ...lat);
    const pts = lat.map((v, i) => {
      const x = lat.length === 1 ? 60 : (i / (lat.length - 1)) * 116 + 2;
      const y = 31 - (v / maxL) * 26;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    svg.innerHTML = `<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${pts}"/>`;
  }

  function esc(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  // Apply 25 Hz SSE Telemetry
  function applyTelemetry(d) {
    if (isWallESpeaking && !d.speaking) lastSpokeEndMs = performance.now();
    isWallESpeaking = !!d.speaking;

    // Header
    $("mood-badge").textContent = "MOOD: " + String(d.mood_label || "Curious").toUpperCase();
    $("audio-badge").textContent = d.audio_label || "SAPI+FX";
    const pct = Math.round(d.solar_charge || 0);
    $("solar-pct").textContent = pct + "%";
    const litCount = Math.round((pct / 100) * 10);
    Array.from(solarBarsEl.children).forEach((seg, idx) => {
      seg.className = "solar-seg" + (idx < litCount ? (pct >= 75 ? " high" : " on") : "");
    });

    const vCode = (d.vlm_status && d.vlm_status.code) || "starting";
    const vLed = $("vlm-led");
    vLed.className = "led " + (vCode === "ready" ? "ok" : vCode === "thinking" ? "think" : "err");
    $("vlm-text").textContent = vCode.toUpperCase() + (d.vlm_status && d.vlm_status.detail ? " • " + d.vlm_status.detail : "");

    const espLed = $("esp-led");
    espLed.className = "led " + (d.serial_connected ? "ok" : "");
    $("esp-text").textContent = d.serial_connected ? "ESP32: LIVE" : "ESP32: VIRTUAL";

    // Camera badges & Telemetry Strip
    $("badge-left").textContent = `LEFT EYE • ${(d.connected && d.connected.left) ? "HW" : "SIM"} ${(d.fps ? d.fps.left : 0).toFixed(1)} FPS`;
    $("badge-right").textContent = `RIGHT EYE • ${(d.connected && d.connected.right) ? "HW" : "SIM"} ${(d.fps ? d.fps.right : 0).toFixed(1)} FPS`;
    const tr = d.track || {};
    $("tel-target").textContent = tr.target_type ? `${tr.target_type.toUpperCase()}${tr.face_count > 0 ? " (" + tr.face_count + ")" : ""}` : "NONE";
    $("tel-prox").textContent = Math.round((tr.proximity || 0) * 100) + "%";
    $("tel-motion").textContent = Number(d.motion || 0).toFixed(1);
    $("tel-bright").textContent = Math.round(d.bright || 0);
    $("tel-gaze").textContent = `(${Number(tr.gaze_x || 0).toFixed(2)}, ${Number(tr.gaze_y || 0).toFixed(2)})`;

    // Virtual SVG Wall-E Head (strict mechanical one-sided angles!)
    const vis = d.visual_deg || {};
    const eyeL = Math.min(0, vis.eye_left || 0);
    const eyeR = Math.min(0, vis.eye_right || 0);
    const browL = Math.max(0, vis.brow_left || 0);
    const browR = Math.max(0, vis.brow_right || 0);
    const shiftL = -0.18 * Math.abs(eyeL);
    const shiftR = 0.18 * Math.abs(eyeR);
    const dropL = 0.12 * Math.abs(eyeL);
    const dropR = 0.12 * Math.abs(eyeR);
    $("pod-left").setAttribute("transform", `translate(${(122 + shiftL).toFixed(1)}, ${(108 + dropL).toFixed(1)}) rotate(${(eyeL).toFixed(2)})`);
    $("pod-right").setAttribute("transform", `translate(${(238 + shiftR).toFixed(1)}, ${(108 + dropR).toFixed(1)}) rotate(${(-eyeR).toFixed(2)})`);
    $("brow-left").setAttribute("transform", `translate(-44, -44) rotate(${(-browL).toFixed(2)})`);
    $("brow-right").setAttribute("transform", `translate(44, -44) rotate(${(browR).toFixed(2)})`);

    const px = ((tr.gaze_x || 0) * 6.5).toFixed(1);
    const py = ((tr.gaze_y || 0) * 5.0).toFixed(1);
    $("pupil-left").setAttribute("transform", `translate(${px}, ${py})`);
    $("pupil-right").setAttribute("transform", `translate(${px}, ${py})`);

    const irisGlow = d.speaking ? (0.65 + 0.35 * (d.speech_level || 0)).toFixed(2) : "0.65";
    const irisColor = d.speaking ? "#34d399" : (d.vlm_status && d.vlm_status.code === "thinking" ? "#f5a623" : "#38bdf8");
    ["iris-left", "iris-right"].forEach((id) => {
      $(id).setAttribute("stroke", irisColor);
      $(id).setAttribute("opacity", irisGlow);
    });

    // Voice output visualizer bars
    $("speak-state").textContent = d.speaking ? "SPEAKING" : "IDLE";
    const bands = d.audio_bands || [];
    Array.from(voiceBarsEl.children).forEach((bar, i) => {
      const h = Math.max(2, Math.round((bands[i] || 0) * 22));
      bar.style.height = h + "px";
    });

    // Angles & Emotions
    const a = d.angles || {};
    $("deg-l").textContent = `L: ${Number(a.eye_left || 90).toFixed(1)}°`;
    $("deg-r").textContent = `R: ${Number(a.eye_right || 90).toFixed(1)}°`;
    $("deg-bl").textContent = `BL: ${Number(a.brow_left || 90).toFixed(1)}°`;
    $("deg-br").textContent = `BR: ${Number(a.brow_right || 90).toFixed(1)}°`;
    $("emo-active").textContent = String(d.emotion || "neutral").toUpperCase();
    document.querySelectorAll("[data-emo]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.emo === d.emotion);
    });

    // Servo Studio Live Telemetry Bars
    if (appState && appState.servo_config) {
      CHANNELS.forEach((ch) => {
        const c = appState.servo_config[ch];
        const v = Number(a[ch] ?? c.neutral);
        const valEl = $(`srv-val-${ch}`);
        const fillEl = $(`srv-fill-${ch}`);
        const sldEl = $(`srv-sld-${ch}`);
        if (valEl) valEl.textContent = v.toFixed(1) + "°";
        if (fillEl) fillEl.style.width = `${Math.max(0, Math.min(100, ((v - c.min) / Math.max(1, c.max - c.min)) * 100))}%`;
        if (sldEl && !$("manual-toggle").checked) sldEl.value = v;
      });
    }

    if (d.flags) applyFlags(d.flags);
    if ((typeof d.rev === "number" && d.rev !== lastRev) || (vCode === "ready" && $("model-select").options.length <= 1)) {
      fetchFullState();
    }
  }

  // SSE + MJPEG socket lifecycle (frees HTTP/1.1 connection pool on hidden/closed tabs)
  let sseSource = null;
  let sseTimer = null;

  function connectSSE() {
    if (sseTimer) {
      clearTimeout(sseTimer);
      sseTimer = null;
    }
    if (sseSource) {
      sseSource.close();
      sseSource = null;
    }
    if (document.hidden) return;
    const es = new EventSource("/api/events");
    sseSource = es;
    es.onmessage = (ev) => {
      try { applyTelemetry(JSON.parse(ev.data)); } catch {}
    };
    es.onerror = () => {
      if (sseSource === es) sseSource = null;
      es.close();
      if (!document.hidden && !sseTimer) {
        sseTimer = setTimeout(() => { sseTimer = null; connectSSE(); }, 1500);
      }
    };
  }

  function startLiveStreams() {
    if (document.hidden) return;
    const t = Date.now();
    const imgL = $("img-left");
    const imgR = $("img-right");
    if (imgL && !imgL.getAttribute("src")) imgL.src = `/stream/left?t=${t}`;
    if (imgR && !imgR.getAttribute("src")) imgR.src = `/stream/right?t=${t}`;
    if (!sseSource) connectSSE();
  }

  function stopLiveStreams() {
    if (sseTimer) {
      clearTimeout(sseTimer);
      sseTimer = null;
    }
    if (sseSource) {
      sseSource.close();
      sseSource = null;
    }
    const imgL = $("img-left");
    const imgR = $("img-right");
    if (imgL) imgL.removeAttribute("src");
    if (imgR) imgR.removeAttribute("src");
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      stopLiveStreams();
    } else {
      fetchFullState();
      startLiveStreams();
    }
  });
  window.addEventListener("pagehide", stopLiveStreams);
  window.addEventListener("beforeunload", stopLiveStreams);

  // =========================================================================
  // Browser Web Audio Recorder: Push-to-Talk + Hands-Free Auto-VAD + Echo Guard
  // =========================================================================
  let audioCtx = null;
  let micStream = null;
  let micProc = null;
  let pttActive = false;
  let vadEnabled = false;
  let vadSpeaking = false;
  let vadSilenceMs = 0;
  let noiseFloor = 0.012;
  let pttChunks = [];
  let vadPreRoll = [];
  let vadUtterance = [];
  let vadTotalSamples = 0;

  async function ensureBrowserMic() {
    if (audioCtx && micStream) return true;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return false;
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
    });
    const AC = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AC();
    if (audioCtx.state === "suspended") await audioCtx.resume();
    const src = audioCtx.createMediaStreamSource(micStream);
    micProc = audioCtx.createScriptProcessor(2048, 1, 1);
    const muteGain = audioCtx.createGain();
    muteGain.gain.value = 0.0;
    micProc.onaudioprocess = onMicAudio;
    src.connect(micProc);
    micProc.connect(muteGain);
    muteGain.connect(audioCtx.destination);
    return true;
  }

  function onMicAudio(ev) {
    const input = ev.inputBuffer.getChannelData(0);
    const sr = audioCtx.sampleRate || 48000;
    let sumSq = 0;
    for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
    const rms = Math.sqrt(sumSq / input.length);

    // Update live Mic VU + 16-bar mic spectrum
    $("vu-fill").style.width = Math.min(100, Math.round(rms * 550)) + "%";
    const step = Math.floor(input.length / 16);
    Array.from(micBarsEl.children).forEach((bar, bi) => {
      let acc = 0;
      for (let j = 0; j < step; j++) acc += Math.abs(input[bi * step + j]);
      const lvl = (acc / Math.max(1, step)) * 90;
      bar.style.height = Math.max(2, Math.min(22, Math.round(lvl))) + "px";
    });

    if (pttActive) {
      pttChunks.push(new Float32Array(input));
      if (pttChunks.length * input.length > sr * 6.5) stopPTTUpload();
      return;
    }

    if (!vadEnabled) return;

    // Echo guard: ignore while Wall-E speaks + 800 ms cooldown
    const echoCool = isWallESpeaking || (performance.now() - lastSpokeEndMs < 800);
    if (echoCool) {
      vadSpeaking = false;
      vadUtterance = [];
      vadTotalSamples = 0;
      vadSilenceMs = 0;
      $("mic-state").textContent = "ECHO GUARD";
      return;
    }

    const chunkMs = (input.length / sr) * 1000;
    if (!vadSpeaking) {
      noiseFloor = 0.96 * noiseFloor + 0.04 * Math.min(rms, 0.05);
      vadPreRoll.push(new Float32Array(input));
      if (vadPreRoll.length > 6) vadPreRoll.shift();
      const onsetThresh = Math.max(0.022, noiseFloor * 2.5);
      $("mic-state").textContent = "LISTENING";
      if (rms > onsetThresh) {
        vadSpeaking = true;
        vadSilenceMs = 0;
        vadUtterance = vadPreRoll.map((c) => c);
        vadUtterance.push(new Float32Array(input));
        vadTotalSamples = vadUtterance.reduce((s, c) => s + c.length, 0);
        $("mic-state").textContent = "HEARING YOU";
      }
    } else {
      vadUtterance.push(new Float32Array(input));
      vadTotalSamples += input.length;
      if (rms < Math.max(0.015, noiseFloor * 1.9)) {
        vadSilenceMs += chunkMs;
      } else {
        vadSilenceMs = 0;
      }
      if (vadSilenceMs >= 900 || vadTotalSamples >= sr * 7.0) {
        const chunks = vadUtterance;
        vadSpeaking = false;
        vadUtterance = [];
        vadTotalSamples = 0;
        vadSilenceMs = 0;
        uploadFloatChunks(chunks, sr);
      }
    }
  }

  function encodeWav16k(chunks, srcRate) {
    const total = chunks.reduce((s, c) => s + c.length, 0);
    const merged = new Float32Array(total);
    let off = 0;
    chunks.forEach((c) => { merged.set(c, off); off += c.length; });

    const dstRate = 16000;
    const outLen = Math.max(1, Math.floor((merged.length * dstRate) / srcRate));
    const pcm = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const pos = (i * srcRate) / dstRate;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = merged[idx] || 0;
      const s1 = merged[Math.min(merged.length - 1, idx + 1)] || 0;
      const val = Math.max(-1, Math.min(1, s0 + (s1 - s0) * frac));
      pcm[i] = val < 0 ? val * 0x8000 : val * 0x7fff;
    }

    const buf = new ArrayBuffer(44 + pcm.length * 2);
    const view = new DataView(buf);
    const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + pcm.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, dstRate, true);
    view.setUint32(28, dstRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, pcm.length * 2, true);
    for (let i = 0; i < pcm.length; i++) view.setInt16(44 + i * 2, pcm[i], true);
    return buf;
  }

  async function uploadFloatChunks(chunks, srcRate) {
    if (!chunks.length) return;
    $("mic-state").textContent = "TRANSCRIBING";
    const wavBuf = encodeWav16k(chunks, srcRate);
    try {
      await fetch("/api/voice", { method: "POST", headers: { "Content-Type": "audio/wav" }, body: wavBuf });
    } finally {
      $("mic-state").textContent = vadEnabled ? "LISTENING" : "OFF";
    }
  }

  async function toggleTalk() {
    if (pttActive) {
      stopPTTUpload();
      return;
    }
    try {
      const ok = await ensureBrowserMic();
      if (!ok) throw new Error("No browser mic");
      pttChunks = [];
      pttActive = true;
      $("btn-talk").classList.add("rec");
      $("btn-talk").textContent = "Recording... Click to Send";
      $("mic-state").textContent = "REC";
    } catch {
      // Clean fallback to server-side Windows MCI mic
      const r = await postJson("/api/ptt");
      $("btn-talk").classList.toggle("rec", !!r.recording);
      $("btn-talk").textContent = r.recording ? "Server Mic REC [V]" : "Talk [V]";
    }
  }

  function stopPTTUpload() {
    pttActive = false;
    $("btn-talk").classList.remove("rec");
    $("btn-talk").textContent = "Talk [V]";
    $("mic-state").textContent = vadEnabled ? "LISTENING" : "OFF";
    if (audioCtx && pttChunks.length) uploadFloatChunks(pttChunks, audioCtx.sampleRate);
    pttChunks = [];
  }

  $("btn-talk").addEventListener("click", toggleTalk);
  $("btn-vad").addEventListener("click", async () => {
    if (!vadEnabled) {
      try {
        const ok = await ensureBrowserMic();
        if (!ok) return showToast("Browser microphone unavailable");
        vadEnabled = true;
        $("btn-vad").classList.add("on");
        $("btn-vad").textContent = "Hands-Free VAD: ON";
        $("mic-state").textContent = "LISTENING";
      } catch {
        showToast("Allow microphone access in your browser for Hands-Free VAD");
      }
    } else {
      vadEnabled = false;
      vadSpeaking = false;
      $("btn-vad").classList.remove("on");
      $("btn-vad").textContent = "Hands-Free VAD: OFF";
      $("mic-state").textContent = "OFF";
    }
  });

  // Global keyboard shortcuts (disabled while typing in inputs/selects)
  document.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    const k = e.key.toLowerCase();
    if (e.code === "Space") { e.preventDefault(); postJson("/api/scan"); }
    else if (k === "v") { e.preventDefault(); toggleTalk(); }
    else if (k === "a") postJson("/api/toggle", { key: "auto_vlm" });
    else if (k === "s") postJson("/api/toggle", { key: "swap_eyes" });
    else if (k === "t") postJson("/api/toggle", { key: "tts" });
    else if (k === "f") postJson("/api/toggle", { key: "walle_fx" });
    else if (k === "m") postJson("/api/toggle", { key: "muted" });
    else if (k >= "1" && k <= "7") {
      const map = { "1": "neutral", "2": "curious", "3": "happy", "4": "shocked", "5": "sad", "6": "confused", "7": "excited" };
      postJson("/api/emotion", { emotion: map[k] });
    }
  });

  fetchFullState().finally(startLiveStreams);
})();
</script>
</body>
</html>
"""


class _QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler], controller: WallEController) -> None:
        self.controller = controller
        super().__init__(server_address, handler_cls)

    def handle_error(self, request: Any, client_address: Any) -> None:  # noqa: ARG002
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError)):
            return
        super().handle_error(request, client_address)


class WallEWebHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, ARG002
        pass

    def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 1024 * 1024))
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def do_GET(self) -> None:  # noqa: N802
        ctrl: WallEController = self.server.controller  # type: ignore[attr-defined]
        path = urlparse(self.path).path
        try:
            if path in ("/", "/index.html"):
                self._send_bytes(WEB_UI_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/state":
                self._send_json(ctrl.get_full_state())
            elif path == "/api/events":
                self._serve_sse(ctrl)
            elif path == "/stream/left":
                self._serve_mjpeg(ctrl, "left")
            elif path == "/stream/right":
                self._serve_mjpeg(ctrl, "right")
            else:
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def do_POST(self) -> None:  # noqa: N802
        ctrl: WallEController = self.server.controller  # type: ignore[attr-defined]
        path = urlparse(self.path).path
        try:
            if path == "/api/voice":
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 8 * 1024 * 1024:
                    self._send_json({"ok": False, "error": "Invalid audio size"}, status=HTTPStatus.BAD_REQUEST)
                    return
                wav_bytes = self.rfile.read(length)
                self._send_json(ctrl.submit_browser_voice(wav_bytes))
                return

            data = self._read_json_body()
            if path == "/api/scan":
                self._send_json(ctrl.trigger_scan())
            elif path == "/api/chat":
                self._send_json(ctrl.submit_chat(str(data.get("text", "")), source="text"))
            elif path == "/api/ptt":
                self._send_json(ctrl.toggle_ptt())
            elif path == "/api/emotion":
                self._send_json(ctrl.trigger_emotion(str(data.get("emotion", "curious")), data.get("sound")))
            elif path == "/api/sound":
                self._send_json(ctrl.play_sound_clip(str(data.get("clip", ""))))
            elif path == "/api/toggle":
                self._send_json(ctrl.toggle_flag(str(data.get("key", ""))))
            elif path == "/api/model":
                model = str(data.get("model", "")).strip()
                ctrl.vlm.set_model(model)
                ctrl.mood.record_system_note(f"Switched VLM model -> {model}")
                self._send_json({"ok": True, "model": ctrl.vlm.model})
            elif path == "/api/servo/manual":
                if data.get("center"):
                    angles = ctrl.servos.center_all()
                    ctrl.mood.bump()
                    self._send_json({"ok": True, "angles": angles})
                    return
                if "enabled" in data:
                    ctrl.servos.set_manual_mode(bool(data["enabled"]))
                angles_in = data.get("angles")
                out_angles = ctrl.servos.set_manual_angles(angles_in) if isinstance(angles_in, dict) else ctrl.servos.get_state()[1]
                ctrl.mood.bump()
                self._send_json({"ok": True, "manual_mode": ctrl.servos.is_manual_mode(), "angles": out_angles})
            elif path == "/api/servo/config":
                new_cfg = data.get("config")
                if not isinstance(new_cfg, dict):
                    self._send_json({"ok": False, "error": "Missing config object"}, status=HTTPStatus.BAD_REQUEST)
                    return
                updated = ctrl.servos.update_config(new_cfg, save=bool(data.get("save", False)))
                ctrl.mood.bump()
                self._send_json({"ok": True, "servo_config": updated})
            elif path == "/api/serial":
                action = str(data.get("action", "rescan")).lower()
                if action == "connect":
                    ok, msg = ctrl.servos.connect_serial(str(data.get("port", "")), int(data.get("baud", 115200)))
                    ctrl.mood.record_system_note(msg)
                    self._send_json({"ok": ok, "message": msg, "serial": ctrl.servos.serial_status()})
                elif action == "disconnect":
                    ctrl.servos.disconnect_serial()
                    ctrl.mood.record_system_note("ESP32 Serial disconnected")
                    self._send_json({"ok": True, "serial": ctrl.servos.serial_status()})
                else:
                    self._send_json({"ok": True, "serial": ctrl.servos.serial_status()})
            else:
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def _serve_sse(self, ctrl: WallEController) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        while not ctrl.stop_event.is_set():
            payload = json.dumps(ctrl.get_live_event())
            self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
            self.wfile.flush()
            ctrl.stop_event.wait(0.04)

    def _serve_mjpeg(self, ctrl: WallEController, eye: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last_seq = -1
        while not ctrl.stop_event.is_set():
            jpg, seq = ctrl.get_preview_jpeg(eye)
            if jpg is not None and seq != last_seq:
                last_seq = seq
                header = (
                    f"--frame\r\n"
                    f"Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpg)}\r\n\r\n"
                ).encode("ascii")
                self.wfile.write(header)
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            ctrl.stop_event.wait(0.032)


class WallEWebServer:
    """Hosts the BnL Web Control Deck on 127.0.0.1:<web_port>."""

    def __init__(self, controller: WallEController, port: int = WEB_PORT) -> None:
        self.controller = controller
        self.port = port
        self._httpd: _QuietHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        self._httpd = _QuietHTTPServer(("127.0.0.1", self.port), WallEWebHandler, self.controller)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="WallEWebServer", daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self.port}/"

    def stop(self) -> None:
        self.controller.stop_event.set()
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:  # noqa: BLE001
                pass
            self._httpd = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)


# ==============================================================================
# 8. CLI ENTRYPOINT
# ==============================================================================


def main() -> None:
    p = argparse.ArgumentParser(description="Wall-E Dual-Eye VLM, Audio, Tracker & BnL Web Control Deck")
    p.add_argument("--left-cam", type=int, default=None, help="Left eye webcam index (auto-detected if omitted)")
    p.add_argument("--right-cam", type=int, default=None, help="Right eye webcam index (auto-detected if omitted)")
    p.add_argument("--model", type=str, default=VLM_MODEL)
    p.add_argument("--port", type=str, default=None, help="Optional ESP32 COM port (e.g. COM3)")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--simulate-cams", action="store_true")
    p.add_argument("--stereo-vlm", action="store_true", help="Send side-by-side stereo image to VLM instead of primary eye")
    p.add_argument("--single-eye-vlm", action="store_true", help="Send single primary-eye frame to VLM (now default)")
    p.add_argument("--voicebox-url", type=str, default=VOICEBOX_URL, help="Local Voicebox API URL (used for Whisper STT & optional TTS)")
    p.add_argument("--voicebox-tts", action="store_true", help="Use Voicebox neural TTS instead of default instant SAPI5 + Wall-E FX")
    p.add_argument("--voicebox-voice", type=str, default=None, help="Voicebox profile name/ID")
    p.add_argument("--voicebox-model", type=str, default=VOICEBOX_MODEL, help="Voicebox TTS model")
    p.add_argument("--no-voicebox", action="store_true", help="Disable Voicebox STT/TTS completely")
    p.add_argument("--no-walle-fx", action="store_true", help="Disable Wall-E robotic voice DSP filter")
    p.add_argument("--no-tts", action="store_true")
    p.add_argument("--no-auto", action="store_true")
    p.add_argument("--list-cams", action="store_true", help="Scan webcams & test 30fps dual capture")
    p.add_argument("--web-port", type=int, default=WEB_PORT, help="BnL Web Control Deck port (default 8765)")
    p.add_argument("--no-browser", action="store_true", help="Do not automatically open the Web Control Deck in a browser")
    p.add_argument("--legacy-ui", action="store_true", help="Also open the classic OpenCV desktop window")
    args = p.parse_args()

    if args.list_cams:
        list_cameras()
        return

    left_idx = LEFT_CAM if args.left_cam is None else args.left_cam
    right_idx = RIGHT_CAM if args.right_cam is None else args.right_cam
    if not args.simulate_cams and (args.left_cam is None or args.right_cam is None):
        found = detect_camera_indices()
        if len(found) >= 3:
            auto_l, auto_r = found[-2], found[-1]
            print(f"[Cameras] Found indices {found}. Auto-selecting external eyes: left={auto_l}, right={auto_r} (override with --left-cam / --right-cam)", flush=True)
        elif len(found) == 2:
            auto_l, auto_r = found[0], found[1]
            print(f"[Cameras] Found indices {found}. Using left={auto_l}, right={auto_r}", flush=True)
        else:
            auto_l, auto_r = LEFT_CAM, RIGHT_CAM
            print(f"[Cameras] Found indices {found}. Falling back to left={auto_l}, right={auto_r}", flush=True)
        if args.left_cam is None:
            left_idx = auto_l
        if args.right_cam is None:
            right_idx = auto_r

    stereo_vlm = bool(args.stereo_vlm) and not args.single_eye_vlm
    ensure_default_sounds()
    left_cam = EyeCamera(left_idx, "LEFT EYE", simulate=args.simulate_cams)
    right_cam = EyeCamera(right_idx, "RIGHT EYE", simulate=args.simulate_cams, open_delay=0.3)
    tracker = VisualTracker()
    print(f"[Tracker] {'YuNet Neural Face + MOG2 active' if tracker.yunet_loaded else 'MOG2 motion tracker active'}", flush=True)

    mood = WallEMood()
    vlm = LocalVLM(model=args.model, stereo_mode=stereo_vlm)
    use_vbx_tts = (bool(args.voicebox_tts) or USE_VOICEBOX_TTS) and not args.no_voicebox
    audio = WallEAudio(
        tts_enabled=not args.no_tts,
        voicebox_url=args.voicebox_url if use_vbx_tts else None,
        voicebox_voice=args.voicebox_voice,
        voicebox_model=args.voicebox_model,
        walle_fx=not args.no_walle_fx,
    )
    servos = ServoAnimator(port=args.port, baud=args.baud)
    mic = PushToTalkMic()
    transcriber = VoiceTranscriber(voicebox_url=None if args.no_voicebox else args.voicebox_url)

    left_cam.start()
    right_cam.start()
    vlm.start()
    audio.start()
    transcriber.start()
    servos.start()
    servos.play_emotion("happy")
    audio.play("startup_chime", "")

    controller = WallEController(
        left_cam=left_cam,
        right_cam=right_cam,
        vlm=vlm,
        audio=audio,
        servos=servos,
        mic=mic,
        transcriber=transcriber,
        tracker=tracker,
        mood=mood,
        auto_vlm=not args.no_auto,
        stereo_vlm=stereo_vlm,
        legacy_ui=bool(args.legacy_ui),
    )

    web_server = WallEWebServer(controller, port=args.web_port)
    url = web_server.start()
    print(f"[WebUI] BnL Control Deck ready -> {url}", flush=True)
    if not args.no_browser and not args.legacy_ui:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        controller.run_loop()
    finally:
        web_server.stop()
        mic.close()
        transcriber.stop()
        vlm.stop()
        audio.stop()
        servos.stop()
        left_cam.stop()
        right_cam.stop()


if __name__ == "__main__":
    main()
