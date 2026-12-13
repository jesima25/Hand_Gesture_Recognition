"""
GestureDeck - Hand Gesture Recognition & Media Control Demo

What it does
  * Detects hand landmarks (21 points per hand) in real time with MediaPipe.
  * Classifies 6 gestures from joint angles (rule-based, no training needed):
        OPEN PALM, FIST, THUMB UP, THUMB DOWN, PEACE, POINT
  * Maps gestures to media actions (play/pause, volume, next/previous track).
  * Hold-to-trigger: a gesture must be held for a moment, with a progress ring,
    so random hand movement never triggers an action.
  * Safe by default: starts in SIMULATION mode (on-screen player only).
    Press L to switch to LIVE mode, which sends real media keys to your PC.

Run
  python gesture_deck.py                  # webcam, simulation mode
  python gesture_deck.py --live           # webcam, real media keys
  python gesture_deck.py --image hand.jpg # test on a single photo
  python gesture_deck.py --camera 1       # use a different camera

Keys (webcam window)
  q = quit   b = learn background (OpenCV mode)   l = toggle LIVE mode
  d = debug overlay   s = save screenshot
"""

import argparse
import math
import os
import platform
import sys
import time
import urllib.request
from collections import Counter, deque

import cv2
import numpy as np

# ----------------------------------------------------------------------
# Settings you can tune
# ----------------------------------------------------------------------
FINGER_STRAIGHT_DEG = 140   # finger counts as "extended" if joint angle > this
THUMB_STRAIGHT_DEG = 150    # thumb straightness
THUMB_REACH = 0.55          # thumb tip distance from index knuckle / palm size
THUMB_VERTICAL = 0.45       # how vertical the thumb must be for up / down
SMOOTH_FRAMES = 8           # look at the last N frames
SMOOTH_MIN = 6              # gesture must win at least this many of N frames
HOLD_ONCE = 0.8             # seconds to hold for one-shot actions
HOLD_REPEAT = 0.4           # seconds before volume starts repeating
REPEAT_EVERY = 0.35         # seconds between volume steps
VOLUME_STEP = 5             # simulated volume change per step

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
FINGERTIPS = (4, 8, 12, 16, 20)

# finger name -> (knuckle, middle joint, tip) landmark ids
FINGERS = {
    "index": (5, 6, 8),
    "middle": (9, 10, 12),
    "ring": (13, 14, 16),
    "pinky": (17, 18, 20),
}

# gesture -> (label on screen, media key for LIVE mode, mode)
ACTIONS = {
    "OPEN_PALM": ("Play / Pause", "playpause", "once"),
    "FIST": ("Mute / Unmute", "volumemute", "once"),
    "THUMB_UP": ("Volume Up", "volumeup", "repeat"),
    "THUMB_DOWN": ("Volume Down", "volumedown", "repeat"),
    "PEACE": ("Next Track", "nexttrack", "once"),
    "POINT": ("Previous Track", "prevtrack", "once"),
}
# OpenCV-only mode cannot see thumb down, so Peace is used for Volume Down there
ACTIONS_CV = dict(ACTIONS)
ACTIONS_CV["PEACE"] = ("Volume Down", "volumedown", "repeat")
GESTURE_NAMES = {
    "OK": "OK sign",
    "THREE": "Three fingers",
    "FOUR": "Four fingers",
    "OPEN_PALM": "Open palm",
    "FIST": "Fist",
    "THUMB_UP": "Thumb up",
    "THUMB_DOWN": "Thumb down",
    "PEACE": "Peace",
    "POINT": "Point",
}


# ----------------------------------------------------------------------
# Geometry + gesture classification (pure functions, easy to test)
# ----------------------------------------------------------------------
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def angle(a, b, c):
    """Angle at point b (degrees) formed by a-b-c. 180 = perfectly straight."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def analyze(pts):
    """pts = 21 (x, y) pixel points. Returns dict with gesture + debug info."""
    palm = max(dist(pts[0], pts[9]), 1e-6)

    angles = {n: angle(pts[m], pts[p], pts[t]) for n, (m, p, t) in FINGERS.items()}
    ext = {n: a > FINGER_STRAIGHT_DEG for n, a in angles.items()}

    thumb_angle = angle(pts[2], pts[3], pts[4])
    thumb_reach = dist(pts[4], pts[5]) / palm
    thumb_ext = thumb_angle > THUMB_STRAIGHT_DEG and thumb_reach > THUMB_REACH
    thumb_dy = (pts[4][1] - pts[2][1]) / palm  # negative = thumb points up

    four_up = all(ext.values())
    four_down = not any(ext.values())

    ok_touch = dist(pts[4], pts[8]) / palm < 0.4    # thumb tip touches index tip

    gesture = None
    if ok_touch and ext["middle"] and ext["ring"] and ext["pinky"]:
        gesture = "OK"
    elif four_up:
        gesture = "OPEN_PALM" if thumb_ext else "FOUR"
    elif ext["index"] and ext["middle"] and ext["ring"] and not ext["pinky"]:
        gesture = "THREE"
    elif four_down and thumb_ext:
        if thumb_dy < -THUMB_VERTICAL:
            gesture = "THUMB_UP"
        elif thumb_dy > THUMB_VERTICAL:
            gesture = "THUMB_DOWN"
    elif four_down and not thumb_ext:
        gesture = "FIST"
    elif ext["index"] and ext["middle"] and not ext["ring"] and not ext["pinky"]:
        gesture = "PEACE"
    elif ext["index"] and not ext["middle"] and not ext["ring"] and not ext["pinky"]:
        gesture = "POINT"

    return {
        "gesture": gesture,
        "palm": palm,
        "angles": angles,
        "ext": ext,
        "thumb_ext": thumb_ext,
        "thumb_reach": thumb_reach,
        "thumb_dy": thumb_dy,
    }


def stable_gesture(history):
    """Majority vote over recent frames so the label does not flicker."""
    counts = Counter(g for g in history if g is not None)
    if not counts:
        return None
    gesture, n = counts.most_common(1)[0]
    return gesture if n >= SMOOTH_MIN else None


# ----------------------------------------------------------------------
# Hold-to-trigger logic
# ----------------------------------------------------------------------
class Trigger:
    """Fires an action only after a gesture is held. Returns (fired, progress)."""

    def __init__(self, actions=None):
        self.actions = actions or ACTIONS
        self.current = None
        self.since = 0.0
        self.last_seen = 0.0
        self.last_fire = 0.0
        self.armed = True

    def update(self, gesture, now):
        if gesture is None:
            # short grace period so a one-frame flicker does not re-arm
            if now - self.last_seen > 0.3:
                self.current = None
                self.armed = True
            return False, 0.0

        self.last_seen = now
        if gesture not in self.actions:      # shown on screen only (OK, three, four)
            self.current = None
            return False, 0.0
        if gesture != self.current:
            self.current = gesture
            self.since = now
            self.armed = True
            self.last_fire = 0.0

        mode = self.actions[gesture][2]
        held = now - self.since
        if mode == "once":
            if self.armed and held >= HOLD_ONCE:
                self.armed = False
                return True, 1.0
            return False, 0.0 if not self.armed else min(held / HOLD_ONCE, 1.0)

        # repeat mode (volume)
        progress = min(held / HOLD_REPEAT, 1.0) if self.last_fire == 0.0 else 0.0
        if held >= HOLD_REPEAT and now - self.last_fire >= REPEAT_EVERY:
            self.last_fire = now
            return True, 1.0
        return False, progress


# ----------------------------------------------------------------------
# Simulated media player (what the demo controls on screen)
# ----------------------------------------------------------------------
class VirtualPlayer:
    def __init__(self, cv_mode=False):
        self.cv_mode = cv_mode
        self.playing = False
        self.muted = False
        self.volume = 50
        self.track = 1

    def apply(self, gesture):
        if gesture == "OPEN_PALM":
            self.playing = not self.playing
        elif gesture == "FIST":
            self.muted = not self.muted
        elif gesture == "THUMB_UP":
            self.muted = False
            self.volume = min(100, self.volume + VOLUME_STEP)
        elif gesture == "THUMB_DOWN":
            self.volume = max(0, self.volume - VOLUME_STEP)
        elif gesture == "PEACE" and self.cv_mode:
            self.volume = max(0, self.volume - VOLUME_STEP)
        elif gesture == "PEACE":
            self.track = self.track % 10 + 1
        elif gesture == "POINT":
            self.track = (self.track - 2) % 10 + 1


def press_media_key(key):
    """Send a real media key (LIVE mode). Returns False if not possible."""
    try:
        import pyautogui
        pyautogui.PAUSE = 0
        pyautogui.press(key)
        return True
    except Exception as e:
        print(f"Could not send key '{key}': {e}")
        return False


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------
VERSION = "v7"
WINDOW = "GestureDeck - click here, then press q or Esc to quit"
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, YELLOW, WHITE, GREY = (0, 220, 0), (0, 0, 230), (0, 220, 255), (255, 255, 255), (150, 150, 150)


def shade(frame, x1, y1, x2, y2, alpha=0.55):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 <= x1 or y2 <= y1:
        return
    sub = frame[y1:y2, x1:x2]
    dark = np.full_like(sub, (25, 25, 25))
    cv2.addWeighted(dark, alpha, sub, 1 - alpha, 0, sub)


def text(frame, s, org, scale=0.55, color=WHITE, thick=1):
    cv2.putText(frame, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_hand(frame, pts, color=None):
    """21-point skeleton: white bones and red joints."""
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], WHITE, 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(frame, p, 7 if i in FINGERTIPS else 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, p, 7 if i in FINGERTIPS else 5, WHITE, 1, cv2.LINE_AA)


def hand_box(pts, pad=15):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad


def draw_label(frame, pts, label, color):
    x1, y1, x2, y2 = hand_box(pts)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
    top = max(y1 - th - 10, 0)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + th + 10), color, -1)
    text(frame, label, (x1 + 4, top + th + 3), 0.6, (0, 0, 0), 2)


def draw_player(frame, player, live):
    shade(frame, 10, 10, 270, 140)
    mode_color = RED if live else GREEN
    text(frame, "LIVE: controlling PC" if live else "SIMULATION MODE",
         (20, 32), 0.55, mode_color, 2)

    # play / pause icon
    if player.playing:
        cv2.fillPoly(frame, [np.array([(25, 50), (25, 90), (60, 70)])], GREEN)
    else:
        cv2.rectangle(frame, (25, 50), (36, 90), YELLOW, -1)
        cv2.rectangle(frame, (46, 50), (57, 90), YELLOW, -1)
    text(frame, "Playing" if player.playing else "Paused", (75, 62), 0.6, WHITE, 2)
    text(frame, f"Track {player.track}", (75, 85), 0.55, GREY)

    # volume bar
    text(frame, "MUTED" if player.muted else f"Volume {player.volume}", (20, 112), 0.5, WHITE)
    cv2.rectangle(frame, (20, 120), (255, 130), GREY, 1)
    fill = 0 if player.muted else int(233 * player.volume / 100)
    if fill > 0:
        cv2.rectangle(frame, (21, 121), (21 + fill, 129), GREEN, -1)


LEGEND_BOTTOM = 196  # the legend never reaches below this y (the hand box starts under it)


def draw_legend(frame, active, disabled=(), actions=None, extra=False):
    actions = actions or ACTIONS
    h, w = frame.shape[:2]
    x0 = w - 250
    rows = [(g, a[0]) for g, a in actions.items() if g not in disabled]
    bottom = 50 + 21 * len(rows) + (18 if (disabled or extra) else 0)
    shade(frame, x0 - 10, 10, w - 10, bottom)
    text(frame, "GESTURES", (x0, 28), 0.5, GREY)
    for i, (g, label) in enumerate(rows):
        text(frame, f"{GESTURE_NAMES[g]:<11} {label}", (x0, 50 + 21 * i),
             0.46, GREEN if g == active else WHITE)
    note = "OpenCV mode: 4 gestures" if disabled else ("Also shown: OK, Three, Four" if extra else "")
    if note:
        text(frame, note, (x0, 50 + 21 * len(rows)), 0.42, YELLOW)


def draw_progress(frame, center, progress, color):
    cv2.ellipse(frame, center, (28, 28), -90, 0, 360, GREY, 3, cv2.LINE_AA)
    if progress > 0:
        cv2.ellipse(frame, center, (28, 28), -90, 0, int(360 * progress), color, 5, cv2.LINE_AA)


def draw_debug(frame, info):
    h = frame.shape[0]
    shade(frame, 10, h - 120, 330, h - 10)
    y = h - 100
    for name, a in info["angles"].items():
        flag = "UP" if info["ext"][name] else "down"
        text(frame, f"{name:<7} {a:5.0f} deg  {flag}", (20, y), 0.45, WHITE)
        y += 18
    text(frame, f"thumb reach {info['thumb_reach']:.2f}  dy {info['thumb_dy']:+.2f}  "
                f"{'OUT' if info['thumb_ext'] else 'in'}", (20, y), 0.45, YELLOW)


def draw_flash(frame, message):
    h, w = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(message, FONT, 1.0, 2)
    x, y = (w - tw) // 2, h - 40
    shade(frame, x - 15, y - th - 15, x + tw + 15, y + 15, 0.7)
    text(frame, message, (x, y), 1.0, GREEN, 2)


# ----------------------------------------------------------------------
# MediaPipe setup
# ----------------------------------------------------------------------
def ensure_model():
    os.makedirs(MODEL_DIR, exist_ok=True)
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 100_000:
        return
    print("Downloading hand_landmarker.task (about 7 MB) ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as e:
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        print(f"\nDownload failed: {e}")
        print("Download this file in your browser:")
        print(f"  {MODEL_URL}")
        print(f"and save it here:\n  {MODEL_PATH}")
        sys.exit(1)


def create_landmarker(image_mode):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    ensure_model()
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE if image_mode else vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options), mp


def detect_hands(frame, landmarker, mp, timestamp_ms=None):
    """Return a list of hands; each hand is a list of 21 (x, y) pixel points."""
    h, w = frame.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    if timestamp_ms is None:
        result = landmarker.detect(image)
    else:
        result = landmarker.detect_for_video(image, timestamp_ms)
    return [[(int(p.x * w), int(p.y * h)) for p in lms] for lms in result.hand_landmarks]


# ----------------------------------------------------------------------
# OpenCV-DNN hand landmarks (the MediaPipe hand models, run by OpenCV itself)
# Works on computers where MediaPipe's own DLL is blocked: only OpenCV is needed.
# Palm detector + hand landmark code adapted from OpenCV Zoo
# (https://github.com/opencv/opencv_zoo, Apache License 2.0).
# ----------------------------------------------------------------------
_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/"
PALM_MODEL = os.path.join(MODEL_DIR, "palm_detection_mediapipe_2023feb.onnx")
HANDPOSE_MODEL = os.path.join(MODEL_DIR, "handpose_estimation_mediapipe_2023feb.onnx")
DNN_MODEL_URLS = {
    PALM_MODEL: _ZOO + "palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx",
    HANDPOSE_MODEL: _ZOO + "handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx",
}


def ensure_dnn_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for path, url in DNN_MODEL_URLS.items():
        if os.path.exists(path) and os.path.getsize(path) > 100_000:
            continue
        print(f"Downloading {os.path.basename(path)} ...")
        try:
            urllib.request.urlretrieve(url, path)
            if os.path.getsize(path) < 100_000:
                raise RuntimeError("downloaded file is too small (not the real model)")
        except Exception as e:
            if os.path.exists(path):
                os.remove(path)
            raise RuntimeError(
                f"Could not download {os.path.basename(path)}: {e}\n"
                f"Open this link in your browser:\n  {url}\n"
                f"and save the file here:\n  {path}")


def make_anchors():
    """SSD anchors of the 192x192 palm detector (2016 centre points)."""
    strides, size, layers = [8, 16, 16, 16], 192, 4
    min_s, max_s = 0.1484375, 0.75
    out, layer = [], 0
    while layer < layers:
        per_cell, last = 0, layer
        while last < layers and strides[last] == strides[layer]:
            per_cell += 2          # one anchor + one interpolated-scale anchor
            last += 1
        fm = int(math.ceil(size / strides[layer]))
        for y in range(fm):
            for x in range(fm):
                out.extend([[(x + 0.5) / fm, (y + 0.5) / fm]] * per_cell)
        layer = last
    return np.array(out, dtype=np.float32)


class PalmDetector:
    def __init__(self, model_path, nms=0.3, score=0.5, top_k=5000):
        self.nms, self.score, self.top_k = nms, score, top_k
        self.input_size = np.array([192, 192])  # w, h
        self.model = cv2.dnn.readNet(model_path)
        self.anchors = make_anchors()

    def _preprocess(self, image):
        pad_bias = np.array([0., 0.])
        ratio = min(self.input_size / image.shape[:2])
        if image.shape[0] != self.input_size[0] or image.shape[1] != self.input_size[1]:
            ratio_size = (np.array(image.shape[:2]) * ratio).astype(np.int32)
            image = cv2.resize(image, (ratio_size[1], ratio_size[0]))
            pad_h = self.input_size[0] - ratio_size[0]
            pad_w = self.input_size[1] - ratio_size[1]
            pad_bias[0] = left = pad_w // 2
            pad_bias[1] = top = pad_h // 2
            image = cv2.copyMakeBorder(image, top, pad_h - top, left, pad_w - left,
                                       cv2.BORDER_CONSTANT, None, (0, 0, 0))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return image[np.newaxis, :, :, :], (pad_bias / ratio).astype(np.int32)

    def infer(self, image):
        h, w = image.shape[:2]
        blob, pad_bias = self._preprocess(image)
        self.model.setInput(blob)
        out = self.model.forward(self.model.getUnconnectedOutLayersNames())
        return self._postprocess(out, np.array([w, h]), pad_bias)

    def _postprocess(self, out, original_shape, pad_bias):
        score = 1 / (1 + np.exp(-out[1][0, :, 0].astype(np.float64)))
        box_delta = out[0][0, :, 0:4]
        landmark_delta = out[0][0, :, 4:]
        scale = max(original_shape)
        cxy = box_delta[:, :2] / self.input_size
        wh = box_delta[:, 2:] / self.input_size
        xy1 = (cxy - wh / 2 + self.anchors) * scale
        xy2 = (cxy + wh / 2 + self.anchors) * scale
        boxes = np.concatenate([xy1, xy2], axis=1)
        boxes -= [pad_bias[0], pad_bias[1], pad_bias[0], pad_bias[1]]
        keep = cv2.dnn.NMSBoxes(boxes, score, self.score, self.nms, top_k=self.top_k)
        if len(keep) == 0:
            return np.empty(shape=(0, 19))
        keep = np.array(keep).reshape(-1)
        lm = landmark_delta[keep].reshape(-1, 7, 2) / self.input_size
        for i, a in enumerate(self.anchors[keep]):
            lm[i] += a
        lm *= scale
        lm -= pad_bias
        return np.c_[boxes[keep].reshape(-1, 4), lm.reshape(-1, 14), score[keep].reshape(-1, 1)]


class HandPoseNet:
    def __init__(self, model_path, conf=0.8):
        self.conf_threshold = conf
        self.input_size = np.array([224, 224])
        self.PALM_BOX_PRE_SHIFT_VECTOR = [0, 0]
        self.PALM_BOX_PRE_ENLARGE_FACTOR = 4
        self.PALM_BOX_SHIFT_VECTOR = [0, -0.4]
        self.PALM_BOX_ENLARGE_FACTOR = 3
        self.HAND_BOX_SHIFT_VECTOR = [0, -0.1]
        self.HAND_BOX_ENLARGE_FACTOR = 1.65
        self.model = cv2.dnn.readNet(model_path)

    def _crop_and_pad(self, image, palm_bbox, for_rotation=False):
        wh = palm_bbox[1] - palm_bbox[0]
        shift = self.PALM_BOX_PRE_SHIFT_VECTOR if for_rotation else self.PALM_BOX_SHIFT_VECTOR
        palm_bbox = palm_bbox + shift * wh
        center = np.sum(palm_bbox, axis=0) / 2
        wh = palm_bbox[1] - palm_bbox[0]
        enlarge = self.PALM_BOX_PRE_ENLARGE_FACTOR if for_rotation else self.PALM_BOX_ENLARGE_FACTOR
        half = wh * enlarge / 2
        palm_bbox = np.array([center - half, center + half]).astype(np.int32)
        palm_bbox[:, 0] = np.clip(palm_bbox[:, 0], 0, image.shape[1])
        palm_bbox[:, 1] = np.clip(palm_bbox[:, 1], 0, image.shape[0])
        image = image[palm_bbox[0][1]:palm_bbox[1][1], palm_bbox[0][0]:palm_bbox[1][0], :]
        side = np.linalg.norm(image.shape[:2]) if for_rotation else max(image.shape[:2])
        side = int(side)
        pad_h, pad_w = side - image.shape[0], side - image.shape[1]
        left, top = pad_w // 2, pad_h // 2
        image = cv2.copyMakeBorder(image, top, pad_h - top, left, pad_w - left,
                                   cv2.BORDER_CONSTANT, None, (0, 0, 0))
        return image, palm_bbox, palm_bbox[0] - [left, top]

    def _preprocess(self, image, palm):
        pad_bias = np.array([0, 0], dtype=np.int32)
        palm_bbox = palm[0:4].reshape(2, 2)
        image, palm_bbox, bias = self._crop_and_pad(image, palm_bbox, True)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pad_bias += bias
        palm_bbox -= pad_bias
        palm_landmarks = palm[4:18].reshape(7, 2) - pad_bias
        p1, p2 = palm_landmarks[0], palm_landmarks[2]
        radians = np.pi / 2 - np.arctan2(-(p2[1] - p1[1]), p2[0] - p1[0])
        radians = radians - 2 * np.pi * np.floor((radians + np.pi) / (2 * np.pi))
        angle = np.rad2deg(radians)
        center = np.sum(palm_bbox, axis=0) / 2
        rot = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, rot, (image.shape[1], image.shape[0]))
        homo = np.c_[palm_landmarks, np.ones(palm_landmarks.shape[0])]
        rotated_lm = np.array([np.dot(homo, rot[0]), np.dot(homo, rot[1])])
        rotated_bbox = np.array([np.amin(rotated_lm, axis=1), np.amax(rotated_lm, axis=1)])
        crop, rotated_bbox, _ = self._crop_and_pad(rotated, rotated_bbox)
        blob = cv2.resize(crop, dsize=tuple(int(v) for v in self.input_size),
                          interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        return blob[np.newaxis, :, :, :], rotated_bbox, angle, rot, pad_bias

    def infer(self, image, palm):
        blob, rotated_bbox, angle, rot, pad_bias = self._preprocess(image, palm)
        self.model.setInput(blob)
        out = self.model.forward(self.model.getUnconnectedOutLayersNames())
        return self._postprocess(out, rotated_bbox, angle, rot, pad_bias)

    def _postprocess(self, blob, rotated_bbox, angle, rot, pad_bias):
        landmarks, conf, handedness, _world = blob
        conf = conf[0][0]
        if conf < self.conf_threshold:
            return None
        landmarks = landmarks[0].reshape(-1, 3)
        wh = rotated_bbox[1] - rotated_bbox[0]
        scale = max(wh / self.input_size)
        landmarks[:, :2] = (landmarks[:, :2] - self.input_size / 2) * scale
        coords_rot = cv2.getRotationMatrix2D((0, 0), angle, 1.0)
        rotated = np.dot(landmarks[:, :2], coords_rot[:, :2])
        rot_comp = np.array([[rot[0][0], rot[1][0]], [rot[0][1], rot[1][1]]])
        trans = np.array([rot[0][2], rot[1][2]])
        inv_trans = np.array([-np.dot(rot_comp[0], trans), -np.dot(rot_comp[1], trans)])
        inv_rot = np.c_[rot_comp, inv_trans]
        center = np.append(np.sum(rotated_bbox, axis=0) / 2, 1)
        original_center = np.array([np.dot(center, inv_rot[0]), np.dot(center, inv_rot[1])])
        return rotated + original_center + pad_bias      # 21 x 2 pixel points


def detect_hands_dnn(frame, palm_det, pose_net, max_hands=2):
    """Return a list of hands; each hand is 21 (x, y) pixel points."""
    palms = palm_det.infer(frame)
    if len(palms) == 0:
        return []
    palms = palms[np.argsort(-palms[:, -1])][:max_hands]
    hands = []
    for palm in palms:
        try:
            pts = pose_net.infer(frame, palm)
        except cv2.error:
            continue        # hand at the very edge of the picture
        if pts is not None:
            hands.append([(int(x), int(y)) for x, y in pts])
    return hands


# ----------------------------------------------------------------------
# OpenCV-only backend (used when MediaPipe cannot start on this computer)
#   Skin colour -> largest blob -> palm circle -> fingers via convexity defects.
#   Less accurate than MediaPipe: needs good light, plain background and the
#   hand inside the box. Supports 4 gestures: open palm, fist, peace, thumb up.
# ----------------------------------------------------------------------
ROI = (0.50, 0.40, 0.98, 0.97)  # hand box as fractions of the frame (x1, y1, x2, y2)
OPENCV_DISABLED = ("THUMB_DOWN", "POINT")


def skin_mask(bgr):
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)  # light close, keeps finger gaps
    return mask


def prep_color(roi):
    return cv2.GaussianBlur(roi, (7, 7), 0).astype(np.float32)


def diff_mask(roi, bg):
    """Hand = whatever differs in colour from the learned empty background."""
    d = prep_color(roi) - bg
    d = d - np.median(d.reshape(-1, 3), axis=0)   # ignore overall brightness change (auto exposure)
    mag = np.sqrt((d ** 2).sum(axis=2))
    thr = max(28.0, 5.0 * float(np.median(mag)))   # noisier camera -> higher threshold
    mask = (mag > thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return mask


def biggest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea) if contours else None


def classify_mask(mask):
    """Return (gesture, details). details holds the contour and palm circle."""
    cnt = biggest_contour(mask)
    if cnt is None or cv2.contourArea(cnt) < 0.06 * mask.shape[0] * mask.shape[1]:
        return None, {}

    # palm centre + radius = biggest circle that fits inside the blob
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [cnt], -1, 255, -1)
    dt = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    _, radius, _, (px, py) = cv2.minMaxLoc(dt)
    if radius < 0.09 * mask.shape[0]:
        return None, {}

    # cut off the wrist / forearm below the palm
    filled[int(py + 1.25 * radius):, :] = 0
    cnt = biggest_contour(filled)
    if cnt is None:
        return None, {}

    # fingertips = far-away points on the convex hull, kept at least 0.9R apart
    centre = (px, py)
    hull = cv2.convexHull(cnt)[:, 0, :]
    far = [tuple(int(v) for v in q) for q in hull
           if dist(q, centre) > 1.5 * radius and q[1] < py + 0.2 * radius]
    far.sort(key=lambda q: -dist(q, centre))
    tips = []
    for q in far:
        if all(dist(q, t) > 0.9 * radius for t in tips):
            tips.append(q)
    tips = tips[:5]

    top = cv2.boundingRect(cnt)[1]
    rise = (py - top) / radius                      # how far the shape rises above the palm
    row = min(max(int(top + 0.25 * (py - top)), 0), filled.shape[0] - 1)
    top_width = np.count_nonzero(filled[row]) / (2.0 * radius)

    n = len(tips)
    if n >= 3:
        gesture = "OPEN_PALM"
    elif n == 2:
        both_up = all(py - t[1] > 1.4 * radius for t in tips)    # two fingers pointing up
        if top_width > 0.7:
            gesture = "OPEN_PALM"                                 # wide top = flat hand
        elif both_up:
            gesture = "PEACE"
        else:
            gesture = "THUMB_UP" if rise > 1.45 else "FIST"
    elif n == 1 and rise > 1.45:
        gesture = "OPEN_PALM" if top_width > 0.7 else "THUMB_UP"
    else:
        gesture = "FIST"

    return gesture, {"cnt": cnt, "palm": (int(px), int(py)), "radius": int(radius),
                     "tips": tips, "rise": rise, "top_width": top_width}


def opencv_step(frame, debug, state):
    """Detect a gesture inside the hand box. Draws on frame. Returns (gesture, ring_pos)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = int(ROI[0] * w), max(int(ROI[1] * h), LEGEND_BOTTOM + 4), int(ROI[2] * w), int(ROI[3] * h)
    ring_pos = (x1 + 45, y1 + 80)
    roi = frame[y1:y2, x1:x2]

    # learning the empty background (press B with your hand OUT of the box)
    if state["learn"] > 0:
        g = prep_color(roi)
        state["acc"] = g if state["acc"] is None else state["acc"] + g
        state["n"] += 1
        state["learn"] -= 1
        if state["learn"] == 0:
            state["bg"] = state["acc"] / state["n"]
            print("Background learned. Now put your hand in the box.")
        cv2.rectangle(frame, (x1, y1), (x2, y2), YELLOW, 3)
        text(frame, "Learning background...", (x1 + 8, y1 + 30), 0.6, YELLOW, 2)
        text(frame, "Keep your hand OUT of the box", (x1 + 8, y1 + 56), 0.5, WHITE, 1)
        return None, ring_pos, (x1 + 8, y1 + 30)

    mask = diff_mask(roi, state["bg"]) if state["bg"] is not None else skin_mask(roi)
    gesture, det = classify_mask(mask)

    color = GREEN if gesture else YELLOW
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    text(frame, "HAND BOX", (x1 + 8, y2 - 12), 0.6, color, 2)
    if det:
        offset = np.array([x1, y1])
        cv2.drawContours(frame, [(det["cnt"] + offset).astype(np.int32)], -1, (200, 200, 200), 1)
        centre = (det["palm"][0] + x1, det["palm"][1] + y1)
        cv2.circle(frame, centre, det["radius"], color, 2)
        for tx, ty in det["tips"]:           # lines from the palm to each fingertip
            tip = (tx + x1, ty + y1)
            cv2.line(frame, centre, tip, WHITE, 2, cv2.LINE_AA)
            cv2.circle(frame, tip, 8, color, -1, cv2.LINE_AA)
        cv2.circle(frame, centre, 6, WHITE, -1, cv2.LINE_AA)
    else:
        text(frame, "Put your hand in this box", (x1 + 8, y1 + 30), 0.6, WHITE, 2)
    if state["bg"] is None:
        text(frame, "Optional: hand OUT, press B", (x1 + 8, y2 - 40), 0.45, YELLOW, 1)

    if debug:
        small = cv2.resize(mask, (160, max(int(160 * mask.shape[0] / mask.shape[1]), 1)))
        sh, sw = small.shape
        frame[h - 40 - sh:h - 40, 10:10 + sw] = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        if det:
            text(frame, f"tips {len(det['tips'])}  rise {det['rise']:.2f}  width {det['top_width']:.2f}",
                 (10, h - 46 - sh), 0.45, YELLOW)
    return gesture, ring_pos, (x1 + 8, y1 + 30)


# ----------------------------------------------------------------------
# Modes
# ----------------------------------------------------------------------
def make_detector(backend, image_mode=False):
    """Return (name, detect). detect(frame, timestamp_ms) -> list of hands (21 points each).
    Returns (None, None) when only the plain OpenCV skin/background mode is left."""
    if backend in ("auto", "mediapipe"):
        try:
            landmarker, mp = create_landmarker(image_mode)
            return "MediaPipe", (lambda frame, ts: detect_hands(frame, landmarker, mp, None if image_mode else ts))
        except Exception as e:  # e.g. a blocked MediaPipe DLL on a managed PC
            if backend == "mediapipe":
                raise
            print(f"\nMediaPipe could not start: {e}")
            print("Trying OpenCV hand-landmark models instead ...\n")
    if backend in ("auto", "dnn"):
        try:
            ensure_dnn_models()
            palm, pose = PalmDetector(PALM_MODEL), HandPoseNet(HANDPOSE_MODEL)
            return "OpenCV-DNN", (lambda frame, ts: detect_hands_dnn(frame, palm, pose))
        except Exception as e:
            if backend == "dnn":
                raise
            print(f"\nOpenCV hand-landmark models could not start: {e}")
            print("Switching to the simple OpenCV mode (4 gestures, needs good light).\n")
    return None, None


def run_image(path, backend="auto"):
    frame = cv2.imread(path)
    if frame is None:
        print(f"Cannot read image: {path}")
        return
    mode_name, detect = make_detector(backend, True)
    if detect is None:
        gesture, det = classify_mask(skin_mask(frame))
        label = GESTURE_NAMES[gesture] if gesture else "Unknown"
        if det:
            cv2.drawContours(frame, [det["cnt"]], -1, GREEN, 2)
        text(frame, label, (20, 40), 1.0, GREEN, 2)
        print(f"Gesture: {label}" + (f"  ->  {ACTIONS[gesture][0]}" if gesture else ""))
    else:
        hands = detect(frame, None)
        if not hands:
            print("No hand found in the image.")
        for pts in hands:
            info = analyze(pts)
            g = info["gesture"]
            label = GESTURE_NAMES[g] if g else "Unknown"
            draw_hand(frame, pts, GREEN if g else RED)
            draw_label(frame, pts, label, GREEN if g else RED)
            print(f"Gesture: {label}" + (f"  ->  {ACTIONS[g][0]}" if g else ""))
    out = os.path.splitext(path)[0] + "_result.jpg"
    cv2.imwrite(out, frame)
    print(f"Saved {out}")
    cv2.imshow("Result (press any key)", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam(camera, live, backend="auto"):
    mode_name, detect = make_detector(backend, False)
    use_mp = detect is not None          # True = real hand landmarks (MediaPipe or OpenCV-DNN)
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print("Cannot open the webcam. Close other apps using it, or try --camera 1")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    actions = ACTIONS if use_mp else ACTIONS_CV
    player, trigger = VirtualPlayer(cv_mode=not use_mp), Trigger(actions)
    history = deque(maxlen=SMOOTH_FRAMES)
    debug, flash, flash_time, shots = False, "", 0.0, 0
    cv_state = {"bg": None, "learn": 0, "acc": None, "n": 0}
    start, prev = time.perf_counter(), time.time()
    print("GestureDeck %s" % VERSION)
    print("Running (%s). Click the camera window first, then: q or Esc = quit, b = learn background (OpenCV mode), l = live mode, d = debug, s = screenshot"
          % (mode_name if use_mp else "OpenCV-only"))

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame not received.")
            break
        frame = cv2.flip(frame, 1)  # mirror view feels natural

        hands, infos, ctrl, ring_pos, label_pos = [], [], None, None, None
        if use_mp:
            ts = int((time.perf_counter() - start) * 1000)
            hands = detect(frame, ts)
            infos = [analyze(p) for p in hands]
            # the closest (largest) hand is the controller
            ctrl = max(range(len(infos)), key=lambda i: infos[i]["palm"]) if infos else None
            raw = infos[ctrl]["gesture"] if ctrl is not None else None
        else:
            raw, ring_pos, label_pos = opencv_step(frame, debug, cv_state)

        history.append(raw)
        stable = stable_gesture(history)

        now = time.time()
        fired, progress = trigger.update(stable, now)
        if fired:
            label, key, _ = actions[stable]
            player.apply(stable)
            if live and not press_media_key(key):
                live = False
            flash, flash_time = label, now

        for i, (pts, info) in enumerate(zip(hands, infos)):
            is_ctrl = i == ctrl
            g = info["gesture"]
            color = GREEN if (is_ctrl and stable) else (YELLOW if g else RED)
            draw_hand(frame, pts, color)
            name = GESTURE_NAMES[g] if g else "Unknown"
            draw_label(frame, pts, name + (" (control)" if is_ctrl and len(hands) > 1 else ""), color)
            if is_ctrl and stable and progress > 0:
                draw_progress(frame, (pts[0][0], pts[0][1] + 45), progress, GREEN)
        if not use_mp:
            if stable:
                text(frame, GESTURE_NAMES[stable], label_pos, 0.9, GREEN, 2)
            elif raw:
                text(frame, GESTURE_NAMES[raw] + " ?", label_pos, 0.7, YELLOW, 2)
            if stable and progress > 0:
                draw_progress(frame, ring_pos, progress, GREEN)

        draw_player(frame, player, live)
        draw_legend(frame, stable, () if use_mp else OPENCV_DISABLED, actions, extra=use_mp)
        if flash and now - flash_time < 1.2:
            draw_flash(frame, flash)
        if debug and ctrl is not None:
            draw_debug(frame, infos[ctrl])
        fps = 1.0 / max(now - prev, 1e-6)
        prev = now
        hud_y = frame.shape[0] - 8 - (125 if (debug and use_mp) else 0)
        text(frame, f"FPS {fps:.0f}  " + (f"{mode_name}  hands {len(hands)}" if use_mp else "OpenCV mode") + f"  {VERSION}",
             (10, hud_y), 0.5, YELLOW)

        cv2.imshow(WINDOW, frame)
        code = cv2.waitKey(1) & 0xFF
        ch = chr(code).lower() if 0 < code < 255 else ""
        if ch == "q" or code == 27:  # q, Q or Esc
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break  # window closed with the X button
        if ch == "d":
            debug = not debug
        elif ch == "l":
            live = not live
            print("LIVE mode ON: real media keys are sent." if live else "Simulation mode.")
        elif ch == "b" and not use_mp:
            cv_state.update(bg=None, learn=15, acc=None, n=0)
            print("Learning the background... keep your hand OUT of the box.")
        elif ch == "s":
            shots += 1
            fname = os.path.join(BASE_DIR, f"gesture_screenshot_{shots}.png")
            cv2.imwrite(fname, frame)
            print(f"Saved {fname}")

    cap.release()
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="GestureDeck - hand gesture control demo")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--live", action="store_true", help="send real media keys (needs pyautogui)")
    p.add_argument("--image", help="classify a single image instead of the webcam")
    p.add_argument("--backend", choices=["auto", "mediapipe", "dnn", "opencv"], default="auto",
                   help="auto = MediaPipe, then OpenCV-DNN landmarks, then simple OpenCV mode")
    args = p.parse_args()

    if args.image:
        run_image(args.image, args.backend)
    else:
        run_webcam(args.camera, args.live, args.backend)


if __name__ == "__main__":
    main()
