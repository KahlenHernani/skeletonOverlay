"""
Skeleton overlay tool.

Uses MediaPipe's PoseLandmarker (Tasks API) to track the body of the person in
each video inside the `videos/` folder, blurs the face, and draws a solid-color
skeleton:
    - GREEN  : left side  (left arm + left leg)
    - BLUE   : right side (right arm + right leg)
    - ORANGE : torso      (anterior + posterior surfaces)

To keep the overlay attached to the athlete:
    - landmark positions use temporal median smoothing plus a One Euro filter,
    - short model dropouts are filled from recent good landmarks, and
    - the face mask persists briefly when face landmarks are unreliable.

Annotated copies are written to `output/` at the source resolution (4K in,
4K out).
"""

import os
import glob
import math
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

# --- Folders -----------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(HERE, "videos")
OUTPUT_DIR = os.path.join(HERE, "output")
MODEL_PATH = os.path.join(HERE, "models", "pose_landmarker_full.task")

VIDEO_EXTENSIONS = ("*.mov", "*.MOV", "*.mp4", "*.MP4", "*.avi", "*.AVI")

# Leave empty to process every video. Add exact filename stems here when you
# only want a specific research batch, for example: ["Recovery #2"].
TARGET_VIDEO_STEMS = []

# --- Colors (BGR) ------------------------------------------------------------
GREEN = (0, 200, 0)      # left side
BLUE = (255, 60, 0)      # right side
ORANGE = (0, 165, 255)   # torso

# --- Landmark groups ---------------------------------------------------------
# PoseLandmarker returns 33 landmarks in the classic MediaPipe order.
FACE_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

# Skeleton bones grouped by the body region they belong to, each with a color.
# Face connections are intentionally omitted (the face is blurred).
LEFT_CONNECTIONS = [
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),  # left arm
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),            # left leg
]
RIGHT_CONNECTIONS = [
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),  # right arm
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),            # right leg
]
TORSO_CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),                      # shoulders/hips
]

CONNECTION_GROUPS = [
    (LEFT_CONNECTIONS, GREEN),
    (RIGHT_CONNECTIONS, BLUE),
    (TORSO_CONNECTIONS, ORANGE),
]

# A joint must be at least this visible for a point/bone touching it to draw.
VISIBILITY_THRESHOLD = 0.45

# Research export defaults: prioritize stability/privacy over speed and low lag.
MEDIAN_WINDOW = 5
MAX_HOLD_FRAMES = 10
FACE_HOLD_FRAMES = 20
ANALYZE_THEN_RENDER = True
FACE_DETECT_EVERY_FRAME = True
ENABLE_BACKWARD_FILL = True
MAX_FACE_GAP_FILL_FRAMES = 90
FACE_BLUR_SCALE = 2.6
SKELETON_MEDIAN_WINDOW = 7
FACE_MEDIAN_WINDOW = 9
ENABLE_OPTICAL_FLOW_FACE_TRACKING = True
FORCE_FACE_BLUR_EVERY_FRAME = True
FALLBACK_FACE_BLUR_SCALE = 3.2
OPENCV_FACE_SCALE_FACTOR = 1.05
OPENCV_FACE_MIN_NEIGHBORS = 4

# Lower cutoff/beta values smooth jitter and single-frame pose glitches more
# aggressively. The median window above removes short spikes before this filter.
FILTER_MIN_CUTOFF = 1.2
FILTER_BETA = 0.25
FILTER_D_CUTOFF = 1.0

LEFT_LANDMARKS = {11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31}
RIGHT_LANDMARKS = {12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32}


class OneEuroFilter:
    """Vectorized One Euro filter (Casiez et al.) for an array of signals.

    Smooths slow movement hard (kills jitter) while staying responsive to fast
    movement (no lag on quick motion). Applied to normalized landmark coords.
    """

    def __init__(self, mincutoff=1.0, beta=0.3, dcutoff=1.0):
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t, x):
        x = np.asarray(x, dtype=np.float64)
        if self.x_prev is None:
            self.x_prev = x
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x

        dt = t - self.t_prev
        if dt <= 0:
            dt = 1e-3

        # Filter the derivative.
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.dcutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        # Adaptive cutoff: higher when moving fast -> less smoothing -> no lag.
        cutoff = self.mincutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)  # elementwise (cutoff is an array)
        x_hat = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat


class PoseStabilizer:
    """Reduce pose flicker while allowing short landmark dropouts.

    MediaPipe can occasionally emit one-frame jumps during fast falls or when
    the subject is partially occluded. This class first reuses recent good
    positions for brief low-confidence gaps, then applies a temporal median
    before the One Euro filter.
    """

    def __init__(self, window=MEDIAN_WINDOW, max_hold_frames=MAX_HOLD_FRAMES):
        self.window = window
        self.max_hold_frames = max_hold_frames
        self.history_x = deque(maxlen=window)
        self.history_y = deque(maxlen=window)
        self.last_x = None
        self.last_y = None
        self.last_vis = None
        self.missing_counts = None
        self.fx = OneEuroFilter(
            mincutoff=FILTER_MIN_CUTOFF,
            beta=FILTER_BETA,
            dcutoff=FILTER_D_CUTOFF,
        )
        self.fy = OneEuroFilter(
            mincutoff=FILTER_MIN_CUTOFF,
            beta=FILTER_BETA,
            dcutoff=FILTER_D_CUTOFF,
        )

    def __call__(self, t_sec, xs, ys, vis):
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        vis = np.asarray(vis, dtype=np.float64)

        if self.last_x is None:
            self.last_x = xs.copy()
            self.last_y = ys.copy()
            self.last_vis = vis.copy()
            self.missing_counts = np.zeros_like(vis, dtype=np.int32)

        valid = (
            (vis >= 0.25)
            & np.isfinite(xs)
            & np.isfinite(ys)
            & (xs >= -0.15)
            & (xs <= 1.15)
            & (ys >= -0.15)
            & (ys <= 1.15)
        )

        held = ~valid & (self.missing_counts < self.max_hold_frames)
        xs = xs.copy()
        ys = ys.copy()
        vis = vis.copy()
        xs[held] = self.last_x[held]
        ys[held] = self.last_y[held]
        vis[held] = np.minimum(self.last_vis[held], VISIBILITY_THRESHOLD)

        self.missing_counts[valid] = 0
        self.missing_counts[~valid] += 1
        self.last_x[valid] = xs[valid]
        self.last_y[valid] = ys[valid]
        self.last_vis[valid] = vis[valid]

        self.history_x.append(xs.copy())
        self.history_y.append(ys.copy())
        median_x = np.median(np.stack(self.history_x, axis=0), axis=0)
        median_y = np.median(np.stack(self.history_y, axis=0), axis=0)

        return self.fx(t_sec, median_x), self.fy(t_sec, median_y), vis


class FaceMaskTracker:
    """Track a conservative face ellipse and keep it during brief dropouts."""

    def __init__(self, hold_frames=FACE_HOLD_FRAMES):
        self.hold_frames = hold_frames
        self.ellipse = None
        self.missing = 0

    def update(self, frame, landmarks):
        ellipse = estimate_face_ellipse(frame, landmarks)
        if ellipse is not None:
            self.ellipse = ellipse
            self.missing = 0
        elif self.ellipse is not None and self.missing < self.hold_frames:
            self.missing += 1
        else:
            self.ellipse = None

        if self.ellipse is not None:
            apply_face_blur(frame, self.ellipse)


def estimate_face_ellipse(frame, landmarks):
    """Estimate a privacy-first head ellipse from face or upper-body points."""
    h, w = frame.shape[:2]

    xs, ys = [], []
    for idx in FACE_INDICES:
        lm = landmarks[idx]
        # Skip landmarks the model is unsure are present / in frame.
        if getattr(lm, "visibility", 1.0) < 0.3:
            continue
        xs.append(lm.x * w)
        ys.append(lm.y * h)

    if len(xs) >= 2:
        cx = float(sum(xs) / len(xs))
        cy = float(sum(ys) / len(ys))
        spread = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
        radius = spread * 1.55 + 18
        return cx, cy, radius, radius * 1.35

    # Fallback for side/back views and fast motion: infer the head location from
    # nose/shoulders. This intentionally over-masks to preserve privacy.
    upper = []
    for idx in (0, 11, 12):
        lm = landmarks[idx]
        if getattr(lm, "visibility", 1.0) >= 0.25:
            upper.append((lm.x * w, lm.y * h))

    if len(upper) < 2:
        return None

    shoulder_points = []
    for idx in (11, 12):
        lm = landmarks[idx]
        if getattr(lm, "visibility", 1.0) >= 0.25:
            shoulder_points.append((lm.x * w, lm.y * h))

    if len(shoulder_points) == 2:
        (sx1, sy1), (sx2, sy2) = shoulder_points
        shoulder_width = max(abs(sx2 - sx1), 1.0)
        cx = (sx1 + sx2) / 2.0
        cy = min(sy1, sy2) - shoulder_width * 0.45
        rx = max(shoulder_width * 0.42, 35.0)
        ry = rx * 1.35
        return cx, cy, rx, ry

    cx, cy = upper[0]
    radius = max(h * 0.035, 35.0)
    return cx, cy, radius, radius * 1.35


def estimate_face_ellipse_from_arrays(width, height, xs, ys, vis):
    """Estimate the face mask directly from normalized pose landmark arrays."""
    if xs is None or ys is None or vis is None:
        return None

    face_points = []
    for idx in FACE_INDICES:
        if idx >= len(xs) or vis[idx] < VISIBILITY_THRESHOLD:
            continue
        if not np.isfinite(xs[idx]) or not np.isfinite(ys[idx]):
            continue
        face_points.append((xs[idx] * width, ys[idx] * height))

    if len(face_points) >= 2:
        px = [p[0] for p in face_points]
        py = [p[1] for p in face_points]
        cx = float(sum(px) / len(px))
        cy = float(sum(py) / len(py))
        spread = max(max(px) - min(px), max(py) - min(py), 1.0)
        radius = spread * 1.55 + 18
        return cx, cy, radius, radius * 1.35

    if len(xs) <= 12:
        return None

    shoulder_points = []
    for idx in (11, 12):
        if vis[idx] >= 0.25 and np.isfinite(xs[idx]) and np.isfinite(ys[idx]):
            shoulder_points.append((xs[idx] * width, ys[idx] * height))

    nose_ok = (
        vis[0] >= 0.25
        and np.isfinite(xs[0])
        and np.isfinite(ys[0])
    )
    if nose_ok:
        return (
            float(xs[0] * width),
            float(ys[0] * height),
            max(height * 0.035, 35.0),
            max(height * 0.047, 47.0),
        )

    if len(shoulder_points) == 2:
        (sx1, sy1), (sx2, sy2) = shoulder_points
        shoulder_width = max(abs(sx2 - sx1), 1.0)
        cx = (sx1 + sx2) / 2.0
        cy = min(sy1, sy2) - shoulder_width * 0.45
        rx = max(shoulder_width * 0.42, 35.0)
        return cx, cy, rx, rx * 1.35

    return None


def apply_face_blur(frame, ellipse):
    """Blur an elliptical region around the head."""
    if ellipse is None:
        return

    h, w = frame.shape[:2]
    cx, cy, rx, ry = ellipse
    cx = int(round(cx))
    cy = int(round(cy))
    rx = min(max(int(round(rx)), 1), w)
    ry = min(max(int(round(ry)), 1), h)

    # Bounding box of the ellipse, clamped to the frame.
    x0, x1 = max(cx - rx, 0), min(cx + rx, w)
    y0, y1 = max(cy - ry, 0), min(cy + ry, h)
    if x1 <= x0 or y1 <= y0:
        return

    roi = frame[y0:y1, x0:x1]
    # Kernel scaled to the region (so the blur stays strong regardless of head
    # size) but capped so a bad/oversized detection can't blow up cost/memory.
    k = max(roi.shape[0], roi.shape[1]) // 4
    k = max(11, min(k, 75)) | 1  # clamp to [11, 75] and force odd
    blurred = cv2.GaussianBlur(roi, (k, k), 0)

    # Apply the blur only within an ellipse so corners of the box stay sharp.
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    cv2.ellipse(
        mask,
        (cx - x0, cy - y0),
        ((x1 - x0) // 2, (y1 - y0) // 2),
        0, 0, 360, 255, -1,
    )
    mask3 = mask[:, :, None].astype(bool)
    roi[:] = np.where(mask3, blurred, roi)


def make_face_cascades():
    """Load OpenCV's built-in frontal/profile face detectors if available."""
    cascade_dir = cv2.data.haarcascades
    names = [
        "haarcascade_frontalface_default.xml",
        "haarcascade_profileface.xml",
    ]
    cascades = []
    for name in names:
        cascade = cv2.CascadeClassifier(os.path.join(cascade_dir, name))
        if not cascade.empty():
            cascades.append(cascade)
    return cascades


def estimate_face_ellipse_from_box(frame_shape, box):
    """Convert an OpenCV face box to the same ellipse format."""
    h, _ = frame_shape[:2]
    x, y, bw, bh = box
    if bw <= 1 or bh <= 1:
        return None

    cx = x + bw / 2.0
    cy = y + bh / 2.0
    rx = max(bw * 0.75, h * 0.035, 35.0)
    ry = max(bh * 0.85, h * 0.045, 45.0)
    return cx, cy, rx, ry


def detect_face_ellipse_opencv(gray, frame_shape, cascades):
    """Detect the largest face with OpenCV's built-in cascades."""
    if not cascades:
        return None

    best = None
    best_area = -1
    min_size = (
        max(24, frame_shape[1] // 40),
        max(24, frame_shape[0] // 40),
    )

    for cascade in cascades:
        boxes = cascade.detectMultiScale(
            gray,
            scaleFactor=OPENCV_FACE_SCALE_FACTOR,
            minNeighbors=OPENCV_FACE_MIN_NEIGHBORS,
            minSize=min_size,
        )
        for box in boxes:
            x, y, bw, bh = box
            area = int(bw) * int(bh)
            if area > best_area:
                best = box
                best_area = area

    if best is None:
        return None
    return estimate_face_ellipse_from_box(frame_shape, best)


def track_ellipse_with_optical_flow(prev_gray, gray, ellipse):
    """Move the last face ellipse using sparse optical flow."""
    if prev_gray is None or ellipse is None:
        return None

    h, w = gray.shape[:2]
    cx, cy, rx, ry = ellipse
    x0, x1 = max(int(cx - rx), 0), min(int(cx + rx), w)
    y0, y1 = max(int(cy - ry), 0), min(int(cy + ry), h)
    if x1 <= x0 or y1 <= y0:
        return None

    mask = np.zeros_like(prev_gray, dtype=np.uint8)
    cv2.ellipse(
        mask,
        (int(cx), int(cy)),
        (max(int(rx), 1), max(int(ry), 1)),
        0, 0, 360, 255, -1,
    )

    points = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=60,
        qualityLevel=0.01,
        minDistance=5,
        mask=mask,
    )
    if points is None or len(points) < 6:
        return None

    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        gray,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if next_points is None or status is None:
        return None

    good_prev = points[status.ravel() == 1].reshape(-1, 2)
    good_next = next_points[status.ravel() == 1].reshape(-1, 2)
    if len(good_prev) < 6:
        return None

    deltas = good_next - good_prev
    dx, dy = np.median(deltas, axis=0)
    moved = (cx + float(dx), cy + float(dy), rx, ry)

    mcx, mcy, mrx, mry = moved
    if mcx + mrx < 0 or mcx - mrx > w or mcy + mry < 0 or mcy - mry > h:
        return None
    return moved


def scaled_ellipse(ellipse, scale):
    if ellipse is None:
        return None
    cx, cy, rx, ry = ellipse
    return cx, cy, rx * scale, ry * scale


def default_privacy_ellipse(width, height):
    """Last-resort mask when no detector/landmark track is available.

    The goal is to fail closed for privacy. This is intentionally large and
    centered high in the frame because these videos contain a single subject.
    """
    rx = max(width * 0.28, height * 0.18, 90.0)
    ry = max(height * 0.28, width * 0.16, 120.0)
    return (
        width * 0.5,
        height * 0.32,
        rx * FALLBACK_FACE_BLUR_SCALE,
        ry * FALLBACK_FACE_BLUR_SCALE,
    )


def centered_median(values, window):
    """Median-smooth an array over a centered temporal window."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0 or window <= 1:
        return values
    half = window // 2
    out = np.empty_like(values)
    for i in range(len(values)):
        lo = max(0, i - half)
        hi = min(len(values), i + half + 1)
        out[i] = np.median(values[lo:hi], axis=0)
    return out


def interpolate_series(values, valid, max_gap=None):
    """Fill missing rows using nearest endpoints and linear interpolation."""
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    n = len(values)
    if n == 0 or not np.any(valid):
        return values, valid

    x = np.arange(n)
    out = values.copy()
    good = x[valid]

    for col in range(values.shape[1]):
        out[:, col] = np.interp(x, good, values[valid, col])

    filled = np.ones(n, dtype=bool)
    if max_gap is not None:
        missing = ~valid
        i = 0
        while i < n:
            if not missing[i]:
                i += 1
                continue
            start = i
            while i < n and missing[i]:
                i += 1
            end = i
            touches_edge = start == 0 or end == n
            if not touches_edge and (end - start) > max_gap:
                filled[start:end] = False
    return out, filled


def analyze_video(input_path):
    """First pass: run detectors and save raw per-frame pose/head data."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"  !! Could not open {input_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frames = []
    prev_gray = None
    prev_face_ellipse = None
    face_cascades = make_face_cascades()
    with make_landmarker() as landmarker:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            t_sec = frame_idx / fps
            timestamp_ms = int(t_sec * 1000)

            pose_result = landmarker.detect_for_video(mp_image, timestamp_ms)

            xs = ys = vis = None
            pose_ellipse = None
            if pose_result.pose_landmarks:
                landmarks = pose_result.pose_landmarks[0]
                xs = np.array([lm.x for lm in landmarks], dtype=np.float64)
                ys = np.array([lm.y for lm in landmarks], dtype=np.float64)
                vis = np.array(
                    [getattr(lm, "visibility", 1.0) for lm in landmarks],
                    dtype=np.float64,
                )
                pose_ellipse = estimate_face_ellipse(frame, landmarks)

            face_ellipse = (
                detect_face_ellipse_opencv(gray, frame.shape, face_cascades)
                if FACE_DETECT_EVERY_FRAME
                else None
            )
            flow_ellipse = None
            if ENABLE_OPTICAL_FLOW_FACE_TRACKING and face_ellipse is None:
                flow_ellipse = track_ellipse_with_optical_flow(
                    prev_gray,
                    gray,
                    prev_face_ellipse,
                )

            if face_ellipse is None:
                face_ellipse = flow_ellipse
            if face_ellipse is not None:
                prev_face_ellipse = face_ellipse

            frames.append({
                "xs": xs,
                "ys": ys,
                "vis": vis,
                "face_ellipse": face_ellipse,
                "pose_ellipse": pose_ellipse,
            })

            prev_gray = gray
            frame_idx += 1
            if total and frame_idx % 30 == 0:
                print(f"  analyze frame {frame_idx}/{total}", end="\r")

    cap.release()
    print("  analysis complete" + " " * 20)
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "total": total,
        "frames": frames,
    }


def clean_pose_timeline(frames, fps):
    """Use the whole video to fill and smooth skeleton landmarks."""
    n = len(frames)
    if n == 0:
        return []

    xs = np.full((n, 33), np.nan, dtype=np.float64)
    ys = np.full((n, 33), np.nan, dtype=np.float64)
    vis = np.zeros((n, 33), dtype=np.float64)
    valid = np.zeros((n, 33), dtype=bool)

    for i, data in enumerate(frames):
        if data["xs"] is None:
            continue
        xs[i] = data["xs"]
        ys[i] = data["ys"]
        vis[i] = data["vis"]
        valid[i] = (
            (vis[i] >= 0.25)
            & np.isfinite(xs[i])
            & np.isfinite(ys[i])
            & (xs[i] >= -0.15)
            & (xs[i] <= 1.15)
            & (ys[i] >= -0.15)
            & (ys[i] <= 1.15)
        )

    cleaned = [{"xs": None, "ys": None, "vis": None} for _ in range(n)]
    smoothed_x = np.full_like(xs, np.nan)
    smoothed_y = np.full_like(ys, np.nan)
    smoothed_vis = np.zeros_like(vis)

    for lm_idx in range(33):
        landmark_valid = valid[:, lm_idx]
        if not np.any(landmark_valid):
            continue

        track = np.column_stack((xs[:, lm_idx], ys[:, lm_idx]))
        filled, drawable = interpolate_series(track, landmark_valid)
        filled = centered_median(filled, SKELETON_MEDIAN_WINDOW)

        fx = OneEuroFilter(
            mincutoff=FILTER_MIN_CUTOFF,
            beta=FILTER_BETA,
            dcutoff=FILTER_D_CUTOFF,
        )
        fy = OneEuroFilter(
            mincutoff=FILTER_MIN_CUTOFF,
            beta=FILTER_BETA,
            dcutoff=FILTER_D_CUTOFF,
        )
        for frame_idx in range(n):
            t_sec = frame_idx / fps
            smoothed_x[frame_idx, lm_idx] = fx(t_sec, filled[frame_idx, 0])
            smoothed_y[frame_idx, lm_idx] = fy(t_sec, filled[frame_idx, 1])

        smoothed_vis[:, lm_idx] = np.maximum(
            vis[:, lm_idx],
            np.where(drawable, VISIBILITY_THRESHOLD, 0.0),
        )

    for i in range(n):
        if np.any(np.isfinite(smoothed_x[i]) & np.isfinite(smoothed_y[i])):
            cleaned[i] = {
                "xs": smoothed_x[i],
                "ys": smoothed_y[i],
                "vis": smoothed_vis[i],
            }
    return cleaned


def clean_face_timeline(frames, cleaned_pose, width, height):
    """Anchor blur to pose face landmarks, then use detector/flow as fallback."""
    n = len(frames)
    ellipses = np.full((n, 4), np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)

    for i, data in enumerate(frames):
        ellipse = None
        pose = cleaned_pose[i] if i < len(cleaned_pose) else None
        if pose and pose["xs"] is not None:
            ellipse = estimate_face_ellipse_from_arrays(
                width,
                height,
                pose["xs"],
                pose["ys"],
                pose["vis"],
            )

        if ellipse is None:
            ellipse = data["pose_ellipse"] or data["face_ellipse"]
        if ellipse is None:
            continue
        ellipses[i] = scaled_ellipse(ellipse, FACE_BLUR_SCALE)
        valid[i] = True

    if not np.any(valid):
        fallback = default_privacy_ellipse(width, height)
        return [fallback for _ in range(n)]

    # Privacy must fail closed: fill every face gap, including long gaps and
    # the beginning/end of the video. OpenCV/pose/flow only determine the track;
    # they do not decide whether a frame gets blurred.
    filled, _ = interpolate_series(ellipses, valid, max_gap=None)
    filled = centered_median(filled, FACE_MEDIAN_WINDOW)

    cleaned = []
    for i in range(n):
        if np.all(np.isfinite(filled[i])):
            cleaned.append(tuple(float(v) for v in filled[i]))
        elif FORCE_FACE_BLUR_EVERY_FRAME:
            cleaned.append(default_privacy_ellipse(width, height))
        else:
            cleaned.append(None)
    return cleaned


def smooth_and_fill_detections(analysis):
    frames = analysis["frames"]
    pose = clean_pose_timeline(frames, analysis["fps"])
    faces = clean_face_timeline(
        frames,
        pose,
        analysis["width"],
        analysis["height"],
    )
    return {"pose": pose, "faces": faces}


def draw_pose(frame, xs, ys, vis, thickness):
    """Draw solid-color bones and landmark points.

    `xs`, `ys` are normalized coordinates (already smoothed); `vis` is the
    per-landmark visibility. Bones and circles draw only for landmarks visible
    enough, so uncertain points simply don't render.
    """
    h, w = frame.shape[:2]
    radius = max(3, round(thickness * 1.25))

    def point(idx):
        return int(xs[idx] * w), int(ys[idx] * h)

    def landmark_color(idx):
        if idx in LEFT_LANDMARKS:
            return GREEN
        if idx in RIGHT_LANDMARKS:
            return BLUE
        return ORANGE

    for connections, color in CONNECTION_GROUPS:
        for a, b in connections:
            if vis[a] < VISIBILITY_THRESHOLD or vis[b] < VISIBILITY_THRESHOLD:
                continue
            cv2.line(frame, point(a), point(b), color, thickness, cv2.LINE_AA)

    for idx in range(len(xs)):
        if idx in FACE_INDICES:
            continue
        if vis[idx] < VISIBILITY_THRESHOLD:
            continue
        cv2.circle(
            frame,
            point(idx),
            radius,
            landmark_color(idx),
            -1,
            cv2.LINE_AA,
        )


def make_landmarker():
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return PoseLandmarker.create_from_options(options)


def process_video(input_path, output_path):
    if ANALYZE_THEN_RENDER:
        analysis = analyze_video(input_path)
        if analysis is None:
            return
        cleaned = smooth_and_fill_detections(analysis)
        render_video(input_path, output_path, analysis, cleaned)
        return

    process_video_single_pass(input_path, output_path)


def render_video(input_path, output_path, analysis, cleaned):
    """Second pass: render from the cleaned whole-video timeline."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"  !! Could not open {input_path}")
        return

    fps = analysis["fps"]
    width = analysis["width"]
    height = analysis["height"]
    total = len(analysis["frames"])

    # Line thickness scaled to the resolution so bones read well at 4K.
    thickness = max(2, round(height / 270))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx < total:
            pose = cleaned["pose"][frame_idx]
            if pose["xs"] is not None:
                draw_pose(frame, pose["xs"], pose["ys"], pose["vis"], thickness)

            face = cleaned["faces"][frame_idx]
            if face is None and FORCE_FACE_BLUR_EVERY_FRAME:
                face = default_privacy_ellipse(width, height)
            apply_face_blur(frame, face)

        elif FORCE_FACE_BLUR_EVERY_FRAME:
            apply_face_blur(frame, default_privacy_ellipse(width, height))

        writer.write(frame)
        frame_idx += 1

        if total and frame_idx % 30 == 0:
            print(f"  render frame {frame_idx}/{total}", end="\r")

    cap.release()
    writer.release()
    print(f"  done -> {output_path}{' ' * 20}")


def process_video_single_pass(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"  !! Could not open {input_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    thickness = max(2, round(height / 270))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    stabilizer = PoseStabilizer()
    face_mask = FaceMaskTracker()

    frame_idx = 0
    with make_landmarker() as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # Timestamp in milliseconds, derived from frame index + fps.
            t_sec = frame_idx / fps
            result = landmarker.detect_for_video(mp_image, int(t_sec * 1000))

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                face_mask.update(frame, landmarks)  # blur before skeleton draw

                xs = np.array([lm.x for lm in landmarks])
                ys = np.array([lm.y for lm in landmarks])
                vis = np.array([getattr(lm, "visibility", 1.0)
                                for lm in landmarks])

                xs, ys, vis = stabilizer(t_sec, xs, ys, vis)

                draw_pose(frame, xs, ys, vis, thickness)

            writer.write(frame)
            frame_idx += 1

            if total and frame_idx % 30 == 0:
                print(f"  frame {frame_idx}/{total}", end="\r")

    cap.release()
    writer.release()
    print(f"  done -> {output_path}{' ' * 20}")


def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(
            f"Model not found: {MODEL_PATH}\n"
            "Download pose_landmarker_full.task into the models/ folder."
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    paths = []
    for ext in VIDEO_EXTENSIONS:
        paths.extend(glob.glob(os.path.join(INPUT_DIR, ext)))
    paths = sorted(set(paths))
    if TARGET_VIDEO_STEMS:
        wanted = {stem.lower() for stem in TARGET_VIDEO_STEMS}
        paths = [
            path for path in paths
            if os.path.splitext(os.path.basename(path))[0].lower() in wanted
        ]

    if not paths:
        print(f"No videos found in {INPUT_DIR}")
        return

    print(f"Found {len(paths)} video(s).")
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(OUTPUT_DIR, f"{name}_skeleton.mp4")
        print(f"Processing {os.path.basename(path)} ...")
        process_video(path, out_path)

    print("All done.")


if __name__ == "__main__":
    main()
