"""
hand_tracker.py
===============
Handles webcam capture and MediaPipe hand-landmark detection using the
new Tasks API (mediapipe >= 0.10.x).

Provides smoothed 3D coordinates for every landmark on both hands.
"""

import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

# ---------------------------------------------------------------------------
# Path to the .task model file (download from Google if missing)
# ---------------------------------------------------------------------------

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'hand_landmarker.task')

# ---------------------------------------------------------------------------
# Smoothing helpers
# ---------------------------------------------------------------------------

class LandmarkSmoother:
    """Exponential moving-average smoother for a fixed number of 3-D points."""

    def __init__(self, num_points: int = 21, alpha: float = 0.45):
        """
        Parameters
        ----------
        num_points : int
            Number of landmarks per hand (MediaPipe gives 21).
        alpha : float
            Smoothing factor in [0, 1].  Higher = less smoothing.
        """
        self.alpha = alpha
        self.num_points = num_points
        self.prev: np.ndarray | None = None          # shape (num_points, 3)

    def smooth(self, raw: np.ndarray) -> np.ndarray:
        """Apply exponential smoothing and return filtered landmarks."""
        if self.prev is None:
            self.prev = raw.copy()
            return raw
        self.prev = self.alpha * raw + (1 - self.alpha) * self.prev
        return self.prev.copy()

    def reset(self):
        self.prev = None


# ---------------------------------------------------------------------------
# Drawing connections (same as MediaPipe HAND_CONNECTIONS)
# ---------------------------------------------------------------------------

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # index
    (0, 9), (9, 10), (10, 11), (11, 12),   # middle  (via wrist→9)
    (0, 13), (13, 14), (14, 15), (15, 16), # ring    (via wrist→13)
    (0, 17), (17, 18), (18, 19), (19, 20), # pinky   (via wrist→17)
    (5, 9), (9, 13), (13, 17),             # palm connections
]

# ---------------------------------------------------------------------------
# Main tracker
# ---------------------------------------------------------------------------

class HandTracker:
    """
    Wraps MediaPipe Hand Landmarker (Tasks API) to detect up to two hands.

    Attributes
    ----------
    hands_data : dict
        ``{'Left': {'raw': np.ndarray, 'smooth': np.ndarray}, 'Right': …}``
        Arrays have shape ``(21, 3)`` — (x, y, z) normalised.
    """

    # Landmark indices for quick reference
    WRIST = 0
    THUMB_TIP = 4
    INDEX_TIP = 8
    MIDDLE_TIP = 12
    RING_TIP = 16
    PINKY_TIP = 20

    FINGER_TIPS = [4, 8, 12, 16, 20]
    FINGER_PIPS = [3, 6, 10, 14, 18]      # proximal inter-phalangeal joints
    FINGER_MCPS = [2, 5, 9, 13, 17]       # metacarpo-phalangeal joints

    def __init__(
        self,
        max_hands: int = 2,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.6,
        smoothing_alpha: float = 0.45,
    ):
        # Create the Hand Landmarker using the Tasks API
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=tracking_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.landmarker = HandLandmarker.create_from_options(options)

        # Smoothers keyed by handedness label
        self._smoothers: dict[str, LandmarkSmoother] = {
            'Left':  LandmarkSmoother(alpha=smoothing_alpha),
            'Right': LandmarkSmoother(alpha=smoothing_alpha),
        }

        # Public — updated every frame by process()
        self.hands_data: dict[str, dict] = {}
        self.num_hands: int = 0

        # Frame counter for VIDEO mode timestamps
        self._frame_ts = 0

    # ------------------------------------------------------------------
    # Core processing
    # ------------------------------------------------------------------

    def process(self, frame: np.ndarray) -> np.ndarray:
        """
        Detect hands in *frame* (BGR).  Updates ``self.hands_data``.

        Returns
        -------
        np.ndarray
            The original *frame* (unmodified) for later rendering.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires monotonically increasing timestamps (ms)
        self._frame_ts += 33  # ~30 fps
        result = self.landmarker.detect_for_video(mp_image, self._frame_ts)

        self.hands_data.clear()
        self.num_hands = 0

        if result.hand_landmarks and result.handedness:
            self.num_hands = len(result.hand_landmarks)
            for hand_lms, hand_info in zip(
                result.hand_landmarks,
                result.handedness,
            ):
                label = hand_info[0].category_name   # 'Left' / 'Right'
                raw = self._landmarks_to_array(hand_lms)
                smooth = self._smoothers[label].smooth(raw)
                self.hands_data[label] = {
                    'raw': raw,
                    'smooth': smooth,
                }
        else:
            # Reset smoothers when hand disappears
            for s in self._smoothers.values():
                s.reset()

        return frame

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def draw_skeleton(self, frame: np.ndarray, label: str,
                      color: tuple[int, int, int] | None = None) -> None:
        """Draw full 21-point skeleton on *frame* for hand *label*."""
        data = self.hands_data.get(label)
        if data is None:
            return

        pts = data['smooth']  # (21, 3)
        h, w, _ = frame.shape
        joint_color = color or ((0, 255, 128) if label == 'Right' else (255, 128, 0))

        # Draw connections
        for i, j in HAND_CONNECTIONS:
            x1, y1 = int(pts[i, 0] * w), int(pts[i, 1] * h)
            x2, y2 = int(pts[j, 0] * w), int(pts[j, 1] * h)
            cv2.line(frame, (x1, y1), (x2, y2), joint_color, 2)

        # Draw joints
        for idx in range(21):
            x = int(pts[idx, 0] * w)
            y = int(pts[idx, 1] * h)
            cv2.circle(frame, (x, y), 3, joint_color, -1)
            cv2.circle(frame, (x, y), 4, (255, 255, 255), 1)

    def draw_fingertips(self, frame: np.ndarray, label: str,
                        radius: int = 10, glow: bool = True) -> None:
        """Draw only fingertips with optional glow circles (artistic mode)."""
        data = self.hands_data.get(label)
        if data is None:
            return
        h, w, _ = frame.shape
        pts = data['smooth']
        base_hue = 0 if label == 'Right' else 120  # green / cyan

        for i, idx in enumerate(self.FINGER_TIPS):
            x = int(pts[idx, 0] * w)
            y = int(pts[idx, 1] * h)
            hue = (base_hue + i * 30) % 180
            bgr = self._hsv_to_bgr(hue, 255, 255)

            if glow:
                overlay = frame.copy()
                cv2.circle(overlay, (x, y), radius * 3, bgr, -1)
                cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
            cv2.circle(frame, (x, y), radius, bgr, -1)

    # ------------------------------------------------------------------
    # Convenience getters
    # ------------------------------------------------------------------

    def get_landmark(self, label: str, idx: int,
                     smoothed: bool = True) -> np.ndarray | None:
        """Return (x, y, z) ndarray for a single landmark, or None."""
        data = self.hands_data.get(label)
        if data is None:
            return None
        key = 'smooth' if smoothed else 'raw'
        return data[key][idx]

    def get_fingertip_positions(self, label: str) -> dict[str, np.ndarray] | None:
        """Return dict mapping finger name → (x, y, z)."""
        data = self.hands_data.get(label)
        if data is None:
            return None
        pts = data['smooth']
        names = ['thumb', 'index', 'middle', 'ring', 'pinky']
        return {n: pts[i] for n, i in zip(names, self.FINGER_TIPS)}

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _landmarks_to_array(hand_lms) -> np.ndarray:
        """Convert Tasks API landmark list → (21, 3) ndarray."""
        return np.array([[lm.x, lm.y, lm.z] for lm in hand_lms],
                        dtype=np.float32)

    @staticmethod
    def _hsv_to_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
        """Convert single HSV pixel to BGR tuple."""
        pixel = np.uint8([[[h, s, v]]])
        bgr = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0][0]
        return int(bgr[0]), int(bgr[1]), int(bgr[2])

    # ------------------------------------------------------------------
    def release(self):
        self.landmarker.close()
