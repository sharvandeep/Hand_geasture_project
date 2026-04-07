"""
gesture_detector.py
===================
Recognises gestures from hand-landmark positions using geometric rules.

Supported gestures
------------------
- POINT         : only index finger extended
- TWO_FINGERS   : index + middle extended
- PINCH         : thumb tip close to index tip
- FIST          : all fingers curled
- OPEN_PALM     : all fingers extended
- THREE_FINGERS : index + middle + ring extended (used for object spawn)
- NONE          : no recognisable gesture (fallback)

Two-hand gestures
-----------------
- TWO_HANDS_OPEN : both hands show OPEN_PALM
"""

from __future__ import annotations
import math
import numpy as np
from hand_tracker import HandTracker


# ---------------------------------------------------------------------------
# Gesture labels (simple string enum)
# ---------------------------------------------------------------------------

class Gesture:
    NONE          = 'NONE'
    POINT         = 'POINT'
    TWO_FINGERS   = 'TWO_FINGERS'
    THREE_FINGERS = 'THREE_FINGERS'
    PINCH         = 'PINCH'
    FIST          = 'FIST'
    OPEN_PALM     = 'OPEN_PALM'
    TWO_HANDS_OPEN = 'TWO_HANDS_OPEN'
    WIPE          = 'WIPE'


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class GestureDetector:
    """
    Stateless gesture classifier.  Call ``detect()`` once per frame
    after ``HandTracker.process()`` has run.
    """

    # Distance threshold for pinch (normalised coords)
    PINCH_THRESHOLD = 0.055

    def __init__(self):
        self.left_gesture:  str = Gesture.NONE
        self.right_gesture: str = Gesture.NONE
        self.combined_gesture: str = Gesture.NONE   # for two-hand gestures

        # Extra quantities useful for interactions
        self.pinch_distance:  float = 1.0      # 0-1 normalised
        self.two_hand_distance: float = 1.0    # distance between palm centres
        self.hand_angle: float = 0.0           # approx wrist→middle-mcp angle (radians)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, tracker: HandTracker) -> None:
        """Run detection on the current tracker state (call once per frame)."""
        self.left_gesture  = self._classify_single(tracker, 'Left')
        self.right_gesture = self._classify_single(tracker, 'Right')
        self._detect_combined(tracker)
        self._compute_extras(tracker)

    # ------------------------------------------------------------------
    # Single-hand classification
    # ------------------------------------------------------------------

    def _classify_single(self, tracker: HandTracker, label: str) -> str:
        data = tracker.hands_data.get(label)
        if data is None:
            return Gesture.NONE

        pts = data['smooth']  # (21, 3)

        # Finger-up flags (True = extended)
        fingers_up = self._fingers_up(pts, label)
        count_up = sum(fingers_up)

        # Pinch check first — thumb + index tips close
        pinch_dist = np.linalg.norm(pts[4, :2] - pts[8, :2])
        if pinch_dist < self.PINCH_THRESHOLD:
            self.pinch_distance = pinch_dist / self.PINCH_THRESHOLD
            return Gesture.PINCH

        # Wipe check — index, middle, ring, pinky extended and close together
        max_dist_between_fingers = np.linalg.norm(pts[8, :2] - pts[20, :2])
        if fingers_up[1] and fingers_up[2] and fingers_up[3] and fingers_up[4]:
            if max_dist_between_fingers < 0.12:  # Threshold for touching fingers
                return Gesture.WIPE

        # Fist — no fingers up (including thumb)
        if count_up == 0:
            return Gesture.FIST

        # Open palm — all five up
        if count_up == 5:
            return Gesture.OPEN_PALM

        # Point — only index
        if fingers_up == [False, True, False, False, False]:
            return Gesture.POINT

        # Two fingers — index + middle
        if fingers_up[1] and fingers_up[2] and count_up == 2:
            return Gesture.TWO_FINGERS

        # Three fingers — index + middle + ring
        if fingers_up[1] and fingers_up[2] and fingers_up[3] and count_up == 3:
            return Gesture.THREE_FINGERS

        return Gesture.NONE

    # ------------------------------------------------------------------
    # Two-hand gestures
    # ------------------------------------------------------------------

    def _detect_combined(self, tracker: HandTracker) -> None:
        left  = tracker.hands_data.get('Left')
        right = tracker.hands_data.get('Right')

        if left is not None and right is not None:
            if (self.left_gesture == Gesture.OPEN_PALM and
                    self.right_gesture == Gesture.OPEN_PALM):
                self.combined_gesture = Gesture.TWO_HANDS_OPEN
            else:
                self.combined_gesture = Gesture.NONE

            # Distance between wrist centres (for zoom)
            l_wrist = left['smooth'][0, :2]
            r_wrist = right['smooth'][0, :2]
            self.two_hand_distance = float(np.linalg.norm(l_wrist - r_wrist))
        else:
            self.combined_gesture = Gesture.NONE
            self.two_hand_distance = 1.0

    # ------------------------------------------------------------------
    # Extra numeric features
    # ------------------------------------------------------------------

    def _compute_extras(self, tracker: HandTracker) -> None:
        """Compute hand rotation angle (for right hand by default)."""
        data = tracker.hands_data.get('Right') or tracker.hands_data.get('Left')
        if data is None:
            self.hand_angle = 0.0
            return
        pts = data['smooth']
        wrist = pts[0, :2]
        mid_mcp = pts[9, :2]
        delta = mid_mcp - wrist
        self.hand_angle = math.atan2(delta[1], delta[0])

    # ------------------------------------------------------------------
    # Finger-up heuristics
    # ------------------------------------------------------------------

    @staticmethod
    def _fingers_up(pts: np.ndarray, label: str) -> list[bool]:
        """
        Return [thumb, index, middle, ring, pinky] booleans.

        Uses simple geometric checks:
        - For thumb: compare tip x vs IP joint x (mirrored for left hand).
        - For other fingers: tip y < PIP y means extended (screen coords).
        """
        flags: list[bool] = []

        # Thumb — lateral comparison
        # MediaPipe mirrors: for Right hand (appears on left side of image),
        # thumb tip x < thumb IP x means extended.
        thumb_tip = pts[4]
        thumb_ip  = pts[3]
        if label == 'Right':
            flags.append(thumb_tip[0] < thumb_ip[0])
        else:
            flags.append(thumb_tip[0] > thumb_ip[0])

        # Four fingers — tip.y < pip.y  (lower y = higher on screen = extended)
        for tip_idx, pip_idx in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            flags.append(pts[tip_idx, 1] < pts[pip_idx, 1])

        return flags

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def gesture_for(self, label: str) -> str:
        """Return single-hand gesture for 'Left' or 'Right'."""
        return self.left_gesture if label == 'Left' else self.right_gesture

    def any_gesture(self) -> str:
        """Return the first non-NONE gesture found (right hand priority)."""
        if self.right_gesture != Gesture.NONE:
            return self.right_gesture
        if self.left_gesture != Gesture.NONE:
            return self.left_gesture
        if self.combined_gesture != Gesture.NONE:
            return self.combined_gesture
        return Gesture.NONE
