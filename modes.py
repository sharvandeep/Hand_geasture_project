"""
modes.py
========
Implements the four interaction modes, the mode-switching logic, and
integrates the screen-space UI system for reliable mode/tool selection.

Modes
-----
- DrawMode    : air-draw smooth coloured lines on the webcam feed AND in 3D
- BlobMode    : build 3D particle blobs from hand movement
- ObjectMode  : spawn / manipulate basic 3D shapes (cube, sphere, pyramid)
- ControlMode : two-hand 3D camera control (zoom, rotate)

The ``ModeManager`` holds the active mode, handles switching via the
sidebar menu dwell buttons, and exposes a unified ``update()`` / ``render()``
API.
"""

from __future__ import annotations
import math
import json
import time
import numpy as np
import cv2

from hand_tracker import HandTracker
from gesture_detector import Gesture, GestureDetector
from ui import SidebarMenu, ScreenButton, ToolPalette


# ======================================================================
# Helpers
# ======================================================================

def get_world_pos(pt: np.ndarray) -> np.ndarray:
    return np.array([
        (pt[0] - 0.5) * 6.0,
        -(pt[1] - 0.5) * 4.5,
        -pt[2] * 5.0
    ], dtype=np.float32)


def get_hand_positions(tracker, detector):
    hand_positions = {}
    for label in ('Right', 'Left'):
        tip = tracker.get_landmark(label, HandTracker.INDEX_TIP)
        thumb = tracker.get_landmark(label, HandTracker.THUMB_TIP)
        if tip is not None and thumb is not None:
            tip_w = get_world_pos(tip)
            thumb_w = get_world_pos(thumb)
            midpoint = (tip_w + thumb_w) / 2.0
            hand_positions[label] = {
                'midpoint': midpoint,
                'gesture': detector.gesture_for(label)
            }
    return hand_positions


# ======================================================================
# Base mode
# ======================================================================

class BaseMode:
    """Abstract base for all modes."""

    name: str = "BASE"

    def update(self, tracker: HandTracker, detector: GestureDetector,
               frame_w: int, frame_h: int) -> list[str]:
        """Process one frame.  Return a list of status strings for the HUD."""
        return []

    def render_3d(self, renderer) -> None:
        """Draw 3D content into the OpenGL scene."""
        pass

    def render_overlay(self, frame: np.ndarray, tracker: HandTracker) -> None:
        """Draw 2D content directly onto the webcam frame."""
        pass

    def on_enter(self):
        """Called when mode becomes active."""
        pass

    def on_exit(self):
        """Called when mode is deactivated."""
        pass

    def get_tool_buttons(self) -> list[ScreenButton]:
        """Return contextual tool buttons for this mode."""
        return []


# ======================================================================
# Draw Mode — draws on BOTH the webcam feed (2D) and the 3D scene
# ======================================================================

class DrawMode(BaseMode):
    """
    Track index fingertip and draw smooth coloured lines.

    - POINT gesture activates drawing
    - WIPE erases trails near the hand
    - PINCH cycles colour
    - FIST clears all drawings
    """

    name = "DRAW"

    PALETTE_BGR = [
        (50,  50,  255),   # red
        (50,  255, 100),   # green
        (255, 180, 50),    # blue
        (0,   230, 255),   # yellow
        (255, 80,  220),   # magenta
        (255, 255, 50),    # cyan
        (100, 200, 255),   # orange
        (200, 150, 255),   # pink
    ]

    PALETTE_GL = [
        (1.0, 0.2, 0.2),
        (0.4, 1.0, 0.2),
        (0.2, 0.7, 1.0),
        (1.0, 0.9, 0.0),
        (0.86, 0.31, 1.0),
        (0.2, 1.0, 1.0),
        (1.0, 0.78, 0.39),
        (1.0, 0.59, 0.78),
    ]

    def __init__(self):
        self.trails_2d: list[list[dict]] = []
        self._current_2d: list[dict] = []
        self._drawing = False
        self._color_idx = 0
        self._last_px: tuple | None = None
        self._precision = False
        self._color_cooldown = 0

    def get_tool_buttons(self) -> list[ScreenButton]:
        """Color picker + clear buttons."""
        buttons = []
        
        def make_color_handler(idx):
            def handler():
                self._color_idx = idx
            return handler

        # Show 4 color options
        color_names = ["R", "G", "B", "Y"]
        for i in range(4):
            b = ScreenButton(
                f"color_{i}", color_names[i], color_names[i],
                color_bgr=self.PALETTE_BGR[i],
                callback=make_color_handler(i)
            )
            if i == self._color_idx:
                b.is_active = True
            buttons.append(b)

        # Clear button
        buttons.append(ScreenButton(
            "clear_draw", "CLR", "X",
            color_bgr=(80, 80, 255),
            callback=self._clear_all
        ))
        return buttons

    def _clear_all(self):
        self.trails_2d.clear()
        self._current_2d.clear()
        self._drawing = False
        self._last_px = None

    def update(self, tracker, detector, frame_w, frame_h):
        status = []
        gesture = detector.any_gesture()
        hand_positions = get_hand_positions(tracker, detector)

        if self._color_cooldown > 0:
            self._color_cooldown -= 1

        # WIPE → Physical Eraser
        if gesture == Gesture.WIPE:
            erased_count = 0
            for label, h_data in hand_positions.items():
                if h_data['gesture'] == Gesture.WIPE:
                    hand_pos = h_data['midpoint']
                    new_trails = []
                    for trail in self.trails_2d:
                        keep_trail = True
                        for pt in trail:
                            dist = np.linalg.norm(np.array(pt['gl']) - hand_pos)
                            if dist < 0.8:
                                keep_trail = False
                                break
                        if keep_trail:
                            new_trails.append(trail)
                        else:
                            erased_count += 1
                    self.trails_2d = new_trails
            if erased_count > 0:
                status.append(f"✘ Wiped {erased_count} trail(s)")
            else:
                status.append("✋ Wipe mode — move over drawings")
            return status

        # FIST → clear all
        if gesture == Gesture.FIST:
            self._clear_all()
            status.append("✘ Cleared all drawings")
            return status

        # PINCH → cycle colour
        if gesture == Gesture.PINCH and self._color_cooldown <= 0:
            self._color_idx = (self._color_idx + 1) % len(self.PALETTE_BGR)
            self._color_cooldown = 12
            status.append(f"● Colour {self._color_idx + 1}/{len(self.PALETTE_BGR)}")
            return status

        # POINT → draw
        if gesture == Gesture.POINT:
            tip = tracker.get_landmark('Right', HandTracker.INDEX_TIP)
            if tip is None:
                tip = tracker.get_landmark('Left', HandTracker.INDEX_TIP)
            if tip is not None:
                px_x = int(tip[0] * frame_w)
                px_y = int(tip[1] * frame_h)
                gl_x = (tip[0] - 0.5) * 6.0
                gl_y = -(tip[1] - 0.5) * 4.5
                gl_z = -tip[2] * 5.0
                bgr = self.PALETTE_BGR[self._color_idx]
                gl_c = self.PALETTE_GL[self._color_idx]

                pt = {
                    'px': (px_x, px_y),
                    'bgr': bgr,
                    'gl': (gl_x, gl_y, gl_z),
                    'gl_c': gl_c,
                }

                if self._last_px is not None:
                    dist = math.hypot(px_x - self._last_px[0],
                                      px_y - self._last_px[1])
                    if dist > 4:
                        steps = max(2, int(dist / 3))
                        for s in range(1, steps):
                            t = s / steps
                            ix = int(self._last_px[0] + (px_x - self._last_px[0]) * t)
                            iy = int(self._last_px[1] + (px_y - self._last_px[1]) * t)
                            igx = self._current_2d[-1]['gl'][0] + (gl_x - self._current_2d[-1]['gl'][0]) * t
                            igy = self._current_2d[-1]['gl'][1] + (gl_y - self._current_2d[-1]['gl'][1]) * t
                            igz = self._current_2d[-1]['gl'][2] + (gl_z - self._current_2d[-1]['gl'][2]) * t
                            self._current_2d.append({
                                'px': (ix, iy), 'bgr': bgr,
                                'gl': (igx, igy, igz), 'gl_c': gl_c,
                            })

                self._current_2d.append(pt)
                self._last_px = (px_x, px_y)
                self._drawing = True
                status.append("✎ Drawing…")
        else:
            if self._drawing and len(self._current_2d) > 1:
                self.trails_2d.append(list(self._current_2d))
            self._current_2d.clear()
            self._last_px = None
            self._drawing = False

        return status

    def render_3d(self, renderer):
        all_trails = []
        for trail in self.trails_2d:
            gl_trail = [(p['gl'][0], p['gl'][1], p['gl'][2],
                         p['gl_c'][0], p['gl_c'][1], p['gl_c'][2])
                        for p in trail]
            all_trails.append(gl_trail)
        if self._current_2d:
            gl_trail = [(p['gl'][0], p['gl'][1], p['gl'][2],
                         p['gl_c'][0], p['gl_c'][1], p['gl_c'][2])
                        for p in self._current_2d]
            all_trails.append(gl_trail)
        renderer.draw_trails(all_trails, width=4.0)

    def render_overlay(self, frame, tracker):
        h, w = frame.shape[:2]
        for trail in self.trails_2d:
            self._draw_trail_on_frame(frame, trail)
        if self._current_2d:
            self._draw_trail_on_frame(frame, self._current_2d)

        # Colour swatch
        c = self.PALETTE_BGR[self._color_idx]
        cv2.rectangle(frame, (w - 55, 60), (w - 15, 95), c, -1)
        cv2.rectangle(frame, (w - 55, 60), (w - 15, 95), (255, 255, 255), 2)
        cv2.putText(frame, "Color", (w - 58, 112),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

    @staticmethod
    def _draw_trail_on_frame(frame, trail):
        if len(trail) < 2:
            return
        bgr = trail[0]['bgr']
        pts = np.array([p['px'] for p in trail], dtype=np.int32)
        overlay = frame.copy()
        cv2.polylines(overlay, [pts], False, bgr, 8, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        cv2.polylines(frame, [pts], False, bgr, 3, cv2.LINE_AA)
        cv2.polylines(frame, [pts], False,
                      (min(255, bgr[0]+80), min(255, bgr[1]+80), min(255, bgr[2]+80)),
                      1, cv2.LINE_AA)


# ======================================================================
# Blob Mode
# ======================================================================

class BlobMode(BaseMode):
    """
    Create 3D particle blobs from hand movement.

    - POINT → add particles at fingertip
    - WIPE → erase particles physically
    - PINCH → increase density
    - OPEN_PALM → expand blob outward
    - FIST → clear all
    """

    name = "BLOB"

    def __init__(self):
        self.particles: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._density = 2
        self._max_particles = 5000
        self._base_color = (0.3, 0.9, 0.6)

    def get_tool_buttons(self) -> list[ScreenButton]:
        buttons = []
        buttons.append(ScreenButton(
            "blob_clear", "CLR", "X",
            color_bgr=(80, 80, 255),
            callback=lambda: setattr(self, 'particles', np.empty((0, 3), dtype=np.float32))
        ))
        return buttons

    def update(self, tracker, detector, frame_w, frame_h):
        status = []
        gesture = detector.any_gesture()
        hand_positions = get_hand_positions(tracker, detector)

        # WIPE → Erase particles physically
        if gesture == Gesture.WIPE:
            erased_count = 0
            for label, h_data in hand_positions.items():
                if h_data['gesture'] == Gesture.WIPE and self.particles.shape[0] > 0:
                    hand_pos = h_data['midpoint']
                    dists = np.linalg.norm(self.particles - hand_pos, axis=1)
                    keep_mask = dists > 1.2
                    erased_count += int(np.sum(~keep_mask))
                    self.particles = self.particles[keep_mask]
            if erased_count > 0:
                status.append(f"✘ Wiped {erased_count} particles")
            else:
                status.append("✋ Wipe mode — move over particles")
            return status

        # FIST → clear
        if gesture == Gesture.FIST:
            self.particles = np.empty((0, 3), dtype=np.float32)
            self._density = 2
            status.append("✘ Blob cleared")
            return status

        # PINCH → increase density
        if gesture == Gesture.PINCH:
            self._density = min(12, self._density + 1)
            status.append(f"◆ Density: {self._density}")

        # OPEN_PALM → expand blob
        if gesture == Gesture.OPEN_PALM and len(self.particles) > 0:
            centroid = self.particles.mean(axis=0)
            directions = self.particles - centroid
            norms = np.linalg.norm(directions, axis=1, keepdims=True) + 1e-6
            self.particles += (directions / norms) * 0.025
            status.append("↔ Expanding")

        # POINT → add particles
        if gesture == Gesture.POINT:
            tip = tracker.get_landmark('Right', HandTracker.INDEX_TIP)
            if tip is None:
                tip = tracker.get_landmark('Left', HandTracker.INDEX_TIP)
            if tip is not None:
                cx = (tip[0] - 0.5) * 6.0
                cy = -(tip[1] - 0.5) * 4.5
                cz = -tip[2] * 5.0
                new_pts = np.random.randn(self._density, 3).astype(np.float32) * 0.15
                new_pts[:, 0] += cx
                new_pts[:, 1] += cy
                new_pts[:, 2] += cz
                if len(self.particles) + len(new_pts) <= self._max_particles:
                    self.particles = np.vstack([self.particles, new_pts])
                status.append(f"● Particles: {len(self.particles)}")

        return status

    def render_3d(self, renderer):
        renderer.draw_blob_particles(self.particles, self._base_color)

    def render_overlay(self, frame, tracker):
        h, w = frame.shape[:2]
        if len(self.particles) > 0:
            for pt in self.particles[::3]:
                px = int((pt[0] / 6.0 + 0.5) * w)
                py = int((-pt[1] / 4.5 + 0.5) * h)
                if 0 <= px < w and 0 <= py < h:
                    cv2.circle(frame, (px, py), 2, (80, 230, 160), -1)
        info = f"Particles: {len(self.particles)} | Density: {self._density}"
        cv2.putText(frame, info, (w - 280, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 230, 160), 1)


# ======================================================================
# Object Mode
# ======================================================================

class ObjectMode(BaseMode):
    """
    Spawn and manipulate 3D objects physics-style.

    - THREE_FINGERS → spawn next shape type
    - Hover over object → highlights yellow
    - PINCH while hovering → grab and hold object
    - Pinch with other hand while grabbed → scale object
    - FIST while hovered/grabbed → delete
    """

    name = "OBJECT"
    SHAPE_CYCLE = ['cube', 'sphere', 'pyramid']

    def __init__(self):
        self.scene: list[dict] = []
        self._selected_idx: int | None = None
        self._grabbed_obj_idx: int | None = None
        self._grabbing_hand: str | None = None

        self._shape_cycle_idx = 0
        self._spawn_cooldown = 0
        self._other_hand_base_pinch: float | None = None
        self._base_scale: float = 1.0
        self._spawn_type = 'cube'  # default spawn type

    def get_tool_buttons(self) -> list[ScreenButton]:
        buttons = []
        for shape in self.SHAPE_CYCLE:
            icon = {"cube": "C", "sphere": "S", "pyramid": "P"}[shape]
            color = {"cube": (200, 200, 50), "sphere": (50, 150, 255), "pyramid": (220, 80, 220)}[shape]
            b = ScreenButton(
                f"spawn_{shape}", shape[:3].upper(), icon,
                color_bgr=color,
                callback=lambda s=shape: self._set_spawn_type(s)
            )
            if shape == self._spawn_type:
                b.is_active = True
            buttons.append(b)

        # Clear all button
        buttons.append(ScreenButton(
            "obj_clear", "CLR", "X",
            color_bgr=(80, 80, 255),
            callback=lambda: self.scene.clear()
        ))
        return buttons

    def _set_spawn_type(self, shape_type: str):
        self._spawn_type = shape_type

    def update(self, tracker, detector, frame_w, frame_h):
        status = []

        if self._spawn_cooldown > 0:
            self._spawn_cooldown -= 1

        hand_positions = get_hand_positions(tracker, detector)

        # 1. Spawning (THREE_FINGERS spawns the selected type)
        if detector.any_gesture() == Gesture.THREE_FINGERS and self._spawn_cooldown <= 0:
            spawn_pos = np.array([0., 0., 0.])
            if 'Right' in hand_positions:
                spawn_pos = hand_positions['Right']['midpoint']
            elif 'Left' in hand_positions:
                spawn_pos = hand_positions['Left']['midpoint']

            obj = {
                'type': self._spawn_type,
                'pos': spawn_pos.tolist(),
                'scale': 1.0,
                'rotation': [0.0, 0.0, 0.0],
                'color': list(self._next_color()),
            }
            self.scene.append(obj)
            self._spawn_cooldown = 20
            status.append(f"✦ Spawned {self._spawn_type}")

        # 2. Grab Logic
        if self._grabbed_obj_idx is not None:
            if self._grabbed_obj_idx >= len(self.scene):
                self._grabbed_obj_idx = None
            else:
                grabbing_hand = self._grabbing_hand
                if grabbing_hand in hand_positions and hand_positions[grabbing_hand]['gesture'] == Gesture.PINCH:
                    obj = self.scene[self._grabbed_obj_idx]
                    target = hand_positions[grabbing_hand]['midpoint']
                    for i in range(3):
                        obj['pos'][i] += (target[i] - obj['pos'][i]) * 0.4

                    status.append(f"✋ Holding {obj['type']}")

                    # Scale using OTHER hand
                    other_hand = 'Left' if grabbing_hand == 'Right' else 'Right'
                    other_tip = tracker.get_landmark(other_hand, HandTracker.INDEX_TIP)
                    other_thumb = tracker.get_landmark(other_hand, HandTracker.THUMB_TIP)
                    if other_tip is not None and other_thumb is not None:
                        dist = np.linalg.norm(other_tip[:2] - other_thumb[:2])
                        if (other_hand in hand_positions and
                            hand_positions[other_hand]['gesture'] == Gesture.PINCH) or dist < 0.15:
                            if self._other_hand_base_pinch is None:
                                self._other_hand_base_pinch = dist
                                self._base_scale = obj['scale']
                            else:
                                diff = dist - self._other_hand_base_pinch
                                obj['scale'] = max(0.2, min(5.0, self._base_scale + diff * 10.0))
                                status.append(f"↔ Scale: {obj['scale']:.2f}")
                        else:
                            self._other_hand_base_pinch = None
                    else:
                        self._other_hand_base_pinch = None

                    # Rotate
                    angle_deg = math.degrees(detector.hand_angle)
                    obj['rotation'][1] += (angle_deg - obj['rotation'][1]) * 0.1

                    # Delete while grabbed
                    if (detector.gesture_for(grabbing_hand) == Gesture.FIST or
                        (other_hand in hand_positions and
                         hand_positions[other_hand]['gesture'] == Gesture.FIST)):
                        removed = self.scene.pop(self._grabbed_obj_idx)
                        status.append(f"✘ Deleted {removed['type']}")
                        self._grabbed_obj_idx = None
                        self._selected_idx = None
                else:
                    self._grabbed_obj_idx = None
                    self._grabbing_hand = None
                    self._other_hand_base_pinch = None

        # 3. Hover / Touch Logic
        if self._grabbed_obj_idx is None:
            closest_idx = None
            closest_dist = 999.0
            hover_hand = None

            for i, obj in enumerate(self.scene):
                obj_pos = np.array(obj['pos'])
                rad = obj['scale'] * 0.6
                for label, h_data in hand_positions.items():
                    dist = np.linalg.norm(h_data['midpoint'] - obj_pos)
                    if dist < rad and dist < closest_dist:
                        closest_dist = dist
                        closest_idx = i
                        hover_hand = label

            self._selected_idx = closest_idx

            if self._selected_idx is not None:
                status.append("🖐 Touch detected")
                if hover_hand and hand_positions[hover_hand]['gesture'] == Gesture.PINCH:
                    self._grabbed_obj_idx = self._selected_idx
                    self._grabbing_hand = hover_hand
                    status.append("Grabbed!")
                if hover_hand and hand_positions[hover_hand]['gesture'] == Gesture.FIST:
                    removed = self.scene.pop(self._selected_idx)
                    status.append(f"✘ Deleted {removed['type']}")
                    self._selected_idx = None

        if not status:
            status.append(f"Objects: {len(self.scene)} | Type: {self._spawn_type}")
        return status

    def render_3d(self, renderer):
        for i, obj in enumerate(self.scene):
            renderer.draw_scene_object(obj)
            if i == self._selected_idx or i == self._grabbed_obj_idx:
                renderer.draw_selection_highlight(obj)

    def render_overlay(self, frame, tracker):
        h, w = frame.shape[:2]
        for i, obj in enumerate(self.scene):
            px = int((obj['pos'][0] / 6.0 + 0.5) * w)
            py = int((-obj['pos'][1] / 4.5 + 0.5) * h)
            is_sel = (i == self._selected_idx or i == self._grabbed_obj_idx)
            c = (0, 255, 255) if is_sel else (200, 200, 200)
            r = 18 if is_sel else 12
            cv2.circle(frame, (px, py), r, c, 2)
            label = obj['type'][0].upper()
            cv2.putText(frame, label, (px - 5, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)

        idx = self._grabbed_obj_idx if self._grabbed_obj_idx is not None else self._selected_idx
        if idx is not None and idx < len(self.scene):
            obj = self.scene[idx]
            info = f"[{obj['type'].upper()}] Scale:{obj['scale']:.1f}"
            cv2.putText(frame, info, (w - 240, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

    @staticmethod
    def _next_color():
        hue = np.random.uniform(0, 1)
        return (
            0.5 + 0.5 * math.sin(hue * 6.28),
            0.5 + 0.5 * math.sin(hue * 6.28 + 2.09),
            0.5 + 0.5 * math.sin(hue * 6.28 + 4.19),
        )


# Need OpenGL for render_3d highlight
from OpenGL.GL import (glPushAttrib, glPopAttrib, glDisable, glPolygonMode,
                       glLineWidth, glColor3f, GL_ALL_ATTRIB_BITS,
                       GL_LIGHTING, GL_FRONT_AND_BACK, GL_LINE, GL_FILL)


# ======================================================================
# Control Mode (Smoothed)
# ======================================================================

class ControlMode(BaseMode):
    """Two-hand 3D camera control with heavy smoothing."""

    name = "CONTROL"

    def __init__(self):
        self._prev_dist: float | None = None
        self._smooth_zoom: float = 0.0
        self._smooth_rot: float = 0.0

    def update(self, tracker, detector, frame_w, frame_h):
        status = []
        if detector.combined_gesture == Gesture.TWO_HANDS_OPEN:
            status.append("🙌 Two-hand control active")
            dist = detector.two_hand_distance
            status.append(f"↔ Distance: {dist:.3f}")
        else:
            self._prev_dist = None
            status.append("Show both palms for camera control")

        angle = math.degrees(detector.hand_angle)
        status.append(f"∠ Hand angle: {angle:.0f}°")
        return status

    def apply_to_camera(self, camera, detector):
        if detector.combined_gesture == Gesture.TWO_HANDS_OPEN:
            if self._prev_dist is not None:
                dist = detector.two_hand_distance
                delta = dist - self._prev_dist
                self._smooth_zoom += -delta * 8.0
                self._prev_dist = dist
            else:
                self._prev_dist = detector.two_hand_distance
        else:
            self._prev_dist = None

        angle_deg = math.degrees(detector.hand_angle)
        self._smooth_rot += angle_deg * 0.01

        # Apply with heavy dampening
        camera.zoom(self._smooth_zoom * 0.08)
        camera.rotate(self._smooth_rot * 0.08, 0)

        self._smooth_zoom *= 0.85
        self._smooth_rot *= 0.85

    def render_overlay(self, frame, tracker):
        h, w = frame.shape[:2]
        cv2.putText(frame, "CAMERA CONTROL", (w // 2 - 80, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        cv2.putText(frame, "Two palms: zoom | Hand tilt: orbit",
                    (w // 2 - 130, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)


# ======================================================================
# Mode Manager
# ======================================================================

class ModeManager:
    """
    Holds all modes. Uses a 2D Sidebar Menu for mode switching.
    The user hovers their index finger over a button for 0.6s to switch.
    """

    MODE_ORDER = ['DRAW', 'BLOB', 'OBJECT', 'CONTROL']

    MODE_ICONS = {
        'DRAW':    'D',
        'BLOB':    'B',
        'OBJECT':  'O',
        'CONTROL': 'C',
    }

    MODE_COLORS_BGR = {
        'DRAW':    (50, 200, 100),
        'BLOB':    (80, 230, 160),
        'OBJECT':  (0, 200, 255),
        'CONTROL': (255, 180, 50),
    }

    def __init__(self):
        self.modes: dict[str, BaseMode] = {
            'DRAW':    DrawMode(),
            'BLOB':    BlobMode(),
            'OBJECT':  ObjectMode(),
            'CONTROL': ControlMode(),
        }
        self._active_key = 'DRAW'

        # --- Build Sidebar Menu ---
        self.sidebar = SidebarMenu()
        for key in self.MODE_ORDER:
            btn = ScreenButton(
                id=f"mode_{key}",
                label=key,
                icon=self.MODE_ICONS[key],
                color_bgr=self.MODE_COLORS_BGR[key],
                callback=self._make_switch_handler(key)
            )
            self.sidebar.add_button(btn)
        self.sidebar.set_active(f"mode_{self._active_key}")

        # --- Tool Palette ---
        self.tool_palette = ToolPalette()
        self._refresh_tools()

    def _make_switch_handler(self, key: str):
        def handler():
            if self._active_key != key:
                self.active.on_exit()
                self._active_key = key
                self.active.on_enter()
                self.sidebar.set_active(f"mode_{key}")
                self._refresh_tools()
        return handler

    def _refresh_tools(self):
        """Refresh contextual tool palette for the current mode."""
        self.tool_palette.set_buttons(self.active.get_tool_buttons())

    @property
    def active(self) -> BaseMode:
        return self.modes[self._active_key]

    @property
    def active_name(self) -> str:
        return self._active_key

    def switch_next(self):
        idx = self.MODE_ORDER.index(self._active_key)
        self.active.on_exit()
        self._active_key = self.MODE_ORDER[(idx + 1) % len(self.MODE_ORDER)]
        self.active.on_enter()
        self.sidebar.set_active(f"mode_{self._active_key}")
        self._refresh_tools()

    def update(self, tracker: HandTracker, detector: GestureDetector,
               frame_w: int, frame_h: int) -> list[str]:
        # Get index fingertip position in screen space
        finger_x, finger_y = None, None
        tip = tracker.get_landmark('Right', HandTracker.INDEX_TIP)
        if tip is None:
            tip = tracker.get_landmark('Left', HandTracker.INDEX_TIP)
        if tip is not None:
            finger_x = int(tip[0] * frame_w)
            finger_y = int(tip[1] * frame_h)

        # Layout menus
        self.sidebar.layout(frame_h)
        self.tool_palette.layout(frame_w)

        # Update sidebar (mode switching)
        menu_status = self.sidebar.update(finger_x, finger_y)

        # Update tool palette (contextual tools)
        self._refresh_tools()
        self.tool_palette.layout(frame_w)
        tool_status = self.tool_palette.update(finger_x, finger_y)

        # Update active mode
        mode_status = self.active.update(tracker, detector, frame_w, frame_h)

        return menu_status + tool_status + mode_status

    def render_3d(self, renderer):
        self.active.render_3d(renderer)

    def render_overlay(self, frame, tracker):
        self.active.render_overlay(frame, tracker)
        # Draw sidebar and tool palette on top
        self.sidebar.draw(frame)
        self.tool_palette.draw(frame)

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save_state(self, path: str = 'scene_state.json'):
        data = {}
        draw_mode: DrawMode = self.modes['DRAW']
        serialised_trails = []
        for trail in draw_mode.trails_2d:
            serialised_trails.append([{
                'px': list(p['px']), 'bgr': list(p['bgr']),
                'gl': list(p['gl']), 'gl_c': list(p['gl_c']),
            } for p in trail])
        data['trails'] = serialised_trails

        blob_mode: BlobMode = self.modes['BLOB']
        data['blob_particles'] = blob_mode.particles.tolist()

        obj_mode: ObjectMode = self.modes['OBJECT']
        data['scene_objects'] = obj_mode.scene

        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    def load_state(self, path: str = 'scene_state.json'):
        try:
            with open(path) as f:
                data = json.load(f)
        except FileNotFoundError:
            return

        draw_mode: DrawMode = self.modes['DRAW']
        raw_trails = data.get('trails', [])
        draw_mode.trails_2d = []
        for trail in raw_trails:
            draw_mode.trails_2d.append([{
                'px': tuple(p['px']), 'bgr': tuple(p['bgr']),
                'gl': tuple(p['gl']), 'gl_c': tuple(p['gl_c']),
            } for p in trail])

        blob_mode: BlobMode = self.modes['BLOB']
        pts = data.get('blob_particles', [])
        blob_mode.particles = (np.array(pts, dtype=np.float32).reshape(-1, 3)
                                if pts else np.empty((0, 3), dtype=np.float32))

        obj_mode: ObjectMode = self.modes['OBJECT']
        obj_mode.scene = data.get('scene_objects', [])
