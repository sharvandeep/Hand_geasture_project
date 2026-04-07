"""
renderer.py
===========
Handles all visual output — polished OpenCV HUD overlays and Pygame + PyOpenGL 3D scene.
"""

from __future__ import annotations
import math
import time
import cv2
import numpy as np

import pygame
from pygame.locals import DOUBLEBUF, OPENGL
from OpenGL.GL import *
from OpenGL.GLU import *

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WINDOW_W, WINDOW_H = 960, 720
BG_COLOR = (0.05, 0.05, 0.08, 1.0)

# Colours for UI text (BGR for OpenCV)
COL_GREEN  = (0, 255, 128)
COL_CYAN   = (255, 220, 0)
COL_WHITE  = (255, 255, 255)
COL_YELLOW = (0, 255, 255)
COL_RED    = (80, 80, 255)
COL_MUTED  = (160, 160, 170)
COL_HEADER_BG = (15, 15, 25)

# Mode colours for HUD badges
MODE_COLORS = {
    'DRAW':    (50, 200, 100),
    'BLOB':    (80, 230, 160),
    'OBJECT':  (0, 200, 255),
    'CONTROL': (255, 180, 50),
}

# 3D shape colours (RGB floats for OpenGL)
SHAPE_COLORS = {
    'cube':    (0.30, 0.85, 0.95),
    'sphere':  (0.95, 0.55, 0.30),
    'pyramid': (0.85, 0.35, 0.90),
}

# Gesture display names for UI
GESTURE_ICONS = {
    'NONE':          '—',
    'POINT':         '☝ POINT',
    'TWO_FINGERS':   '✌ TWO FINGERS',
    'THREE_FINGERS': '🤟 THREE FINGERS',
    'PINCH':         '🤏 PINCH',
    'FIST':          '✊ FIST',
    'OPEN_PALM':     '🖐 OPEN PALM',
    'TWO_HANDS_OPEN': '🙌 TWO HANDS',
    'WIPE':          '🧹 WIPE',
}


# ---------------------------------------------------------------------------
# 3D Camera state
# ---------------------------------------------------------------------------

class Camera3D:
    """Simple orbit camera controlled by gesture data."""

    def __init__(self):
        self.distance = 8.0
        self.rot_x = 20.0
        self.rot_y = -25.0
        self.target_distance = self.distance

    def apply(self):
        glLoadIdentity()
        gluLookAt(0, 0, self.distance, 0, 0, 0, 0, 1, 0)
        glRotatef(self.rot_x, 1, 0, 0)
        glRotatef(self.rot_y, 0, 1, 0)

    def zoom(self, delta: float):
        self.target_distance = max(3.0, min(20.0, self.target_distance + delta))

    def rotate(self, dx: float, dy: float):
        self.rot_y += dx * 0.5
        self.rot_x += dy * 0.5
        self.rot_x = max(-89, min(89, self.rot_x))

    def update(self):
        self.distance += (self.target_distance - self.distance) * 0.12


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------

class Renderer:
    """
    Manages a Pygame/OpenGL window for the 3D scene and provides
    OpenCV overlay drawing for the webcam feed.
    """

    def __init__(self):
        self.camera = Camera3D()
        self._gl_initialised = False
        self._fps_samples: list[float] = []
        self._last_time = time.perf_counter()
        self._grid_list: int | None = None

        # Generate ambient background dust
        pts = np.random.randn(200, 3).astype(np.float32)
        pts[:, 0] *= 10.0 # x spread
        pts[:, 1] = pts[:, 1] * 5.0 + 3.0 # y spread (higher up)
        pts[:, 2] = pts[:, 2] * 10.0 - 5.0 # z spread
        self._ambient_particles = pts

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def init_gl(self):
        pygame.init()
        pygame.display.set_mode((WINDOW_W, WINDOW_H), DOUBLEBUF | OPENGL)
        pygame.display.set_caption("Gesture 3D — 3D Scene")

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_POINT_SMOOTH)
        glHint(GL_POINT_SMOOTH_HINT, GL_NICEST)
        glEnable(GL_LINE_SMOOTH)
        glHint(GL_LINE_SMOOTH_HINT, GL_NICEST)

        # Lighting
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_LIGHT1)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

        glLightfv(GL_LIGHT0, GL_POSITION, (3.0, 6.0, 5.0, 1.0))
        glLightfv(GL_LIGHT0, GL_DIFFUSE,  (1.0, 0.98, 0.95, 1.0))
        glLightfv(GL_LIGHT0, GL_AMBIENT,  (0.18, 0.18, 0.22, 1.0))

        glLightfv(GL_LIGHT1, GL_POSITION, (-3.0, 2.0, -3.0, 1.0))
        glLightfv(GL_LIGHT1, GL_DIFFUSE,  (0.3, 0.3, 0.5, 1.0))

        # Projection
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(50, WINDOW_W / WINDOW_H, 0.1, 100.0)
        glMatrixMode(GL_MODELVIEW)

        self._compile_grid()
        self._gl_initialised = True

    # ------------------------------------------------------------------
    # Per-frame
    # ------------------------------------------------------------------

    def begin_frame(self):
        glClearColor(*BG_COLOR)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self.camera.update()
        self.camera.apply()

    def end_frame(self):
        pygame.display.flip()

    # ------------------------------------------------------------------
    # Grid
    # ------------------------------------------------------------------

    def _compile_grid(self):
        self._grid_list = glGenLists(1)
        glNewList(self._grid_list, GL_COMPILE)
        glDisable(GL_LIGHTING)
        glBegin(GL_LINES)
        grid_size = 15
        y = -2.0
        
        # We will make it fade out by assigning color per vertex based on distance
        # Neon cyan color base
        i = -grid_size
        while i <= grid_size:
            # Lines parallel to Z
            alpha = max(0.0, 1.0 - (abs(i) / grid_size)) * 0.4
            glColor4f(0.0, 0.8, 1.0, alpha)
            glVertex3f(i, y, -grid_size)
            glVertex3f(i, y,  grid_size)
            
            # Lines parallel to X
            glVertex3f(-grid_size, y, i)
            glVertex3f( grid_size, y, i)
            i += 1
            
        glEnd()
        glEnable(GL_LIGHTING)
        glEndList()

    def draw_ambient_particles(self):
        """Draw slow rotating ambient dust for depth."""
        glPushAttrib(GL_ALL_ATTRIB_BITS)
        glDisable(GL_LIGHTING)
        glEnable(GL_POINT_SMOOTH)
        
        # Slow rotation based on time
        t = time.perf_counter() * 2.0
        glPushMatrix()
        glRotatef(t, 0, 1, 0)
        
        glPointSize(2.0)
        glBegin(GL_POINTS)
        glColor4f(0.8, 0.9, 1.0, 0.3)
        for pt in self._ambient_particles:
            glVertex3f(*pt)
        glEnd()
        
        glPopMatrix()
        glPopAttrib()

    def draw_grid(self):
        if self._grid_list:
            glCallList(self._grid_list)

    # ------------------------------------------------------------------
    # 3D Shape primitives
    # ------------------------------------------------------------------

    def draw_cube(self, pos, size=1.0, color=None):
        c = color or SHAPE_COLORS['cube']
        glPushMatrix()
        glTranslatef(*pos)
        glColor3f(*c)
        self._solid_cube(size)
        glPopMatrix()

    def draw_sphere(self, pos, radius=0.5, color=None):
        c = color or SHAPE_COLORS['sphere']
        glPushMatrix()
        glTranslatef(*pos)
        glColor3f(*c)
        quad = gluNewQuadric()
        gluQuadricNormals(quad, GLU_SMOOTH)
        gluSphere(quad, radius, 32, 20)
        gluDeleteQuadric(quad)
        glPopMatrix()

    def draw_pyramid(self, pos, size=1.0, color=None):
        c = color or SHAPE_COLORS['pyramid']
        s = size * 0.5
        glPushMatrix()
        glTranslatef(*pos)
        glColor3f(*c)
        glBegin(GL_TRIANGLES)
        apex = (0, s * 1.5, 0)
        base = [(-s, -s * 0.5, -s), (s, -s * 0.5, -s),
                (s, -s * 0.5, s), (-s, -s * 0.5, s)]
        for i in range(4):
            a, b = base[i], base[(i + 1) % 4]
            nx = (a[1]-apex[1])*(b[2]-apex[2]) - (a[2]-apex[2])*(b[1]-apex[1])
            ny = (a[2]-apex[2])*(b[0]-apex[0]) - (a[0]-apex[0])*(b[2]-apex[2])
            nz = (a[0]-apex[0])*(b[1]-apex[1]) - (a[1]-apex[1])*(b[0]-apex[0])
            ln = math.sqrt(nx*nx + ny*ny + nz*nz) + 1e-9
            glNormal3f(nx/ln, ny/ln, nz/ln)
            glVertex3f(*apex); glVertex3f(*a); glVertex3f(*b)
        glNormal3f(0, -1, 0)
        glVertex3f(*base[0]); glVertex3f(*base[1]); glVertex3f(*base[2])
        glVertex3f(*base[0]); glVertex3f(*base[2]); glVertex3f(*base[3])
        glEnd()
        glPopMatrix()

    # ------------------------------------------------------------------
    # Blob particles
    # ------------------------------------------------------------------

    def draw_blob_particles(self, points: np.ndarray, base_color=(0.3, 0.9, 0.6)):
        if len(points) == 0:
            return
        glPushAttrib(GL_ALL_ATTRIB_BITS)
        glDisable(GL_LIGHTING)
        glEnable(GL_POINT_SMOOTH)

        # Outer glow
        glPointSize(10.0)
        glBegin(GL_POINTS)
        for pt in points[::2]:  # every other for glow (performance)
            glColor4f(*base_color, 0.12)
            glVertex3f(*pt)
        glEnd()

        # Core points
        glPointSize(4.0)
        glBegin(GL_POINTS)
        for pt in points:
            r = min(1.0, base_color[0] + pt[0] * 0.04)
            g = min(1.0, base_color[1] + pt[1] * 0.04)
            b = min(1.0, base_color[2] + pt[2] * 0.04)
            glColor4f(r, g, b, 0.9)
            glVertex3f(*pt)
        glEnd()

        glPopAttrib()

    # ------------------------------------------------------------------
    # Drawing trails
    # ------------------------------------------------------------------

    def draw_trails(self, trails: list[list[tuple]], width=4.0):
        if not trails:
            return
        glPushAttrib(GL_ALL_ATTRIB_BITS)
        glDisable(GL_LIGHTING)

        # Glow pass
        glLineWidth(width + 4)
        for trail in trails:
            if len(trail) < 2:
                continue
            glBegin(GL_LINE_STRIP)
            for pt in trail:
                r, g, b = (pt[3], pt[4], pt[5]) if len(pt) >= 6 else (1, 1, 1)
                glColor4f(r, g, b, 0.2)
                glVertex3f(pt[0], pt[1], pt[2])
            glEnd()

        # Main line
        glLineWidth(width)
        for trail in trails:
            if len(trail) < 2:
                continue
            glBegin(GL_LINE_STRIP)
            for pt in trail:
                r, g, b = (pt[3], pt[4], pt[5]) if len(pt) >= 6 else (1, 1, 1)
                glColor4f(r, g, b, 0.95)
                glVertex3f(pt[0], pt[1], pt[2])
            glEnd()

        glPopAttrib()

    # ------------------------------------------------------------------
    # Scene object rendering
    # ------------------------------------------------------------------

    def draw_scene_object(self, obj: dict):
        t = obj['type']
        pos = obj['pos']
        scale = obj.get('scale', 1.0)
        color = obj.get('color', SHAPE_COLORS.get(t, (1, 1, 1)))
        rot = obj.get('rotation', [0, 0, 0])

        glPushMatrix()
        glTranslatef(*pos)
        glRotatef(rot[0], 1, 0, 0)
        glRotatef(rot[1], 0, 1, 0)
        glRotatef(rot[2], 0, 0, 1)

        if t == 'cube':
            glColor3f(*color)
            self._solid_cube(scale)
        elif t == 'sphere':
            glColor3f(*color)
            quad = gluNewQuadric()
            gluQuadricNormals(quad, GLU_SMOOTH)
            gluSphere(quad, scale * 0.5, 32, 20)
            gluDeleteQuadric(quad)
        elif t == 'pyramid':
            self.draw_pyramid((0, 0, 0), scale, color)
        glPopMatrix()

    def draw_selection_highlight(self, obj: dict):
        """Draw a glowing wireframe around the selected object."""
        glPushAttrib(GL_ALL_ATTRIB_BITS)
        glDisable(GL_LIGHTING)
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
        glLineWidth(2.0)
        glColor4f(1.0, 1.0, 0.3, 0.7)

        t = obj['type']
        pos = obj['pos']
        scale = obj.get('scale', 1.0) * 1.08
        rot = obj.get('rotation', [0, 0, 0])

        glPushMatrix()
        glTranslatef(*pos)
        glRotatef(rot[0], 1, 0, 0)
        glRotatef(rot[1], 0, 1, 0)
        glRotatef(rot[2], 0, 0, 1)

        if t == 'cube':
            self._solid_cube(scale)
        elif t == 'sphere':
            quad = gluNewQuadric()
            gluQuadricDrawStyle(quad, GLU_LINE)
            gluSphere(quad, scale * 0.5, 16, 10)
            gluDeleteQuadric(quad)
        elif t == 'pyramid':
            self.draw_pyramid((0, 0, 0), scale, (1, 1, 0.3))

        glPopMatrix()
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glPopAttrib()

    # ------------------------------------------------------------------
    # 3D Hand Rendering
    # ------------------------------------------------------------------

    def draw_hand_3d(self, landmarks_3d: np.ndarray, label: str, is_grabbing: bool = False):
        """
        Draw a glowing 3D skeleton of the hand in the OpenGL scene.
        landmarks_3d: (21, 3) array of (x, y, z) coordinates in world space.
        """
        if landmarks_3d is None or len(landmarks_3d) != 21:
            return

        glPushAttrib(GL_ALL_ATTRIB_BITS)
        glDisable(GL_LIGHTING)
        glEnable(GL_BLEND)

        # Hand color depends on handedness and grabbing state
        if is_grabbing:
            base_color = (1.0, 0.9, 0.2, 0.8) # Yellow when grabbing
        else:
            base_color = (0.2, 0.9, 0.6, 0.6) if label == 'Right' else (0.2, 0.6, 0.9, 0.6)

        # Import connections mapping
        from hand_tracker import HAND_CONNECTIONS
        
        # Bones
        glLineWidth(5.0)
        glBegin(GL_LINES)
        glColor4f(*base_color)
        for i, j in HAND_CONNECTIONS:
            glVertex3f(*landmarks_3d[i])
            glVertex3f(*landmarks_3d[j])
        glEnd()

        # Joints
        glEnable(GL_POINT_SMOOTH)
        glPointSize(14.0)
        glBegin(GL_POINTS)
        for i in range(21):
            # Make fingertips slightly brighter/more opaque
            if i in [4, 8, 12, 16, 20]:
                glColor4f(min(1.0, base_color[0]+0.3), min(1.0, base_color[1]+0.3), min(1.0, base_color[2]+0.3), 0.9)
            else:
                glColor4f(*base_color)
            glVertex3f(*landmarks_3d[i])
        glEnd()

        glPopAttrib()

    def draw_ui_button(self, btn):
        """Draws a 3D translucent cube representing a UI button."""
        glPushAttrib(GL_ALL_ATTRIB_BITS)
        glDisable(GL_LIGHTING)
        glEnable(GL_BLEND)

        # Base color
        r, g, b = btn.color
        if btn.is_pressed:
            alpha = 1.0 # Bright flash
            scale = btn.size * 1.2
        elif btn.is_hovered:
            alpha = 0.8
            r = min(1.0, r + 0.3)
            g = min(1.0, g + 0.3)
            b = min(1.0, b + 0.3)
            scale = btn.size * 1.1
        else:
            alpha = 0.5
            scale = btn.size

        glPushMatrix()
        glTranslatef(*btn.pos)
        
        # Render a translucent cube
        glColor4f(r, g, b, alpha)
        self._solid_cube(scale * 2.0)
        
        # Outline wireframe for definition
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
        glLineWidth(2.0)
        glColor4f(1.0, 1.0, 1.0, min(1.0, alpha + 0.3))
        self._solid_cube(scale * 2.0)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

        glPopMatrix()
        glPopAttrib()

    # ------------------------------------------------------------------
    # OpenCV 2D overlay (drawn on webcam frame)
    # ------------------------------------------------------------------

    def draw_hud(self, frame: np.ndarray, mode: str, gesture: str,
                 fps: float, extra_lines: list[str] | None = None) -> np.ndarray:
        h, w = frame.shape[:2]

        # ---- Top header bar ----
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 58), COL_HEADER_BG, -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Thin accent line under header
        mode_col = MODE_COLORS.get(mode, COL_GREEN)
        cv2.line(frame, (0, 58), (w, 58), mode_col, 2)

        # Mode badge with coloured pill
        badge_text = f" {mode} "
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (10, 8), (10 + tw + 12, 8 + th + 12), mode_col, -1)
        cv2.rectangle(frame, (10, 8), (10 + tw + 12, 8 + th + 12), (255, 255, 255), 1)
        cv2.putText(frame, badge_text, (16, 8 + th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

        # Gesture label
        gesture_display = GESTURE_ICONS.get(gesture, gesture)
        cv2.putText(frame, gesture_display, (10 + tw + 30, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COL_CYAN, 1, cv2.LINE_AA)

        # FPS counter
        fps_color = COL_GREEN if fps >= 20 else COL_YELLOW if fps >= 12 else COL_RED
        cv2.putText(frame, f"{fps:.0f} FPS", (w - 90, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, fps_color, 1, cv2.LINE_AA)

        # Hands detected indicator
        cv2.putText(frame, f"MODE {self._mode_index(mode)+1}/4", (w - 90, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COL_MUTED, 1)

        # ---- Status lines ----
        if extra_lines:
            y_start = 80
            for i, line in enumerate(extra_lines):
                cv2.putText(frame, line, (14, y_start + i * 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_WHITE, 1,
                            cv2.LINE_AA)

        # ---- Bottom instruction bar ----
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, h - 32), (w, h), COL_HEADER_BG, -1)
        cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)

        hints = {
            'DRAW':    "POINT=Draw | PINCH=Color | WIPE=Erase | FIST=Clear",
            'BLOB':    "POINT=Add | PINCH=Dense | WIPE=Erase | PALM=Expand",
            'OBJECT':  "3-FINGER=Spawn | PINCH=Grab | WIPE=Erase | FIST=Delete",
            'CONTROL': "Two Palms=Zoom | Tilt=Orbit | Hover sidebar to switch",
        }
        hint = hints.get(mode, "")
        cv2.putText(frame, hint, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, COL_MUTED, 1, cv2.LINE_AA)

        return frame

    def draw_crosshair(self, frame: np.ndarray, x: int, y: int,
                       color=(0, 255, 200), size=14):
        """Draw a targeting crosshair at (x, y)."""
        # Outer ring
        cv2.circle(frame, (x, y), size, color, 1, cv2.LINE_AA)
        # Cross lines with gap
        gap = 4
        cv2.line(frame, (x - size, y), (x - gap, y), color, 1, cv2.LINE_AA)
        cv2.line(frame, (x + gap, y), (x + size, y), color, 1, cv2.LINE_AA)
        cv2.line(frame, (x, y - size), (x, y - gap), color, 1, cv2.LINE_AA)
        cv2.line(frame, (x, y + gap), (x, y + size), color, 1, cv2.LINE_AA)
        # Centre dot
        cv2.circle(frame, (x, y), 2, color, -1)

    # ------------------------------------------------------------------
    # FPS tracking
    # ------------------------------------------------------------------

    def compute_fps(self) -> float:
        now = time.perf_counter()
        dt = now - self._last_time
        self._last_time = now
        self._fps_samples.append(dt)
        if len(self._fps_samples) > 30:
            self._fps_samples.pop(0)
        avg = sum(self._fps_samples) / len(self._fps_samples)
        return 1.0 / avg if avg > 0 else 0.0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _mode_index(mode: str) -> int:
        order = ['DRAW', 'BLOB', 'OBJECT', 'CONTROL']
        return order.index(mode) if mode in order else 0

    @staticmethod
    def _solid_cube(size: float = 1.0):
        s = size * 0.5
        faces = [
            ((0, 0, 1),  [(-s,-s,s),(s,-s,s),(s,s,s),(-s,s,s)]),
            ((0, 0,-1),  [(-s,-s,-s),(-s,s,-s),(s,s,-s),(s,-s,-s)]),
            ((0, 1, 0),  [(-s,s,-s),(-s,s,s),(s,s,s),(s,s,-s)]),
            ((0,-1, 0),  [(-s,-s,-s),(s,-s,-s),(s,-s,s),(-s,-s,s)]),
            ((1, 0, 0),  [(s,-s,-s),(s,s,-s),(s,s,s),(s,-s,s)]),
            ((-1,0, 0),  [(-s,-s,-s),(-s,-s,s),(-s,s,s),(-s,s,-s)]),
        ]
        glBegin(GL_QUADS)
        for normal, verts in faces:
            glNormal3f(*normal)
            for v in verts:
                glVertex3f(*v)
        glEnd()

    # ------------------------------------------------------------------
    def cleanup(self):
        pygame.quit()
