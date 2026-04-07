"""
ui.py
=====
2D Screen-Space interactive menu system for the gesture-controlled 3D app.

Uses the webcam overlay to draw clickable buttons that respond to the user's
index fingertip position. This is far more reliable than 3D collision because
the fingertip's 2D screen position is always accurate.

The menu is rendered as a sleek vertical sidebar on the LEFT side of the
webcam frame. Each button has:
  - An icon/emoji
  - A label
  - Hover glow effect
  - Selection animation (pulse)

Interaction: Move your index fingertip over a button for 0.5s to select it
(dwell-based activation — no pinch needed, extremely reliable).
"""

from __future__ import annotations
import time
import cv2
import numpy as np
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# Button
# ---------------------------------------------------------------------------

class ScreenButton:
    """A 2D screen-space button drawn on the webcam overlay."""

    def __init__(self, id: str, label: str, icon: str,
                 color_bgr: tuple[int, int, int] = (50, 200, 100),
                 callback: Optional[Callable] = None):
        self.id = id
        self.label = label
        self.icon = icon
        self.color_bgr = color_bgr
        self.callback = callback

        # Computed per-frame by the menu layout
        self.rect: tuple[int, int, int, int] = (0, 0, 0, 0)  # x1, y1, x2, y2

        # State
        self.is_hovered = False
        self.is_active = False        # currently selected mode
        self.hover_progress = 0.0     # 0→1 dwell timer
        self._hover_start: float | None = None
        self.flash_until = 0.0        # timestamp of selection flash end

    DWELL_TIME = 0.6  # seconds to hover before triggering

    def check_hover(self, finger_x: int, finger_y: int) -> bool:
        """Check if fingertip is inside this button's rect."""
        x1, y1, x2, y2 = self.rect
        return x1 <= finger_x <= x2 and y1 <= finger_y <= y2

    def update(self, is_hovering: bool) -> bool:
        """Update hover state. Returns True if button was just triggered."""
        now = time.time()
        triggered = False

        if is_hovering and not self.is_active:
            self.is_hovered = True
            if self._hover_start is None:
                self._hover_start = now
            elapsed = now - self._hover_start
            self.hover_progress = min(1.0, elapsed / self.DWELL_TIME)

            if self.hover_progress >= 1.0:
                triggered = True
                self.flash_until = now + 0.4
                self._hover_start = None
                self.hover_progress = 0.0
                if self.callback:
                    self.callback()
        else:
            self.is_hovered = False
            self._hover_start = None
            self.hover_progress = 0.0

        return triggered


# ---------------------------------------------------------------------------
# Sidebar Menu
# ---------------------------------------------------------------------------

class SidebarMenu:
    """
    Draws and manages a vertical sidebar of ScreenButtons on the webcam frame.
    """

    # Layout constants
    SIDEBAR_WIDTH = 55
    BUTTON_HEIGHT = 55
    BUTTON_GAP = 8
    TOP_MARGIN = 70      # below the HUD header
    LEFT_MARGIN = 4
    CORNER_RADIUS = 10

    def __init__(self):
        self.buttons: list[ScreenButton] = []

    def add_button(self, button: ScreenButton):
        self.buttons.append(button)

    def layout(self, frame_h: int):
        """Compute button rects based on frame height."""
        x1 = self.LEFT_MARGIN
        x2 = x1 + self.SIDEBAR_WIDTH
        y = self.TOP_MARGIN

        for btn in self.buttons:
            btn.rect = (x1, y, x2, y + self.BUTTON_HEIGHT)
            y += self.BUTTON_HEIGHT + self.BUTTON_GAP

    def update(self, finger_x: int | None, finger_y: int | None) -> list[str]:
        """Check finger position against all buttons. Returns status messages."""
        status = []
        for btn in self.buttons:
            if finger_x is not None and finger_y is not None:
                hovering = btn.check_hover(finger_x, finger_y)
            else:
                hovering = False
            triggered = btn.update(hovering)
            if triggered:
                status.append(f"► {btn.label}")
        return status

    def draw(self, frame: np.ndarray):
        """Render all buttons onto the webcam frame."""
        now = time.time()
        h, w = frame.shape[:2]

        for btn in self.buttons:
            x1, y1, x2, y2 = btn.rect
            if x2 <= 0 or y2 <= 0:
                continue

            # --- Background ---
            overlay = frame.copy()

            if btn.is_active:
                # Active mode — bright fill
                bg_color = btn.color_bgr
                alpha = 0.85
            elif btn.is_hovered:
                # Hovering — semi-bright
                bg_color = tuple(min(255, c + 60) for c in btn.color_bgr)
                alpha = 0.7
            else:
                # Idle — dark translucent
                bg_color = (30, 30, 40)
                alpha = 0.6

            cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

            # --- Border ---
            border_color = (255, 255, 255) if btn.is_active else (100, 100, 120)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 1)

            # --- Dwell progress bar ---
            if btn.hover_progress > 0 and not btn.is_active:
                bar_w = int((x2 - x1) * btn.hover_progress)
                cv2.rectangle(frame, (x1, y2 - 4), (x1 + bar_w, y2),
                              (0, 255, 255), -1)

            # --- Flash animation ---
            if now < btn.flash_until:
                flash_overlay = frame.copy()
                cv2.rectangle(flash_overlay, (x1, y1), (x2, y2),
                              (255, 255, 255), -1)
                t = (btn.flash_until - now) / 0.4
                cv2.addWeighted(flash_overlay, t * 0.5, frame, 1 - t * 0.5, 0, frame)

            # --- Icon (centered) ---
            icon_x = x1 + (x2 - x1) // 2 - 8
            icon_y = y1 + 25
            text_color = (0, 0, 0) if btn.is_active else (220, 220, 220)
            cv2.putText(frame, btn.icon, (icon_x, icon_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)

            # --- Label (below icon) ---
            (tw, _), _ = cv2.getTextSize(btn.label, cv2.FONT_HERSHEY_SIMPLEX, 0.28, 1)
            label_x = x1 + (x2 - x1 - tw) // 2
            label_y = y2 - 8
            cv2.putText(frame, btn.label, (label_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, text_color, 1, cv2.LINE_AA)

    def set_active(self, button_id: str):
        """Mark one button as active, deactivate the rest."""
        for btn in self.buttons:
            btn.is_active = (btn.id == button_id)


# ---------------------------------------------------------------------------
# Sub-menus (contextual tools per mode)
# ---------------------------------------------------------------------------

class ToolPalette:
    """
    A horizontal row of small tool buttons shown at the top-right of the
    webcam frame. Changes depending on the active mode.
    """

    BUTTON_SIZE = 40
    GAP = 6
    TOP = 68
    RIGHT_MARGIN = 10

    def __init__(self):
        self.buttons: list[ScreenButton] = []

    def set_buttons(self, buttons: list[ScreenButton]):
        self.buttons = buttons

    def layout(self, frame_w: int):
        """Position buttons from right to left at the top."""
        x = frame_w - self.RIGHT_MARGIN - self.BUTTON_SIZE
        y1 = self.TOP
        y2 = y1 + self.BUTTON_SIZE

        for btn in reversed(self.buttons):
            btn.rect = (x, y1, x + self.BUTTON_SIZE, y2)
            x -= (self.BUTTON_SIZE + self.GAP)

    def update(self, finger_x: int | None, finger_y: int | None) -> list[str]:
        status = []
        for btn in self.buttons:
            if finger_x is not None and finger_y is not None:
                hovering = btn.check_hover(finger_x, finger_y)
            else:
                hovering = False
            triggered = btn.update(hovering)
            if triggered:
                status.append(f"Tool: {btn.label}")
        return status

    def draw(self, frame: np.ndarray):
        now = time.time()
        for btn in self.buttons:
            x1, y1, x2, y2 = btn.rect
            if x2 <= 0:
                continue

            overlay = frame.copy()
            if btn.is_active:
                bg = btn.color_bgr
                alpha = 0.85
            elif btn.is_hovered:
                bg = tuple(min(255, c + 60) for c in btn.color_bgr)
                alpha = 0.7
            else:
                bg = (25, 25, 35)
                alpha = 0.55

            cv2.rectangle(overlay, (x1, y1), (x2, y2), bg, -1)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

            border = (255, 255, 255) if btn.is_active else (80, 80, 100)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border, 1)

            # Dwell progress
            if btn.hover_progress > 0 and not btn.is_active:
                bar_w = int((x2 - x1) * btn.hover_progress)
                cv2.rectangle(frame, (x1, y2 - 3), (x1 + bar_w, y2),
                              (0, 255, 255), -1)

            # Flash
            if now < btn.flash_until:
                fo = frame.copy()
                cv2.rectangle(fo, (x1, y1), (x2, y2), (255, 255, 255), -1)
                t = (btn.flash_until - now) / 0.4
                cv2.addWeighted(fo, t * 0.4, frame, 1 - t * 0.4, 0, frame)

            # Icon
            text_color = (0, 0, 0) if btn.is_active else (200, 200, 200)
            ix = x1 + (x2 - x1) // 2 - 6
            iy = y1 + (y2 - y1) // 2 + 5
            cv2.putText(frame, btn.icon, (ix, iy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, text_color, 1, cv2.LINE_AA)
