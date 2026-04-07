"""
ui.py
=====
Provides 3D interactive floating menus for the gesture-controlled scene.
"""

import numpy as np
from typing import Callable, Optional

class Button3D:
    def __init__(self, id: str, pos: list[float], size: float, color: tuple[float, float, float], label: str = ""):
        self.id = id
        self.pos = np.array(pos, dtype=np.float32)
        self.size = size
        self.color = color
        self.label = label
        
        # State
        self.is_hovered = False
        self.is_pressed = False
        self.press_cooldown = 0
        
        # Callbacks
        self.on_click: Optional[Callable] = None


class Menu3D:
    def __init__(self):
        self.buttons: list[Button3D] = []
        self._global_cooldown = 0
        
    def add_button(self, button: Button3D):
        self.buttons.append(button)
        
    def update(self, hand_positions: dict, gesture_detector) -> list[str]:
        """
        Updates button states and triggers callbacks if pinched.
        hand_positions is a dict similar to ObjectMode:
        { 'Right': {'midpoint': np.array, 'gesture': Gesture...}, 'Left': ... }
        """
        status = []
        if self._global_cooldown > 0:
            self._global_cooldown -= 1
            
        for btn in self.buttons:
            if btn.press_cooldown > 0:
                btn.press_cooldown -= 1
                
            btn.is_hovered = False
            btn.is_pressed = False
            
            # Check interaction with each hand
            for label, h_data in hand_positions.items():
                dist = np.linalg.norm(h_data['midpoint'] - btn.pos)
                if dist < btn.size * 1.5:  # Collision radius
                    btn.is_hovered = True
                    
                    # If pinch while hovering and no cooldown
                    from gesture_detector import Gesture
                    if h_data['gesture'] == Gesture.PINCH and btn.press_cooldown == 0 and self._global_cooldown == 0:
                        btn.is_pressed = True
                        btn.press_cooldown = 20
                        self._global_cooldown = 10
                        if btn.on_click:
                            btn.on_click()
                        status.append(f"Button '{btn.id}' clicked")
        return status

    def render_3d(self, renderer):
        for btn in self.buttons:
            renderer.draw_ui_button(btn)
            
    def render_overlay(self, frame, renderer, frame_w, frame_h):
        import cv2
        for btn in self.buttons:
            # We don't have a camera projection matrix easily accessible here in 2D
            # But we can approximate the 2D projection as we do elsewhere:
            px = int((btn.pos[0] / 6.0 + 0.5) * frame_w)
            py = int((-btn.pos[1] / 4.5 + 0.5) * frame_h)
            
            if 0 <= px < frame_w and 0 <= py < frame_h:
                if btn.is_hovered:
                    cv2.putText(frame, btn.label, (px + 20, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                    cv2.putText(frame, "PINCH TO SELECT", (px + 20, py + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
