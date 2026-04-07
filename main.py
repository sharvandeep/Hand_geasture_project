"""
main.py
=======
Entry point for the Gesture-Controlled 3D Interaction System.

Runs two visual windows simultaneously:
1. **OpenCV window** — live webcam feed with hand tracking, drawings, and HUD
2. **Pygame/OpenGL window** — 3D scene with objects, blobs, and trails

Keyboard shortcuts (in OpenCV window):
    Q / ESC  → quit
    S        → save scene state
    L        → load scene state
    V        → toggle skeleton / artistic visualisation
    M        → manually cycle mode
"""

from __future__ import annotations
import sys
import cv2
import numpy as np
import pygame

from hand_tracker import HandTracker
from gesture_detector import GestureDetector, Gesture
from renderer import Renderer
from modes import ModeManager, ControlMode


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

WEBCAM_INDEX = 0
WEBCAM_W, WEBCAM_H = 640, 480
SAVE_PATH = 'scene_state.json'


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # ---- Init components ----
    tracker  = HandTracker(max_hands=2, detection_confidence=0.65,
                           tracking_confidence=0.55, smoothing_alpha=0.5)
    detector = GestureDetector()
    renderer = Renderer()
    manager  = ModeManager()

    # ---- Open webcam ----
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WEBCAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_H)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.  Change WEBCAM_INDEX in main.py.")
        sys.exit(1)

    # ---- Init OpenGL window ----
    renderer.init_gl()

    # ---- State ----
    vis_mode = 'skeleton'   # 'skeleton' | 'artistic'

    print("=" * 60)
    print("  Gesture 3D — Interactive System  (running)")
    print("  Q/ESC=quit  S=save  L=load  V=viz toggle  M=mode")
    print("=" * 60)

    running = True
    while running:
        # ---- Pygame events ----
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

        # ---- Grab frame ----
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]

        # ---- Hand tracking ----
        tracker.process(frame)

        # ---- Gesture detection ----
        detector.detect(tracker)

        # ---- Mode logic ----
        status_lines = manager.update(tracker, detector, fw, fh)

        # ---- Camera control (Control mode) ----
        if isinstance(manager.active, ControlMode):
            manager.active.apply_to_camera(renderer.camera, detector)

        # ---- FPS ----
        fps = renderer.compute_fps()

        # ========== 3D RENDERING ==========
        renderer.begin_frame()
        renderer.draw_grid()
        renderer.draw_ambient_particles()

        # Render 3D Hands
        for label, h_data in tracker.hands_data.items():
            pts = h_data['smooth']
            if pts is not None:
                # Convert to world coordinates 
                pts_world = np.zeros_like(pts)
                pts_world[:, 0] = (pts[:, 0] - 0.5) * 6.0
                pts_world[:, 1] = -(pts[:, 1] - 0.5) * 4.5
                pts_world[:, 2] = -pts[:, 2] * 5.0
                
                is_grab = (manager.active_name == 'OBJECT' and getattr(manager.active, '_grabbing_hand', None) == label)
                renderer.draw_hand_3d(pts_world, label, is_grabbing=is_grab)

        manager.render_3d(renderer)
        renderer.end_frame()

        # ========== 2D OVERLAY ==========

        # Hand visualisation
        for label in ('Left', 'Right'):
            if label in tracker.hands_data:
                if vis_mode == 'skeleton':
                    tracker.draw_skeleton(frame, label)
                else:
                    tracker.draw_fingertips(frame, label, radius=10, glow=True)

        # Crosshair at index tip when pointing
        for label in ('Right', 'Left'):
            tip = tracker.get_landmark(label, HandTracker.INDEX_TIP)
            if tip is not None and detector.gesture_for(label) == Gesture.POINT:
                x = int(tip[0] * fw)
                y = int(tip[1] * fh)
                renderer.draw_crosshair(frame, x, y)

        # Mode-specific 2D overlay (draws trails, object markers, etc.)
        manager.render_overlay(frame, tracker)

        # HUD
        frame = renderer.draw_hud(
            frame,
            mode=manager.active_name,
            gesture=detector.any_gesture(),
            fps=fps,
            extra_lines=status_lines,
        )

        # Show webcam window
        cv2.imshow("Gesture 3D", frame)

        # ---- Keyboard ----
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            running = False
        elif key == ord('s'):
            manager.save_state(SAVE_PATH)
            print(f"[INFO] Saved → {SAVE_PATH}")
        elif key == ord('l'):
            manager.load_state(SAVE_PATH)
            print(f"[INFO] Loaded ← {SAVE_PATH}")
        elif key == ord('v'):
            vis_mode = 'artistic' if vis_mode == 'skeleton' else 'skeleton'
            print(f"[INFO] Visualisation: {vis_mode}")
        elif key == ord('m'):
            manager.switch_next()
            print(f"[INFO] Mode: {manager.active_name}")

    # ---- Cleanup ----
    cap.release()
    cv2.destroyAllWindows()
    tracker.release()
    renderer.cleanup()
    print("[INFO] Shutdown complete.")


if __name__ == '__main__':
    main()
