# Gesture-Controlled 3D Interaction System

A real-time, touchless system that uses both hands to draw, manipulate, and create 3D objects using your webcam. Built with MediaPipe hand tracking, OpenCV, and PyOpenGL.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-orange)

## Features

### 🖐 Hand Tracking
- Detects and tracks **both hands** simultaneously using MediaPipe
- All **21 landmarks** per hand with x, y, z coordinates
- **Exponential smoothing** to reduce jitter

### 🎨 Visualization Modes
- **Skeleton Mode**: Full 21-point hand skeleton with distinct colours per hand
- **Artistic Mode**: Glowing fingertip-only visualization with colour transitions
- Toggle with `V` key

### ✋ Gesture Recognition
| Gesture | Description | Action |
|---------|-------------|--------|
| ☝️ Point (index up) | Index finger extended | Draw / Move / Add particles |
| ✌️ Two Fingers | Index + middle | Switch mode |
| 🤏 Pinch | Thumb + index close | Select, scale, change colour |
| ✊ Fist | All fingers curled | Delete / clear / reset |
| 🖐 Open Palm | All fingers extended | Idle / expand blob / precision toggle |
| 🤟 Three Fingers | Index + middle + ring | Spawn 3D object |
| 🙌 Two Hands Open | Both palms open | 3D camera control |

### 🎮 Interaction Modes

#### 1. Draw Mode (`DRAW`)
- Air-draw smooth coloured lines tracked by index fingertip
- Automatic point interpolation (no gaps)
- Colour cycling via pinch gesture
- Precision mode toggle via open palm

#### 2. Blob Mode (`BLOB`)
- Create 3D particle clouds from hand movement
- Pinch increases particle density
- Open palm expands the blob outward
- Up to 4000 particles supported

#### 3. Object Mode (`OBJECT`)
- Spawn basic 3D shapes: **cube**, **sphere**, **pyramid**
- Move objects by pointing
- Scale objects with pinch distance
- Rotate objects using hand orientation
- Cycle selection with two-finger gesture

#### 4. Control Mode (`CONTROL`)
- Two-hand camera control
- Move hands apart → zoom out
- Move hands together → zoom in
- Hand rotation → orbit camera

### 💾 Save & Load
- Press `S` to save the current scene (drawings, blobs, objects) to JSON
- Press `L` to reload a saved scene

### 📊 Performance
- Targets **20+ FPS** on modern hardware
- Efficient numpy-based data structures
- SmoothedLandmarks reduce per-frame noise

## Project Structure

```
gesture-3d/
├── main.py              # Entry point — main loop
├── hand_tracker.py      # MediaPipe hand detection + smoothing
├── gesture_detector.py  # Geometric gesture recognition
├── renderer.py          # OpenCV HUD + PyOpenGL 3D rendering
├── modes.py             # Draw, Blob, Object, Control modes
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

## Setup & Installation

### Prerequisites
- **Python 3.9+** (tested on 3.10, 3.11, 3.12)
- A **webcam** connected to your computer

### Install Dependencies

```bash
# Clone or navigate to the project directory
cd gesture-3d

# (Recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # macOS / Linux

# Install packages
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

Two windows will open:
1. **Webcam window** — shows your hands with skeleton/artistic overlay and HUD
2. **3D Scene window** — PyOpenGL scene showing your drawings, blobs, and objects

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `S` | Save scene to `scene_state.json` |
| `L` | Load scene from `scene_state.json` |
| `V` | Toggle skeleton / artistic visualization |
| `M` | Manually switch mode |

## How It Works

```
Webcam → MediaPipe Hand Detection → Landmark Smoothing
                 ↓
         Gesture Classification (geometric rules)
                 ↓
         Mode Logic (Draw / Blob / Object / Control)
                 ↓
    ┌────────────┴────────────┐
    ↓                         ↓
OpenCV 2D overlay       PyOpenGL 3D scene
(webcam + HUD)          (objects + trails)
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Camera not found | Change `WEBCAM_INDEX` in `main.py` (try 1, 2, etc.) |
| Low FPS | Lower `detection_confidence` / `tracking_confidence` in `main.py` |
| PyOpenGL errors | Ensure `PyOpenGL` and `PyOpenGL-accelerate` are installed |
| MediaPipe import error | Use Python ≤ 3.12 (MediaPipe may not support 3.13+) |

## Dependencies

| Package | Purpose |
|---------|---------|
| `opencv-python` | Webcam capture + 2D drawing |
| `mediapipe` | Hand landmark detection |
| `numpy` | Numeric computation + smoothing |
| `pygame` | Window management for OpenGL |
| `PyOpenGL` | 3D rendering |
| `PyOpenGL-accelerate` | Optional OpenGL performance boost |

## License

This project is released under the MIT License.
