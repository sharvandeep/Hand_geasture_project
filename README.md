# Gesture-Controlled 3D Interaction System

A real-time hand-gesture-controlled 3D environment built with **Python**, **OpenCV**, **MediaPipe**, and **PyOpenGL**. Control a full 3D scene using nothing but your hands!

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?style=for-the-badge)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-orange?style=for-the-badge)
![OpenGL](https://img.shields.io/badge/PyOpenGL-3D-purple?style=for-the-badge)

---

## ✨ Features

### 🖐️ Interactive Sidebar Menu
- **No keyboard needed!** A sleek sidebar with 4 mode buttons lives on the left side of your webcam feed.
- Simply hover your index finger over a button for 0.6 seconds to switch modes.
- A progress bar fills up as you hover — instant visual feedback.
- Active mode glows bright so you always know where you are.

### 🎨 4 Interaction Modes

| Mode | Icon | What It Does |
|------|------|-------------|
| **DRAW** | ✎ | Air-draw coloured lines in 2D AND 3D simultaneously |
| **BLOB** | ✨ | Create 3D particle clouds from hand movement |
| **OBJECT** | 📦 | Spawn, grab, scale, rotate, and delete 3D shapes |
| **CONTROL** | 🎥 | Zoom and orbit the 3D camera with two hands |

### 🧹 Physical Wipe Eraser
Hold 4 fingers extended and pressed together, then sweep your hand across drawings or particles to physically erase them — like a real sponge!

### 🛠️ Contextual Tool Palette
Each mode has its own set of tool buttons that appear at the top-right:
- **Draw Mode**: Color picker (R/G/B/Y) + Clear button
- **Object Mode**: Shape selector (Cube/Sphere/Pyramid) + Clear
- **Blob Mode**: Clear button

### 🌌 Immersive 3D Scene
- Neon cyan grid that fades into the distance
- Floating ambient stardust particles rotating slowly
- Glowing 3D hand skeletons tracked in real-time
- Professional lighting with two light sources

---

## 🎮 Gesture Reference

| Gesture | How | Action |
|---------|-----|--------|
| **POINT** ☝ | Only index finger up | Draw / Add particles |
| **PINCH** 🤏 | Thumb + index tips touching | Cycle color / Grab objects / Increase density |
| **FIST** ✊ | All fingers curled | Clear all / Delete objects |
| **WIPE** 🧹 | 4 fingers extended & touching | Physical eraser — sweep to erase |
| **THREE FINGERS** 🤟 | Index + Middle + Ring up | Spawn 3D objects |
| **OPEN PALM** 🖐 | All 5 fingers open | Expand blob / Camera control |
| **TWO HANDS** 🙌 | Both palms open | Camera zoom (move apart/together) |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Webcam

### Installation
```bash
# Clone
git clone https://github.com/sharvandeep/Hand_geasture_project.git
cd Hand_geasture_project

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Run
```bash
python main.py
```

Two windows will appear:
1. **Webcam Feed** — Your camera with hand tracking overlay, sidebar menu, and HUD
2. **3D Scene** — OpenGL window showing the 3D world, objects, and hand skeletons

---

## 📁 Project Structure

| File | Purpose |
|------|---------|
| `main.py` | Entry point — orchestrates webcam, tracking, rendering |
| `hand_tracker.py` | MediaPipe hand landmark detection & smoothing |
| `gesture_detector.py` | Geometric gesture classification (POINT, PINCH, WIPE, etc.) |
| `modes.py` | 4 interaction modes + ModeManager with sidebar UI |
| `renderer.py` | OpenGL 3D scene + OpenCV HUD overlays |
| `ui.py` | Screen-space dwell-based button system |

---

## ⌨️ Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `S` | Save scene state |
| `L` | Load scene state |
| `V` | Toggle skeleton/artistic hand visualization |
| `M` | Manually cycle mode (backup) |

---

## 🛠️ Tech Stack

- **Hand Tracking**: MediaPipe Tasks API (Hand Landmarker)
- **3D Rendering**: PyOpenGL + Pygame
- **Computer Vision**: OpenCV
- **Language**: Python 3.10+

---

## 📜 License

MIT License — feel free to use and modify.
