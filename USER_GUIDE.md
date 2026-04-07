# Gesture 3D Interactive System — User Guide

Welcome to the **Gesture 3D Interactive System**! This application uses advanced computer vision to allow you to draw, build, and interact with 3D objects in real-time using only your hand gestures.

---

## 🚀 Getting Started

1. **Launch the app**  
   Run the application using the following command in your terminal:
   ```bash
   python main.py
   ```
2. **Position yourself**  
   Ensure your hands are clearly visible to the webcam. Good lighting helps the tracking system work more accurately.

3. **Dual Windows**  
   When the app launches, you will see two windows:
   - **Gesture 3D (Webcam):** This shows your live webcam feed, the HUD (Heads-Up Display) indicating your current mode and gestures, and 2D overlays (like your drawings).
   - **Gesture 3D — 3D Scene:** This window displays the 3D environment where your drawings, particle blobs, and objects are rendered.

---

## ✋ Hand Gestures Handbook

The system recognizes specific geometric shapes made with your hands. 
*Note: Depending on the mode you are in, these gestures trigger different actions.*

| Gesture Icon | Name | How to Form It | General Action |
|:---:|---|---|---|
| ☝️ | **POINT** | Only index finger extended. | Draw lines, add particles, move objects. |
| ✌️ | **TWO FINGERS** | Index + middle fingers extended. | Switch to the next interaction mode. |
| 🤟 | **THREE FINGERS** | Index + middle + ring fingers extended. | Spawn 3D shapes (in Object mode), stabilize blobs. |
| 🤏 | **PINCH** | Thumb tip pressed to index tip. | Cycle colors, scale objects, increase blob density. |
| 🖐 | **OPEN PALM** | All fingers extended and spread. | Toggle precision, expand blobs. |
| ✊ | **FIST** | All fingers tightly curled. | Clear drawings, delete items, reset. |
| 🙌 | **TWO HANDS OPEN** | Both hands showing open palms. | Activate 3D camera zoom/pan controls. |

---

## 🎨 Interaction Modes 

To cycle through the modes, flash the **✌️ TWO FINGERS** gesture. The current mode is displayed at the top left of your webcam feed.

### 1. ✎ DRAW MODE (Default)
In this mode, you can draw colorful trails in the air that appear both on your webcam feed and in the 3D scene.

* **Start Drawing:** Hold the **☝️ POINT** gesture.
* **Stop Drawing:** Close your hand or drop the point gesture.
* **Change Color:** Briefly make the **🤏 PINCH** gesture to cycle through the 8 available colors.
* **Clear Drawings:** Make a **✊ FIST** to erase everything you've drawn.
* **Precision Mode:** Show an **🖐 OPEN PALM** to toggle "Precision Mode". When active, your drawings will scale down significantly, allowing for fine-grained drawing without moving your hand too much.

### 2. 🟢 BLOB MODE
Create organic clouds of glowing particles in 3D space.

* **Add Particles:** Hold the **☝️ POINT** gesture.
* **Increase Density:** Briefly **🤏 PINCH** to increase how many particles spawn per frame (up to level 12).
* **Expand Blob:** Show an **🖐 OPEN PALM** to push all particles outward from the center.
* **Clear Blob:** Make a **✊ FIST** to clear all particles.

### 3. 🕋 OBJECT MODE
Spawn basic 3D geometry and manipulate it in the scene.

* **Spawn Object:** Show **🤟 THREE FINGERS**. The system continuously cycles between a `Cube`, `Sphere`, and `Pyramid`.
* **Select Object:** Show **✌️ TWO FINGERS** to cycle which object is currently selected. The selected object glows with a yellow wireframe highlight.
* **Move Object:** Hold the **☝️ POINT** gesture to drag the currently selected object to your hand's position.
* **Scale Object:** Hold the **🤏 PINCH** gesture. Moving your thumb and index finger closer or further apart will shrink or grow the selected object.
* **Rotate Object:** Simply **tilt/rotate your hand** at the wrist. The selected object will spin to match your hand's orientation.
* **Delete Object:** Make a **✊ FIST** to delete the selected object.

### 4. 🎥 CONTROL MODE
You can manipulate the master 3D camera to get a better view of your creations.

* **Activate Control:** Provide the **🙌 TWO HANDS OPEN** gesture (both hands open).
* **Zoom In / Out:** While keeping both hands open, bring your hands closer together to zoom out, or spread them apart to zoom in.
* **Orbit Camera:** Tilt your hand left or right to orbit the camera seamlessly around your 3D scene.

---

## ⌨️ Keyboard Shortcuts

Make sure to click on the **Webcam Window** before pressing these keys.

| Key | Description |
|:---:|---|
| **V** | **Toggle Visualizations:** Switches the hand tracking overlay between the `Skeleton` view (lines and joints) and the `Artistic` view (cool glowing fingertips). |
| **S** | **Save Scene:** Saves all your drawings, blobs, and objects to a local file (`scene_state.json`), so you don't lose your work. |
| **L** | **Load Scene:** Reloads your previously saved creations from the file. |
| **M** | **Manual Mode Switch:** Forces a jump to the next mode if you don't want to use the two-finger gesture. |
| **Q** or **ESC** | **Quit:** Safely closes the application. |

---

## 🛠️ Tips for the Best Experience

1. **Slow and Steady:** Computer vision models need a moment to lock onto your hand. Moving steadily yields significantly smoother trails.
2. **Clear Backgrounds:** The tracker works best when it can contrast your hand against the background.
3. **Lighting Changes:** If the model stops tracking your hands properly, ensure the room isn't too dark or heavily backlit.
4. **Debouncing:** Gestures like mode-switching and spawning objects have a built-in "cooldown" (about 1 second). If a gesture doesn't instantly trigger, hold it for half a second.

Enjoy creating in 3D space with your bare hands!
