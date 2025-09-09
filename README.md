# Real-Time Hand Gesture Recognition

**Author:** Supriya 
**Project Goal:** Recognize static hand gestures (Open Palm, Fist, Peace Sign, Thumbs Up) from a live webcam feed in real-time and overlay the detected gesture on the video.

---

## 🔧 Technology Justification

- **MediaPipe Hands** (Google): Provides fast, robust real-time hand detection and 21-keypoint landmark tracking on CPU. It avoids the need to train a model from scratch, enabling a rules-based approach to classify static gestures from landmarks.
- **OpenCV**: For webcam capture, drawing overlays, display windows, and general image handling.
- **NumPy**: Vector and angle computations for gesture logic.

These choices deliver high accuracy and low latency on standard laptops/desktops without a dedicated GPU.

---

## ✋ Gesture Logic Overview

Using the 21 MediaPipe hand landmarks, we compute joint angles to determine if each finger is **extended** or **folded**:

- For **Index, Middle, Ring, Pinky**: compute the angle at the PIP joint (MCP–PIP–TIP). If the angle > ~160°, the finger is considered **open** (extended). Otherwise **closed**.
- For **Thumb**: compute the angle at the IP joint (MCP–IP–TIP). If the angle > ~160°, the thumb is **open**.

**Gestures:**
- **Open Palm**: all five fingers open.
- **Fist**: all five fingers closed.
- **Peace Sign (V)**: index and middle open, ring and pinky closed (thumb can be either, but typically closed).
- **Thumbs Up**: thumb open, other four fingers closed, and the thumb direction is roughly vertical and pointing upward (checked via vector angle and y-direction in image space).

---

## 📦 Project Structure

```text
hand-gesture-recognition/
├─ requirements.txt
├─ README.md
└─ src/
   ├─ main.py
   ├─ hand_detector.py
   └─ gesture_logic.py
```

---

## ▶️ Setup & Execution (Windows/macOS/Linux)

**Option A — Using Python (recommended)**
1. Install **Python 3.10 or 3.11** from python.org.
2. Open a terminal in the project folder.
3. Create and activate a virtual environment:
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - macOS/Linux (bash/zsh):
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Run the app:
   ```bash
   python src/main.py
   ```
   (If you have multiple cameras, you can pass an index like `python src/main.py --camera 1`.)

**Option B — Using Anaconda**
1. `conda create -n gestures python=3.11 -y`
2. `conda activate gestures`
3. `pip install -r requirements.txt`
4. `python src/main.py`

**Recommended IDE/Software:** VS Code or PyCharm. On VS Code, open the folder and select the virtual environment interpreter, then run `src/main.py`.

---

## 🎥 Demonstration

Record a short screen capture of the running window (e.g., using OBS or built-in screen recorder) and save as `demo.mp4` or `demo.gif`. Add it to the repo root and reference it here.

---

## 📝 Notes & Tips

- Good lighting improves detection.
- Keep your hand within the frame and avoid extreme rotations while testing.
- If the window is small or stutters, try reducing resolution via `--width` and `--height` flags.

---

## 📜 License

MIT (or your choice)
