# Virtual Hand Gesture Calculator

A real-time, touchless calculator controlled with hand gestures. The application uses a webcam, MediaPipe hand landmarks, and OpenCV to detect a pinch between the thumb and index finger and translate it into calculator input.

[Watch the demo video](Demo.mp4)

## Highlights

- Tracks 21 hand landmarks in real time with MediaPipe.
- Uses pinch-distance detection for touchless button selection.
- Supports basic arithmetic and scientific functions.
- Provides visual feedback for button presses.
- Runs locally with a standard webcam.

## Tech stack

- Python
- OpenCV
- MediaPipe
- NumPy

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Sarlike/Virtual_Calculator.git
cd Virtual_Calculator
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Start the application

```bash
python V_calculator.py
```

A webcam is required. Performance may vary with lighting, camera position, and background clutter.

## How it works

1. MediaPipe identifies the hand and its landmarks in each webcam frame.
2. The application measures the distance between the thumb and index fingertip.
3. A pinch inside a displayed button triggers the corresponding calculator action.
4. OpenCV renders the camera feed, calculator interface, and interaction feedback.

## Potential applications

The interaction pattern can support contactless kiosks, accessibility tools, laboratory interfaces, and gesture-controlled prototypes.
