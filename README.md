# Hand Gesture Recognition

Real-time hand gesture recognition using webcam. Counts fingers and detects basic gestures.

![Demo](demo.gif)

## What it does

- Counts fingers (0-5)
- Recognizes gestures: fist, open hand, peace sign, thumbs up
- Draws hand skeleton overlay on camera feed

Supported gestures:

| Gesture | Description |
|---------|-------------|
| FIST | Closed fist (0 fingers) |
| OPEN HAND | All fingers extended |
| PEACE | Two fingers in V shape |
| THUMBS UP | Thumb extended upward |

## Installation

```bash
git clone https://github.com/MikeMat22/hand-gesture-recognition.git
cd hand-gesture-recognition
pip install -r requirements.txt
```

Using virtualenv is recommended but not required.

## Usage

```bash
python app.py
```

Press ESC to quit.

## How it works

I'm using MediaPipe to detect 21 hand landmarks. Fingers are counted by comparing Y coordinates of fingertip vs knuckle - if the tip is higher, the finger is extended. This doesn't work for the thumb (it's sideways), so I calculate the angle at the joint instead.

To get rid of flickering between gestures, I use a buffer of the last 7 frames and pick the most common result.

## Configuration

You can tweak these in `app.py`:

- `min_detection_confidence` - detection threshold (default 0.7)
- `min_tracking_confidence` - tracking threshold (default 0.7)  
- `GESTURE_BUFFER_SIZE` - buffer size for stabilization (default 7)

## Requirements

- Python 3.8+
- Webcam
- opencv-python, mediapipe, numpy
