import cv2
import mediapipe as mp
import math
from collections import deque

# ==================================================
# Helper function: calculate angle between 3 points
# ==================================================
def angle(a, b, c):
    """
    Returns the angle (in degrees) at point b
    formed by points a - b - c
    """
    ba = (a.x - b.x, a.y - b.y)
    bc = (c.x - b.x, c.y - b.y)

    dot = ba[0] * bc[0] + ba[1] * bc[1]
    mag_ba = math.sqrt(ba[0] ** 2 + ba[1] ** 2)
    mag_bc = math.sqrt(bc[0] ** 2 + bc[1] ** 2)

    if mag_ba * mag_bc == 0:
        return 0

    cos_angle = dot / (mag_ba * mag_bc)
    cos_angle = max(-1, min(1, cos_angle))
    return math.degrees(math.acos(cos_angle))


# ==================================================
# Gesture detection based on fingers + thumb state
# ==================================================
def detect_gesture(fingers, thumb_up):
    if fingers == 0:
        return "FIST"
    elif fingers == 5:
        return "OPEN HAND"
    elif fingers == 2 and not thumb_up:
        return "PEACE"
    elif fingers == 1 and thumb_up:
        return "THUMBS UP"
    else:
        return "UNKNOWN"


# ==================================================
# Temporal gesture stabilization (anti-flickering)
# ==================================================
def stabilize_gesture(buffer):
    """
    Returns the most common gesture in the buffer
    """
    if len(buffer) == 0:
        return "NO HAND"
    return max(set(buffer), key=buffer.count)


# ==================================================
# Camera and MediaPipe initialization
# ==================================================
cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# Landmark indexes
FINGER_TIPS = [8, 12, 16, 20]
FINGER_PIPS = [6, 10, 14, 18]

# ==================================================
# Gesture stabilization buffer
# ==================================================
GESTURE_BUFFER_SIZE = 7
gesture_buffer = deque(maxlen=GESTURE_BUFFER_SIZE)


# ==================================================
# Main application loop
# ==================================================
while True:
    success, img = cap.read()
    if not success:
        break

    # Mirror image for natural interaction
    img = cv2.flip(img, 1)

    # Convert BGR to RGB for MediaPipe
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    fingers = 0
    thumb_up = False
    gesture = "NO HAND"

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        lm = hand.landmark

        # --------------------------
        # Count four vertical fingers
        # --------------------------
        for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
            if lm[tip].y < lm[pip].y:
                fingers += 1

        # --------------------------
        # Thumb detection using angle
        # --------------------------
        thumb_angle = angle(lm[2], lm[3], lm[4])
        if thumb_angle > 160:
            fingers += 1
            thumb_up = True

        # --------------------------
        # Detect gesture
        # --------------------------
        gesture = detect_gesture(fingers, thumb_up)

        # Draw hand skeleton
        mp_draw.draw_landmarks(
            img,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

    # --------------------------
    # Stabilize gesture over time
    # --------------------------
    gesture_buffer.append(gesture)
    stable_gesture = stabilize_gesture(gesture_buffer)

    # ==================================================
    # Overlay text
    # ==================================================
    cv2.putText(
        img,
        f"Fingers: {fingers}",
        (30, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (0, 255, 0),
        3
    )

    cv2.putText(
        img,
        f"Gesture: {stable_gesture}",
        (30, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (255, 0, 0),
        3
    )

    # ==================================================
    # Display output
    # ==================================================
    cv2.imshow("Finger Counter & Gesture Detection", img)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break


# ==================================================
# Cleanup
# ==================================================
cap.release()
cv2.destroyAllWindows()