
from collections import deque, Counter
from pathlib import Path
import cv2
import mediapipe as mp
import time
import math
import numpy as np

# ==========================================
# 1. MEDIAPIPE SETUP
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17), (5, 9), (9, 13), (13, 17)
]

# ==========================================
# 2. DISTANCE CALCULATION
# ==========================================

def distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2 +
        (a.y - b.y) ** 2
    )


# ==========================================
# 3. FINGER DETECTION
# ==========================================

def finger_extended(hand, tip, pip, mcp):
    return (
        distance(hand[tip], hand[mcp]) >
        distance(hand[pip], hand[mcp]) * 1.08
    )


# ==========================================
# 4. KOREAN FINGER HEART DETECTION
# ==========================================

def detect_finger_heart(hand):
    thumb_tip = hand[4]
    index_tip = hand[8]

    palm_width = distance(hand[5], hand[17])

    if palm_width < 0.01:
        return False

    tips_close = (
        distance(thumb_tip, index_tip) <
        palm_width * 0.45
    )

    index_bent = (
        distance(hand[8], hand[5]) <
        distance(hand[6], hand[5]) * 1.65
    )

    middle_folded = not finger_extended(
        hand, 12, 10, 9
    )

    ring_folded = not finger_extended(
        hand, 16, 14, 13
    )

    pinky_folded = not finger_extended(
        hand, 20, 18, 17
    )

    return (
        tips_close
        and index_bent
        and middle_folded
        and ring_folded
        and pinky_folded
    )


# ==========================================
# 5. GESTURE RECOGNITION
# ==========================================

def recognize_gesture(hand):
    fingers = [
        finger_extended(hand, 8, 6, 5),
        finger_extended(hand, 12, 10, 9),
        finger_extended(hand, 16, 14, 13),
        finger_extended(hand, 20, 18, 17)
    ]

    thumb_open = (
        distance(hand[4], hand[17]) >
        distance(hand[3], hand[17]) * 1.12
    )

    if detect_finger_heart(hand):
        return "KOREAN HEART"

    if (
        fingers[0] and fingers[1]
        and not fingers[2]
        and not fingers[3]
    ):
        return "PEACE SIGN"

    if all(fingers) and thumb_open:
        return "OPEN PALM"

    if not any(fingers) and not thumb_open:
        return "FIST"

    return "UNKNOWN"


# ==========================================
# 6. DRAW RED HEART
# ==========================================

def draw_heart(frame, cx, cy, scale=1.0):
    points = []

    for i in range(101):
        t = 2 * math.pi * i / 100

        x = 16 * math.sin(t) ** 3

        y = (
            13 * math.cos(t)
            - 5 * math.cos(2 * t)
            - 2 * math.cos(3 * t)
            - math.cos(4 * t)
        )

        px = int(cx + x * scale)
        py = int(cy - y * scale)

        points.append([px, py])

    points = np.array(points, dtype=np.int32)

    cv2.fillPoly(
        frame,
        [points],
        (0, 0, 255)
    )


# ==========================================
# 7. GESTURE SMOOTHING
# ==========================================

SMOOTHING_FRAMES = 7
MIN_AGREEMENT = 5

gesture_history = deque(maxlen=SMOOTHING_FRAMES)

def smooth_gesture(current_gesture):
    gesture_history.append(current_gesture)

    most_common, count = Counter(
        gesture_history
    ).most_common(1)[0]

    if count >= MIN_AGREEMENT:
        return most_common

    return "UNKNOWN"


# ==========================================
# 8. WEBCAM INITIALIZATION
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Hand Gesture Recognition Started!")
print("Press Q or ESC to exit.")

start_time = time.monotonic()
last_timestamp = -1

# ==========================================
# 9. MAIN PROGRAM
# ==========================================

try:
    with HandLandmarker.create_from_options(
        options
    ) as landmarker:

        while True:
            success, frame = cap.read()

            if not success:
                print("Failed to read webcam frame.")
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            timestamp_ms = max(
                timestamp_ms,
                last_timestamp + 1
            )
            last_timestamp = timestamp_ms

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            stable_gesture = "NO HAND"

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]

                gesture = recognize_gesture(hand)
                stable_gesture = smooth_gesture(gesture)

                points = []

                for landmark in hand:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (0, 255, 0),
                        -1
                    )

                for start, end in connections:
                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (255, 0, 0),
                        2
                    )

            else:
                gesture_history.clear()

            # ==================================
            # 10. DISPLAY GESTURE NAME
            # ==================================

            cv2.rectangle(
                frame,
                (0, 0),
                (width, 75),
                (30, 30, 30),
                -1
            )

            cv2.putText(
                frame,
                f"Gesture: {stable_gesture}",
                (20, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 255, 0),
                2
            )

            # ==================================
            # 11. KOREAN HEART ANIMATION
            # ==================================

            if stable_gesture == "KOREAN HEART":
                pulse = 1 + 0.15 * math.sin(
                    time.monotonic() * 5
                )

                heart_scale = 5 * pulse

                draw_heart(
                    frame,
                    width // 2,
                    height // 2 + 20,
                    heart_scale
                )

            # ==================================
            # 12. DISPLAY CAMERA
            # ==================================

            cv2.imshow(
                "Hand Gesture Recognition",
                frame
            )

            key = cv2.waitKey(30) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Camera closed successfully.")
