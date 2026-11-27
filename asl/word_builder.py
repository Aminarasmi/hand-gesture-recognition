
import cv2
import mediapipe as mp
import joblib
import math
import time
from pathlib import Path
from collections import deque, Counter

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

MODEL_PATH = BASE_DIR / "asl_model.joblib"
HAND_MODEL_PATH = PROJECT_DIR / "hand_landmarker.task"

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

model = joblib.load(MODEL_PATH)

# ==========================================
# 3. MEDIAPIPE SETUP
# ==========================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(HAND_MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

# ==========================================
# 4. SETTINGS
# ==========================================

CONFIDENCE_THRESHOLD = 0.75
SMOOTHING_FRAMES = 7
MIN_AGREEMENT = 5

letter_history = deque(maxlen=SMOOTHING_FRAMES)

built_text = ""
stable_letter = "NO HAND"

# ==========================================
# 5. FEATURE EXTRACTION
# IMPORTANT: Same as training data
# ==========================================

def extract_features(hand):
    wrist = hand[0]

    scale = max(
        math.sqrt(
            (p.x - wrist.x) ** 2 +
            (p.y - wrist.y) ** 2
        )
        for p in hand
    )

    scale = max(scale, 0.0001)

    features = []

    for point in hand:
        features.extend([
            (point.x - wrist.x) / scale,
            (point.y - wrist.y) / scale,
            (point.z - wrist.z) / scale
        ])

    return features


# ==========================================
# 6. SMOOTH LETTER PREDICTION
# ==========================================

def smooth_letter(letter):
    letter_history.append(letter)

    most_common, count = Counter(
        letter_history
    ).most_common(1)[0]

    if count >= MIN_AGREEMENT:
        return most_common

    return "UNKNOWN"


# ==========================================
# 7. CAMERA SETUP
# ==========================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

start_time = time.monotonic()
last_timestamp = -1

print("ASL Word Builder Started!")
print("SPACE = Add letter")
print("BACKSPACE = Delete last character")
print("C = Clear text")
print("Q = Quit")
print("W = Insert space between words")
# ==========================================
# 8. MAIN PROGRAM
# ==========================================

try:
    with HandLandmarker.create_from_options(
        options
    ) as landmarker:

        while True:
            success, frame = cap.read()

            if not success:
                print("Failed to read camera frame.")
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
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

            stable_letter = "NO HAND"
            confidence = 0.0

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]

                features = extract_features(hand)

                probabilities = model.predict_proba(
                    [features]
                )[0]

                best_index = probabilities.argmax()
                confidence = float(
                    probabilities[best_index]
                )

                predicted_letter = str(
                    model.classes_[best_index]
                )

                if confidence < CONFIDENCE_THRESHOLD:
                    predicted_letter = "UNKNOWN"

                stable_letter = smooth_letter(
                    predicted_letter
                )

                # Draw 21 hand landmarks
                for landmark in hand:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (0, 255, 0),
                        -1
                    )

            else:
                letter_history.clear()

            # ==================================
            # 9. DISPLAY PREDICTION
            # ==================================

            cv2.rectangle(
                frame,
                (0, 0),
                (width, 100),
                (30, 30, 30),
                -1
            )

            cv2.putText(
                frame,
                f"Detected Letter: {stable_letter}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence * 100:.1f}%",
                (15, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            # ==================================
            # 10. DISPLAY BUILT WORD
            # ==================================

            cv2.rectangle(
                frame,
                (0, height - 105),
                (width, height),
                (30, 30, 30),
                -1
            )

            cv2.putText(
                frame,
                f"Text: {built_text[-24:]}",
                (15, height - 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "SPACE: Add | BACKSPACE: Delete",
                (15, height - 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                "W: Space | C: Clear | Q: Quit",
                (15, height - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow("ASL Word Builder", frame)

            # ==================================
            # 11. KEYBOARD CONTROLS
            # ==================================

            key = cv2.waitKey(30) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            elif key == 32:
                # Add the currently detected letter
                if stable_letter not in (
                    "UNKNOWN",
                    "NO HAND"
                ):
                    built_text += stable_letter
                    print("Text:", built_text)

            elif key in (8, 127):
                built_text = built_text[:-1]
                print("Text:", built_text)
            elif key in (ord("w"), ord("W")):
                if built_text and not built_text.endswith(" "):
                     built_text += " "
                     print("Text:", built_text)

            elif key in (ord("c"), ord("C")):
                built_text = ""
                print("Text cleared.")

finally:
    cap.release()
    cv2.destroyAllWindows()

print("ASL Word Builder closed.")
