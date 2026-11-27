
import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

MODEL_PATH = BASE_DIR / "asl_model.joblib"
LANDMARKER_PATH = PROJECT_DIR / "hand_landmarker.task"

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "ASL model not found. Run train_model.py first."
    )

if not LANDMARKER_PATH.exists():
    raise FileNotFoundError(
        "hand_landmarker.task file not found."
    )

model = joblib.load(MODEL_PATH)

print("Random Forest model loaded successfully!")
print("Recognizable letters:", model.classes_)

# ==========================================
# 3. FEATURE EXTRACTION
# SAME AS collect_data.py
# ==========================================

def extract_features(hand):
    # Wrist is the reference point
    wrist = hand[0]

    # Normalize by hand size
    scale = max(
        ((p.x - wrist.x) ** 2 +
         (p.y - wrist.y) ** 2) ** 0.5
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
# 4. MEDIAPIPE SETUP
# ==========================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(LANDMARKER_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17), (5, 9), (9, 13), (13, 17)
]

# ==========================================
# 5. START WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Webcam started!")
print("Show A, B, C, L, or Y")
print("Press Q to quit.")

start_time = time.monotonic()
last_timestamp = -1

try:
    with HandLandmarker.create_from_options(
        options
    ) as landmarker:

        while True:
            success, frame = cap.read()

            if not success:
                print("Unable to read camera frame.")
                break

            # Same mirroring as collect_data.py
            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(
                (time.monotonic() - start_time) * 1000
            )

            timestamp = max(
                timestamp,
                last_timestamp + 1
            )

            last_timestamp = timestamp

            result = landmarker.detect_for_video(
                mp_image,
                timestamp
            )

            prediction = "NO HAND"
            confidence = 0.0

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]

                # ==================================
                # 6. NORMALIZED FEATURES
                # ==================================

                features = extract_features(hand)

                features = np.array(
                    features,
                    dtype=np.float64
                ).reshape(1, -1)

                # ==================================
                # 7. RANDOM FOREST PREDICTION
                # ==================================

                predicted_letter = model.predict(
                    features
                )[0]

                probabilities = model.predict_proba(
                    features
                )[0]

                confidence = float(
                    np.max(probabilities)
                )

                prediction = str(predicted_letter)

                # ==================================
                # 8. DRAW HAND LANDMARKS
                # ==================================

                for start, end in HAND_CONNECTIONS:
                    x1 = int(hand[start].x * width)
                    y1 = int(hand[start].y * height)

                    x2 = int(hand[end].x * width)
                    y2 = int(hand[end].y * height)

                    cv2.line(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                for point in hand:
                    x = int(point.x * width)
                    y = int(point.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (0, 0, 255),
                        -1
                    )

            # ======================================
            # 9. DISPLAY PREDICTION
            # ======================================

            cv2.rectangle(
                frame,
                (0, 0),
                (width, 125),
                (35, 35, 35),
                -1
            )

            cv2.putText(
                frame,
                "ASL ALPHABET RECOGNITION",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Predicted Letter: {prediction}",
                (20, 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 255, 255),
                2
            )

            if prediction != "NO HAND":
                cv2.putText(
                    frame,
                    f"Confidence: {confidence * 100:.1f}%",
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

            cv2.putText(
                frame,
                "Press Q to quit",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "ASL Recognition - Random Forest",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("ASL recognition stopped.")
