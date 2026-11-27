
import cv2
import mediapipe as mp
import csv
import time
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "hand_landmarker.task"
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

LETTERS = ["M", "I", "N"]
SAMPLES_PER_LETTER = 100

# MediaPipe setup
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


def main():
    print("ASL Data Collection")
    print("Letters:", LETTERS)
    print("Press Q to quit.")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Camera could not be opened.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    start_time = time.monotonic()
    last_timestamp = -1

    try:
        with HandLandmarker.create_from_options(
            options
        ) as landmarker:

            for letter in LETTERS:
                filename = DATA_DIR / f"{letter}.csv"
                count = 0

                print(f"\nPrepare ASL letter {letter}")
                print("Press S to start collecting.")

                collecting = False
                last_save = 0

                with open(
                    filename, "w", newline=""
                ) as file:

                    writer = csv.writer(file)

                    while count < SAMPLES_PER_LETTER:
                        success, frame = cap.read()

                        if not success:
                            break

                        frame = cv2.flip(frame, 1)

                        rgb = cv2.cvtColor(
                            frame, cv2.COLOR_BGR2RGB
                        )

                        mp_image = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=rgb
                        )

                        timestamp = int(
                            (time.monotonic() -
                             start_time) * 1000
                        )

                        timestamp = max(
                            timestamp,
                            last_timestamp + 1
                        )
                        last_timestamp = timestamp

                        result = landmarker.detect_for_video(
                            mp_image, timestamp
                        )

                        if result.hand_landmarks:
                            hand = result.hand_landmarks[0]

                            height, width = frame.shape[:2]

                            for point in hand:
                                x = int(point.x * width)
                                y = int(point.y * height)

                                cv2.circle(
                                    frame, (x, y),
                                    4, (0, 255, 0), -1
                                )

                            if collecting:
                                now = time.monotonic()

                                # Save about 5 samples per second
                                if now - last_save >= 0.2:
                                    features = extract_features(
                                        hand
                                    )

                                    writer.writerow(
                                        [letter] + features
                                    )

                                    count += 1
                                    last_save = now

                        cv2.putText(
                            frame,
                            f"Letter: {letter}",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 255, 0), 2
                        )

                        cv2.putText(
                            frame,
                            f"Samples: {count}/100",
                            (20, 85),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (255, 255, 0), 2
                        )

                        status = (
                            "COLLECTING"
                            if collecting
                            else "Press S to start"
                        )

                        cv2.putText(
                            frame, status,
                            (20, 130),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 2
                        )

                        cv2.imshow(
                            "ASL Data Collection",
                            frame
                        )

                        # Check keyboard input
                        key = cv2.waitKey(30) & 0xFF

                        # Start collecting with S
                        if key in (ord("s"), ord("S")):
                            collecting = True
                            print(f"Started collecting {letter}")

                        # Quit with Q or ESC
                        elif key in (ord("q"), ord("Q"), 27):
                            print("Stopping data collection...")
                            return

                        # Detect window close button
                        if cv2.getWindowProperty(
                            "ASL Data Collection",
                            cv2.WND_PROP_VISIBLE
                        ) < 1:
                            print("Window closed.")
                            return

                print(
                    f"Collected {count} samples "
                    f"for letter {letter}"
                )

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
