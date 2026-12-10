import cv2
import mediapipe as mp
import numpy as np
import time
import random
import math

from pathlib import Path

# ==========================================
# SETTINGS
# ==========================================

WIDTH = 960
HEIGHT = 720

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"

GESTURE_HOLD_TIME = 1.0
SMOKE_DURATION = 1.8

# ==========================================
# MEDIAPIPE SETUP
# ==========================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# ==========================================
# NINJA HAND SIGN
# ==========================================

def ninja_sign(hands):

    if len(hands) != 2:
        return False

    h1, h2 = hands

    index1 = h1[8].y < h1[6].y
    index2 = h2[8].y < h2[6].y

    distance = math.hypot(
        h1[8].x - h2[8].x,
        h1[8].y - h2[8].y
    )

    return (
        index1
        and index2
        and distance < 0.10
    )

# ==========================================
# SMOKE PARTICLES
# ==========================================

class SmokeParticle:

    def __init__(self, x, y):

        self.x = x + random.randint(-120, 120)
        self.y = y + random.randint(-150, 150)

        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(60, 240)

        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed - 40

        self.radius = random.randint(45, 100)

        self.life = random.uniform(1.0, 1.8)
        self.max_life = self.life

    def update(self, dt):

        self.x += self.vx * dt
        self.y += self.vy * dt

        self.radius += 45 * dt
        self.life -= dt

    def draw(self, layer):

        if self.life <= 0:
            return

        brightness = int(
            160 + 95 *
            (self.life / self.max_life)
        )

        cv2.circle(
            layer,
            (int(self.x), int(self.y)),
            int(self.radius),
            (brightness, brightness, brightness),
            -1,
            cv2.LINE_AA
        )


def create_smoke(x, y):

    return [
        SmokeParticle(x, y)
        for _ in range(55)
    ]

# ==========================================
# CAMERA
# ==========================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

background = None
invisible = False

capture_time = None
gesture_start = None
gesture_triggered = False

smoke_particles = []
effect_start = None
effect_switched = False

start_time = time.monotonic()
last_time = start_time
last_timestamp = -1

# ==========================================
# MAIN LOOP
# ==========================================

try:

    with HandLandmarker.create_from_options(
        options
    ) as landmarker:

        while True:

            now = time.monotonic()

            dt = min(now - last_time, 0.05)
            last_time = now

            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(
                frame, (WIDTH, HEIGHT)
            )

            # ------------------------------
            # BACKGROUND CAPTURE
            # ------------------------------

            if capture_time is not None:

                remaining = 5 - (
                    now - capture_time
                )

                if remaining <= 0:

                    background = frame.copy()
                    capture_time = None

                    print("Background captured!")

            # ------------------------------
            # HAND TRACKING
            # ------------------------------

            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(
                (now - start_time) * 1000
            )

            timestamp = max(
                timestamp, last_timestamp + 1
            )

            last_timestamp = timestamp

            result = landmarker.detect_for_video(
                mp_image, timestamp
            )

            sign_detected = ninja_sign(
                result.hand_landmarks
            )

            gesture_progress = 0.0

            # ------------------------------
            # GESTURE ACTIVATION
            # ------------------------------

            if sign_detected:

                if gesture_start is None:
                    gesture_start = now

                gesture_progress = min(
                    (now - gesture_start)
                    / GESTURE_HOLD_TIME,
                    1.0
                )

                if (
                    gesture_progress >= 1.0
                    and not gesture_triggered
                    and background is not None
                    and capture_time is None
                    and effect_start is None
                ):

                    effect_start = now
                    effect_switched = False

                    smoke_particles = create_smoke(
                        WIDTH // 2,
                        HEIGHT // 2
                    )

                    gesture_triggered = True

            else:

                gesture_start = None
                gesture_triggered = False

            # ------------------------------
            # VANISH / REAPPEAR
            # ------------------------------

            if effect_start is not None:

                elapsed = now - effect_start

                if (
                    elapsed >= 0.35
                    and not effect_switched
                ):

                    invisible = not invisible
                    effect_switched = True

                if elapsed >= SMOKE_DURATION:

                    effect_start = None
                    smoke_particles.clear()

            if invisible and background is not None:

                display = background.copy()

            else:

                display = frame.copy()

            # ------------------------------
            # SMOKE ANIMATION
            # ------------------------------

            if smoke_particles:

                smoke_layer = display.copy()

                for particle in smoke_particles[:]:

                    particle.update(dt)

                    if particle.life <= 0:

                        smoke_particles.remove(
                            particle
                        )

                    else:

                        particle.draw(smoke_layer)

                smoke_layer = cv2.GaussianBlur(
                    smoke_layer,
                    (31, 31),
                    0
                )

                elapsed = now - effect_start

                alpha = min(
                    1.0,
                    max(
                        0.0,
                        (SMOKE_DURATION - elapsed)
                        / 0.8
                    )
                )

                display = cv2.addWeighted(
                    smoke_layer,
                    alpha,
                    display,
                    1 - alpha,
                    0
                )

                cv2.putText(
                    display,
                    "SHADOW VANISH JUTSU!",
                    (180, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 180, 255),
                    3,
                    cv2.LINE_AA
                )

            # ------------------------------
            # INTERFACE
            # ------------------------------

            cv2.rectangle(
                display,
                (0, 0),
                (WIDTH, 90),
                (15, 15, 25),
                -1
            )

            cv2.putText(
                display,
                "SHADOW VANISH JUTSU",
                (25, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 180, 255),
                2,
                cv2.LINE_AA
            )

            status = (
                "INVISIBLE"
                if invisible
                else "VISIBLE"
            )

            cv2.putText(
                display,
                f"Status: {status}",
                (25, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            # Background status

            bg_status = (
                "BACKGROUND READY"
                if background is not None
                else "PRESS B TO CAPTURE"
            )

            cv2.putText(
                display,
                bg_status,
                (620, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 100),
                2
            )

            # Gesture progress bar

            if sign_detected:

                cv2.rectangle(
                    display,
                    (25, 105),
                    (325, 120),
                    (60, 60, 60),
                    -1
                )

                cv2.rectangle(
                    display,
                    (25, 105),
                    (
                        25 + int(
                            300 * gesture_progress
                        ),
                        120
                    ),
                    (0, 180, 255),
                    -1
                )

            # Background countdown

            if capture_time is not None:

                cv2.putText(
                    display,
                    "MOVE OUT OF THE CAMERA",
                    (180, 300),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    display,
                    str(max(1, int(remaining) + 1)),
                    (WIDTH // 2 - 40, 420),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    3,
                    (0, 180, 255),
                    5
                )

            # Bottom instructions

            cv2.putText(
                display,
                "B: Capture | Hand Sign / V: Jutsu | Q: Quit",
                (20, HEIGHT - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.imshow(
                "Shadow Vanish Jutsu",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            if key in (ord("b"), ord("B")):

                invisible = False
                capture_time = time.monotonic()

                effect_start = None
                smoke_particles.clear()

            # Keyboard backup activation

            if key in (ord("v"), ord("V")):

                if (
                    background is not None
                    and capture_time is None
                    and effect_start is None
                ):

                    effect_start = now
                    effect_switched = False

                    smoke_particles = create_smoke(
                        WIDTH // 2,
                        HEIGHT // 2
                    )

finally:

    cap.release()
    cv2.destroyAllWindows()