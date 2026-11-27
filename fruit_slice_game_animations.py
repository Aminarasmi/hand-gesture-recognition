
import cv2
import mediapipe as mp
import random
import math
import time

from pathlib import Path
from collections import deque

# ==========================================
# 1. GAME SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"

WIDTH = 960
HEIGHT = 720

GRAVITY = 850
SPAWN_INTERVAL = 1.1
STARTING_LIVES = 3
SLICE_POINTS = 10

BOMB_CHANCE = 0.25
BOMB_RADIUS = 32

FRUIT_TYPES = [
    {"name": "APPLE", "color": (45, 45, 235)},
    {"name": "ORANGE", "color": (0, 155, 255)},
    {"name": "LIME", "color": (60, 210, 60)},
    {"name": "PLUM", "color": (190, 70, 150)},
    {"name": "LEMON", "color": (30, 235, 245)}
]

# ==========================================
# 2. MEDIAPIPE SETUP
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Missing model file: {MODEL_PATH}"
    )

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

# ==========================================
# 3. FRUIT CLASS
# ==========================================

class Fruit:
    def __init__(self):
        self.radius = random.randint(28, 40)

        self.x = random.randint(
            self.radius + 50,
            WIDTH - self.radius - 50
        )

        self.y = HEIGHT + self.radius
        self.vx = random.uniform(-110, 110)
        self.vy = random.uniform(-780, -620)

        self.type = random.choice(FRUIT_TYPES)
        self.color = self.type["color"]

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += GRAVITY * dt

    def draw(self, frame):
        x = int(self.x)
        y = int(self.y)
        r = self.radius

        cv2.circle(
            frame, (x, y), r,
            self.color, -1, cv2.LINE_AA
        )

        cv2.circle(
            frame, (x, y), r,
            (35, 35, 35), 2, cv2.LINE_AA
        )

        cv2.circle(
            frame,
            (x - r // 3, y - r // 3),
            max(5, r // 6),
            (245, 245, 245),
            -1, cv2.LINE_AA
        )

        cv2.line(
            frame,
            (x, y - r),
            (x + 4, y - r - 12),
            (40, 100, 45),
            4, cv2.LINE_AA
        )

        cv2.ellipse(
            frame,
            (x + 12, y - r - 8),
            (12, 6),
            -25, 0, 360,
            (50, 200, 70),
            -1, cv2.LINE_AA
        )


# ==========================================
# 4. SLICED FRUIT HALF ANIMATION
# ==========================================

class FruitHalf:
    def __init__(self, fruit, side):
        self.x = fruit.x
        self.y = fruit.y

        self.radius = fruit.radius
        self.color = fruit.color
        self.side = side

        self.vx = (
            fruit.vx +
            side * random.uniform(130, 190)
        )

        self.vy = (
            fruit.vy * 0.30 -
            random.uniform(40, 110)
        )

        self.life = 1.15

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += GRAVITY * dt
        self.life -= dt

    def draw(self, frame):
        x = int(self.x)
        y = int(self.y)
        r = self.radius

        if self.side == -1:
            start, end = 90, 270
        else:
            start, end = 270, 450

        # Fruit semicircle
        cv2.ellipse(
            frame,
            (x, y),
            (r, r),
            0,
            start,
            end,
            self.color,
            -1,
            cv2.LINE_AA
        )

        # Outline
        cv2.ellipse(
            frame,
            (x, y),
            (r, r),
            0,
            start,
            end,
            (35, 35, 35),
            2,
            cv2.LINE_AA
        )

        # Exposed fruit flesh
        cv2.line(
            frame,
            (x, y - r),
            (x, y + r),
            (180, 245, 245),
            4,
            cv2.LINE_AA
        )

        # Seeds
        for offset in (-r // 3, r // 3):
            cv2.circle(
                frame,
                (
                    x + self.side * max(5, r // 4),
                    y + offset
                ),
                2,
                (45, 65, 85),
                -1,
                cv2.LINE_AA
            )


# ==========================================
# 5. BOMB CLASS
# ==========================================

class Bomb:
    def __init__(self):
        self.radius = BOMB_RADIUS

        self.x = random.randint(
            self.radius + 50,
            WIDTH - self.radius - 50
        )

        self.y = HEIGHT + self.radius
        self.vx = random.uniform(-110, 110)
        self.vy = random.uniform(-780, -620)

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += GRAVITY * dt

    def draw(self, frame):
        x = int(self.x)
        y = int(self.y)
        r = self.radius

        # Black bomb
        cv2.circle(
            frame, (x, y), r,
            (25, 25, 25),
            -1, cv2.LINE_AA
        )

        cv2.circle(
            frame, (x, y), r,
            (100, 100, 100),
            3, cv2.LINE_AA
        )

        # Highlight
        cv2.circle(
            frame,
            (x - 10, y - 10),
            7,
            (110, 110, 110),
            -1,
            cv2.LINE_AA
        )

        # Fuse
        cv2.line(
            frame,
            (x, y - r),
            (x + 8, y - r - 18),
            (160, 160, 160),
            4,
            cv2.LINE_AA
        )

        # Spark
        cv2.circle(
            frame,
            (x + 8, y - r - 18),
            7,
            (0, 140, 255),
            -1,
            cv2.LINE_AA
        )

        # Red X
        cv2.line(
            frame,
            (x - 9, y - 9),
            (x + 9, y + 9),
            (0, 0, 255),
            3
        )

        cv2.line(
            frame,
            (x + 9, y - 9),
            (x - 9, y + 9),
            (0, 0, 255),
            3
        )


# ==========================================
# 6. PARTICLE EFFECTS
# ==========================================

class Particle:
    def __init__(self, x, y, color):
        self.x = x
        self.y = y

        angle = random.uniform(
            0, 2 * math.pi
        )

        speed = random.uniform(70, 250)

        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed

        self.color = color
        self.life = random.uniform(0.3, 0.7)
        self.radius = random.randint(3, 8)

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += 400 * dt
        self.life -= dt

    def draw(self, frame):
        if self.life > 0:
            cv2.circle(
                frame,
                (int(self.x), int(self.y)),
                self.radius,
                self.color,
                -1,
                cv2.LINE_AA
            )


# ==========================================
# 7. COLLISION DETECTION
# ==========================================

def segment_hits_circle(a, b, center, radius):
    ax, ay = a
    bx, by = b
    cx, cy = center

    dx = bx - ax
    dy = by - ay

    length_sq = dx * dx + dy * dy

    if length_sq == 0:
        return False

    t = (
        (cx - ax) * dx +
        (cy - ay) * dy
    ) / length_sq

    t = max(0, min(1, t))

    closest_x = ax + t * dx
    closest_y = ay + t * dy

    distance_sq = (
        (closest_x - cx) ** 2 +
        (closest_y - cy) ** 2
    )

    return distance_sq <= radius ** 2


# ==========================================
# 8. GAME RESET
# ==========================================

def reset_game():
    return {
        "fruits": [],
        "bombs": [],
        "fruit_halves": [],
        "particles": [],
        "score": 0,
        "lives": STARTING_LIVES,
        "spawn_timer": 0,
        "game_over": False
    }


# ==========================================
# 9. CAMERA SETUP
# ==========================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError(
        "Webcam could not be opened."
    )

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH, WIDTH
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT
)

game = reset_game()

finger_trail = deque(maxlen=10)
previous_finger = None

last_time = time.monotonic()
start_time = last_time
last_timestamp = -1

print("Fruit Slice Ninja started!")
print("R = Restart | Q = Quit")


# ==========================================
# 10. MAIN GAME LOOP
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
                print("Camera frame unavailable.")
                break

            frame = cv2.flip(frame, 1)

            frame = cv2.resize(
                frame, (WIDTH, HEIGHT)
            )

            frame = cv2.convertScaleAbs(
                frame,
                alpha=0.75,
                beta=0
            )

            # ------------------------------
            # HAND TRACKING
            # ------------------------------

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(
                (now - start_time) * 1000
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

            current_finger = None

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                tip = hand[8]

                current_finger = (
                    int(tip.x * WIDTH),
                    int(tip.y * HEIGHT)
                )

                finger_trail.append(
                    current_finger
                )

            else:
                finger_trail.clear()
                previous_finger = None

            # ------------------------------
            # GAME LOGIC
            # ------------------------------

            if not game["game_over"]:

                game["spawn_timer"] += dt

                spawn_interval = max(
                    0.55,
                    SPAWN_INTERVAL -
                    game["score"] / 500
                )

                if (
                    game["spawn_timer"]
                    >= spawn_interval
                ):
                    game["spawn_timer"] = 0

                    if random.random() < BOMB_CHANCE:
                        game["bombs"].append(
                            Bomb()
                        )
                    else:
                        game["fruits"].append(
                            Fruit()
                        )

                # --------------------------
                # FRUIT SLICING
                # --------------------------

                for fruit in game["fruits"][:]:

                    fruit.update(dt)

                    if current_finger is not None:

                        finger_touching = (
                            math.dist(
                                current_finger,
                                (fruit.x, fruit.y)
                            )
                            <= fruit.radius + 40
                        )

                        finger_swiping = (
                            previous_finger is not None
                            and segment_hits_circle(
                                previous_finger,
                                current_finger,
                                (fruit.x, fruit.y),
                                fruit.radius + 40
                            )
                        )

                        if (
                            finger_touching
                            or finger_swiping
                        ):

                            game["score"] += SLICE_POINTS

                            # Create two fruit halves
                            game["fruit_halves"].append(
                                FruitHalf(fruit, -1)
                            )

                            game["fruit_halves"].append(
                                FruitHalf(fruit, 1)
                            )

                            # Juice particles
                            for _ in range(15):
                                game["particles"].append(
                                    Particle(
                                        fruit.x,
                                        fruit.y,
                                        fruit.color
                                    )
                                )

                            game["fruits"].remove(
                                fruit
                            )

                            continue

                    # Missed fruit
                    if fruit.y - fruit.radius > HEIGHT:

                        game["lives"] -= 1

                        game["fruits"].remove(
                            fruit
                        )

                        if game["lives"] <= 0:
                            game["game_over"] = True
                            break

                
                # --------------------------
                # BOMB COLLISION
                # --------------------------

                if not game["game_over"]:

                    for bomb in game["bombs"][:]:

                        bomb.update(dt)

                        bomb_touching = False
                        bomb_swiping = False

                        if current_finger is not None:

                            # Check fingertip touching bomb
                            bomb_touching = (
                                math.dist(
                                    current_finger,
                                    (bomb.x, bomb.y)
                                )
                                <= bomb.radius + 20
                            )

                            # Check finger swipe crossing bomb
                            bomb_swiping = (
                                previous_finger is not None
                                and segment_hits_circle(
                                    previous_finger,
                                    current_finger,
                                    (bomb.x, bomb.y),
                                    bomb.radius + 20
                                )
                            )

                        if bomb_touching or bomb_swiping:

                            # Explosion particles
                            for _ in range(40):
                                game["particles"].append(
                                    Particle(
                                        bomb.x,
                                        bomb.y,
                                        (0, 100, 255)
                                    )
                                )

                            game["bombs"].remove(bomb)

                            # Immediate game over
                            game["lives"] = 0
                            game["game_over"] = True

                            print("BOOM! You hit a bomb!")

                            break

                        # Missing a bomb is safe
                        if bomb.y - bomb.radius > HEIGHT:
                            game["bombs"].remove(bomb)



                # --------------------------
                # UPDATE FRUIT HALVES
                # --------------------------

                for half in game["fruit_halves"][:]:

                    half.update(dt)

                    if (
                        half.life <= 0
                        or half.y - half.radius > HEIGHT
                    ):
                        game["fruit_halves"].remove(
                            half
                        )

                # --------------------------
                # UPDATE PARTICLES
                # --------------------------

                for particle in game["particles"][:]:

                    particle.update(dt)

                    if particle.life <= 0:
                        game["particles"].remove(
                            particle
                        )

            previous_finger = current_finger

            # ------------------------------
            # DRAW GAME OBJECTS
            # ------------------------------

            for fruit in game["fruits"]:
                fruit.draw(frame)

            for bomb in game["bombs"]:
                bomb.draw(frame)

            for half in game["fruit_halves"]:
                half.draw(frame)

            for particle in game["particles"]:
                particle.draw(frame)

            # ------------------------------
            # FINGER TRAIL
            # ------------------------------

            trail_points = list(finger_trail)

            for i in range(
                1, len(trail_points)
            ):

                thickness = max(
                    2, i // 2
                )

                cv2.line(
                    frame,
                    trail_points[i - 1],
                    trail_points[i],
                    (255, 255, 0),
                    thickness,
                    cv2.LINE_AA
                )

            if current_finger is not None:

                cv2.circle(
                    frame,
                    current_finger,
                    10,
                    (255, 255, 255),
                    -1,
                    cv2.LINE_AA
                )

                cv2.circle(
                    frame,
                    current_finger,
                    15,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA
                )

            # ------------------------------
            # SCORE DISPLAY
            # ------------------------------

            cv2.rectangle(
                frame,
                (0, 0),
                (WIDTH, 80),
                (25, 25, 25),
                -1
            )

            cv2.putText(
                frame,
                f"SCORE: {game['score']}",
                (25, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                f"LIVES: {game['lives']}",
                (WIDTH - 220, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            # ------------------------------
            # GAME OVER SCREEN
            # ------------------------------

            if game["game_over"]:

                overlay = frame.copy()

                cv2.rectangle(
                    overlay,
                    (150, 220),
                    (WIDTH - 150, 500),
                    (20, 20, 20),
                    -1
                )

                frame = cv2.addWeighted(
                    overlay, 0.85,
                    frame, 0.15,
                    0
                )

                cv2.putText(
                    frame,
                    "GAME OVER",
                    (280, 300),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.6,
                    (0, 100, 255),
                    3,
                    cv2.LINE_AA
                )

                cv2.putText(
                    frame,
                    f"Final Score: {game['score']}",
                    (325, 365),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    frame,
                    "Press R to Restart",
                    (315, 430),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )

            cv2.putText(
                frame,
                "Index Finger: Slice | R: Restart | Q: Quit",
                (18, HEIGHT - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.imshow(
                "Fruit Slice Ninja - Animations",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (
                ord("q"),
                ord("Q"),
                27
            ):
                break

            if key in (
                ord("r"),
                ord("R")
            ):
                game = reset_game()
                finger_trail.clear()
                previous_finger = None

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Thanks for playing!")
