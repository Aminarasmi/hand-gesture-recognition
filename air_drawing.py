
import cv2
import mediapipe as mp
import numpy as np
import math
import time

from pathlib import Path
from datetime import datetime

# ==========================================
# AIR CANVAS STUDIO - SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"
SAVE_DIR = BASE_DIR / "drawings"

SAVE_DIR.mkdir(exist_ok=True)

WIDTH = 960
HEIGHT = 720

TOOLBAR_HEIGHT = 138
STATUS_HEIGHT = 66

COLORS = [
    ("CORAL", (100, 115, 255)),
    ("MINT", (160, 230, 90)),
    ("SKY", (255, 185, 85)),
    ("GOLD", (65, 205, 255)),
    ("VIOLET", (220, 110, 185)),
    ("WHITE", (255, 255, 255))
]

BRUSH_SIZES = [4, 8, 14, 22]

selected_color = COLORS[0][1]
brush_size = 8
eraser_size = 48

canvas = np.zeros(
    (HEIGHT, WIDTH, 3),
    dtype=np.uint8
)

canvas_mask = np.zeros(
    (HEIGHT, WIDTH),
    dtype=np.uint8
)

previous_point = None
previous_mode = None

selection_target = None
selection_started = 0
selection_done = False

SELECTION_HOLD = 0.35

notification = ""
notification_until = 0

# ==========================================
# MEDIAPIPE
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Missing MediaPipe model: {MODEL_PATH}"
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
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# ==========================================
# UI HELPERS
# ==========================================

def rounded_rect(
    img, p1, p2, color, radius=16, thickness=-1
):
    x1, y1 = p1
    x2, y2 = p2

    radius = min(
        radius,
        (x2 - x1) // 2,
        (y2 - y1) // 2
    )

    if thickness == -1:
        cv2.rectangle(
            img,
            (x1 + radius, y1),
            (x2 - radius, y2),
            color, -1
        )

        cv2.rectangle(
            img,
            (x1, y1 + radius),
            (x2, y2 - radius),
            color, -1
        )

        for cx, cy in [
            (x1 + radius, y1 + radius),
            (x2 - radius, y1 + radius),
            (x1 + radius, y2 - radius),
            (x2 - radius, y2 - radius)
        ]:
            cv2.circle(
                img, (cx, cy),
                radius, color, -1,
                cv2.LINE_AA
            )

    else:
        cv2.line(
            img,
            (x1 + radius, y1),
            (x2 - radius, y1),
            color, thickness,
            cv2.LINE_AA
        )

        cv2.line(
            img,
            (x1 + radius, y2),
            (x2 - radius, y2),
            color, thickness,
            cv2.LINE_AA
        )

        cv2.line(
            img,
            (x1, y1 + radius),
            (x1, y2 - radius),
            color, thickness,
            cv2.LINE_AA
        )

        cv2.line(
            img,
            (x2, y1 + radius),
            (x2, y2 - radius),
            color, thickness,
            cv2.LINE_AA
        )

        corners = [
            ((x1 + radius, y1 + radius), 90, 180),
            ((x2 - radius, y1 + radius), 0, 90),
            ((x1 + radius, y2 - radius), 180, 270),
            ((x2 - radius, y2 - radius), 270, 360)
        ]

        for center, start, end in corners:
            cv2.ellipse(
                img, center,
                (radius, radius),
                0, start, end,
                color, thickness,
                cv2.LINE_AA
            )


def text(
    img, message, position,
    scale=0.55,
    color=(255, 255, 255),
    thickness=1
):
    cv2.putText(
        img,
        message,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def show_notification(message):
    global notification, notification_until

    notification = message
    notification_until = time.monotonic() + 2.5


# ==========================================
# HAND GESTURE RECOGNITION
# ==========================================

def finger_extended(hand, tip_id, pip_id):
    wrist = (hand[0].x, hand[0].y)

    tip = (
        hand[tip_id].x,
        hand[tip_id].y
    )

    pip = (
        hand[pip_id].x,
        hand[pip_id].y
    )

    return (
        math.dist(tip, wrist)
        >
        math.dist(pip, wrist) * 1.12
    )


def recognize_gesture(hand):
    index_up = finger_extended(hand, 8, 6)
    middle_up = finger_extended(hand, 12, 10)
    ring_up = finger_extended(hand, 16, 14)
    pinky_up = finger_extended(hand, 20, 18)

    if (
        index_up and middle_up
        and ring_up and pinky_up
    ):
        return "ERASE"

    if (
        index_up and middle_up
        and not ring_up and not pinky_up
    ):
        return "SELECT"

    if (
        index_up and not middle_up
        and not ring_up and not pinky_up
    ):
        return "DRAW"

    return "PAUSE"


def landmark_point(hand, index):
    return (
        int(hand[index].x * WIDTH),
        int(hand[index].y * HEIGHT)
    )


# ==========================================
# DRAWING FUNCTIONS
# ==========================================

def draw_heart(image, center, size, color, mask=False):
    """
    Draw a filled heart at the given position.
    """
    cx, cy = center

    points = []

    for i in range(60):
        t = 2 * math.pi * i / 60

        x = 16 * math.sin(t) ** 3

        y = -(
            13 * math.cos(t)
            - 5 * math.cos(2 * t)
            - 2 * math.cos(3 * t)
            - math.cos(4 * t)
        )

        px = int(cx + x * size / 18)
        py = int(cy + y * size / 18)

        points.append([px, py])

    points = np.array(
        points,
        dtype=np.int32
    )

    fill_color = 255 if mask else color

    cv2.fillPoly(
        image,
        [points],
        fill_color,
        cv2.LINE_AA
    )


def draw_line(start, end):
    """
    Draw a continuous trail of hearts
    instead of a normal brush stroke.
    """

    heart_size = max(8, brush_size * 2)

    spacing = max(5, heart_size * 0.55)

    dx = end[0] - start[0]
    dy = end[1] - start[1]

    distance = math.hypot(dx, dy)

    steps = max(
        1,
        int(distance / spacing)
    )

    for i in range(steps + 1):
        t = i / steps

        x = int(start[0] + dx * t)
        y = int(start[1] + dy * t)

        draw_heart(
            canvas,
            (x, y),
            heart_size,
            selected_color
        )

        draw_heart(
            canvas_mask,
            (x, y),
            heart_size,
            255,
            mask=True
        )



def erase_line(start, end):
    cv2.line(
        canvas,
        start,
        end,
        (0, 0, 0),
        eraser_size,
        cv2.LINE_AA
    )

    cv2.line(
        canvas_mask,
        start,
        end,
        0,
        eraser_size,
        cv2.LINE_AA
    )


def clear_canvas():
    canvas[:] = 0
    canvas_mask[:] = 0


def composite_canvas(background):
    alpha = (
        canvas_mask.astype(np.float32)
        / 255.0
    )[:, :, None]

    return (
        canvas.astype(np.float32) * alpha
        +
        background.astype(np.float32) * (1 - alpha)
    ).astype(np.uint8)


def save_canvas():
    background = np.full(
        (HEIGHT, WIDTH, 3),
        255,
        dtype=np.uint8
    )

    artwork = composite_canvas(background)

    filename = (
        "air_canvas_"
        + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
        + ".png"
    )

    path = SAVE_DIR / filename

    if cv2.imwrite(str(path), artwork):
        show_notification("Artwork saved successfully!")
        print(f"Saved: {path}")
    else:
        show_notification("Could not save artwork")


# ==========================================
# TOOLBAR ITEMS
# ==========================================

def build_toolbar():
    items = []

    for i, (name, color) in enumerate(COLORS):
        x = 250 + i * 74

        items.append({
            "type": "color",
            "name": name,
            "value": color,
            "rect": (x, 22, x + 56, 76)
        })

    for i, size in enumerate(BRUSH_SIZES):
        x = 360 + i * 90

        items.append({
            "type": "size",
            "name": str(size),
            "value": size,
            "rect": (x, 91, x + 75, 125)
        })

    return items


TOOLBAR_ITEMS = build_toolbar()


def find_toolbar_item(point):
    x, y = point

    for item in TOOLBAR_ITEMS:
        x1, y1, x2, y2 = item["rect"]

        if x1 <= x <= x2 and y1 <= y <= y2:
            return item

    return None


def draw_toolbar(frame, hovered=None):
    # Dark top panel
    rounded_rect(
        frame,
        (12, 10),
        (WIDTH - 12, TOOLBAR_HEIGHT),
        (31, 29, 27),
        20
    )

    text(
        frame,
        "AIR CANVAS",
        (34, 49),
        0.78,
        (255, 255, 255),
        2
    )

    text(
        frame,
        "CREATIVE STUDIO",
        (35, 70),
        0.37,
        (165, 175, 185)
    )

    text(
        frame,
        "COLORS",
        (175, 55),
        0.44,
        (170, 185, 200)
    )

    text(
        frame,
        "BRUSH SIZE",
        (230, 114),
        0.43,
        (170, 185, 200)
    )

    for item in TOOLBAR_ITEMS:
        x1, y1, x2, y2 = item["rect"]

        if item["type"] == "color":
            active = selected_color == item["value"]

            rounded_rect(
                frame,
                (x1, y1),
                (x2, y2),
                (58, 54, 51),
                14
            )

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            cv2.circle(
                frame,
                (cx, cy),
                17,
                item["value"],
                -1,
                cv2.LINE_AA
            )

        else:
            active = brush_size == item["value"]

            rounded_rect(
                frame,
                (x1, y1),
                (x2, y2),
                (65, 62, 58),
                10
            )

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            cv2.circle(
                frame,
                (cx - 15, cy),
                max(2, item["value"] // 3),
                (240, 240, 240),
                -1,
                cv2.LINE_AA
            )

            text(
                frame,
                str(item["value"]),
                (cx + 3, cy + 6),
                0.52
            )

        if active:
            rounded_rect(
                frame,
                (x1 - 3, y1 - 3),
                (x2 + 3, y2 + 3),
                (0, 220, 255),
                12,
                2
            )

        if hovered is item:
            rounded_rect(
                frame,
                (x1 - 5, y1 - 5),
                (x2 + 5, y2 + 5),
                (255, 255, 255),
                13,
                2
            )

    # Current brush preview
    rounded_rect(
        frame,
        (750, 25),
        (925, 118),
        (51, 48, 45),
        14
    )

    text(
        frame,
        "CURRENT BRUSH",
        (765, 48),
        0.38,
        (175, 185, 200)
    )

    cv2.circle(
        frame,
        (785, 84),
        max(3, brush_size // 2),
        selected_color,
        -1,
        cv2.LINE_AA
    )

    text(
        frame,
        f"{brush_size} px",
        (818, 91),
        0.58
    )


# ==========================================
# STATUS BAR
# ==========================================

def draw_status(frame, gesture):
    y1 = HEIGHT - STATUS_HEIGHT - 12
    y2 = HEIGHT - 12

    rounded_rect(
        frame,
        (12, y1),
        (WIDTH - 12, y2),
        (30, 29, 27),
        18
    )

    mode_colors = {
        "DRAW": (100, 225, 100),
        "ERASE": (90, 120, 255),
        "SELECT": (0, 220, 255),
        "PAUSE": (180, 180, 180),
        "NO HAND": (120, 120, 120)
    }

    mode_color = mode_colors.get(
        gesture,
        (255, 255, 255)
    )

    cv2.circle(
        frame,
        (37, y1 + 32),
        8,
        mode_color,
        -1,
        cv2.LINE_AA
    )

    text(
        frame,
        f"{gesture} MODE",
        (57, y1 + 39),
        0.63,
        (255, 255, 255),
        2
    )

    text(
        frame,
        "INDEX: DRAW   PEACE: SELECT   PALM: ERASE",
        (260, y1 + 29),
        0.43,
        (205, 205, 205)
    )

    text(
        frame,
        "C: CLEAR    S: SAVE    Q: QUIT",
        (355, y1 + 49),
        0.42,
        (155, 205, 230)
    )


# ==========================================
# CAMERA
# ==========================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

start_time = time.monotonic()
last_timestamp = -1

print("Air Canvas Studio started!")

# ==========================================
# MAIN LOOP
# ==========================================

try:
    with HandLandmarker.create_from_options(
        options
    ) as landmarker:

        while True:
            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(
                frame, (WIDTH, HEIGHT)
            )

            now = time.monotonic()

            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = max(
                int((now - start_time) * 1000),
                last_timestamp + 1
            )

            last_timestamp = timestamp

            result = landmarker.detect_for_video(
                mp_image,
                timestamp
            )

            gesture = "NO HAND"
            fingertip = None
            hovered_item = None

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]

                gesture = recognize_gesture(hand)
                fingertip = landmark_point(hand, 8)

                if gesture == "DRAW":
                    selection_target = None
                    selection_done = False

                    if (
                        TOOLBAR_HEIGHT < fingertip[1]
                        < HEIGHT - STATUS_HEIGHT - 12
                    ):
                        if (
                            previous_mode == "DRAW"
                            and previous_point is not None
                        ):
                            draw_line(
                                previous_point,
                                fingertip
                            )
                        else:
                            draw_line(
                                fingertip,
                                fingertip
                            )

                        previous_point = fingertip
                    else:
                        previous_point = None

                elif gesture == "ERASE":
                    selection_target = None
                    selection_done = False

                    if (
                        TOOLBAR_HEIGHT < fingertip[1]
                        < HEIGHT - STATUS_HEIGHT - 12
                    ):
                        if (
                            previous_mode == "ERASE"
                            and previous_point is not None
                        ):
                            erase_line(
                                previous_point,
                                fingertip
                            )
                        else:
                            erase_line(
                                fingertip,
                                fingertip
                            )

                        previous_point = fingertip
                    else:
                        previous_point = None

                elif gesture == "SELECT":
                    previous_point = None

                    hovered_item = find_toolbar_item(
                        fingertip
                    )

                    if hovered_item is None:
                        selection_target = None
                        selection_done = False

                    else:
                        target = (
                            hovered_item["type"],
                            hovered_item["name"]
                        )

                        if target != selection_target:
                            selection_target = target
                            selection_started = now
                            selection_done = False

                        elif (
                            not selection_done
                            and now - selection_started
                            >= SELECTION_HOLD
                        ):
                            if hovered_item["type"] == "color":
                                selected_color = hovered_item["value"]
                            else:
                                brush_size = hovered_item["value"]

                            selection_done = True

                else:
                    previous_point = None
                    selection_target = None
                    selection_done = False

            else:
                previous_point = None
                selection_target = None
                selection_done = False

            previous_mode = gesture

            # Show drawing over webcam
            frame = composite_canvas(frame)

            draw_toolbar(frame, hovered_item)
            draw_status(frame, gesture)

            # Fingertip cursor
            if fingertip is not None:
                if gesture == "DRAW":
                    cursor_color = selected_color
                    radius = max(10, brush_size)

                elif gesture == "ERASE":
                    cursor_color = (70, 100, 255)
                    radius = eraser_size // 2

                elif gesture == "SELECT":
                    cursor_color = (0, 220, 255)
                    radius = 14

                else:
                    cursor_color = (255, 255, 255)
                    radius = 12

                cv2.circle(
                    frame,
                    fingertip,
                    radius,
                    cursor_color,
                    2,
                    cv2.LINE_AA
                )

            # Save/clear notification
            if (
                notification
                and now < notification_until
            ):
                rounded_rect(
                    frame,
                    (295, 155),
                    (665, 205),
                    (45, 45, 40),
                    15
                )

                text(
                    frame,
                    notification,
                    (315, 187),
                    0.58,
                    (130, 255, 170),
                    2
                )

            cv2.imshow(
                "Air Canvas Studio",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            elif key in (ord("c"), ord("C")):
                clear_canvas()
                previous_point = None
                show_notification("Canvas cleared!")

            elif key in (ord("s"), ord("S")):
                save_canvas()

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Air Canvas Studio closed.")
