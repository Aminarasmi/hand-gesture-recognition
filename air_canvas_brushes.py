
import cv2
import mediapipe as mp
import numpy as np
import math
import time
import random

from pathlib import Path
from datetime import datetime

# ==========================================
# SMOOTH FINGER TRACKING
# ==========================================

SMOOTHING_FACTOR = 0.30

smooth_x = None
smooth_y = None

def smooth_finger_position(x, y):
    global smooth_x, smooth_y

    if smooth_x is None or smooth_y is None:
        smooth_x = float(x)
        smooth_y = float(y)
    else:
        smooth_x += SMOOTHING_FACTOR * (x - smooth_x)
        smooth_y += SMOOTHING_FACTOR * (y - smooth_y)

    return int(smooth_x), int(smooth_y)

# ==========================================
# SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"
SAVE_DIR = BASE_DIR / "drawings"
SAVE_DIR.mkdir(exist_ok=True)

WIDTH, HEIGHT = 960, 720
TOOLBAR_WIDTH = 190
TOOLBAR_HEIGHT = 0
STATUS_HEIGHT = 58

PALETTE = [
    ("PINK", (180, 110, 255)),
    ("PURPLE", (245, 145, 165)),
    ("BLUE", (255, 175, 80)),
    ("MINT", (175, 235, 110)),
    ("GOLD", (90, 205, 255)),
    ("RED", (90, 90, 255)),
    ("WHITE", (255, 255, 255)),
]

BRUSHES = ["PEN", "HEART", "STAR", "SPARKLE", "STICKER", "MAGIC GARDEN"]

STICKERS = ["HEART", "STAR", "FLOWER", "BUTTERFLY"]

selected_sticker = "HEART"
sticker_placed = False
BRUSH_SIZES = [4, 8, 14, 22]

primary_color = PALETTE[0][1]
secondary_color = PALETTE[1][1]
active_color_slot = "PRIMARY"

brush_type = "HEART"
brush_size = 14
eraser_size = 50

canvas = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
canvas_mask = np.zeros((HEIGHT, WIDTH), np.uint8)

previous_point = None
previous_mode = None

selection_target = None
selection_started = 0
selection_done = False
SELECTION_HOLD = 0.4

stamp_distance = 0.0
stamp_count = 0

notification = ""
notification_until = 0

# ==========================================
# MEDIAPIPE
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Missing model: {MODEL_PATH}"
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
    num_hands=2
)

# ==========================================
# UI HELPERS
# ==========================================

def rounded_rect(img, p1, p2, color, radius=12):
    x1, y1 = p1
    x2, y2 = p2

    radius = max(
        0,
        min(radius, (x2-x1)//2, (y2-y1)//2)
    )

    cv2.rectangle(
        img,
        (x1+radius, y1),
        (x2-radius, y2),
        color, -1
    )

    cv2.rectangle(
        img,
        (x1, y1+radius),
        (x2, y2-radius),
        color, -1
    )

    for cx, cy in [
        (x1+radius, y1+radius),
        (x2-radius, y1+radius),
        (x1+radius, y2-radius),
        (x2-radius, y2-radius)
    ]:
        cv2.circle(
            img, (cx, cy), radius,
            color, -1, cv2.LINE_AA
        )


def label(img, message, x, y,
          scale=0.5, color=(255,255,255),
          thickness=1):
    cv2.putText(
        img, message, (x,y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale, color, thickness,
        cv2.LINE_AA
    )


def notify(message):
    global notification, notification_until
    notification = message
    notification_until = time.monotonic() + 2.0


# ==========================================
# GESTURE DETECTION
# ==========================================

def finger_extended(hand, tip_id, pip_id):
    wrist = (hand[0].x, hand[0].y)
    tip = (hand[tip_id].x, hand[tip_id].y)
    pip = (hand[pip_id].x, hand[pip_id].y)

    return (
        math.dist(tip, wrist)
        > math.dist(pip, wrist) * 1.12
    )


def recognize_gesture(hand):
    index = finger_extended(hand, 8, 6)
    middle = finger_extended(hand, 12, 10)
    ring = finger_extended(hand, 16, 14)
    pinky = finger_extended(hand, 20, 18)

    if index and middle and ring and pinky:
        return "ERASE"

    if index and middle and not ring and not pinky:
        return "SELECT"

    if index and not middle and not ring and not pinky:
        return "DRAW"

    return "PAUSE"


def fingertip_position(hand):
    return (
        int(hand[8].x * WIDTH),
        int(hand[8].y * HEIGHT)
    )


# ==========================================
# STICKER MODE
# ==========================================

def sticker_ellipse(center, axes, angle, color):
    cv2.ellipse(
        canvas, center, axes, angle,
        0, 360, color, -1, cv2.LINE_AA
    )

    cv2.ellipse(
        canvas_mask, center, axes, angle,
        0, 360, 255, -1, cv2.LINE_AA
    )


def sticker_circle(center, radius, color):
    cv2.circle(
        canvas, center, radius,
        color, -1, cv2.LINE_AA
    )

    cv2.circle(
        canvas_mask, center, radius,
        255, -1, cv2.LINE_AA
    )


def place_sticker(x, y):
    size = max(16, int(brush_size * 2.2))

    if selected_sticker == "HEART":
        points = heart_points(x, y, size)

        cv2.fillPoly(
            canvas, [points],
            primary_color, cv2.LINE_AA
        )

        cv2.fillPoly(
            canvas_mask, [points],
            255, cv2.LINE_AA
        )

        # Small secondary-colored highlight
        sticker_circle(
            (x - size // 4, y - size // 4),
            max(3, size // 7),
            secondary_color
        )

    elif selected_sticker == "STAR":
        points = star_points(x, y, size)

        cv2.fillPoly(
            canvas, [points],
            primary_color, cv2.LINE_AA
        )

        cv2.fillPoly(
            canvas_mask, [points],
            255, cv2.LINE_AA
        )

        sticker_circle(
            (x, y),
            max(3, size // 4),
            secondary_color
        )

    elif selected_sticker == "FLOWER":
        # Five colorful petals
        for i in range(5):
            angle = 2 * math.pi * i / 5

            px = int(x + math.cos(angle) * size * 0.6)
            py = int(y + math.sin(angle) * size * 0.6)

            sticker_circle(
                (px, py),
                max(5, int(size * 0.43)),
                primary_color
            )

        sticker_circle(
            (x, y),
            max(5, int(size * 0.37)),
            secondary_color
        )

    elif selected_sticker == "BUTTERFLY":
        # Upper wings
        sticker_ellipse(
            (x - size // 2, y - size // 3),
            (max(5, size // 2), max(5, size // 3)),
            -35, primary_color
        )

        sticker_ellipse(
            (x + size // 2, y - size // 3),
            (max(5, size // 2), max(5, size // 3)),
            35, primary_color
        )

        # Lower wings
        sticker_ellipse(
            (x - size // 3, y + size // 3),
            (max(4, size // 3), max(4, size // 3)),
            30, secondary_color
        )

        sticker_ellipse(
            (x + size // 3, y + size // 3),
            (max(4, size // 3), max(4, size // 3)),
            -30, secondary_color
        )

        # Butterfly body
        sticker_ellipse(
            (x, y),
            (max(2, size // 9), max(5, size // 2)),
            0, (55, 45, 85)
        )

        # Antennae
        for direction in [-1, 1]:
            end = (
                x + direction * size // 3,
                y - size
            )

            cv2.line(
                canvas,
                (x, y - size // 3),
                end,
                secondary_color,
                2, cv2.LINE_AA
            )

            cv2.line(
                canvas_mask,
                (x, y - size // 3),
                end,
                255,
                2, cv2.LINE_AA
            )

# ==========================================
# BRUSH SHAPES
# ==========================================

def heart_points(x, y, size):
    points = []

    for i in range(50):
        t = 2 * math.pi * i / 50

        hx = 16 * math.sin(t)**3

        hy = -(
            13 * math.cos(t)
            - 5 * math.cos(2*t)
            - 2 * math.cos(3*t)
            - math.cos(4*t)
        )

        points.append([
            int(x + hx * size / 18),
            int(y + hy * size / 18)
        ])

    return np.array(points, np.int32)


def star_points(x, y, size):
    points = []

    for i in range(10):
        angle = -math.pi/2 + i*math.pi/5
        radius = size if i % 2 == 0 else size*0.45

        points.append([
            int(x + math.cos(angle)*radius),
            int(y + math.sin(angle)*radius)
        ])

    return np.array(points, np.int32)


def sparkle_points(x, y, size):
    return np.array([
        [x, y-size],
        [x+size//4, y-size//4],
        [x+size, y],
        [x+size//4, y+size//4],
        [x, y+size],
        [x-size//4, y+size//4],
        [x-size, y],
        [x-size//4, y-size//4]
    ], np.int32)


def stamp_shape(shape, x, y, size, color):
    if shape == "HEART":
        points = heart_points(x, y, size)
    elif shape == "STAR":
        points = star_points(x, y, size)
    else:
        points = sparkle_points(x, y, size)

    cv2.fillPoly(
        canvas, [points], color,
        cv2.LINE_AA
    )

    cv2.fillPoly(
        canvas_mask, [points], 255,
        cv2.LINE_AA
    )



# ==========================================
# MAGIC GARDEN: MIXED ANIMATED FLOWERS
# ==========================================

flower_blooms = []
FLOWER_STYLES = ["CHERRY", "DAISY", "SUNFLOWER", "ROSE", "VIOLET"]


def flower_ellipse(img, center, axes, rotation, color):
    cv2.ellipse(img, center, axes, rotation, 0, 360,
                color, -1, cv2.LINE_AA)


def paint_flower(img, x, y, size, style, rotation):
    """Draw a different cute flower with transparent-background-style shapes."""
    size = max(3, int(size))
    palette = {
        "CHERRY": ((190, 170, 255), (245, 220, 255), 5),
        "DAISY": ((255, 255, 255), (195, 225, 255), 9),
        "SUNFLOWER": ((35, 205, 255), (45, 125, 180), 11),
        "VIOLET": ((235, 130, 190), (245, 210, 255), 5),
    }
    if style == "ROSE":
        cv2.circle(img, (x, y), size, (155, 120, 245), -1, cv2.LINE_AA)
        for j in range(3):
            r = max(2, size - j * max(2, size // 4))
            cv2.ellipse(img, (x, y), (r, max(2, r // 2)),
                        rotation + j * 60, 20, 310,
                        (205, 165, 255) if j % 2 else (130, 95, 225),
                        max(2, size // 5), cv2.LINE_AA)
        return
    petal_color, center_color, count = palette[style]
    for i in range(count):
        theta = 2 * math.pi * i / count + math.radians(rotation)
        px = int(x + math.cos(theta) * size * 0.62)
        py = int(y + math.sin(theta) * size * 0.62)
        flower_ellipse(img, (px, py),
                       (max(2, int(size * .46)), max(2, int(size * .34))),
                       math.degrees(theta), petal_color)
    cv2.circle(img, (x, y), max(2, int(size * .32)),
               center_color, -1, cv2.LINE_AA)
    cv2.circle(img, (x - max(1, size // 8), y - max(1, size // 8)),
               max(1, size // 10), (255, 255, 255), -1, cv2.LINE_AA)


def add_garden_flower(x, y):
    # Mix five flower types automatically; scatter them around the finger.
    style = random.choice(FLOWER_STYLES)
    size = random.randint(8, 15) + brush_size // 3
    x += random.randint(-12, 12)
    y += random.randint(-12, 12)
    flower_blooms.append({
        "x": x, "y": y, "size": size, "style": style,
        "rotation": random.randrange(360), "start": time.monotonic()
    })
    # Limit active animations so the webcam remains responsive.
    if len(flower_blooms) > 80:
        finish_flower(flower_blooms.pop(0))


def finish_flower(f):
    paint_flower(canvas, f["x"], f["y"], f["size"],
                 f["style"], f["rotation"])
    # Matching mask: ensures flowers save, erase and burst correctly.
    # Grayscale mask must be white wherever any flower pixels exist.
    cv2.circle(canvas_mask, (f["x"], f["y"]),
               int(f["size"] * 1.4), 255, -1, cv2.LINE_AA)


def render_flower_blooms(frame, now):
    remaining = []
    for f in flower_blooms:
        progress = min(1.0, (now - f["start"]) / 0.25)
        if progress >= 1:
            finish_flower(f)
        else:
            # Ease-out animation: small buds grow into flowers.
            scale = 1 - (1 - progress) ** 3
            paint_flower(frame, f["x"], f["y"],
                         max(2, int(f["size"] * scale)),
                         f["style"], f["rotation"])
            remaining.append(f)
    flower_blooms[:] = remaining


def draw_stamp(x, y):
    global stamp_count

    # Alternate between primary and secondary
    color = (
        primary_color
        if stamp_count % 2 == 0
        else secondary_color
    )

    size = max(7, brush_size * 1.5)

    if brush_type == "MAGIC GARDEN":
        add_garden_flower(x, y)

    elif brush_type == "SPARKLE":
        # Scatter sparkles around the fingertip
        for _ in range(3):
            sx = x + random.randint(-18, 18)
            sy = y + random.randint(-18, 18)

            sparkle_color = random.choice([
                primary_color,
                secondary_color
            ])

            stamp_shape(
                "SPARKLE", sx, sy,
                random.randint(3, max(5, int(size))),
                sparkle_color
            )

    else:
        stamp_shape(
            brush_type,
            x, y,
            int(size),
            color
        )

        # Tiny secondary accent on large hearts
        if brush_type == "HEART" and size >= 15:
            accent = (
                secondary_color
                if stamp_count % 2 == 0
                else primary_color
            )

            cv2.circle(
                canvas,
                (int(x-size*0.22), int(y-size*0.25)),
                max(2, int(size*0.13)),
                accent, -1, cv2.LINE_AA
            )

    stamp_count += 1


def draw_stroke(start, end):
    global stamp_distance

    if brush_type == "PEN":
        # Two-tone pen: thick base and thin highlight
        cv2.line(
            canvas, start, end,
            primary_color,
            brush_size, cv2.LINE_AA
        )

        cv2.line(
            canvas, start, end,
            secondary_color,
            max(1, brush_size//3),
            cv2.LINE_AA
        )

        cv2.line(
            canvas_mask, start, end,
            255, brush_size,
            cv2.LINE_AA
        )
        return

    # Distance-based stamping keeps hearts and
    # stars evenly spaced at different hand speeds.
    spacing = max(14, brush_size * 1.4) if brush_type == "MAGIC GARDEN" else max(9, brush_size * 1.7)

    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)

    if length == 0:
        if stamp_count == 0:
            draw_stamp(*start)
        return

    travelled = 0.0

    while stamp_distance + (length-travelled) >= spacing:
        step = spacing - stamp_distance
        travelled += step

        t = min(1.0, travelled/length)

        x = int(start[0] + dx*t)
        y = int(start[1] + dy*t)

        draw_stamp(x, y)
        stamp_distance = 0.0

    stamp_distance += length-travelled


def erase_stroke(start, end):
    cv2.line(
        canvas, start, end,
        (0,0,0), eraser_size,
        cv2.LINE_AA
    )

    cv2.line(
        canvas_mask, start, end,
        0, eraser_size,
        cv2.LINE_AA
    )


def clear_canvas():
    global stamp_count, stamp_distance

    flower_blooms.clear()
    canvas[:] = 0
    canvas_mask[:] = 0
    stamp_count = 0
    stamp_distance = 0.0


def composite(background):
    alpha = (
        canvas_mask.astype(np.float32)/255.0
    )[:, :, None]

    return (
        canvas.astype(np.float32)*alpha
        + background.astype(np.float32)*(1-alpha)
    ).astype(np.uint8)


def save_canvas():
    white = np.full(
        (HEIGHT, WIDTH, 3),
        255, np.uint8
    )

    artwork = composite(white)

    filename = (
        "air_canvas_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        + ".png"
    )

    path = SAVE_DIR / filename

    if cv2.imwrite(str(path), artwork):
        notify("Artwork saved!")
        print("Saved:", path)
    else:
        notify("Save failed")


# ==========================================
# INTERACTIVE TOOLBAR
# ==========================================



def build_toolbar():
    items = []

    # Six brushes in left sidebar
    for i, name in enumerate(BRUSHES):
        y = 82 + i * 34

        items.append({
            "type": "brush",
            "value": name,
            "rect": (15, y, 175, y + 30)
        })

    # Primary and secondary colors
    items.append({
        "type": "slot",
        "value": "PRIMARY",
        "rect": (15, 300, 175, 337)
    })

    items.append({
        "type": "slot",
        "value": "SECONDARY",
        "rect": (15, 345, 175, 382)
    })

    # Color palette
    for i, (name, color) in enumerate(PALETTE):
        col = i % 4
        row = i // 4

        x = 15 + col * 43
        y = 423 + row * 43

        items.append({
            "type": "color",
            "value": color,
            "name": name,
            "rect": (x, y, x + 34, y + 34)
        })

    # Brush sizes
    for i, size in enumerate(BRUSH_SIZES):
        col = i % 2
        row = i // 2

        x = 15 + col * 85
        y = 555 + row * 43

        items.append({
            "type": "size",
            "value": size,
            "rect": (x, y, x + 75, y + 35)
        })

    # Sticker selection panel
    for i, name in enumerate(STICKERS):
        x = 230 + i * 170

        items.append({
            "type": "sticker",
            "value": name,
            "rect": (x, 25, x + 155, 65)
        })

    return items


TOOLBAR_ITEMS = build_toolbar()



def find_item(point):
    x, y = point

    for item in TOOLBAR_ITEMS:
        # Sticker choices are only available
        # when Sticker Mode is selected.
        if (
            item["type"] == "sticker"
            and brush_type != "STICKER"
        ):
            continue

        x1, y1, x2, y2 = item["rect"]

        if x1 <= x <= x2 and y1 <= y <= y2:
            return item

    return None




def select_item(item):
    global primary_color, secondary_color
    global active_color_slot
    global brush_type, brush_size
    global stamp_distance, stamp_count
    global selected_sticker, sticker_placed

    kind = item["type"]
    value = item["value"]

    if kind == "brush":
        brush_type = value
        stamp_distance = 0
        stamp_count = 0
        sticker_placed = False

        notify(f"{value.title()} selected")

    elif kind == "sticker":
        selected_sticker = value
        sticker_placed = False

        notify(f"{value.title()} sticker selected")

    elif kind == "slot":
        active_color_slot = value
        notify(f"Editing {value.lower()} color")

    elif kind == "color":
        if active_color_slot == "PRIMARY":
            primary_color = value
        else:
            secondary_color = value

        notify(f"{active_color_slot.title()} color updated")

    elif kind == "size":
        brush_size = value
        notify(f"Brush size: {value}")


# ==========================================
# POLISHED UI HELPERS
# ==========================================

UI_BG = (38, 32, 45)
UI_CARD = (60, 48, 67)
UI_CARD_HOVER = (82, 65, 91)
UI_ACCENT = (225, 155, 245)
UI_TEXT = (250, 245, 255)
UI_MUTED = (195, 175, 205)


def glass_panel(frame, x1, y1, x2, y2, color, alpha=0.88):
    overlay = frame.copy()

    rounded_rect(
        overlay,
        (x1, y1),
        (x2, y2),
        color,
        16
    )

    cv2.addWeighted(
        overlay,
        alpha,
        frame,
        1 - alpha,
        0,
        frame
    )


def draw_centered_text(
    frame, message, x1, y1, x2, y2,
    scale=0.5, color=UI_TEXT, thickness=1
):
    (tw, th), baseline = cv2.getTextSize(
        message,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        thickness
    )

    tx = x1 + (x2 - x1 - tw) // 2
    ty = y1 + (y2 - y1 + th) // 2

    label(
        frame,
        message,
        tx,
        ty,
        scale,
        color,
        thickness
    )


def draw_section_title(frame, title, y):
    label(
        frame,
        title,
        19,
        y,
        0.40,
        UI_MUTED,
        1
    )

    cv2.line(
        frame,
        (18, y + 8),
        (172, y + 8),
        (85, 68, 95),
        1,
        cv2.LINE_AA
    )


def draw_toolbar(frame, hovered):
    # Translucent left sidebar
    glass_panel(
        frame,
        5, 5,
        TOOLBAR_WIDTH - 5,
        HEIGHT - 5,
        UI_BG,
        0.94
    )

    # Studio heading
    label(
        frame,
        "AIR CANVAS",
        18, 34,
        0.67,
        UI_TEXT,
        2
    )

    label(
        frame,
        "CREATIVE STUDIO",
        19, 54,
        0.35,
        UI_ACCENT
    )

    draw_section_title(frame, "BRUSH COLLECTION", 76)
    draw_section_title(frame, "COLOR PAIR", 291)
    draw_section_title(frame, "COLOR PALETTE", 415)
    draw_section_title(frame, "BRUSH THICKNESS", 545)

    # Sticker selector panel
    if brush_type == "STICKER":
        glass_panel(
            frame,
            205, 5,
            925, 80,
            UI_BG,
            0.94
        )

        label(
            frame,
            "STICKER COLLECTION",
            225, 18,
            0.35,
            UI_ACCENT
        )

    for item in TOOLBAR_ITEMS:
        kind = item["type"]
        value = item["value"]

        if kind == "sticker" and brush_type != "STICKER":
            continue

        x1, y1, x2, y2 = item["rect"]

        # Determine selected state
        if kind == "brush":
            active = brush_type == value
            title = value

        elif kind == "slot":
            active = active_color_slot == value
            title = value

        elif kind == "color":
            active = (
                primary_color == value
                if active_color_slot == "PRIMARY"
                else secondary_color == value
            )
            title = ""

        elif kind == "sticker":
            active = selected_sticker == value
            title = value

        else:
            active = brush_size == value
            title = f"{value} px"

        is_hovered = hovered is item

        # Button background
        if active:
            fill = (105, 65, 115)
        elif is_hovered:
            fill = UI_CARD_HOVER
        else:
            fill = UI_CARD

        rounded_rect(
            frame,
            (x1, y1),
            (x2, y2),
            fill,
            10
        )

        # Render button content
        if kind == "color":
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            cv2.circle(
                frame,
                (cx, cy),
                12,
                value,
                -1,
                cv2.LINE_AA
            )

            if active:
                cv2.circle(
                    frame,
                    (cx, cy),
                    15,
                    UI_TEXT,
                    2,
                    cv2.LINE_AA
                )

        elif kind == "slot":
            slot_color = (
                primary_color
                if value == "PRIMARY"
                else secondary_color
            )

            cv2.circle(
                frame,
                (x1 + 18, (y1 + y2) // 2),
                10,
                slot_color,
                -1,
                cv2.LINE_AA
            )

            label(
                frame,
                title,
                x1 + 36,
                y1 + 24,
                0.43,
                UI_TEXT
            )

        else:
            draw_centered_text(
                frame,
                title,
                x1, y1, x2, y2,
                0.46,
                UI_TEXT,
                1
            )

        # Selected / hovered outline
        if active or is_hovered:
            border_color = (
                UI_ACCENT
                if active
                else UI_TEXT
            )

            cv2.rectangle(
                frame,
                (x1 - 2, y1 - 2),
                (x2 + 2, y2 + 2),
                border_color,
                2,
                cv2.LINE_AA
            )

    # Bottom sidebar instructions
    label(
        frame,
        "PEACE  : SELECT",
        18, 668,
        0.36,
        UI_MUTED
    )

    label(
        frame,
        "FIST   : PAUSE",
        18, 688,
        0.36,
        UI_MUTED
    )


def draw_status(frame, gesture):
    y = HEIGHT - STATUS_HEIGHT - 8
    left = TOOLBAR_WIDTH + 8

    glass_panel(
        frame,
        left, y,
        WIDTH - 10,
        HEIGHT - 8,
        UI_BG,
        0.90
    )

    mode_colors = {
        "DRAW": (110, 230, 130),
        "SELECT": (80, 215, 255),
        "ERASE": (100, 100, 255),
        "PAUSE": (175, 175, 175),
        "NO HAND": (130, 130, 130),
        "MAGIC BURST": (255, 180, 255)
    }

    cv2.circle(
        frame,
        (left + 22, y + 28),
        7,
        mode_colors.get(
            gesture, UI_TEXT
        ),
        -1,
        cv2.LINE_AA
    )

    label(
        frame,
        gesture,
        left + 40,
        y + 34,
        0.57,
        UI_TEXT,
        2
    )

    label(
        frame,
        f"{brush_type}  |  {brush_size}px",
        left + 175,
        y + 34,
        0.47,
        UI_MUTED
    )

    cv2.circle(
        frame,
        (left + 360, y + 28),
        10,
        primary_color,
        -1,
        cv2.LINE_AA
    )

    cv2.circle(
        frame,
        (left + 387, y + 28),
        10,
        secondary_color,
        -1,
        cv2.LINE_AA
    )

    label(
        frame,
        "C: CLEAR   S: SAVE   Q: QUIT",
        left + 415,
        y + 34,
        0.39,
        UI_MUTED
    )

# ==========================================
# MAGIC BURST PARTICLES
# ==========================================

burst_particles = []
burst_hold_start = None
burst_armed = True
BURST_HOLD_SECONDS = 0.35


def is_open_palm(hand):
    return all(finger_extended(hand, tip, pip)
               for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)])


def start_magic_burst():
    """Turn painted pixels into outward-flying, fading particles."""
    global burst_particles
    for flower in flower_blooms:
        finish_flower(flower)
    flower_blooms.clear()
    ys, xs = np.where(canvas_mask > 80)
    if len(xs) == 0:
        notify("Draw something first!")
        return

    rng = np.random.default_rng()
    count = min(650, len(xs))
    selected = rng.choice(len(xs), size=count, replace=False)
    center_x = float(np.mean(xs))
    center_y = float(np.mean(ys))
    burst_particles = []

    for idx in selected:
        x, y = float(xs[idx]), float(ys[idx])
        angle = math.atan2(y - center_y, x - center_x)
        angle += float(rng.normal(0, 0.55))
        speed = float(rng.uniform(90, 340))
        color = tuple(int(v) for v in canvas[int(y), int(x)])
        burst_particles.append({
            "x": x, "y": y,
            "vx": math.cos(angle) * speed,
            "vy": math.sin(angle) * speed - 65,
            "color": color,
            "life": float(rng.uniform(0.65, 1.25)),
            "max_life": 1.25,
            "radius": int(rng.integers(2, 5)),
        })

    clear_canvas()
    notify("MAGIC BURST!")


def render_magic_burst(frame, dt):
    global burst_particles
    if not burst_particles:
        return
    overlay = frame.copy()
    remaining = []
    for particle in burst_particles:
        particle["life"] -= dt
        if particle["life"] <= 0:
            continue
        particle["x"] += particle["vx"] * dt
        particle["y"] += particle["vy"] * dt
        particle["vy"] += 120 * dt
        particle["vx"] *= max(0.0, 1 - 0.6 * dt)
        x, y = int(particle["x"]), int(particle["y"])
        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            fade = min(1.0, particle["life"] / 0.6)
            color = tuple(int(c * fade) for c in particle["color"])
            cv2.circle(overlay, (x, y), particle["radius"], color, -1, cv2.LINE_AA)
        remaining.append(particle)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, dst=frame)
    burst_particles = remaining


# ==========================================
# CAMERA SETUP
# ==========================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Webcam unavailable")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

start_time = time.monotonic()
last_frame_time = start_time
last_timestamp = -1

print("Air Canvas Two-Tone Studio started!")
# ==========================================
# FULLSCREEN WINDOW SETTINGS
# ==========================================

WINDOW_NAME = "Air Canvas - Two-Tone Studio"

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

cv2.setWindowProperty(
    WINDOW_NAME,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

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

            frame = cv2.flip(frame,1)
            frame = cv2.resize(
                frame,(WIDTH,HEIGHT)
            )

            now = time.monotonic()
            dt = min(0.05, max(0.0, now - last_frame_time))
            last_frame_time = now

            rgb = cv2.cvtColor(
                frame,cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = max(
                int((now-start_time)*1000),
                last_timestamp+1
            )
            last_timestamp = timestamp

            result = landmarker.detect_for_video(
                mp_image,timestamp
            )

            gesture = "NO HAND"
            fingertip = None
            hovered = None

            # Require BOTH open palms briefly; only one burst per opening.
            both_palms = (
                len(result.hand_landmarks) >= 2
                and all(is_open_palm(h) for h in result.hand_landmarks[:2])
            )
            if both_palms:
                if burst_hold_start is None:
                    burst_hold_start = now
                elif burst_armed and now - burst_hold_start >= BURST_HOLD_SECONDS:
                    start_magic_burst()
                    burst_armed = False
            else:
                burst_hold_start = None
                burst_armed = True

            if result.hand_landmarks and not both_palms:
                hand = result.hand_landmarks[0]

                gesture = recognize_gesture(hand)
                fingertip = fingertip_position(hand)
                if gesture == "DRAW":
                    fingertip = smooth_finger_position(*fingertip)
                else:
                    smooth_x = None
                    smooth_y = None

                inside_canvas = (
                    TOOLBAR_WIDTH < fingertip[0] < WIDTH
                    and 0 < fingertip[1] < HEIGHT - STATUS_HEIGHT - 12
                )

                # Don't place stickers or draw
                # over the sticker selector.
                if (
                    brush_type == "STICKER"
                    and 205 <= fingertip[0] <= 925
                    and 5 <= fingertip[1] <= 80
                ):
                    inside_canvas = False
                
                if gesture == "DRAW":
                    selection_target = None
                    selection_done = False

                    if brush_type == "STICKER":
                        # One sticker per drawing gesture
                        if inside_canvas and not sticker_placed:
                            place_sticker(*fingertip)
                            sticker_placed = True
                            notify(
                                f"{selected_sticker.title()} placed!"
                            )

                        previous_point = None

                    elif inside_canvas:
                        if (
                            previous_mode == "DRAW"
                            and previous_point is not None
                        ):
                            draw_stroke(
                                previous_point,
                                fingertip
                            )
                        else:
                            stamp_distance = 0.0
                            stamp_count = 0

                            if brush_type == "PEN":
                                draw_stroke(
                                    fingertip,
                                    fingertip
                                )
                            else:
                                draw_stamp(*fingertip)

                        previous_point = fingertip

                    else:
                        previous_point = None

    

                elif gesture == "ERASE":
                    selection_target = None
                    selection_done = False
                    stamp_distance = 0.0

                    if inside_canvas:
                        if (
                            previous_mode == "ERASE"
                            and previous_point is not None
                        ):
                            erase_stroke(
                                previous_point,
                                fingertip
                            )
                        else:
                            erase_stroke(
                                fingertip,fingertip
                            )

                        previous_point = fingertip
                    else:
                        previous_point = None

                elif gesture == "SELECT":
                    previous_point = None
                    stamp_distance = 0.0

                    hovered = find_item(fingertip)

                    if hovered is None:
                        selection_target = None
                        selection_done = False
                    else:
                        target = (
                            hovered["type"],
                            str(hovered["value"])
                        )

                        if target != selection_target:
                            selection_target = target
                            selection_started = now
                            selection_done = False

                        elif (
                            not selection_done
                            and now-selection_started
                            >= SELECTION_HOLD
                        ):
                            select_item(hovered)
                            selection_done = True

                else:
                    previous_point = None
                    selection_target = None
                    selection_done = False
                    stamp_distance = 0.0

            else:
                if both_palms:
                    gesture = "MAGIC BURST"
                smooth_x = None
                smooth_y = None
                previous_point = None
                selection_target = None
                selection_done = False
                stamp_distance = 0.0
             # Allow another sticker after releasing
            # the drawing gesture.
            if gesture != "DRAW":
                sticker_placed = False
            previous_mode = gesture

            # Composite drawing with live webcam
            frame = composite(frame)
            render_flower_blooms(frame, now)
            render_magic_burst(frame, dt)

            draw_toolbar(frame, hovered)
            draw_status(frame, gesture)

            # Fingertip cursor
            if fingertip is not None:
                if gesture == "DRAW":
                    color = primary_color
                    radius = max(10,brush_size)
                elif gesture == "ERASE":
                    color = (100,100,255)
                    radius = eraser_size//2
                elif gesture == "SELECT":
                    color = (80,220,255)
                    radius = 14
                else:
                    color = (255,255,255)
                    radius = 12

                cv2.circle(
                    frame,fingertip,radius,
                    color,2,cv2.LINE_AA
                )

            
            if notification and now < notification_until:
                glass_panel(
                    frame,
                    305, 215,
                    655, 265,
                    UI_BG,
                    0.94
                )

                draw_centered_text(
                    frame,
                    notification,
                    305, 215,
                    655, 265,
                    0.55,
                    (170, 255, 210),
                    2
                )

            cv2.imshow(WINDOW_NAME, frame)
                       
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"),ord("Q"),27):
                break

            elif key in (ord("c"),ord("C")):
                clear_canvas()
                previous_point = None
                notify("Canvas cleared!")

            elif key in (ord("s"),ord("S")):
                save_canvas()

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Air Canvas closed.")
