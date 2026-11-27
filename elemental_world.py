"""Elemental World: webcam-controlled 2.5D floating island (no 3D engine).
Dependencies: opencv-python, mediapipe, numpy
Model: hand_landmarker.task next to this file.
"""
import math
import random
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

W, H = 900, 600
MODEL = Path(__file__).resolve().parent / 'hand_landmarker.task'
if not MODEL.exists():
    raise FileNotFoundError(f'Missing model: {MODEL}')

random.seed(14)
TREES = [(random.uniform(-0.84, 0.84), random.uniform(-0.82, 0.82), random.uniform(.75, 1.25)) for _ in range(28)]
FLOWERS = [(random.uniform(-.9, .9), random.uniform(-.9, .9)) for _ in range(45)]
SPARKS = []
angle = .15
zoom = 1.0
burn = 0.0  # 0 = green; 1 = destroyed
mode = 'LIVING'
prev_tip = None
prev_pinch = None
candidate = ''
candidate_at = 0.0
last_trigger = 0.0
last_time = time.monotonic()


def blend(a, b, t):
    return tuple(int(a[i] * (1-t) + b[i] * t) for i in range(3))


def put(frame, s, x, y, size=.58, color=(235, 241, 245), thick=1):
    cv2.putText(frame, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)


def poly(frame, pts, color):
    cv2.fillPoly(frame, [np.array(pts, dtype=np.int32)], color, lineType=cv2.LINE_AA)


def ellipse_point(x, y, cx, cy, sx, sy, a):
    # World plane rotates around vertical screen axis, giving 2.5D appearance.
    xx = x * math.cos(a) - y * math.sin(a)
    yy = x * math.sin(a) + y * math.cos(a)
    return int(cx + xx*sx), int(cy + yy*sy)


def project(x, y, cx, cy, radius, a):
    return ellipse_point(x, y, cx, cy, radius, radius*.39, a)


def draw_tree(frame, px, py, scale, health, depth):
    trunk_h = int((24 + depth*7) * scale)
    trunk_w = max(2, int(5 * scale))
    top = py - trunk_h
    cv2.line(frame, (px, py), (px, top), blend((67, 91, 119), (34, 40, 47), health), trunk_w, cv2.LINE_AA)
    if health > .84:
        cv2.line(frame, (px, top+8), (px-9, top-7), (60, 66, 70), 2, cv2.LINE_AA)
        return
    crown = max(1, int((17 + depth*3) * scale * (1-health*.6)))
    green = blend((55, 166, 78), (36, 65, 76), health)
    for ox, oy, factor in [(-.55, -.05, .65), (.55, -.05, .65), (0, -.5, .82)]:
        cv2.circle(frame, (px+int(ox*crown), top+int(oy*crown)), max(2,int(crown*factor)), green, -1, cv2.LINE_AA)
    cv2.circle(frame, (px-4, top-8), max(2,int(crown*.36)), blend((85, 211, 113), (39, 75, 90), health), -1, cv2.LINE_AA)


def draw_island(frame, a, z, damage, t):
    cx, cy = int(W * .76), 307
    radius = int(112*z)
    ry = int(radius*.39)
    # Soft shadow beneath the floating terrain
    shadow = frame.copy()
    cv2.ellipse(shadow, (cx, cy+95), (int(radius*.82), int(ry*.37)), 0, 0, 360, (8, 13, 23), -1, cv2.LINE_AA)
    cv2.addWeighted(shadow, .35, frame, .65, 0, frame)

    rim = []
    for i in range(64):
        theta = 2*math.pi*i/64
        rr = 1 + .04*math.sin(7*theta) + .03*math.sin(11*theta+1)
        rim.append((cx+int(radius*rr*math.cos(theta)), cy+int(ry*rr*math.sin(theta))))
    # Suspended rocky underside
    for i in range(64):
        p1, p2 = rim[i], rim[(i+1)%64]
        point = (cx+int((p1[0]+p2[0]-2*cx)*.20), cy+int(86*z + 8*math.sin(i*2.1)))
        poly(frame, [p1,p2,point], blend((54, 77, 87), (40, 42, 49), damage))
    poly(frame, rim, blend((56, 137, 74), (38, 47, 53), damage))
    cv2.polylines(frame, [np.array(rim, np.int32)], True, blend((96, 201, 131), (74, 83, 90), damage), 3, cv2.LINE_AA)

    # Inner grassy contours
    for scale in [.82, .59]:
        cv2.ellipse(frame, (cx, cy), (int(radius*scale), int(ry*scale)), 0, 0, 360,
                    blend((69, 154, 83), (47, 53, 56), damage), 1, cv2.LINE_AA)

    # Lake and waterfall, fade as terrain burns
    lake = project(.35, .08, cx, cy, radius, a)
    lake_col = blend((211, 165, 61), (65, 66, 70), damage)
    cv2.ellipse(frame, lake, (max(5,int(29*z)), max(3,int(12*z))), 0, 0, 360, lake_col, -1, cv2.LINE_AA)
    cv2.ellipse(frame, lake, (max(3,int(19*z)), max(2,int(7*z))), 0, 0, 360,
                blend((247, 215, 121), (85, 83, 81), damage), 2, cv2.LINE_AA)

    # Mountains, using triangles from 3D-ish projected locations
    mountains = [(-.48, -.32, 63), (-.2, -.42, 90), (.05, -.32, 69)]
    for mx, my, height in mountains:
        px,py = project(mx,my,cx,cy,radius,a)
        h = int(height*z*.72)
        poly(frame, [(px-int(26*z),py),(px,py-h),(px+int(28*z),py)], blend((102, 125, 111),(73, 67, 67),damage))
        poly(frame, [(px,py-h),(px+int(28*z),py),(px+int(5*z),py)], blend((66, 93, 94),(53, 48, 51),damage))
        poly(frame, [(px-int(7*z),py-int(h*.64)),(px,py-h),(px+int(9*z),py-int(h*.65))], blend((229,235,227),(104,105,104),damage))

    # Draw trees from farthest to nearest in projected plane
    sorted_trees = []
    for x,y,s in TREES:
        if x*x+y*y > .88: continue
        px,py = project(x,y,cx,cy,radius,a)
        sorted_trees.append((py,px,s))
    sorted_trees.sort()
    for py,px,s in sorted_trees:
        draw_tree(frame, px,py,s*z*.73,damage,py/max(H,1))

    if damage < .7:
        for x,y in FLOWERS:
            if x*x+y*y > .8: continue
            px,py = project(x,y,cx,cy,radius,a)
            col = blend((174, 145, 255), (65, 69, 70), min(1,damage*1.5))
            cv2.circle(frame,(px,py),max(1,int(2.4*z)),col,-1,cv2.LINE_AA)

    # Flames and ember particles
    if damage > .03 and mode == 'BURNING':
        for _ in range(5):
            x,y,s = random.choice(TREES)
            if x*x+y*y > .88: continue
            px,py = project(x,y,cx,cy,radius,a)
            SPARKS.append([float(px),float(py-20*z),random.uniform(-32,32),random.uniform(-125,-55),random.uniform(.45,1.1),random.choice([(20,125,255),(32,190,255),(70,226,255)])])
    for p in SPARKS[:]:
        p[0] += p[2] * min(.05,t)
        p[1] += p[3] * min(.05,t)
        p[4] -= min(.05,t)
        if p[4] <= 0:
            SPARKS.remove(p)
        else:
            cv2.circle(frame,(int(p[0]),int(p[1])),max(1,int(4*p[4]*z)),p[5],-1,cv2.LINE_AA)
    if len(SPARKS)>250: del SPARKS[:-250]


def hand_distance(hand,i,j):
    return math.hypot(hand[i].x-hand[j].x, hand[i].y-hand[j].y)


def detect_gesture(hand):
    ext = [hand_distance(hand,tip,0)>1.13*hand_distance(hand,pip,0) for tip,pip in [(8,6),(12,10),(16,14),(20,18)]]
    palm = max(.01,hand_distance(hand,5,17))
    pinch = hand_distance(hand,4,8)
    if sum(ext)==0: return 'FIST'
    if all(ext): return 'OPEN PALM'
    if ext == [True,False,False,False] and pinch < palm*.5: return 'PINCH'
    if ext == [True,False,False,False]: return 'ROTATE'
    return 'IDLE'


def glass_panel(frame, x1, y1, x2, y2, alpha=.82):
    """Draw crisp, rounded-looking dark cards without blurring the scene."""
    layer = frame[y1:y2, x1:x2].copy()
    base = np.full_like(layer, (28, 28, 35))
    frame[y1:y2, x1:x2] = cv2.addWeighted(layer, 1-alpha, base, alpha, 0)
    cv2.rectangle(frame, (x1,y1), (x2,y2), (76, 70, 69), 1, cv2.LINE_AA)


def panel(frame, gesture):
    # Compact header and footer leave the island unobstructed.
    glass_panel(frame, 18, 14, W-18, 78, .72)
    cv2.rectangle(frame, (18, 14), (23, 78), (215, 178, 96), -1)
    put(frame, 'ELEMENTAL WORLD', 39, 42, .72, (246, 244, 237), 2)
    put(frame, 'YOUR WORLD, YOUR MAGIC', 40, 63, .34, (161, 174, 187))

    status = ('BURNING' if mode == 'BURNING' else
              'RESTORING' if mode == 'RESTORING' else
              'DESTROYED' if burn > .95 else 'LIVING')
    status_color = (71, 157, 255) if status in ('BURNING', 'DESTROYED') else (134, 220, 145)
    put(frame, 'WORLD', 607, 38, .35, (162, 178, 187))
    put(frame, status, 665, 40, .54, status_color, 2)
    put(frame, f'HAND  {gesture}', 607, 63, .40, (231, 234, 235))

    # Small progress widget, away from the terrain.
    glass_panel(frame, W-214, 94, W-18, 146, .72)
    put(frame, 'DESTRUCTION', W-202, 113, .36, (193, 205, 210))
    cv2.rectangle(frame, (W-202, 123), (W-34, 131), (73, 74, 78), -1)
    if burn > 0:
        cv2.rectangle(frame, (W-202, 123), (W-202+int(168*burn), 131), (74, 151, 252), -1)
    put(frame, f'{int(burn*100)}%', W-66, 113, .34, (242, 242, 238))

    glass_panel(frame, 18, H-73, W-18, H-14, .72)
    put(frame, 'FIST', 35, H-47, .45, (121, 184, 255), 2)
    put(frame, 'BURN', 84, H-47, .40, (235, 236, 237))
    put(frame, 'PALM', 168, H-47, .45, (121, 221, 160), 2)
    put(frame, 'RESTORE', 222, H-47, .40, (235, 236, 237))
    put(frame, 'INDEX', 327, H-47, .45, (215, 190, 246), 2)
    put(frame, 'ROTATE', 386, H-47, .40, (235, 236, 237))
    put(frame, 'PINCH', 493, H-47, .45, (231, 207, 130), 2)
    put(frame, 'ZOOM', 554, H-47, .40, (235, 236, 237))
    put(frame, 'B  Burn     R  Restore     Q  Quit', 35, H-25, .36, (154, 174, 187))


options=mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1)

cap=cv2.VideoCapture(0,cv2.CAP_DSHOW)
if not cap.isOpened(): cap=cv2.VideoCapture(0)
if not cap.isOpened(): raise RuntimeError('Cannot open webcam. Close other camera apps and try again.')
cap.set(cv2.CAP_PROP_FRAME_WIDTH,W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,H)
cv2.namedWindow('Elemental World', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Elemental World', W, H)
start=time.monotonic()
last_stamp=-1

try:
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as tracker:
        while True:
            ok,frame=cap.read()
            if not ok: break
            frame=cv2.flip(cv2.resize(frame,(W,H)),1)
            now=time.monotonic()
            dt=min(.06,now-last_time)
            last_time=now
            # Dim camera but preserve its detail
            tint=np.full_like(frame,(25,28,34))
            frame=cv2.addWeighted(frame,.86,tint,.14,0)
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            stamp=max(last_stamp+1,int((now-start)*1000))
            last_stamp=stamp
            result=tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb)),stamp)
            gesture='NO HAND'
            if result.hand_landmarks:
                hand=result.hand_landmarks[0]
                gesture=detect_gesture(hand)
                if gesture!=candidate:
                    candidate=gesture
                    candidate_at=now
                elif now-candidate_at>.28 and now-last_trigger>.8:
                    if gesture=='FIST' and mode!='BURNING':
                        mode='BURNING';last_trigger=now
                    elif gesture=='OPEN PALM' and mode!='RESTORING':
                        mode='RESTORING';last_trigger=now
                if gesture=='ROTATE':
                    tip=hand[8].x
                    if prev_tip is not None and abs(tip-prev_tip)<.12:
                        angle += (tip-prev_tip)*5
                    prev_tip=tip
                    prev_pinch=None
                elif gesture=='PINCH':
                    # Pinch and move the hand vertically to zoom
                    pos=hand[8].y
                    if prev_pinch is not None and abs(pos-prev_pinch)<.12:
                        zoom=float(np.clip(zoom+(prev_pinch-pos)*1.8,.65,1.3))
                    prev_pinch=pos
                    prev_tip=None
                else:
                    prev_tip=None;prev_pinch=None
                px=int(hand[8].x*W);py=int(hand[8].y*H)
                cv2.circle(frame,(px,py),9,(235,242,255),2,cv2.LINE_AA)
            else:
                candidate='';prev_tip=None;prev_pinch=None
            if mode=='BURNING':
                burn=min(1.0,burn+dt*.28)
                if burn>=1: mode='DESTROYED'
            elif mode=='RESTORING':
                burn=max(0.0,burn-dt*.35)
                if burn<=0: mode='LIVING'
            draw_island(frame,angle,zoom,burn,dt)
            panel(frame,gesture)
            cv2.imshow('Elemental World',frame)
            key=cv2.waitKey(1)&255
            if key in (ord('q'),27): break
            if key==ord('b'): mode='BURNING'
            if key==ord('r'): mode='RESTORING'
finally:
    cap.release()
    cv2.destroyAllWindows()
