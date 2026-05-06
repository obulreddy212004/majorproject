import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import math

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

# =========================
# SETTINGS
# =========================
CAM_W = 640
CAM_H = 480
SMOOTHING = 4
MARGIN = 40

MOVE_SCALE_X = 1.0
MOVE_SCALE_Y = 1.0

CLICK_DIST = 28
RIGHT_CLICK_DIST = 32
DOUBLE_CLICK_DIST = 26
DRAG_DIST = 24

CLICK_GAP = 0.35
SCROLL_GAP = 0.12
SCROLL_STEP = 80

# =========================
# CAMERA
# =========================
# On many Windows systems CAP_DSHOW is smoother than CAP_MSMF
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Camera not opened")
    exit()

# =========================
# MEDIAPIPE
# =========================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,  # faster
    min_detection_confidence=0.65,
    min_tracking_confidence=0.65
)

# =========================
# SCREEN
# =========================
screen_w, screen_h = pyautogui.size()

prev_x, prev_y = 0, 0
last_click = 0
last_scroll = 0
dragging = False

tip_ids = [4, 8, 12, 16, 20]

# =========================
# HELPERS
# =========================
def fingers_up(lm_list):
    fingers = []

    # Thumb
    if lm_list[4][1] > lm_list[3][1]:
        fingers.append(1)
    else:
        fingers.append(0)

    # Index to pinky
    for i in range(1, 5):
        if lm_list[tip_ids[i]][2] < lm_list[tip_ids[i] - 2][2]:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers

def distance(p1, p2):
    return math.hypot(p1[1] - p2[1], p1[2] - p2[2])

def put_label(img, text, y, color):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

# =========================
# FPS
# =========================
p_time = time.time()

# =========================
# MAIN LOOP
# =========================
while True:
    success, frame = cap.read()
    if not success:
        print("Frame not read")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    lm_list = []

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]

        for idx, lm in enumerate(hand_landmarks.landmark):
            cx, cy = int(lm.x * w), int(lm.y * h)
            lm_list.append((idx, cx, cy))

        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            mp_draw.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2)
        )

    if lm_list:
        fingers = fingers_up(lm_list)

        thumb = lm_list[4]
        index = lm_list[8]
        middle = lm_list[12]
        ring = lm_list[16]

        x_index, y_index = index[1], index[2]
        x_middle, y_middle = middle[1], middle[2]

        d_thumb_index = distance(thumb, index)
        d_index_middle = distance(index, middle)
        d_thumb_middle = distance(thumb, middle)
        d_thumb_ring = distance(thumb, ring)

        put_label(frame, "HAND DETECTED", 35, (0, 255, 0))

        # 1) PAUSE : all fingers up
        if fingers == [1, 1, 1, 1, 1]:
            put_label(frame, "PAUSE", 75, (255, 255, 255))
            if dragging:
                pyautogui.mouseUp()
                dragging = False

        # 2) MOVE : only index or thumb+index
        elif fingers == [0, 1, 0, 0, 0] or fingers == [1, 1, 0, 0, 0]:
            map_x = np.interp(x_index, (MARGIN, w - MARGIN), (0, screen_w * MOVE_SCALE_X))
            map_y = np.interp(y_index, (MARGIN, h - MARGIN), (0, screen_h * MOVE_SCALE_Y))

            map_x = max(0, min(screen_w - 1, map_x))
            map_y = max(0, min(screen_h - 1, map_y))

            curr_x = prev_x + (map_x - prev_x) / SMOOTHING
            curr_y = prev_y + (map_y - prev_y) / SMOOTHING

            pyautogui.moveTo(curr_x, curr_y)

            prev_x, prev_y = curr_x, curr_y

            cv2.circle(frame, (x_index, y_index), 10, (255, 0, 255), cv2.FILLED)
            put_label(frame, "MOVE", 75, (255, 255, 0))

            if dragging:
                pyautogui.mouseUp()
                dragging = False

        # 3) LEFT CLICK : index + middle up and pinch them
        elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0:
            put_label(frame, "LEFT CLICK MODE", 75, (0, 255, 255))

            if d_index_middle < CLICK_DIST:
                now = time.time()
                if now - last_click > CLICK_GAP:
                    pyautogui.click()
                    last_click = now
                    put_label(frame, "LEFT CLICK", 115, (0, 0, 255))

            if dragging:
                pyautogui.mouseUp()
                dragging = False

        # 4) RIGHT CLICK : index + middle + ring up and thumb close to ring
        elif fingers == [0, 1, 1, 1, 0] or fingers == [1, 1, 1, 1, 0]:
            put_label(frame, "RIGHT CLICK MODE", 75, (255, 200, 0))

            if d_thumb_ring < RIGHT_CLICK_DIST:
                now = time.time()
                if now - last_click > CLICK_GAP:
                    pyautogui.rightClick()
                    last_click = now
                    put_label(frame, "RIGHT CLICK", 115, (255, 0, 0))

            if dragging:
                pyautogui.mouseUp()
                dragging = False

        # 5) DOUBLE CLICK : thumb close to middle
        elif fingers[2] == 1 and d_thumb_middle < DOUBLE_CLICK_DIST:
            put_label(frame, "DOUBLE CLICK MODE", 75, (0, 255, 255))

            now = time.time()
            if now - last_click > CLICK_GAP:
                pyautogui.doubleClick()
                last_click = now
                put_label(frame, "DOUBLE CLICK", 115, (0, 255, 255))

            if dragging:
                pyautogui.mouseUp()
                dragging = False

        # 6) DRAG : thumb pinch index while index up
        elif fingers[1] == 1 and d_thumb_index < DRAG_DIST:
            map_x = np.interp(x_index, (MARGIN, w - MARGIN), (0, screen_w))
            map_y = np.interp(y_index, (MARGIN, h - MARGIN), (0, screen_h))

            map_x = max(0, min(screen_w - 1, map_x))
            map_y = max(0, min(screen_h - 1, map_y))

            curr_x = prev_x + (map_x - prev_x) / SMOOTHING
            curr_y = prev_y + (map_y - prev_y) / SMOOTHING

            pyautogui.moveTo(curr_x, curr_y)

            if not dragging:
                pyautogui.mouseDown()
                dragging = True

            prev_x, prev_y = curr_x, curr_y
            put_label(frame, "DRAG", 75, (0, 255, 0))

        # 7) SCROLL : only middle finger up
        elif fingers == [0, 0, 1, 0, 0] or fingers == [1, 0, 1, 0, 0]:
            put_label(frame, "SCROLL MODE", 75, (255, 255, 0))

            now = time.time()
            if now - last_scroll > SCROLL_GAP:
                if y_middle < h // 2:
                    pyautogui.scroll(SCROLL_STEP)
                    put_label(frame, "SCROLL UP", 115, (0, 255, 255))
                else:
                    pyautogui.scroll(-SCROLL_STEP)
                    put_label(frame, "SCROLL DOWN", 115, (0, 255, 255))
                last_scroll = now

            if dragging:
                pyautogui.mouseUp()
                dragging = False

        else:
            if dragging:
                pyautogui.mouseUp()
                dragging = False

    else:
        put_label(frame, "NO HAND", 35, (0, 0, 255))
        if dragging:
            pyautogui.mouseUp()
            dragging = False

    # FPS
    c_time = time.time()
    fps = 1 / (c_time - p_time) if c_time != p_time else 0
    p_time = c_time
    cv2.putText(frame, f"FPS: {int(fps)}", (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Fast Gesture Mouse", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:   # ESC
        break

cap.release()
cv2.destroyAllWindows()