import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

pyautogui.FAILSAFE = False

# ----------------------------
# Settings
# ----------------------------
smoothening = 8
click_delay = 0.4
scroll_delay = 0.2

left_click_threshold = 35
double_click_threshold = 35
drag_threshold = 30

# Small margin so edge tracking is better
margin = 20

# ----------------------------
# Camera
# ----------------------------
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

if not cap.isOpened():
    print("Camera could not open")
    exit()

# ----------------------------
# MediaPipe
# ----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ----------------------------
# Screen size
# ----------------------------
screen_w, screen_h = pyautogui.size()

prev_x, prev_y = 0, 0
tip_ids = [4, 8, 12, 16, 20]

last_click_time = 0
last_scroll_time = 0
dragging = False

# ----------------------------
# Finger state
# ----------------------------
def fingers_up(lm_list):
    fingers = []

    # Thumb
    if lm_list[4][1] > lm_list[3][1]:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    for i in range(1, 5):
        if lm_list[tip_ids[i]][2] < lm_list[tip_ids[i] - 2][2]:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers

# ----------------------------
# Main loop
# ----------------------------
while True:
    success, img = cap.read()
    if not success or img is None:
        print("Could not read frame")
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    lm_list = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            for idx, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((idx, cx, cy))

            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_draw.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2)
            )

    if lm_list:
        cv2.putText(img, "HAND DETECTED", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        fingers = fingers_up(lm_list)

        x_thumb, y_thumb = lm_list[4][1], lm_list[4][2]
        x_index, y_index = lm_list[8][1], lm_list[8][2]
        x_middle, y_middle = lm_list[12][1], lm_list[12][2]

        distance_thumb_index = np.hypot(x_thumb - x_index, y_thumb - y_index)
        distance_index_middle = np.hypot(x_middle - x_index, y_middle - y_index)
        distance_thumb_middle = np.hypot(x_thumb - x_middle, y_thumb - y_middle)

        # Pause
        if fingers == [1, 1, 1, 1, 1]:
            cv2.putText(img, "PAUSE", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            if dragging:
                pyautogui.mouseUp()
                dragging = False

        # Move cursor
        elif fingers == [0, 1, 0, 0, 0] or fingers == [1, 1, 0, 0, 0]:
            # map almost full frame to whole screen
            screen_x = np.interp(x_index, (margin, w - margin), (0, screen_w))
            screen_y = np.interp(y_index, (margin, h - margin), (0, screen_h))

            screen_x = max(0, min(screen_w, screen_x))
            screen_y = max(0, min(screen_h, screen_y))

            curr_x = prev_x + (screen_x - prev_x) / smoothening
            curr_y = prev_y + (screen_y - prev_y) / smoothening

            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y

            cv2.circle(img, (x_index, y_index), 10, (255, 0, 255), cv2.FILLED)
            cv2.putText(img, "MOVE", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            if dragging:
                pyautogui.mouseUp()
                dragging = False

        # Left click
        elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0:
            cv2.putText(img, "CLICK MODE", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            if distance_index_middle < left_click_threshold:
                current_time = time.time()
                if current_time - last_click_time > click_delay:
                    pyautogui.click()
                    last_click_time = current_time
                    cv2.putText(img, "LEFT CLICK", (10, 115),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            if dragging:
                pyautogui.mouseUp()
                dragging = False

        # Right click
        elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1 and fingers[4] == 0:
            current_time = time.time()
            if current_time - last_click_time > click_delay:
                pyautogui.rightClick()
                last_click_time = current_time
                cv2.putText(img, "RIGHT CLICK", (10, 115),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            if dragging:
                pyautogui.mouseUp()
                dragging = False

        # Double click
        elif distance_thumb_middle < double_click_threshold and fingers[2] == 1:
            current_time = time.time()
            if current_time - last_click_time > click_delay:
                pyautogui.doubleClick()
                last_click_time = current_time
                cv2.putText(img, "DOUBLE CLICK", (10, 115),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            if dragging:
                pyautogui.mouseUp()
                dragging = False

        # Scroll
        elif fingers == [0, 0, 1, 0, 0] or fingers == [1, 0, 1, 0, 0]:
            current_time = time.time()
            if current_time - last_scroll_time > scroll_delay:
                if y_middle < h // 2:
                    pyautogui.scroll(60)
                    cv2.putText(img, "SCROLL UP", (10, 115),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                else:
                    pyautogui.scroll(-60)
                    cv2.putText(img, "SCROLL DOWN", (10, 115),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                last_scroll_time = current_time

            if dragging:
                pyautogui.mouseUp()
                dragging = False

        # Drag
        elif distance_thumb_index < drag_threshold and fingers[1] == 1:
            screen_x = np.interp(x_index, (margin, w - margin), (0, screen_w))
            screen_y = np.interp(y_index, (margin, h - margin), (0, screen_h))

            screen_x = max(0, min(screen_w, screen_x))
            screen_y = max(0, min(screen_h, screen_y))

            curr_x = prev_x + (screen_x - prev_x) / smoothening
            curr_y = prev_y + (screen_y - prev_y) / smoothening

            pyautogui.moveTo(curr_x, curr_y)

            if not dragging:
                pyautogui.mouseDown()
                dragging = True

            prev_x, prev_y = curr_x, curr_y

            cv2.putText(img, "DRAG", (10, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        else:
            if dragging:
                pyautogui.mouseUp()
                dragging = False

    else:
        cv2.putText(img, "NO HAND", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        if dragging:
            pyautogui.mouseUp()
            dragging = False

    cv2.imshow("Virtual Mouse", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()