import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import math

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

# =========================================
# SETTINGS
# =========================================
CAM_WIDTH = 1280
CAM_HEIGHT = 720
SMOOTHENING = 5
FRAME_REDUCTION = 10

MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.7
MAX_HANDS = 1

LEFT_CLICK_DISTANCE = 30
RIGHT_CLICK_DISTANCE = 35
DOUBLE_CLICK_DISTANCE = 28
DRAG_DISTANCE = 25

CLICK_COOLDOWN = 0.35
SCROLL_COOLDOWN = 0.12

SCROLL_AMOUNT = 80

# =========================================
# CAMERA SETUP
# =========================================
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

if not cap.isOpened():
    print("Error: Camera not opened")
    exit()

# =========================================
# MEDIAPIPE SETUP
# =========================================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=MAX_HANDS,
    model_complexity=1,
    min_detection_confidence=MIN_DETECTION_CONFIDENCE,
    min_tracking_confidence=MIN_TRACKING_CONFIDENCE
)

# =========================================
# SCREEN SIZE
# =========================================
screen_w, screen_h = pyautogui.size()

# =========================================
# VARIABLES
# =========================================