import cv2
import mediapipe as mp
import pyautogui
import math
import numpy as np
import time    # understood the imports

pyautogui.FAILSAFE = True   # what? built-in safety mechanism called failsafe. why? automation scripts can sometimes go out of control and lock up system (take over mouse). this ensures you have control. how? if cursor moves to any corner of screen, failsafeexception is raised to stop script. 

# INITIALIZATION
screen_w, screen_h = pyautogui.size() # get screen resolution (width and height).  
cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands # imports mediapipe's pre-built hand detection solution, identifies 21 3d landmarks per hand. 
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) # creates hand-tracker instance. the min_detection_confidence=0.7 sets 70% confidence to track hands across frames without re-detection.

mp_draw = mp.solutions.drawing_utils # loads utilies for drawing detected hand landmarks and connetions.

# =============================
# PARAMETERS
# =============================
frame_margin = 100

# Cursor Kalman parameters
kalman_x = cv2.KalmanFilter(4, 2)
kalman_x.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
kalman_x.transitionMatrix = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], np.float32)
kalman_x.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03

# Scroll smoothing
scroll_k = 15
scroll_deadzone = 0.002
scroll_scale_base = 2000

# Speed-based dynamic responsiveness
k_base = 12
speed_gain = 0.02

# Gesture thresholds
pinch_ratio_threshold = 0.25

# =============================
# STATE VARIABLES
# =============================
prev_time = time.time()
prev_mapped_x, prev_mapped_y = 0, 0
filtered_scroll_velocity = 0
prev_middle_y = None
clicking = False
dragging = False
gesture_state = "IDLE"
speed = 0

# For visual cursor
filtered_x, filtered_y = 0, 0

# =============================
# MAIN LOOP
# =============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    current_time = time.time()
    dt = current_time - prev_time
    prev_time = current_time

    # Initialize per-frame variables
    cursor_color = (0, 0, 255)  # default red

    # Draw control region
    cv2.rectangle(frame, (frame_margin, frame_margin),
                  (w - frame_margin, h - frame_margin), (255, 0, 255), 2)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # =============================
        # LANDMARKS
        # =============================
        index_tip = hand_landmarks.landmark[8]
        middle_tip = hand_landmarks.landmark[12]
        thumb_tip = hand_landmarks.landmark[4]
        wrist = hand_landmarks.landmark[0]
        middle_mcp = hand_landmarks.landmark[9]

        # Finger state detection
        index_up = index_tip.y < hand_landmarks.landmark[6].y
        middle_up = middle_tip.y < hand_landmarks.landmark[10].y

        # Determine gesture state
        if index_up and middle_up:
            gesture_state = "SCROLL"
        else:
            gesture_state = "CURSOR"

        # ===============================
        # SCROLL MODE
        # ===============================
        if gesture_state == "SCROLL":
            current_middle_y = middle_tip.y
            if prev_middle_y is not None:
                velocity = prev_middle_y - current_middle_y
                if abs(velocity) < scroll_deadzone:
                    velocity = 0
                alpha_scroll = 1 - math.exp(-scroll_k * dt)
                filtered_scroll_velocity += alpha_scroll * (velocity - filtered_scroll_velocity)
                scroll_speed = abs(filtered_scroll_velocity)
                scroll_scale = scroll_scale_base + scroll_speed * 1000
                scroll_amount = int(filtered_scroll_velocity * scroll_scale)
                if scroll_amount != 0:
                    pyautogui.scroll(scroll_amount)
            prev_middle_y = current_middle_y
        else:
            prev_middle_y = None
            filtered_scroll_velocity *= 0.8

            # ===============================
            # CURSOR MODE
            # ===============================
            ix = int(index_tip.x * w)
            iy = int(index_tip.y * h)
            mapped_x = np.interp(ix, (frame_margin, w - frame_margin), (0, screen_w))
            mapped_y = np.interp(iy, (frame_margin, h - frame_margin), (0, screen_h))
            mapped_x = np.clip(mapped_x, 0, screen_w)
            mapped_y = np.clip(mapped_y, 0, screen_h)

            speed = math.hypot(mapped_x - prev_mapped_x, mapped_y - prev_mapped_y)
            prev_mapped_x, prev_mapped_y = mapped_x, mapped_y

            k = k_base + speed * speed_gain
            alpha = 1 - math.exp(-k * dt)

            # Kalman filter
            kalman_prediction = kalman_x.predict()
            measured = np.array([[np.float32(mapped_x)], [np.float32(mapped_y)]])
            kalman_x.correct(measured)
            filtered_x, filtered_y = kalman_x.statePost[0][0], kalman_x.statePost[1][0]

            pyautogui.moveTo(filtered_x, filtered_y)


            ix = int(index_tip.x * w)
            iy = int(index_tip.y * h)
            tx = int(thumb_tip.x * w)
            ty = int(thumb_tip.y * h)

            hand_size = math.hypot((wrist.x - middle_mcp.x) * w, (wrist.y - middle_mcp.y) * h)
            pinch_distance = math.hypot(tx - ix, ty - iy)
            pinch_ratio = pinch_distance / hand_size



        # ===============================
# PINCH CLICK + DRAG WITH FULL PALM STOP
# ===============================
# full palm detection
            thumb_up = thumb_tip.y < hand_landmarks.landmark[3].y
            index_up = index_tip.y < hand_landmarks.landmark[6].y
            middle_up = middle_tip.y < hand_landmarks.landmark[10].y
            ring_up = hand_landmarks.landmark[16].y < hand_landmarks.landmark[13].y
            pinky_up = hand_landmarks.landmark[20].y < hand_landmarks.landmark[17].y
            full_palm = thumb_up and index_up and middle_up and ring_up and pinky_up

# Click + drag logic
            if pinch_ratio < pinch_ratio_threshold and not full_palm:
                if not clicking:
                    pyautogui.click()       # first click
                    clicking = True
                    dragging = False        # not dragging yet
                else:
        # pinch still held → start drag
                    if not dragging:
                        pyautogui.mouseDown()
                        dragging = True
            else:
    # either pinch released or full palm → stop drag
                if dragging:
                    pyautogui.mouseUp()
                    dragging = False
                clicking = False


        # ===============================
        # VISUAL CURSOR
        # ===============================
        vis_x = int((filtered_x / screen_w) * w)
        vis_y = int((filtered_y / screen_h) * h)
        cv2.circle(frame, (vis_x, vis_y), 15, cursor_color, -1)

        

    else:
        gesture_state = "IDLE"
        prev_middle_y = None

    cv2.imshow("Gesture Mouse Mark II+ Premium", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()




 









