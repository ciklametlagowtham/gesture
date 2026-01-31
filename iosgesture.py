import cv2
import mediapipe as mp
import pyautogui
import math
import time

# ✅ Disable PyAutoGUI fail-safe to avoid crash when cursor reaches corner
pyautogui.FAILSAFE = False

# Screen size for pointer control
screen_width, screen_height = pyautogui.size()

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Webcam setup
cap = cv2.VideoCapture(0)

# Settings
sensitivity = 2.5
smooth_factor = 0.3
prev_x, prev_y = screen_width / 2, screen_height / 2

# For detecting double-click
last_click_time = 0
double_click_gap = 0.4  # seconds between taps


# ✅ Thumbs Up Detection: Simple and Reliable
def is_thumbs_up(landmarks):
    thumb_tip = landmarks.landmark[4]
    index_tip = landmarks.landmark[8]
    wrist = landmarks.landmark[0]
    return thumb_tip.y < index_tip.y and thumb_tip.y < wrist.y


while True:
    ret, frame = cap.read()
    if not ret:
        continue  # Skip this frame if camera gives bad frame

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            index_finger_tip = hand_landmarks.landmark[8]
            thumb_tip = hand_landmarks.landmark[4]

            x = int(index_finger_tip.x * w)
            y = int(index_finger_tip.y * h)
            thumb_x = int(thumb_tip.x * w)
            thumb_y = int(thumb_tip.y * h)

            cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)
            cv2.circle(frame, (thumb_x, thumb_y), 10, (0, 0, 255), -1)

            # Pointer sensitivity mapping
            center_x = 0.5
            center_y = 0.5
            offset_x = (index_finger_tip.x - center_x) * sensitivity
            offset_y = (index_finger_tip.y - center_y) * sensitivity

            target_x = screen_width / 2 + offset_x * screen_width
            target_y = screen_height / 2 + offset_y * screen_height

            # Smooth movement
            screen_x = prev_x + (target_x - prev_x) * smooth_factor
            screen_y = prev_y + (target_y - prev_y) * smooth_factor

            screen_x = max(0, min(screen_x, screen_width - 1))
            screen_y = max(0, min(screen_y, screen_height - 1))

            pyautogui.moveTo(screen_x, screen_y)
            prev_x, prev_y = screen_x, screen_y

            # Click detection (thumb touching index)
            distance = math.hypot(thumb_x - x, thumb_y - y)
            now = time.time()
            if distance < 30:
                if now - last_click_time < double_click_gap:
                    pyautogui.doubleClick()
                    last_click_time = 0
                else:
                    pyautogui.click()
                    last_click_time = now

            # Thumbs up scroll down
            if is_thumbs_up(hand_landmarks):
                pyautogui.scroll(-30)
                time.sleep(0.2)  # Prevents excessive fast scroll

    cv2.imshow("Advanced Hand Gesture Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
