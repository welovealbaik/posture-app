import math
import time
import cv2
import mediapipe as mp
from plyer import notification

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
drawing = mp.solutions.drawing_utils

BAD_SECONDS = 10          # bad posture this long -> reminder
BREAK_MINUTES = 20        # screen time before break reminder

cap = cv2.VideoCapture(0)
bad_since = None
last_alert = 0
screen_seconds = 0
last_tick = time.time()
last_break = time.time()

def notify(title, msg):
    notification.notify(title=title, message=msg, timeout=5)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    now = time.time()
    result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    status, color = "No person detected", (200, 200, 200)

    if result.pose_landmarks:
        # screen time counts only while a person is in view
        screen_seconds += now - last_tick

        lm = result.pose_landmarks.landmark
        ear = lm[mp_pose.PoseLandmark.LEFT_EAR]
        l_sh = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
        r_sh = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        dx = abs(ear.x - l_sh.x)
        dy = l_sh.y - ear.y                      # positive when the ear is above the shoulder
        neck_angle = math.degrees(math.atan2(dx, dy)) if dy > 0 else 90
        tilt = abs(l_sh.y - r_sh.y)
        bad = neck_angle > 25 or tilt > 0.06

        if bad:
            status, color = "Bad posture", (0, 0, 255)
            bad_since = bad_since or now
            if now - bad_since > BAD_SECONDS and now - last_alert > 60:
                notify("Posture", "Sit up straight blacky!")
                last_alert = now
        else:
            status, color = "Good posture", (0, 200, 0)
            bad_since = None

        drawing.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    if now - last_break > BREAK_MINUTES * 60:
        notify("Take a break", "Look away from the screen for 20 seconds.")
        last_break = now

    last_tick = now
    mins = int(screen_seconds // 60)
    cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.putText(frame, f"Screen time: {mins} min", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imshow("Posture Monitor", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()