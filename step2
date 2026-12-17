import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    status = "No person detected"
    color = (200, 200, 200)

    if result.pose_landmarks:
        lm = result.pose_landmarks.landmark
        ear = lm[mp_pose.PoseLandmark.LEFT_EAR]
        l_sh = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
        r_sh = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]

        forward = abs(ear.x - l_sh.x)   # head pushed forward (side view)
        tilt = abs(l_sh.y - r_sh.y)     # shoulders uneven (front view)

        if forward > 0.12 or tilt > 0.06:
            status, color = "Bad posture", (0, 0, 255)
        else:
            status, color = "Good posture", (0, 200, 0)

        drawing.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("Posture Monitor", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()