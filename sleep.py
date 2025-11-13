import cv2
import mediapipe as mp
from scipy.spatial import distance
import time

# ---------- CONFIG ----------
DEFAULT_EAR_THRESH = 0.25   # ค่าต่ำสุดของ EAR ที่ถือว่าตาหลับ (ใช้หากคาลิเบรทไม่ได้)
CONSEC_FRAMES = 25          # จำนวนเฟรมต่อเนื่องที่ถือว่าง่วง
CALIBRATION_SECONDS = 5.0   # ช่วงเวลาเก็บค่า EAR เฉลี่ยเริ่มต้น
THRESHOLD_RATIO = 0.8       # สัดส่วนของค่า EAR เฉลี่ยที่ใช้เป็น threshold
# ----------------------------

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
mp_draw = mp.solutions.drawing_utils

# index ของ landmark รอบตาซ้ายและขวา (จาก MediaPipe FaceMesh)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

BUTTON_POSITION = (30, 190)   # x, y
BUTTON_SIZE = (180, 45)       # width, height

def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

cap = cv2.VideoCapture(0)
cv2.namedWindow("Drowsiness Detection")

paused_state = {"value": False}
counter = 0
baseline_values = []
baseline_start = time.time()
dynamic_threshold = DEFAULT_EAR_THRESH
adaptive_mode = True
calibrated = False

def handle_mouse(event, x, y, flags, param):
    global counter, baseline_start, calibrated
    if event == cv2.EVENT_LBUTTONDOWN:
        bx, by = BUTTON_POSITION
        bw, bh = BUTTON_SIZE
        if bx <= x <= bx + bw and by <= y <= by + bh:
            paused_state["value"] = not paused_state["value"]
            if paused_state["value"]:
                counter = 0
            else:
                if adaptive_mode:
                    baseline_values.clear()
                    baseline_start = time.time()
                    calibrated = False

cv2.setMouseCallback("Drowsiness Detection", handle_mouse)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0]
        # ดึงพิกัดตาซ้ายขวา
        left_eye = [(int(lm.landmark[i].x * w), int(lm.landmark[i].y * h)) for i in LEFT_EYE_IDX]
        right_eye = [(int(lm.landmark[i].x * w), int(lm.landmark[i].y * h)) for i in RIGHT_EYE_IDX]

        # คำนวณ EAR
        left_EAR = eye_aspect_ratio(left_eye)
        right_EAR = eye_aspect_ratio(right_eye)
        ear = (left_EAR + right_EAR) / 2.0

        if paused_state["value"]:
            cv2.putText(frame, "Detection paused", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            counter = 0
        else:
            now = time.time()

            if adaptive_mode and not calibrated:
                baseline_values.append(ear)
                elapsed = now - baseline_start
                cv2.putText(frame, "Calibrating...", (30, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                cv2.putText(frame, "Hold still, keep eyes open", (30, 115),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                if elapsed >= CALIBRATION_SECONDS and baseline_values:
                    baseline_avg = sum(baseline_values) / len(baseline_values)
                    dynamic_threshold = max(baseline_avg * THRESHOLD_RATIO, 0.12)
                    calibrated = True
            else:
                current_threshold = dynamic_threshold if adaptive_mode else DEFAULT_EAR_THRESH

                # แสดง EAR และ threshold บนจอ
                cv2.putText(frame, f"EAR: {ear:.2f}", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(frame, f"Threshold: {current_threshold:.2f}", (30, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                mode_text = "Mode: Adaptive" if adaptive_mode else "Mode: Fixed"
                cv2.putText(frame, mode_text, (30, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, "Press A to toggle mode", (30, 165),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "Press R to recalibrate", (30, 195),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # ถ้าตาหลับนานเกิน threshold → เตือน
                if ear < current_threshold:
                    counter += 1
                    if counter >= CONSEC_FRAMES:
                        cv2.putText(frame, "DROWSY!", (100, 220),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 4)
                else:
                    counter = 0

        for (x, y) in left_eye + right_eye:
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
    else:
        if adaptive_mode and not calibrated and not paused_state["value"]:
            baseline_start = time.time()
            baseline_values.clear()

    bx, by = BUTTON_POSITION
    bw, bh = BUTTON_SIZE
    button_color = (0, 140, 255) if paused_state["value"] else (0, 200, 0)
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), button_color, -1)
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (255, 255, 255), 2)
    button_label = "Resume" if paused_state["value"] else "Pause"
    cv2.putText(frame, f"{button_label} Detection", (bx + 10, by + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    cv2.imshow("Drowsiness Detection", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # กด ESC เพื่อออก
        break
    elif key in (ord('a'), ord('A')):
        adaptive_mode = not adaptive_mode
        if adaptive_mode:
            baseline_start = time.time()
            baseline_values.clear()
            calibrated = False
        else:
            calibrated = True  # ใช้ threshold แบบคงที่ทันที
        counter = 0
    elif key in (ord('r'), ord('R')):
        if adaptive_mode:
            baseline_start = time.time()
            baseline_values.clear()
            calibrated = False

cap.release()
cv2.destroyAllWindows()
