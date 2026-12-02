"""
DAY 3 - Drowsiness Detection Project
-------------------------------------
Goal: Add Yawn Detection (MAR) on top of Day 2's eye-closure (EAR) code.
Now we track TWO signals: eyes closing AND yawning.
 
Press ESC to quit the webcam window.
"""
 
import cv2
import mediapipe as mp
import math
 
# ---- Step A: Set up MediaPipe's Face Mesh tool ----
mp_face_mesh = mp.solutions.face_mesh
 
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
 
# ---- Step B: Landmark indexes ----
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
 
# Mouth landmarks: [left_corner, top_lip_center, right_corner, bottom_lip_center]
# We use 4 points this time (simpler than the eye, since we only need
# one vertical + one horizontal measurement).
MOUTH = [61, 13, 291, 14]
 
# ---- Step C: Settings you can tune later ----
EAR_THRESHOLD = 0.22
EAR_CONSEC_FRAMES = 20
ear_counter = 0
eye_alert = False
 
MAR_THRESHOLD = 0.6        # above this = mouth considered "open wide" (yawning)
MAR_CONSEC_FRAMES = 15     # how many frames in a row before we call it a yawn
mar_counter = 0
yawn_alert = False
 
 
def euclidean_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
 
 
def calculate_ear(landmarks, eye_points, frame_w, frame_h):
    coords = []
    for idx in eye_points:
        lm = landmarks[idx]
        coords.append((int(lm.x * frame_w), int(lm.y * frame_h)))
 
    vertical_1 = euclidean_distance(coords[1], coords[5])
    vertical_2 = euclidean_distance(coords[2], coords[4])
    horizontal = euclidean_distance(coords[0], coords[3])
 
    return (vertical_1 + vertical_2) / (2.0 * horizontal)
 
 
def calculate_mar(landmarks, mouth_points, frame_w, frame_h):
    """
    mouth_points order: [left_corner, top_lip, right_corner, bottom_lip]
    """
    coords = []
    for idx in mouth_points:
        lm = landmarks[idx]
        coords.append((int(lm.x * frame_w), int(lm.y * frame_h)))
 
    vertical = euclidean_distance(coords[1], coords[3])   # top to bottom lip
    horizontal = euclidean_distance(coords[0], coords[2])  # corner to corner
 
    return vertical / horizontal
 
 
# ---- Step D: Open the webcam ----
cap = cv2.VideoCapture(0)
 
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue
 
    frame = cv2.flip(frame, 1)
    frame_h, frame_w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
 
    results = face_mesh.process(rgb_frame)
 
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark
 
            # ---- Eye closure (EAR) ----
            left_ear = calculate_ear(landmarks, LEFT_EYE, frame_w, frame_h)
            right_ear = calculate_ear(landmarks, RIGHT_EYE, frame_w, frame_h)
            avg_ear = (left_ear + right_ear) / 2.0
 
            if avg_ear < EAR_THRESHOLD:
                ear_counter += 1
                if ear_counter >= EAR_CONSEC_FRAMES:
                    eye_alert = True
            else:
                ear_counter = 0
                eye_alert = False
 
            # ---- Yawn (MAR) ----
            mar = calculate_mar(landmarks, MOUTH, frame_w, frame_h)
 
            if mar > MAR_THRESHOLD:
                mar_counter += 1
                if mar_counter >= MAR_CONSEC_FRAMES:
                    yawn_alert = True
            else:
                mar_counter = 0
                yawn_alert = False
 
            # ---- Draw info on screen ----
            cv2.putText(frame, f'EAR: {avg_ear:.2f}', (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f'MAR: {mar:.2f}', (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
 
            if eye_alert:
                cv2.putText(frame, 'DROWSINESS ALERT! (eyes closed)', (20, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
 
            if yawn_alert:
                cv2.putText(frame, 'YAWN DETECTED!', (20, 155),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 140, 255), 3)
 
            # Draw landmarks for visualization
            for idx in LEFT_EYE + RIGHT_EYE:
                lm = landmarks[idx]
                x, y = int(lm.x * frame_w), int(lm.y * frame_h)
                cv2.circle(frame, (x, y), 2, (255, 255, 0), -1)
 
            for idx in MOUTH:
                lm = landmarks[idx]
                x, y = int(lm.x * frame_w), int(lm.y * frame_h)
                cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)
 
    cv2.imshow('Day 3 - Eye + Yawn Detection', frame)
 
    if cv2.waitKey(5) & 0xFF == 27:
        break
 
cap.release()
cv2.destroyAllWindows()
 