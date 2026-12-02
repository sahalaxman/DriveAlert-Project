import cv2
import mediapipe as mp
import math
import numpy as np
import threading
import winsound
import csv
import os
from datetime import datetime
 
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
MOUTH = [61, 13, 291, 14]
 
# ---- Step C: Settings ----
EAR_THRESHOLD = 0.22
EAR_CONSEC_FRAMES = 20
ear_counter = 0
eye_alert = False
 
MAR_THRESHOLD = 0.6
MAR_CONSEC_FRAMES = 15
mar_counter = 0
yawn_alert = False
 
PITCH_THRESHOLD = 15
YAW_THRESHOLD = 25
POSE_CONSEC_FRAMES = 20
pose_counter = 0
pose_alert = False
 
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype=np.float64)
 
# ---- Step D: Logging setup ----
LOG_FILE = "drowsiness_log.csv"
 
# Create the log file with headers if it doesn't already exist
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Event"])
 
# Keep track of what we've already logged so we don't spam
# the same alert every single frame while it's active.
already_logged = {"eye": False, "yawn": False, "pose": False}
 
# ---- Continuous siren alarm setup ----
# Instead of one soft beep, this runs in the background and keeps
# beeping (alternating two tones, like a siren) for as long as
# ANY alert is currently active. It turns off automatically the
# moment all conditions clear (eyes open, mouth closes, head straightens).
any_alert_active = False   # shared flag the siren thread watches
stop_siren_thread = False  # set True only when the whole program exits
 
 
def log_event(event_name):
    with open(LOG_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), event_name])
    print(f"[LOGGED] {event_name}")
 
 
def siren_loop():
    """
    Runs forever in its own background thread.
    Keeps alternating between two loud tones WHILE any_alert_active is True.
    Goes silent as soon as any_alert_active becomes False.
    """
    while not stop_siren_thread:
        if any_alert_active:
            winsound.Beep(1500, 200)  # high tone
            winsound.Beep(1000, 200)  # low tone
        else:
            # Sleep briefly when no alert, so this loop doesn't hog the CPU
            threading.Event().wait(0.1)
 
 
# Start the siren thread once, right away. It just sits quiet
# until any_alert_active turns True.
threading.Thread(target=siren_loop, daemon=True).start()
 
 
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
    coords = []
    for idx in mouth_points:
        lm = landmarks[idx]
        coords.append((int(lm.x * frame_w), int(lm.y * frame_h)))
    vertical = euclidean_distance(coords[1], coords[3])
    horizontal = euclidean_distance(coords[0], coords[2])
    return vertical / horizontal
 
 
def get_head_pose(landmarks, frame_w, frame_h):
    image_points = np.array([
        (landmarks[1].x * frame_w, landmarks[1].y * frame_h),
        (landmarks[152].x * frame_w, landmarks[152].y * frame_h),
        (landmarks[33].x * frame_w, landmarks[33].y * frame_h),
        (landmarks[263].x * frame_w, landmarks[263].y * frame_h),
        (landmarks[61].x * frame_w, landmarks[61].y * frame_h),
        (landmarks[291].x * frame_w, landmarks[291].y * frame_h),
    ], dtype=np.float64)
 
    focal_length = frame_w
    center = (frame_w / 2, frame_h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)
 
    dist_coeffs = np.zeros((4, 1))
 
    success, rotation_vec, translation_vec = cv2.solvePnP(
        MODEL_POINTS, image_points, camera_matrix, dist_coeffs
    )
 
    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    pose_mat = cv2.hconcat((rotation_mat, translation_vec))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
 
    pitch, yaw, roll = euler_angles.flatten()
    return pitch, yaw, roll
 
 
# ---- Step E: Open the webcam ----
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
 
            # ---- Head pose ----
            pitch, yaw, roll = get_head_pose(landmarks, frame_w, frame_h)
            if pitch > 90:
                pitch -= 180
            elif pitch < -90:
                pitch += 180
 
            looking_down = abs(pitch) > PITCH_THRESHOLD
            looking_side = abs(yaw) > YAW_THRESHOLD
 
            if looking_down or looking_side:
                pose_counter += 1
                if pose_counter >= POSE_CONSEC_FRAMES:
                    pose_alert = True
            else:
                pose_counter = 0
                pose_alert = False
 
            # ---- Logging (only log ONCE per new event, not every frame) ----
            if eye_alert and not already_logged["eye"]:
                log_event("Drowsiness (eyes closed)")
                already_logged["eye"] = True
            elif not eye_alert:
                already_logged["eye"] = False
 
            if yawn_alert and not already_logged["yawn"]:
                log_event("Yawn detected")
                already_logged["yawn"] = True
            elif not yawn_alert:
                already_logged["yawn"] = False
 
            if pose_alert and not already_logged["pose"]:
                log_event("Distraction (head turned/down)")
                already_logged["pose"] = True
            elif not pose_alert:
                already_logged["pose"] = False
 
            # ---- Siren control ----
            # The siren keeps blaring continuously as long as ANY alert
            # is active, and goes silent the instant all of them clear.
            any_alert_active = eye_alert or yawn_alert or pose_alert
 
            # ---- Draw info on screen ----
            cv2.putText(frame, f'EAR: {avg_ear:.2f}', (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f'MAR: {mar:.2f}', (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f'Pitch: {pitch:.1f}  Yaw: {yaw:.1f}', (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
 
            y_offset = 140
            if eye_alert:
                cv2.putText(frame, 'DROWSINESS ALERT! (eyes closed)', (20, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
                y_offset += 35
            if yawn_alert:
                cv2.putText(frame, 'YAWN DETECTED!', (20, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 3)
                y_offset += 35
            if pose_alert:
                cv2.putText(frame, 'DISTRACTION ALERT! (head turned/down)', (20, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
 
    cv2.imshow('Day 5 - Final: Full Detection + Alarm + Logging', frame)
 
    if cv2.waitKey(5) & 0xFF == 27:
        break
 
cap.release()
cv2.destroyAllWindows()
 