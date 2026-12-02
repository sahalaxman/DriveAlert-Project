"""
DAY 6 - Drowsiness Detection Project (ENHANCED FINAL VERSION)
----------------------------------------------------------------
Adds two new features on top of Day 5:
  1. Night Mode Enhancement - automatically brightens/improves contrast
     in low-light conditions so detection stays accurate at night.
  2. Fatigue Score - a running score that builds up over time based on
     how often you get flagged, instead of just instant alerts.
     Crossing a high score triggers a stronger "PULL OVER" warning.
 
Press ESC to quit the webcam window.
"""
 
import cv2
import mediapipe as mp
import math
import numpy as np
import threading
import winsound
import csv
import os
import time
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
 
# ---- Step C: Detection settings ----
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
SNAPSHOT_DIR = None  # not used in this version, kept simple
 
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Event", "FatigueScore"])
 
already_logged = {"eye": False, "yawn": False, "pose": False}
 
 
def log_event(event_name, score):
    with open(LOG_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), event_name, score])
    print(f"[LOGGED] {event_name} | Fatigue Score: {score}")
 
 
# ---- Step E: Siren alarm (continuous while any alert active) ----
any_alert_active = False
severe_alert_active = False   # True when fatigue score crosses the high threshold
stop_siren_thread = False
 
 
def siren_loop():
    while not stop_siren_thread:
        if severe_alert_active:
            # Faster, more urgent siren when fatigue score is high
            winsound.Beep(1800, 120)
            winsound.Beep(900, 120)
        elif any_alert_active:
            winsound.Beep(1500, 200)
            winsound.Beep(1000, 200)
        else:
            threading.Event().wait(0.1)
 
 
threading.Thread(target=siren_loop, daemon=True).start()
 
# ---- Step F: Fatigue score settings ----
fatigue_score = 0
MAX_SCORE = 100
EAR_POINTS_PER_TICK = 5     # points added every ~1 second while eyes stay closed
YAWN_POINTS_PER_TICK = 4    # points added every ~1 second while yawning
POSE_POINTS_PER_TICK = 2    # points added every ~1 second while distracted
DECAY_PER_SECOND = 1
MODERATE_THRESHOLD = 30
SEVERE_THRESHOLD = 60
last_decay_time = time.time()
last_score_tick_time = time.time()
 
 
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
 
 
def enhance_low_light(frame):
    """
    NIGHT MODE: Checks how dark the frame is. If it's too dark,
    applies CLAHE (a smarter form of contrast enhancement) on the
    brightness channel only, so colors don't look weird, just clearer.
    Returns (enhanced_frame, night_mode_was_applied: bool)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_brightness = np.mean(gray)
 
    BRIGHTNESS_THRESHOLD = 90  # below this, we consider it "low light"
 
    if mean_brightness < BRIGHTNESS_THRESHOLD:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
 
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_channel)
 
        enhanced_lab = cv2.merge((l_enhanced, a_channel, b_channel))
        enhanced_frame = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        return enhanced_frame, True
 
    return frame, False
 
 
# ---- Step G: Open the webcam ----
cap = cv2.VideoCapture(0)
 
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue
 
    frame = cv2.flip(frame, 1)
 
    # ---- NIGHT MODE: enhance frame if it's dark ----
    frame, night_mode_on = enhance_low_light(frame)
 
    frame_h, frame_w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
 
    results = face_mesh.process(rgb_frame)
 
    # ---- Fatigue score natural decay over time ----
    current_time = time.time()
    elapsed = current_time - last_decay_time
    if elapsed >= 1.0:
        fatigue_score = max(0, fatigue_score - int(elapsed * DECAY_PER_SECOND))
        last_decay_time = current_time
 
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
 
            # ---- Logging: log the FIRST moment each alert type triggers ----
            if eye_alert and not already_logged["eye"]:
                log_event("Drowsiness (eyes closed) - STARTED", fatigue_score)
                already_logged["eye"] = True
            elif not eye_alert and already_logged["eye"]:
                log_event("Drowsiness (eyes closed) - ENDED", fatigue_score)
                already_logged["eye"] = False
 
            if yawn_alert and not already_logged["yawn"]:
                log_event("Yawn detected - STARTED", fatigue_score)
                already_logged["yawn"] = True
            elif not yawn_alert and already_logged["yawn"]:
                log_event("Yawn detected - ENDED", fatigue_score)
                already_logged["yawn"] = False
 
            if pose_alert and not already_logged["pose"]:
                log_event("Distraction (head turned/down) - STARTED", fatigue_score)
                already_logged["pose"] = True
            elif not pose_alert and already_logged["pose"]:
                log_event("Distraction (head turned/down) - ENDED", fatigue_score)
                already_logged["pose"] = False
 
            # ---- Fatigue score: keeps climbing every ~1 second while ANY alert stays active ----
            now = time.time()
            if now - last_score_tick_time >= 1.0:
                if eye_alert:
                    fatigue_score = min(MAX_SCORE, fatigue_score + EAR_POINTS_PER_TICK)
                if yawn_alert:
                    fatigue_score = min(MAX_SCORE, fatigue_score + YAWN_POINTS_PER_TICK)
                if pose_alert:
                    fatigue_score = min(MAX_SCORE, fatigue_score + POSE_POINTS_PER_TICK)
                last_score_tick_time = now
 
            # ---- Siren control ----
            any_alert_active = eye_alert or yawn_alert or pose_alert
            severe_alert_active = fatigue_score >= SEVERE_THRESHOLD
 
            # ---- Draw detection info ----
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
                y_offset += 35
 
            if severe_alert_active:
                cv2.putText(frame, 'HIGH FATIGUE - PLEASE PULL OVER!', (20, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
 
    # ---- Night mode indicator ----
    if night_mode_on:
        cv2.putText(frame, 'NIGHT MODE ACTIVE', (frame_w - 260, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
 
    # ---- Fatigue score bar (visual meter, top-right area) ----
    bar_x, bar_y, bar_w, bar_h = frame_w - 220, 50, 200, 20
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (255, 255, 255), 1)
    filled_w = int((fatigue_score / MAX_SCORE) * bar_w)
 
    if fatigue_score < MODERATE_THRESHOLD:
        bar_color = (0, 255, 0)       # green = fine
    elif fatigue_score < SEVERE_THRESHOLD:
        bar_color = (0, 165, 255)     # orange = moderate
    else:
        bar_color = (0, 0, 255)       # red = severe
 
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_w, bar_y + bar_h), bar_color, -1)
    cv2.putText(frame, f'Fatigue: {fatigue_score}', (bar_x, bar_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
 
    cv2.imshow('Day 6 - Enhanced Final: Night Mode + Fatigue Score', frame)
 
    if cv2.waitKey(5) & 0xFF == 27:
        break
 
cap.release()
cv2.destroyAllWindows()
 