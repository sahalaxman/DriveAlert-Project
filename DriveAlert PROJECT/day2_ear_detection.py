"""
DAY 2 - Drowsiness Detection Project
-------------------------------------
Goal: Calculate the Eye Aspect Ratio (EAR) in real time and detect
when the eyes have been closed for too long (drowsiness signal).
 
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
 
# ---- Step B: Landmark indexes for the eyes ----
# MediaPipe's face mesh has 468 points. These specific numbers
# always correspond to the same spots around the eyes, no matter
# whose face it is. We picked 6 points per eye (like a hexagon
# shape around each eye) to calculate EAR.
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
 
# ---- Step C: Settings you can tune later ----
EAR_THRESHOLD = 0.22       # below this = eye considered "closed"
CONSEC_FRAMES = 20         # how many frames in a row before we call it "drowsy"
counter = 0                # counts how many consecutive frames eyes were closed
alert_on = False
 
 
def euclidean_distance(p1, p2):
    """Straight-line distance between two (x, y) points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
 
 
def calculate_ear(landmarks, eye_points, frame_w, frame_h):
    """
    Calculates Eye Aspect Ratio for one eye.
    eye_points = 6 landmark indexes in this order:
    [left_corner, top1, top2, right_corner, bottom1, bottom2]
    """
    coords = []
    for idx in eye_points:
        lm = landmarks[idx]
        coords.append((int(lm.x * frame_w), int(lm.y * frame_h)))
 
    # Vertical distances (top to bottom, two pairs)
    vertical_1 = euclidean_distance(coords[1], coords[5])
    vertical_2 = euclidean_distance(coords[2], coords[4])
 
    # Horizontal distance (corner to corner)
    horizontal = euclidean_distance(coords[0], coords[3])
 
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear
 
 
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
 
            left_ear = calculate_ear(landmarks, LEFT_EYE, frame_w, frame_h)
            right_ear = calculate_ear(landmarks, RIGHT_EYE, frame_w, frame_h)
            avg_ear = (left_ear + right_ear) / 2.0
 
            # ---- Step E: Drowsiness logic ----
            if avg_ear < EAR_THRESHOLD:
                counter += 1
                if counter >= CONSEC_FRAMES:
                    alert_on = True
            else:
                counter = 0
                alert_on = False
 
            # ---- Step F: Draw info on screen ----
            cv2.putText(frame, f'EAR: {avg_ear:.2f}', (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
 
            if alert_on:
                cv2.putText(frame, 'DROWSINESS ALERT!', (20, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
 
            # Draw small dots on the eye landmarks so you can see what's being tracked
            for idx in LEFT_EYE + RIGHT_EYE:
                lm = landmarks[idx]
                x, y = int(lm.x * frame_w), int(lm.y * frame_h)
                cv2.circle(frame, (x, y), 2, (255, 255, 0), -1)
 
    cv2.imshow('Day 2 - Eye Closure (EAR) Test', frame)
 
    if cv2.waitKey(5) & 0xFF == 27:
        break
 
cap.release()
cv2.destroyAllWindows()