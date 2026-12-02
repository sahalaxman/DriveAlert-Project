"""
DAY 1 - Drowsiness Detection Project
-------------------------------------
Goal: Just get the webcam working and see MediaPipe detect your face.
Nothing fancy yet - this is the foundation for everything else.
 
Press ESC to quit the webcam window.
"""
 
import cv2
import mediapipe as mp
 
# ---- Step A: Set up MediaPipe's Face Mesh tool ----
# This is a ready-made model. We are NOT training anything.
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
 
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,            # only track 1 face (the driver)
    refine_landmarks=True,       # gives extra detail around eyes/lips (we need this later)
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
 
# ---- Step B: Open the webcam ----
cap = cv2.VideoCapture(0)   # 0 = your default webcam
 
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Camera not found, skipping frame...")
        continue
 
    # Flip so it feels like a mirror (more natural)
    frame = cv2.flip(frame, 1)
 
    # MediaPipe needs RGB images, but OpenCV gives us BGR by default
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
 
    # ---- Step C: Run face mesh detection on this frame ----
    results = face_mesh.process(rgb_frame)
 
    # ---- Step D: If a face was found, draw the mesh on it ----
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )
 
    # ---- Step E: Show the video window ----
    cv2.imshow('Day 1 - Face Mesh Test (press ESC to quit)', frame)
 
    if cv2.waitKey(5) & 0xFF == 27:  # 27 = ESC key
        break
 
cap.release()
cv2.destroyAllWindows()
 