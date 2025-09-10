import cv2
import mediapipe as mp
import math
import numpy as np

# Face and landmark utilities
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,
                                  max_num_faces=1,
                                  refine_landmarks=True,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)

# Landmark groups
left_Eye = [362, 385, 387, 263, 373, 380]
right_Eye = [33, 160, 158, 133, 153, 144]
lips = [61, 291, 0, 17, 78, 308, 14, 13, 82, 312]

# Eye Aspect Ratio (EAR)
def eye_aspect_ratio(eye):
    A = math.dist(eye[1], eye[5])
    B = math.dist(eye[2], eye[4])
    C = math.dist(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# Mouth Aspect Ratio (MAR)
def mouth_aspect_ratio(lip):
    A = math.dist(lip[2], lip[7])
    B = math.dist(lip[3], lip[6])
    C = math.dist(lip[0], lip[1])
    mar = (A + B) / (2.0 * C)
    return mar

# Eyes visibility check based on position (not visibility attribute)
def eyes_visible(coords, width, height):
    try:
        return all(0 <= coords[i][0] < width and 0 <= coords[i][1] < height for i in left_Eye + right_Eye)
    except:
        return False

# Mouth visibility check
def mouth_visible(coords, width, height):
    try:
        return all(0 <= coords[i][0] < width and 0 <= coords[i][1] < height for i in lips)
    except:
        return False

# Start webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    h, w, _ = image.shape
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image_rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            coords = {}
            for id, lm in enumerate(face_landmarks.landmark):
                x, y = int(lm.x * w), int(lm.y * h)
                coords[id] = (x, y)

            eyes_visible_flag = eyes_visible(coords, w, h)
            mouth_visible_flag = mouth_visible(coords, w, h)

            if not eyes_visible_flag:
                cv2.putText(image, "Eyes not visible!", (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 0, 255), 2)

            if not mouth_visible_flag:
                cv2.putText(image, "Mouth not visible!", (30, 90), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 0, 255), 2)

            if eyes_visible_flag and mouth_visible_flag:
                left_eye = [coords[i] for i in left_Eye]
                right_eye = [coords[i] for i in right_Eye]
                lips_coords = [coords[i] for i in lips]

                left_ear = eye_aspect_ratio(left_eye)
                right_ear = eye_aspect_ratio(right_eye)
                ear = (left_ear + right_ear) / 2.0

                mar = mouth_aspect_ratio(lips_coords)

                # Display EAR and MAR
                cv2.putText(image, f"EAR: {ear:.2f}", (30, 130), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 0), 2)
                cv2.putText(image, f"MAR: {mar:.2f}", (30, 160), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 0), 2)

    else:
        cv2.putText(image, "Face not detected!", (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 2)

    cv2.imshow('Visibility Detection', image)

    if cv2.waitKey(5) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
