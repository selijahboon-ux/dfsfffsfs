import cv2
import mediapipe as mp
import time
from collections import deque
from eye import EyeFeatures

def main():
    cap = cv2.VideoCapture(0)
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
    drawing_utils = mp.solutions.drawing_utils

    eye_features = EyeFeatures(close_threshold=0.18, open_threshold=0.20, eye_duration=35)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        
        frame = cv2.flip(frame, 1)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = face_mesh.process(img_rgb)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                
                drawing_utils.draw_landmarks(frame, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS)

                
                h, w, _ = frame.shape
                landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

                curr =time.time()
                ear = eye_features.calc_ear(landmarks)
                eye_features.updated_eye_states(ear,curr) 
                perclos_val = eye_features.perclos()
                blink_count = eye_features.blink_counter(ear,curr)  

                
                cv2.putText(frame, f"EAR: {ear:.3f}", (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"PERCLOS: {perclos_val:.3f}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.putText(frame, f"Blinks (last min): {blink_count}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow('Eye Features Real-time', frame)

        if cv2.waitKey(1) & 0xFF == 27:  
            break
        
        
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
