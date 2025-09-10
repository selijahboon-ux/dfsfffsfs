import torch
import torch.nn as nn
import numpy as np
import cv2
import mediapipe as mp
import time
from collections import deque

# ---------- Model Definition ----------
class DrowsinessLSTM(nn.Module):
    def __init__(self, input_size=2, hidden_size=128, num_layers=2, output_size=1):
        super(DrowsinessLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc1 = nn.Linear(hidden_size * 2, 32)  # match saved model
        self.fc2 = nn.Linear(32, output_size)      # match saved model
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        _, (hn, cn) = self.lstm(x)
        hn = hn[-1]
        cn = cn[-1]
        combined = torch.cat((hn, cn), dim=1)
        x = self.fc1(combined)
        x = self.fc2(x)
        return self.sigmoid(x)


# ---------- EAR and MAR Utilities ----------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1, color=(0, 255, 255))

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
OUTER_LIPS = [61, 291, 81, 178, 13, 14, 17, 84]

def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def compute_ear(landmarks):
    left = [landmarks[i] for i in LEFT_EYE]
    right = [landmarks[i] for i in RIGHT_EYE]

    def ear_calc(eye):
        A = euclidean(eye[1], eye[5])
        B = euclidean(eye[2], eye[4])
        C = euclidean(eye[0], eye[3])
        return (A + B) / (2.0 * C)

    return (ear_calc(left) + ear_calc(right)) / 2.0

def compute_mar(landmarks):
    lip = [landmarks[i] for i in OUTER_LIPS]
    A = euclidean(lip[1], lip[5])
    B = euclidean(lip[2], lip[4])
    C = euclidean(lip[0], lip[3])
    return (A + B) / (2.0 * C)

# ---------- Load Model ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DrowsinessLSTM()
model.load_state_dict(torch.load("drowsiness_lstm_3class.pth", map_location=device))
model.eval()

# ---------- Video and Prediction ----------
sequence_length = 30
buffer = deque(maxlen=sequence_length)

cap = cv2.VideoCapture(0)
print("[INFO] Starting video stream...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image_rgb)

    if results.multi_face_landmarks:
        h, w, _ = frame.shape
        face_landmarks = results.multi_face_landmarks[0]
        landmarks = face_landmarks.landmark
        coords = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

        # Draw the face mesh overlay
        mp_drawing.draw_landmarks(
            image=frame,
            landmark_list=face_landmarks,
            connections=mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=drawing_spec,
            connection_drawing_spec=drawing_spec
        )

        ear = compute_ear(coords)
        mar = compute_mar(coords)
        buffer.append([ear, mar])

        # Draw EAR and MAR values
        cv2.putText(frame, f"EAR: {ear:.3f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, f"MAR: {mar:.3f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        if len(buffer) == sequence_length:
            input_seq = torch.tensor([list(buffer)], dtype=torch.float32).to(device)
            with torch.no_grad():
                pred = model(input_seq).item()
            status = "DROWSY" if pred > 0.5 else "AWAKE"
            color = (0, 0, 255) if pred > 0.5 else (0, 255, 0)
            cv2.putText(frame, f"Status: {status}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Drowsiness Detection with Face Mesh", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
