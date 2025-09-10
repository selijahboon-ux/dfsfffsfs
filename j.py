import os
import cv2 as c
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn
from collections import deque

# Constants
SEQ_LENGTH = 10
IMAGE_SIZE = (640, 480)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======= Model Definition =======
class DrowsinessLSTM(nn.Module):
    def __init__(self, input_size=6, hidden_size=128, num_layers=2, output_size=1):
        super(DrowsinessLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.fc(lstm_out[:, -1, :])
        return self.sigmoid(out)

# ======= Feature Extraction Class =======
class Features:
    def __init__(self, seq_length):
        self.seq_length = seq_length
        self.ear_buffer = []
        self.mar_buffer = []
        self.yawn_counter = 0
        self.blink_counter = 0
        self.closed_eyes_frames = 0

    def compute_ear(self, coords):
        def euclidean(p1, p2):
            return np.linalg.norm(np.array(p1) - np.array(p2))

        left_eye = [coords[i] for i in [33, 160, 158, 133, 153, 144]]
        right_eye = [coords[i] for i in [362, 385, 387, 263, 373, 380]]
        try:
            left_ear = (euclidean(left_eye[1], left_eye[5]) + euclidean(left_eye[2], left_eye[4])) / (2 * euclidean(left_eye[0], left_eye[3]))
            right_ear = (euclidean(right_eye[1], right_eye[5]) + euclidean(right_eye[2], right_eye[4])) / (2 * euclidean(right_eye[0], right_eye[3]))
            ear = (left_ear + right_ear) / 2.0
        except:
            ear = 0.0

        self.ear_buffer.append(ear)
        if len(self.ear_buffer) > self.seq_length:
            self.ear_buffer.pop(0)

        if ear < 0.2:
            self.closed_eyes_frames += 1
        else:
            if 1 < self.closed_eyes_frames < 5:
                self.blink_counter += 1
            self.closed_eyes_frames = 0

        return ear

    def compute_mar(self, coords):
        def euclidean(p1, p2):
            return np.linalg.norm(np.array(p1) - np.array(p2))

        mouth = [coords[i] for i in [13, 14, 87, 178]]
        try:
            mar = (euclidean(mouth[0], mouth[1]) + euclidean(mouth[2], mouth[3])) / 2
        except:
            mar = 0.0

        self.mar_buffer.append(mar)
        if len(self.mar_buffer) > self.seq_length:
            self.mar_buffer.pop(0)

        if mar > 20:
            self.yawn_counter += 1

        return mar

    def get_perclos(self):
        closed = [1 for e in self.ear_buffer if e < 0.2]
        return sum(closed) / len(self.ear_buffer) if self.ear_buffer else 0.0

    def get_yawn_duration(self):
        return self.yawn_counter

    def get_blink_count(self):
        return self.blink_counter

# ======= Load Model =======
model = DrowsinessLSTM().to(DEVICE)
model.load_state_dict(torch.load("drowsiness_lstm.pth", map_location=DEVICE))
model.eval()

# ======= Init MediaPipe and Other =======
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

sequence = deque(maxlen=SEQ_LENGTH)
features = Features(seq_length=SEQ_LENGTH)

cap = c.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    resized_frame = c.resize(frame, IMAGE_SIZE)
    rgb_frame = c.cvtColor(resized_frame, c.COLOR_BGR2RGB)
    result = face_mesh.process(rgb_frame)

    if result.multi_face_landmarks:
        landmarks = result.multi_face_landmarks[0].landmark
        coords = [(lm.x * resized_frame.shape[1], lm.y * resized_frame.shape[0]) for lm in landmarks]

        ear = features.compute_ear(coords)
        mar = features.compute_mar(coords)
        perclos = features.get_perclos()
        yawn = features.get_yawn_duration()
        blink = features.get_blink_count()

        # Head pose estimation (pitch)
        pitch = 0.0
        try:
            image_points = np.array([coords[1], coords[33], coords[263], coords[61], coords[291], coords[199]], dtype='double')
            model_points = np.array([
                (0.0, 0.0, 0.0), (0.0, -330.0, -65.0), (0.0, -330.0, 65.0),
                (-225.0, 170.0, -135.0), (225.0, 170.0, -135.0), (0.0, 330.0, -135.0)
            ])
            focal_length = resized_frame.shape[1]
            center = (resized_frame.shape[1] / 2, resized_frame.shape[0] / 2)
            camera_matrix = np.array([[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]])
            dist_coeffs = np.zeros((4, 1))

            success, rotation_vector, _ = c.solvePnP(model_points, image_points, camera_matrix, dist_coeffs)
            if success:
                rotation_mat, _ = c.Rodrigues(rotation_vector)
                pose_mat = c.hconcat((rotation_mat, np.zeros((3, 1))))
                _, _, _, _, _, _, euler_angles = c.decomposeProjectionMatrix(pose_mat)
                pitch = float(euler_angles[0].item()) if hasattr(euler_angles[0], "item") else float(euler_angles[0])
        except:
            pitch = 0.0

        # Print extracted features
        print(f"Pitch: {pitch:.2f}, EAR: {ear:.2f}, MAR: {mar:.2f}, PERCLOS: {perclos:.2f}, Yawn: {yawn}, Blinks: {blink}")
        c.putText(frame, f"Pitch: {pitch:.2f}", (30, 90), c.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        c.putText(frame, f"EAR: {ear:.2f}", (30, 120), c.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        c.putText(frame, f"MAR: {mar:.2f}", (30, 150), c.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        c.putText(frame, f"PERCLOS: {perclos:.2f}", (30, 180), c.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        c.putText(frame, f"Yawn: {yawn}", (30, 210), c.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        c.putText(frame, f"Blinks: {blink}", (30, 240), c.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)


        # Prepare input and predict
        feature_vector = [pitch, ear, mar, perclos, yawn, blink]
        sequence.append(feature_vector)

        if len(sequence) == SEQ_LENGTH:
            input_tensor = torch.tensor([list(sequence)], dtype=torch.float32).to(DEVICE)
            with torch.no_grad():
                pred = model(input_tensor).item()
                label = "Drowsy" if pred > 0.5 else "Awake"
                color = (0, 0, 255) if label == "Drowsy" else (0, 255, 0)
                c.putText(frame, f"{label} ({pred:.2f})", (30, 50), c.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
    

    c.imshow("Drowsiness Detection", frame)
    if c.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
c.destroyAllWindows()
