import os
import cv2 as c
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import classification_report   
from tqdm import tqdm

SEQ_LENGTH = 10
IMAGE_SIZE = (640, 480)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DrowsinessLSTM(nn.Module):
    def __init__(self, input_size=6, hidden_size=128,num_layers=2, output_size=1):
        super(DrowsinessLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size,num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.fc(lstm_out[:, -1, :])
        return self.sigmoid(out)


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


mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)

def image_processing(path, features: Features):
    frame = c.imread(path)
    if frame is None:
        return None

    frame = c.resize(frame, IMAGE_SIZE)
    result = face_mesh.process(c.cvtColor(frame, c.COLOR_BGR2RGB))
    if not result.multi_face_landmarks:
        return None

    landmarks = result.multi_face_landmarks[0].landmark
    coords = [(lm.x * frame.shape[1], lm.y * frame.shape[0]) for lm in landmarks]

   
    ear = features.compute_ear(coords)
    mar = features.compute_mar(coords)
    perclos = features.get_perclos()
    yawn = features.get_yawn_duration()
    blink = features.get_blink_count()

    
    pitch = 0.0
    try:
        image_points = np.array([coords[1], coords[33], coords[263], coords[61], coords[291], coords[199]], dtype='double')
        model_points = np.array([
            (0.0, 0.0, 0.0), (0.0, -330.0, -65.0), (0.0, -330.0, 65.0),
            (-225.0, 170.0, -135.0), (225.0, 170.0, -135.0), (0.0, 330.0, -135.0)
        ])
        focal_length = frame.shape[1]
        center = (frame.shape[1] / 2, frame.shape[0] / 2)
        camera_matrix = np.array([[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]])
        dist_coeffs = np.zeros((4, 1))

        success, rotation_vector, _ = c.solvePnP(model_points, image_points, camera_matrix, dist_coeffs)
        if success:
            rotation_mat, _ = c.Rodrigues(rotation_vector)
            pose_mat = c.hconcat((rotation_mat, np.zeros((3, 1))))
            _, _, _, _, _, _, euler_angles = c.decomposeProjectionMatrix(pose_mat)
            pitch = float(euler_angles[0].item()) if hasattr(euler_angles[0], "item") else float(euler_angles[0])
    except:
        pass

    return [pitch, ear, mar, perclos, yawn, blink]


def extract_sequences_from_folder(folder_path, label, seq_length):
    image_files = sorted(os.listdir(folder_path))
    sequences = []
    labels = []
    temp_sequence = []
    features = Features(seq_length)

    for file in tqdm(image_files, desc=f"Processing {os.path.basename(folder_path)}", leave=False):
        img_path = os.path.join(folder_path, file)
        result = image_processing(img_path, features)
        if result:
            temp_sequence.append(result)
            if len(temp_sequence) == seq_length:
                sequences.append(temp_sequence.copy())
                labels.append(label)
                temp_sequence.pop(0)
                features = Features(seq_length)  

    return sequences, labels


def load_dataset():
    awake_path = "dataset/awake"
    drowsy_path = "dataset/drowsy"

    awake_seq, awake_labels = extract_sequences_from_folder(awake_path, 0, SEQ_LENGTH)
    drowsy_seq, drowsy_labels = extract_sequences_from_folder(drowsy_path, 1, SEQ_LENGTH)

    X = np.array(awake_seq + drowsy_seq, dtype=np.float32)
    y = np.array(awake_labels + drowsy_labels, dtype=np.float32)

    if len(X) == 0:
        raise ValueError("[ERROR] No valid sequences extracted!")

    return X, y


def train_model(X, y, num_epochs=500):
    X = np.array(X)
    y = np.array(y)
    assert len(X.shape) == 3, f"X must be 3D (samples, sequence, features), got shape {X.shape}"
    assert len(y.shape) == 1 or (len(y.shape) == 2 and y.shape[1] == 1), f"y must be 1D or 2D column vector, got shape {y.shape}"

    model = DrowsinessLSTM().to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    dataset = TensorDataset(X_tensor, y_tensor)

    train_len = int(0.8 * len(dataset))
    train_ds, val_ds = random_split(dataset, [train_len, len(dataset) - train_len])

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(batch_X).squeeze()
            loss = criterion(outputs, batch_y.squeeze())
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                outputs = model(batch_X).squeeze()
                all_preds.extend((outputs > 0.5).cpu().numpy())
                all_targets.extend(batch_y.cpu().numpy())

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss:.4f}")
        print(classification_report(all_targets, all_preds))

    return model


if __name__ == "__main__":
    X, y = load_dataset()
    trained_model = train_model(X, y)
    torch.save(trained_model.state_dict(), "drowsiness_lstm.pth")
