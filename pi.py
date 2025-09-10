import cv2
import mediapipe as mp
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import classification_report

# MediaPipe setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)

# Landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
OUTER_LIPS = [61, 291, 81, 178, 13, 14, 17, 84]

# EAR/MAR utility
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

def process_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return None
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        h, w, _ = image.shape
        landmarks = results.multi_face_landmarks[0].landmark
        coords = [(int(pt.x * w), int(pt.y * h)) for pt in landmarks]
        ear = compute_ear(coords)
        mar = compute_mar(coords)
        return [ear, mar]
    return None

def extract_sequences_from_folder(folder_path, label, seq_length=30):
    features = []
    image_files = sorted(os.listdir(folder_path))

    for file in image_files:
        path = os.path.join(folder_path, file)
        result = process_image(path)
        if result:
            features.append(result)

    sequences = []
    labels = []
    for i in range(0, len(features) - seq_length + 1, seq_length):
        seq = features[i:i + seq_length]
        if len(seq) == seq_length:
            sequences.append(seq)
            labels.append(label)
    return sequences, labels

# Define LSTM model
class DrowsinessLSTM(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, output_size=1):
        super(DrowsinessLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, output_size)
        self.sigmoid = nn.Sigmoid() 

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        x = self.fc1(hn.squeeze(0))
        x = self.fc2(x)
        return self.sigmoid(x)

def train_lstm_model(X, y, epochs=500, batch_size=16):   
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    X = torch.tensor(np.array(X), dtype=torch.float32)
    y = torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(X, y)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = DrowsinessLSTM().to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

    # Evaluation
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = (outputs.cpu().numpy() > 0.5).astype(int)
            all_preds.extend(preds)
            all_labels.extend(targets.numpy())

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, digits=4))

    torch.save(model.state_dict(), "drowsiness_lstm_model10.pth")
    print("[INFO] PyTorch model saved.")

# ---------------------
# MAIN EXECUTION
# ---------------------
if __name__ == "__main__":
    seq_len = 30
    awake_path = "dataset/awake"
    drowsy_path = "dataset/drowsy"

    awake_X, awake_y = extract_sequences_from_folder(awake_path, label=0, seq_length=seq_len)
    drowsy_X, drowsy_y = extract_sequences_from_folder(drowsy_path, label=1, seq_length=seq_len)

    X = awake_X + drowsy_X
    y = awake_y + drowsy_y

    np.save("ear_mar_sequences.npy", np.array(X))
    np.save("labels.npy", np.array(y))

    train_lstm_model(X, y)
