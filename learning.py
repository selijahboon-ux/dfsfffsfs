import os
import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


dataset_folders = {
    "datasets/drowsy_without_sunglasses": 1,
    "datasets/drowsy_with_sunglasses": 1,
    "datasets/awake_without_sunglasses": 0,
    "datasets/awake_with_sunglasses": 0
}


class DrowsinessLSTM(nn.Module):
    def __init__(self, input_size=3, hidden_size=64, output_size=1):
        super(DrowsinessLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        x = self.fc1(lstm_out[:, -1, :])
        x = self.fc2(x)
        return self.sigmoid(x)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)

def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def extract_features(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image_rgb)

    if not results.multi_face_landmarks:
        return None

    h, w, _ = image.shape
    landmarks = results.multi_face_landmarks[0].landmark
    lm = [(int(pt.x * w), int(pt.y * h)) for pt in landmarks]

  
    left = [33, 160, 158, 133, 153, 144]
    A = euclidean(lm[1], lm[5])
    B = euclidean(lm[2], lm[4])
    C = euclidean(lm[0], lm[3])
    EAR = (A + B) / (2.0 * C)

    
    mouth = [13, 14, 87, 317, 0, 78, 308]
    A = euclidean(lm[13], lm[14])
    B = euclidean(lm[87], lm[317])
    C = euclidean(lm[0], lm[78])
    D = euclidean(lm[0], lm[308])
    MAR = (A + B + C) / (3.0 * D)

    
    image_points = np.array([
        lm[1], lm[152], lm[263], lm[33], lm[287], lm[57]
    ], dtype='double')
    model_points = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (43.3, 32.7, -26.0),
        (-43.3, 32.7, -26.0),
        (28.9, -28.9, -24.1),
        (-28.9, -28.9, -24.1)
    ])
    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([[focal_length, 0, center[0]],
                               [0, focal_length, center[1]],
                               [0, 0, 1]], dtype='double')
    dist_coeffs = np.zeros((4, 1))
    _, rvec, _, = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs)
    pitch = cv2.Rodrigues(rvec)[0][0][0]

    return [EAR, MAR, pitch]

SEQUENCE_LENGTH = 500
X, y = [], []

for folder, label in dataset_folders.items():
    files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(('.jpg', '.png'))])
    buffer = []

    for file in tqdm(files, desc=f"Processing {folder}"):
        img = cv2.imread(file)
        features = extract_features(img)
        if features is not None:
            buffer.append(features)
        if len(buffer) == SEQUENCE_LENGTH:
            X.append(buffer.copy())
            y.append(label)
            buffer.pop(0)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32).reshape(-1, 1)


X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)


X_train_tensor = torch.tensor(X_train).to(device)
y_train_tensor = torch.tensor(y_train).to(device)
X_val_tensor = torch.tensor(X_val).to(device)
y_val_tensor = torch.tensor(y_val).to(device)


model = DrowsinessLSTM().to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


EPOCHS = 30
BATCH_SIZE = 32

for epoch in range(EPOCHS):
    model.train()
    permutation = torch.randperm(X_train_tensor.size(0))
    epoch_loss = 0

    for i in tqdm(range(0, X_train_tensor.size(0), BATCH_SIZE), desc=f"Epoch {epoch+1}/{EPOCHS}"):
        indices = permutation[i:i+BATCH_SIZE]
        batch_x, batch_y = X_train_tensor[indices], y_train_tensor[indices]

        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    
    model.eval()
    with torch.no_grad():
        preds = model(X_val_tensor)
        predicted = (preds > 0.5).float()
        acc = accuracy_score(y_val_tensor.cpu(), predicted.cpu())

    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {epoch_loss:.4f}, Validation Accuracy: {acc:.4f}")
