import cv2 as c  
import mediapipe as mp
from collections import deque
import numpy as np
import os
import torch 
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import classification_report

# ========================== #
#       LANDMARK SETUP       #
# ========================== #
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

left_Eye = [33, 160, 158, 133, 153, 144]
right_Eye = [362, 385, 387, 263, 373, 380]
lips = [61, 291, 13, 14, 81, 84, 178, 17]

FPS = 30
eye_states = deque(maxlen=FPS * 10) 
yawn_time = deque(maxlen=FPS * 7)

ear_threshold = 0.21
mar_threshold = 0.60

# ========================== #
#      FEATURE FUNCTIONS     #
# ========================== #
def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def ear_calc(landmarks):
    left = [landmarks[i] for i in left_Eye]
    right = [landmarks[i] for i in right_Eye]

    def ear(eye):
        A = euclidean(eye[1], eye[5])
        B = euclidean(eye[2], eye[4])
        C = euclidean(eye[0], eye[3])
        return (A + B) / (2.0 * C)

    return (ear(left) + ear(right)) / 2.0

def mar_calc(landmarks):
    mouth = [landmarks[i] for i in lips]
    A = euclidean(mouth[2], mouth[3])
    B = euclidean(mouth[4], mouth[5])
    C = euclidean(mouth[6], mouth[7])
    D = euclidean(mouth[0], mouth[1])
    return (A + B + C) / (2.0 * D)

def updated_eye_states(ear):
    eye_states.append(1 if ear < ear_threshold else 0)

def perclos():
    return sum(eye_states) / len(eye_states) if eye_states else 0

def yawn_time_states(mar):
    yawn_time.append(1 if mar >= mar_threshold else 0)

def yawndur():
    return sum(yawn_time) / len(yawn_time) if yawn_time else 0

# ========================== #
#     IMAGE PROCESSING       #
# ========================== #
def image_processing(image_path):
    frame = c.imread(image_path)
    if frame is None:
        return None
    frame_rgb = c.cvtColor(frame, c.COLOR_BGR2RGB)
    results = face_mesh.process(frame_rgb)
    
    if results.multi_face_landmarks:
        h, w, _ = frame.shape
        landmarks = results.multi_face_landmarks[0].landmark
        coords = [(int(pt.x * w), int(pt.y * h)) for pt in landmarks]
        ear = ear_calc(coords)
        mar = mar_calc(coords)
        updated_eye_states(ear)
        yawn_time_states(mar)
        return [ear, mar, perclos(), yawndur()]
    return None

# ========================== #
#      DATA EXTRACTION       #
# ========================== #
def extract_sequences_from_folder(folder_path, label, seq_length=30):
    features = []
    for file in sorted(os.listdir(folder_path)):
        path = os.path.join(folder_path, file)
        result = image_processing(path)
        if result:
            features.append(result)
    sequences, labels = [], []
    for i in range(0, len(features) - seq_length + 1, seq_length):
        seq = features[i:i + seq_length]
        sequences.append(seq)
        labels.append(label)
    return sequences, labels

# ========================== #
#         LSTM MODEL         #
# ========================== #
class DrowsinessLSTM(nn.Module):
    def __init__(self, input_size=4, hidden_size=128, num_layers=2, output_size=1):
        super(DrowsinessLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc1 = nn.Linear(hidden_size * 2, 32)
        self.fc2 = nn.Linear(32, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        _, (hn, cn) = self.lstm(x)
        hn = hn[-1]  # shape [batch, hidden_size]
        cn = cn[-1]  # shape [batch, hidden_size]
        combined = torch.cat((hn, cn), dim=1)  # shape [batch, 256]
        x = self.fc1(combined)
        x = self.fc2(x)
        return self.sigmoid(x)

# ========================== #
#         TRAINING           #
# ========================== #
def train_lstm_model(X, y, epochs=150, batch_size=16):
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
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

    # Validation
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = (outputs.cpu().numpy() > 0.5).astype(int)
            all_preds.extend(preds)
            all_labels.extend(targets.numpy())

    print("\nClassification Report:")   
    print(classification_report(all_labels, all_preds, digits=4))

    torch.save(model.state_dict(), "drowsiness_lstm_model5.pth")
    print("[INFO] Model saved to 'drowsiness_lstm_model5.pth'")

# ========================== #
#           MAIN             #  
# ========================== #
if __name__ == "__main__":
    seq_len = 30
    awake_X, awake_y = extract_sequences_from_folder("dataset/awake", label=0, seq_length=seq_len)
    drowsy_X, drowsy_y = extract_sequences_from_folder("dataset/drowsy", label=1, seq_length=seq_len)

    X = awake_X + drowsy_X
    y = awake_y + drowsy_y

    np.save("ear_mar_sequences.npy", np.array(X))
    np.save("labels.npy", np.array(y))

    train_lstm_model(X, y)
