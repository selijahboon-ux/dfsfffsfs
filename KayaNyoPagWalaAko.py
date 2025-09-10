import cv2 as c  
import mediapipe as mp
from collections import deque
import numpy as np
import os
import torch 
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import classification_report
#############################################################################
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True
)
#############################################################################
left_Eye = [33, 160, 158, 133, 153, 144]
right_Eye = [362, 385, 387, 263, 373, 380]
lips = [61, 291, 13, 14, 81, 84, 178, 17]
FPS = 30
#############################################################################
def euclidean(p1, p2):
        return np.linalg.norm(np.array(p1) - np.array(p2))
#############################################################################
class EyeTracker:
    def __init__(self, ear_threshold=0.21, eye_states=deque(maxlen=FPS * 10)):
        self.ear_threshold = ear_threshold
        self.eye_states = eye_states
    
    def ear_calc(self,landmarks):
        left = [landmarks[i] for i in left_Eye]
        right = [landmarks[i] for i in right_Eye]

        def ear(eye):
            A = euclidean(eye[1], eye[5])
            B = euclidean(eye[2], eye[4])
            C = euclidean(eye[0], eye[3])
            return (A + B) / (2.0 * C)
        return (ear(left) + ear(right)) / 2.0
    
    def updated_eye_states(self, ear ):
        self.eye_states.append(1 if ear < self.ear_threshold else 0)
    
    def perclos(self):
        return sum(self.eye_states) / len(self.eye_states) if self.eye_states else 0
#############################################################################
class MouthTracker:
    def __init__(self, mar_threshold = 0.60, yawn_time=deque(maxlen=FPS * 7)):
        self.mar_threshold = mar_threshold
        self.yawn_time = yawn_time
    
    def mar_calc(self,landmarks):
        mouth = [landmarks[i] for i in lips]
        A = euclidean(mouth[2], mouth[3])
        B = euclidean(mouth[4], mouth[5])
        C = euclidean(mouth[6], mouth[7])
        D = euclidean(mouth[0], mouth[1])
        return (A + B + C) / (2.0 * D)

    def yawn_time_states(self,mar):
        self.yawn_time.append(1 if mar >= self.mar_threshold else 0)

    def yawndur(self):
        return sum(self.yawn_time) / len(self.yawn_time) if self.yawn_time else 0
#############################################################################
def image_processing(image_path,eye_tracker,mouth_tracker):
    frame = c.imread(image_path)
    frame = c.resize(frame, (640, 360))  
    if frame is None:
        return None
    frame_rgb = c.cvtColor(frame, c.COLOR_BGR2RGB)
    results = face_mesh.process(frame_rgb)
    
    if results.multi_face_landmarks:
        h, w, _ = frame.shape
        landmarks = results.multi_face_landmarks[0].landmark
        coords = [(int(pt.x * w), int(pt.y * h)) for pt in landmarks]
        ear = eye_tracker.ear_calc(coords)
        mar = mouth_tracker.mar_calc(coords)

        eye_tracker.updated_eye_states(ear)
        mouth_tracker.yawn_time_states(mar)
        return [ear, mar, eye_tracker.perclos(), mouth_tracker.yawndur()]
    return None
#############################################################################
def extract_sequences_from_folder(folder_path, label, seq_length=30):
    eye_tracker = EyeTracker()
    mouth_tracker = MouthTracker()
    features = []
    for file in tqdm(sorted(os.listdir(folder_path)), desc="Processing folder", unit="file", ncols=80):
        path = os.path.join(folder_path, file)
        result = image_processing(path, eye_tracker, mouth_tracker)
        if result:
            features.append(result)
    sequences, labels = [], []
    for i in range(0, len(features) - seq_length + 1, seq_length):
        seq = features[i:i + seq_length]
        sequences.append(seq)
        labels.append(label)
    return sequences, labels
#############################################################################
class DrowsinessLSTM(nn.Module):
    def __init__(self, input_size=4, hidden_size=128, num_layers=2, output_size=1):
        super(DrowsinessLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers)
        self.fc1 = nn.Linear(hidden_size, 128)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        _, (hn, _) = self.lstm(x)  
        x = hn.squeeze(0)
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.dropout(x)        
        x = self.fc2(x)
        return self.sigmoid(x)

#############################################################################
def train_lstm_model(X, y, epochs=500, batch_size=64):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
   
    X = torch.tensor(np.array(X), dtype=torch.float32)
    y = torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(1)  # Ensure shape [batch, 1]

    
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
        total_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)

           
            targets = targets.view_as(outputs)

            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")  

   
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)

            
            preds = (outputs > 0.5).int().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(targets.view_as(outputs).cpu().numpy())

    
    
    print("\nClassification Report:")   
    print(classification_report(all_labels, all_preds, digits=4))

   
    torch.save(model.state_dict(), "drowsiness_lstm_model.pth")
    print("[INFO] Model saved to 'drowsiness_lstm_model.pth'")

#############################################################################
if __name__ == "__main__":
    seq_len = 40
    awake_X, awake_y = extract_sequences_from_folder("dataset/awake", label=0, seq_length=seq_len)
    drowsy_X, drowsy_y = extract_sequences_from_folder("dataset/drowsy", label=1, seq_length=seq_len)

    X = np.array(awake_X + drowsy_X, dtype=np.float32)
    y = np.array(awake_y + drowsy_y, dtype=np.float32)

    np.save("ear_mar_sequences.npy", X)
    np.save("labels.npy", y)

    # Convert to PyTorch tensors
    X_tensor = torch.tensor(X)  # [num_samples, seq_len, 4]
    y_tensor = torch.tensor(y).unsqueeze(1)  # [num_samples, 1]

    dataset = TensorDataset(X_tensor, y_tensor)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)

    model = DrowsinessLSTM()
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_lstm_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device, num_epochs=50)

    # Save the trained model
    torch.save(model.state_dict(), "drowsiness_lstm_model.pth")
    print("✅ Model saved to 'drowsiness_lstm_model.pth'")
