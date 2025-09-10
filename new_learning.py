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
from tqdm import tqdm  # Added for progress bars

#==================================================================================
#                    + =============== +
#                    + MEDIAPIPE SETUP +
#                    + =============== +  
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode = False,
    max_num_faces = 1,
    refine_landmarks = True
)

#==================================================================================
#                  + =============================== +
#                  + LANDMARK POINTS FROM MEDIA PIPE +
#                  + =============================== +
left_Eye = [33, 160, 158, 133, 153, 144]
right_Eye = [362, 385, 387, 263, 373, 380]
lips = [61, 291, 13, 14, 81, 84, 178, 17]

FPS = 30 
ear_threshold = 0.21
eye_states = deque(maxlen=FPS * 60)
mar_threshold = 0.70
yawn_time = deque(maxlen=FPS * 7)

#==================================================================================
#                    + ================ +
#                    + EYE-ASPECT-RATIO +
#                    + ================ +  
def euclidean(p1,p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))
    
def ear_clac(landmarks):
    left = [landmarks[i] for i in left_Eye]
    right = [landmarks[i] for i in right_Eye]
    
    def ear(eye):
        A = euclidean(eye[1], eye[5])
        B = euclidean(eye[2], eye[4])
        C = euclidean(eye[0], eye[3])
        return (A + B) / (2.0 * C)
    
    return (ear(left) + ear(right)) / 2.0

#================================================================================== 
#                    + ========================= +
#                    + PERCENTAGE-OF-EYE-CLOSURE +
#                    + ========================= +  
def updated_eye_states(ear,eye_states):
    eye_states.append(1 if ear < ear_threshold else 0)

def perclos(eye_states):
    return sum(eye_states) / len(eye_states) if eye_states else 0

#================================================================================== 
#                    + ================== +
#                    + MOUTH-ASPECT-RATIO +
#                    + ================== +  
def mar_calc(landmarks):
    mouth = [landmarks[i] for i in lips]   
    A = euclidean(mouth[2], mouth[3])
    B = euclidean(mouth[4], mouth[5])
    C = euclidean(mouth[6], mouth[7])
    D = euclidean(mouth[0], mouth[1])
    return (A + B + C) / (2.0 * D)

#==================================================================================
#                    + =========================== +
#                    + MOUTH-ASPECT-RATIO-DURATION +
#                    + =========================== + 
def yawn_time_states(mar, yawn_time):
    yawn_time.append(1 if mar >= mar_threshold else 0)

def yawndur(mar_time):
    return sum(mar_time) / len(mar_time) if mar_time else 0

#================================================================================== 
#                    + ============= +
#                    + PROCESS-IMAGE +
#                    + ============= + 
def image_processing(image_path):
    frame = c.imread(image_path)
    if frame is None:
        return None
    frame_rgb = c.cvtColor(frame, c.COLOR_BGR2RGB)
    results = face_mesh.process(frame_rgb)
    
    if results.multi_face_landmarks:
        h,w,_= frame.shape 
        landmarks = results.multi_face_landmarks[0].landmark
        coords = [(int(pt.x * w), int(pt.y * h)) for pt in landmarks]
        ear = ear_clac(coords)
        mar = mar_calc(coords)
        
        updated_eye_states(ear, eye_states)
        yawn_time_states(mar, yawn_time)
        
        perclos_val = perclos(eye_states)
        yawn_duration = yawndur(yawn_time)

        return [ear, mar, perclos_val, yawn_duration]
    return None

#==================================================================================
#                    + ================== +
#                    + SEQUENCE-EXTRACTON +
#                    + ================== + 
def extract_sequences_from_folder(folder_path, label, seq_length=30):
    features = []
    image_files = sorted(os.listdir(folder_path))

    print(f"[INFO] Processing files in: {folder_path}")
    for file in tqdm(image_files, desc=f"Processing {folder_path}"):
        path = os.path.join(folder_path, file)
        result = image_processing(path)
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

#==================================================================================
#                    + ========== +
#                    + LSTM-MODEL +
#                    + ========== + 

class DrowsinessLSTM(nn.Module):
    def __init__(self, input_size=4, hidden_size=128, num_layers=2, output_size=3, dropout_prob=0.5):
        super(DrowsinessLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout_prob)
        self.dropout = nn.Dropout(dropout_prob) 
        self.fc1 = nn.Linear(hidden_size, 128)
        self.fc2 = nn.Linear(128, output_size)  

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        hn = hn[-1]  
        x = self.dropout(hn)  
        x = self.fc1(x)
        x = self.dropout(x)  
        x = self.fc2(x)  
        return x

def train_lstm_model(X, y, epochs=500, batch_size=16):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    X = torch.tensor(np.array(X), dtype=torch.float32)
    y = torch.tensor(np.array(y), dtype=torch.long)  # <-- integers 0,1,2

    dataset = TensorDataset(X, y)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = DrowsinessLSTM(output_size=3).to(device)
    criterion = nn.CrossEntropyLoss()  # Multi-class
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in tqdm(range(epochs), desc="Training Progress"):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            optimizer.zero_grad()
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
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(targets.numpy())

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, digits=4))

    torch.save(model.state_dict(), "drowsiness_lstm_3class.pth")
    print("[INFO] PyTorch 3-class model saved.")


#==================================================================================
#                                + ========= +
#                                + __MAIN__ +
#                                + ========= +
if __name__ == "__main__":
    seq_len = 90
    awake_path = "dataset/awake"
    mod_drowsy_path = "dataset/mod_drowsy"
    ext_drowsy_path = "dataset/ext_drowsy"

    awake_X, awake_y = extract_sequences_from_folder("dataset/awake", label=0)
    mod_X, mod_y = extract_sequences_from_folder("dataset/mod_drowsy", label=1)
    ext_X, ext_y = extract_sequences_from_folder("dataset/ext_drowsy", label=2)

    X = awake_X + mod_X + ext_X
    y = awake_y + mod_y + ext_y

    np.save("ear_mar_sequences.npy", np.array(X))
    np.save("labels.npy", np.array(y))

    train_lstm_model(X, y)
