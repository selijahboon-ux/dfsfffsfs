import cv2 as c  
import mediapipe as mp
from collections import deque
import numpy as np
import os
import torch 
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.metrics import accuracy_score

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,max_num_faces=1,refine_landmarks=True)    

left_Eye = [33, 160, 158, 133, 153, 144]
right_Eye = [362, 385, 387, 263, 373, 380]
lips = [61, 291, 13, 14, 81, 84, 178, 17]    


def eyes_visible(landmarks):
    try:
        return all(landmarks[i].visibility > 0.5 for i in left_Eye + right_Eye)
    except:
        return False

def mouth_visible(landmarks):
    try:
        return all(landmarks[i].visibility > 0.5 for i in lips)
    except:
        return False
        
class Features:
    def __init__(self,ear_threshold=0.21,mar_threshold=0.60,tilt_threshold=20,seq_length=30,FPS=30,blink_counts=0):
        self.tilt_threshold = tilt_threshold
        self.ear_threshold = ear_threshold
        self.mar_threshold = mar_threshold  
        self.sequence_length = seq_length
        self.blink_counter = blink_counts
        self.eye_closed = False
        self.fps = FPS
        
        self.head_states = deque(maxlen=self.sequence_length)
        self.eye_states = deque(maxlen=self.sequence_length)
        self.blink_states = deque(maxlen=self.sequence_length)
        self.mouth_states = deque(maxlen=self.sequence_length)
                
    def euclidean(self,p1,p2):
        return np.linalg.norm(np.array(p1)-np.array(p2))
    
    def ear_computation(self,landmarks):
        left = [landmarks[i] for i in left_Eye]
        right = [landmarks[i] for i in right_Eye]
        
        def ear(eye):
            A = self.euclidean(eye[1], eye[5])
            B = self.euclidean(eye[2], eye[4])
            C = self.euclidean(eye[0], eye[3])
            return (A + B) / (2.0 * C)
        return (ear(left) + ear(right)) / 2.0
             
    def count_blinks(self,ear):
       if ear < self.ear_threshold and not self.eye_closed:
           self.eye_closed = True
       elif ear >= self.ear_threshold and self.eye_closed:
           self.blink_counter +=1
           self.eye_closed = False
   
    def mar_computation(self,landmarks):
        mouth = [landmarks[i] for i in lips]
        A = self.euclidean(mouth[2], mouth[3])
        B = self.euclidean(mouth[4], mouth[5])
        C = self.euclidean(mouth[6], mouth[7])
        D = self.euclidean(mouth[0], mouth[1])
        return (A + B + C) / (2.0 * D)
    
    def updated_head_state(self,pitch):
        self.head_states.append(1 if abs(pitch) < self.tilt_threshold else 0)
    
    def hpe(self):
        return sum(self.head_states)/len(self.head_states) if self.head_states else 0 
        
    def updated_eye_states(self,ear):
        self.eye_states.append(1 if ear < self.ear_threshold else 0)
    
    def perclos(self):
        return sum(self.eye_states)/len(self.eye_states) if self.eye_states else 0
    
    def get_blink_count(self):
        return self.blink_counter
    
    def updated_mouth_states(self,mar):
        self.mouth_states.append(1 if mar >= self.mar_threshold else 0)

    def yawn_duration(self):
        return sum(self.mouth_states)/len(self.mouth_states) if self.mouth_states else 0

        
def image_processing(image_path, features):
    frame = c.imread(image_path)
    if frame is None:
        return None 
    rgb_frame = c.cvtColor(frame, c.COLOR_BGR2RGB)
    result = face_mesh.process(rgb_frame) 
    
    if result.multi_face_landmarks:
        h,w,_=frame.shape
        landmarks = result.multi_face_landmarks[0].landmark
        coords = [(int(pt.x*w),int(pt.y*h)) for pt in landmarks]
        ear = features.ear_computation(coords)
        mar = features.mar_computation(coords)
        
        if eyes_visible(landmarks):
            features.updated_eye_states(ear)
            features.count_blinks(ear)
        else: 
            ear = None

        if mouth_visible(landmarks):
            features.updated_mouth_states(mar)
        else:
            mar = None
         
        model_points = np.array([
            (0.0, 0.0, 0.0),             
            (0.0, -63.6, -12.5),         
            (43.3, 32.7, -26.0),         
            (-43.3, 32.7, -26.0),        
            (28.9, -28.9, -24.1),        
            (-28.9, -28.9, -24.1)        
        ], dtype='double')

        image_points = np.array([
        coords[1],   
        coords[152], 
        coords[263], 
        coords[33],  
        coords[287], 
        coords[57]   
     ], dtype="double")
        
        focal_length = w
        center = (w/2,h/2)
        camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
        ], dtype='double')
        dist_coeffs = np.zeros((4, 1))
        
        success, rotation_vector,_=c.solvePnP(model_points,image_points,camera_matrix,dist_coeffs,flags=c.SOLVEPNP_ITERATIVE)
        if success:
            rotation_mat,_ = c.Rodrigues(rotation_vector)
            pose_mat = c.hconcat((rotation_mat,np.zeros((3,1))))
            _, _, _, _, _, _, euler_angles = c.decomposeProjectionMatrix(pose_mat)
            pitch = float(euler_angles[0].item())
        features.updated_head_state(pitch)
        return [pitch,ear,mar,features.perclos(),features.yawn_duration(),features.get_blink_count()]
    return None   
 
def extract_sequences_from_folder(folder_path, label, seq_length=30):
    features = Features(seq_length=seq_length)
    sequences = []
    labels = []
    temp_sequence = []

    image_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.png'))])
    
    for file in tqdm(image_files, desc=f"Processing {os.path.basename(folder_path)}"):
        path = os.path.join(folder_path, file)
        feature_vector = image_processing(path, features)

        if feature_vector is not None:
            temp_sequence.append(feature_vector)
            
            if len(temp_sequence) == seq_length:
                sequences.append(temp_sequence.copy())
                labels.append(label)
                temp_sequence.pop(0)  
        else:
            temp_sequence.clear() 

    return sequences, labels

 
class DrowsinessLstm(nn.Module):
    def __init__(self, input_size=6, hidden_size=64, output_size=1, num_layers=1):
        super(DrowsinessLstm, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(32, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        _, (hn, _) = self.lstm(x)  
        x = hn[-1]
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return self.sigmoid(x)  


def train_lstm_model(X_train, y_train, X_val, y_val, epochs=500, batch_size=64, lr=0.001, clip_value=1.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = DrowsinessLstm().to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    best_loss = float('inf')
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    model.train()

    for epoch in range(epochs):
        total_train_loss = 0.0
        train_preds = []
        train_labels = []

        
        for batch_X, batch_y in tqdm(train_loader, desc=f"[Train] Epoch {epoch+1}/{epochs}", leave=False):
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            output = model(batch_X)
            loss = criterion(output, batch_y.float())
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), clip_value)
            optimizer.step()

            total_train_loss += loss.item()
            train_preds.extend((output > 0.5).int().cpu().numpy().flatten())
            train_labels.extend(batch_y.cpu().numpy().flatten())

        avg_train_loss = total_train_loss / len(train_loader)
        train_acc = accuracy_score(train_labels, train_preds)
        train_losses.append(avg_train_loss)
        train_accuracies.append(train_acc)

        
        model.eval()
        total_val_loss = 0.0
        val_preds = []
        val_labels = []

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                output = model(batch_X)
                loss = criterion(output, batch_y.float())

                total_val_loss += loss.item()
                val_preds.extend((output > 0.5).int().cpu().numpy().flatten())
                val_labels.extend(batch_y.cpu().numpy().flatten())

        avg_val_loss = total_val_loss / len(val_loader)
        val_acc = accuracy_score(val_labels, val_preds)
        val_losses.append(avg_val_loss)
        val_accuracies.append(val_acc)

        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f} - Train Acc: {train_acc:.4f} | Val Loss: {avg_val_loss:.4f} - Val Acc: {val_acc:.4f}")
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), "best_drowsiness_model.pth")

        model.train()

    
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.title("Loss Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label="Train Acc")
    plt.plot(val_accuracies, label="Val Acc")
    plt.title("Accuracy Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_plot.png")
    plt.show()

    print("Training complete. Best Val Loss:", best_loss)
    return model


if __name__ == "__main__":
    seq_len = 30

    dataset_paths = [
        ("datasets/awake_without_sunglasses", 0),
        ("datasets/awake_with_sunglasses", 0),
        ("datasets/drowsy_without_sunglasses", 1),
        ("datasets/drowsy_with_sunglasses", 1)
    ]

    all_X = []
    all_y = []

    for path, label in tqdm(dataset_paths, desc="Total Dataset Loading", unit="folder"):
        sequences, labels = extract_sequences_from_folder(path, label=label, seq_length=seq_len)
        all_X.extend(sequences)
        all_y.extend(labels)

    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.float32)

    X, y = shuffle(X, y, random_state=42)

    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    X_train_tensor = torch.tensor(X_train)
    y_train_tensor = torch.tensor(y_train).view(-1, 1)
    X_val_tensor = torch.tensor(X_val)
    y_val_tensor = torch.tensor(y_val).view(-1, 1)

    trained_model = train_lstm_model(X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor)


    