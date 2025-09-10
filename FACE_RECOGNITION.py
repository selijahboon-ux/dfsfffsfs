import cv2
from deepface import DeepFace
from scipy.spatial.distance import cosine
import os
import numpy as np

# Folder containing known face images
folder_path = "faces"

# Load all known face embeddings once
print("Loading known faces...")

known_embeddings = []
known_names = []

for filename in os.listdir(folder_path):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        path = os.path.join(folder_path, filename)
        try:
            embedding = DeepFace.represent(img_path=path, model_name="SFace")[0]["embedding"]
            known_embeddings.append(embedding)
            known_names.append(filename)
            print(f"Loaded: {filename}")
        except Exception as e:
            print(f"Skipping {filename} due to error: {e}")

print("All known faces loaded.\n")

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not found!")
    exit()

print("Starting real-time face matching...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Live Feed", frame)

    key = cv2.waitKey(1) & 0xFF

    if cv2.imwrite("live.jpg", frame):
        print("Captured image. Extracting features...")

        try:
            live_embedding = DeepFace.represent(img_path="live.jpg", model_name="SFace")[0]["embedding"]
            
        except Exception as e:
            print("❌ Face not detected in live image:", e)
            continue

        matched = False
        min_distance = float("inf")
        matched_name = "Unknown"

        for i, ref_embedding in enumerate(known_embeddings):
            dist = cosine(live_embedding, ref_embedding)
            if dist < 0.6:  # Adjust threshold as needed
                matched = True
                if dist < min_distance:
                    min_distance = dist
                    matched_name = known_names[i]

        if matched:
            print(f"✅ Face Match Found: {matched_name} | Distance: {min_distance:.4f}")
            break
        else:
            print("❌ No matching face found.")

    elif key == ord('q'):  
        break

cap.release()
cv2.destroyAllWindows()
