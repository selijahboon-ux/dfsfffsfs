import cv2
import mediapipe as mp

# Initialize MediaPipe Face Detection and Face Mesh
mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh

face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)

# Drawing utilities
mp_drawing = mp.solutions.drawing_utils
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

# Smoothing variables (Exponential Moving Average)
alpha = 0.2  # Smoothing factor
prev_x1, prev_y1, prev_x2, prev_y2 = None, None, None, None

# Open the webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect face
    detection_results = face_detection.process(rgb_frame)

    if detection_results.detections:
        for detection in detection_results.detections:
            bbox = detection.location_data.relative_bounding_box
            x, y, bw, bh = bbox.xmin, bbox.ymin, bbox.width, bbox.height

            # Convert to pixel coordinates
            raw_x1 = max(int(x * w), 0)
            raw_y1 = max(int(y * h), 0)
            raw_x2 = min(int((x + bw) * w), w)
            raw_y2 = min(int((y + bh) * h), h)

            # Padding
            pad = 200
            raw_x1 = max(raw_x1 - pad, 0)
            raw_y1 = max(raw_y1 - pad, 0)
            raw_x2 = min(raw_x2 + pad, w)
            raw_y2 = min(raw_y2 + pad, h)

            # Initialize previous values
            if prev_x1 is None:
                prev_x1, prev_y1, prev_x2, prev_y2 = raw_x1, raw_y1, raw_x2, raw_y2

            # Apply exponential moving average
            x1 = int(alpha * raw_x1 + (1 - alpha) * prev_x1)
            y1 = int(alpha * raw_y1 + (1 - alpha) * prev_y1)
            x2 = int(alpha * raw_x2 + (1 - alpha) * prev_x2)
            y2 = int(alpha * raw_y2 + (1 - alpha) * prev_y2)

            # Update previous values
            prev_x1, prev_y1, prev_x2, prev_y2 = x1, y1, x2, y2

            # Crop and zoom into the face
            face_crop = frame[y1:y2, x1:x2]
            zoomed_frame = cv2.resize(face_crop, (w, h))

            # Process face mesh on the zoomed frame
            zoomed_rgb = cv2.cvtColor(zoomed_frame, cv2.COLOR_BGR2RGB)
            mesh_results = face_mesh.process(zoomed_rgb)

            if mesh_results.multi_face_landmarks:
                for face_landmarks in mesh_results.multi_face_landmarks:
                    mp_drawing.draw_landmarks(
                        image=zoomed_frame,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=drawing_spec
                    )

            cv2.imshow('Zoomed Face Mesh', zoomed_frame)
            break  # Process only first detected face
    else:
        # Reset previous values when no face is detected
        prev_x1, prev_y1, prev_x2, prev_y2 = None, None, None, None
        cv2.imshow('Zoomed Face Mesh', frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
