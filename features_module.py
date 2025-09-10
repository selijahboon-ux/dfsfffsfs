import numpy as np
from collections import deque

# Define your eye and lip landmark indices (replace with your actual values)
left_Eye = [33, 160, 158, 133, 153, 144]
right_Eye = [362, 385, 387, 263, 373, 380]
lips = [61, 291, 81, 178, 13, 14, 312, 308]

class Features:
    def __init__(self, ear_threshold=0.21, mar_threshold=0.60, tilt_threshold=20, seq_length=30, FPS=30, blink_counts=0):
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

    def euclidean(self, p1, p2):
        return np.linalg.norm(np.array(p1) - np.array(p2))

    def ear_computation(self, landmarks):
        left = [landmarks[i] for i in left_Eye]
        right = [landmarks[i] for i in right_Eye]
        def ear(eye):
            A = self.euclidean(eye[1], eye[5])
            B = self.euclidean(eye[2], eye[4])
            C = self.euclidean(eye[0], eye[3])
            return (A + B) / (2.0 * C)
        return (ear(left) + ear(right)) / 2.0

    def count_blinks(self, ear):
        if ear < self.ear_threshold and not self.eye_closed:
            self.eye_closed = True
        elif ear >= self.ear_threshold and self.eye_closed:
            self.blink_counter += 1
            self.eye_closed = False

    def mar_computation(self, landmarks):
        mouth = [landmarks[i] for i in lips]
        A = self.euclidean(mouth[2], mouth[3])
        B = self.euclidean(mouth[4], mouth[5])
        C = self.euclidean(mouth[6], mouth[7])
        D = self.euclidean(mouth[0], mouth[1])
        return (A + B + C) / (2.0 * D)

    def updated_head_state(self, pitch):
        self.head_states.append(1 if abs(pitch) < self.tilt_threshold else 0)

    def hpe(self):
        return sum(self.head_states) / len(self.head_states) if self.head_states else 0

    def updated_eye_states(self, ear):
        self.eye_states.append(1 if ear < self.ear_threshold else 0)

    def perclos(self):
        return sum(self.eye_states) / len(self.eye_states) if self.eye_states else 0

    def get_blink_count(self):
        return self.blink_counter

    def updated_mouth_states(self, mar):
        self.mouth_states.append(1 if mar >= self.mar_threshold else 0)

    def yawn_duration(self):
        return sum(self.mouth_states) / len(self.mouth_states) if self.mouth_states else 0
