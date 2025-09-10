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

class Eye_Tracker:
    def __init__(self, ear_landmarks,  eye_states,ear_threshold=0.21,) :
        self.ear_landmarks = ear_landmarks
        