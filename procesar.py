import os
import cv2
import mediapipe as mp 
import csv
import numpy as np

DATASET_PATH = "data/asl_alphabet_train"  
CSV_FILE = "landmarks.csv"
MODEL_PATH = 'hand_landmarker.task' 
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=True,       
    max_num_hands=1,              
    min_detection_confidence=0.5
)

header = ['label']
for i in range(21):
    header.extend([f'x{i}', f'y{i}', f'z{i}'])

with open(CSV_FILE, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(header)  
    labels = sorted(os.listdir(DATASET_PATH))
    for label in labels:
        label_path = os.path.join(DATASET_PATH, label)
        if not os.path.isdir(label_path):
            continue
        print(f"Procesando etiqueta: {label}")

        for image_name in os.listdir(label_path):
            image_path = os.path.join(label_path, image_name)

            image = cv2.imread(image_path)
            if image is None:
                print(f"  Error cargando imagen: {image_name}")
                continue

            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(image_rgb)
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                wrist_coords = hand_landmarks.landmark[0]
                row = [label]
                for landmark in hand_landmarks.landmark:
                    row.append(landmark.x - wrist_coords.x)
                    row.append(landmark.y - wrist_coords.y)
                    row.append(landmark.z - wrist_coords.z)
                writer.writerow(row)

hands.close()
print("¡Pre-procesamiento completado!")
print(f"Datos guardados en: {CSV_FILE}")