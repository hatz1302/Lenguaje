import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from joblib import dump

CSV_FILE = "landmarks.csv"
data = pd.read_csv(CSV_FILE)
X = data.drop('label', axis=1)
y = data['label']

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

dump(encoder, 'label_encoder.joblib')

num_classes = len(encoder.classes_)
print(f"Número de clases detectadas: {num_classes}")

X_reshaped = X.values.reshape(-1, 21, 3)
X_train, X_test, y_train, y_test = train_test_split(
    X_reshaped, y_categorical, test_size=0.2, random_state=42, stratify=y_categorical
)

print(f"Datos de entrenamiento: {X_train.shape}, Datos de prueba: {X_test.shape}")

model = Sequential([
    Input(shape=(21, 3)),   
    Conv1D(64, kernel_size=3, activation='relu'),
    Conv1D(64, kernel_size=3, activation='relu'),
    MaxPooling1D(pool_size=2),
    Conv1D(128, kernel_size=3, activation='relu'),
    Conv1D(128, kernel_size=3, activation='relu'),
    MaxPooling1D(pool_size=2),
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax') 
])
model.summary()

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

history = model.fit(
    X_train, y_train,
    
    epochs=50, 
    batch_size=32,
    validation_data=(X_test, y_test)
)

loss, accuracy = model.evaluate(X_test, y_test)
print(f"\nPrecisión del modelo en datos de prueba: {accuracy * 100:.2f}%")

MODEL_SAVE_PATH = "sign_language_model.h5"
model.save(MODEL_SAVE_PATH)
print(f"Modelo guardado en: {MODEL_SAVE_PATH}")
print("¡Entrenamiento completado!")