import uvicorn
import numpy as np
import tensorflow as tf
from joblib import load
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],  
    allow_headers=["*"],  
)

try:
    model = tf.keras.models.load_model("sign_language_model.h5")
    encoder = load("label_encoder.joblib")
    print("Modelos cargados exitosamente.")
except Exception as e:
    print(f"Error cargando modelos: {e}")
    model = None
    encoder = None

class LandmarkInput(BaseModel):
    landmarks: list[float]

@app.post("/predict")
def predict_sign(data: LandmarkInput):
    """
    Recibe los 63 landmarks de la mano y devuelve la predicción.
    """
    if model is None or encoder is None:
        return {"error": "Modelos no están cargados."}

    try:
        coords = np.array(data.landmarks)
        wrist_coords = coords[0:3] 
        normalized_coords = []
        for i in range(0, 63, 3):
            normalized_coords.append(coords[i] - wrist_coords[0])
            normalized_coords.append(coords[i+1] - wrist_coords[1])
            normalized_coords.append(coords[i+2] - wrist_coords[2])

        input_data = np.array(normalized_coords).reshape(1, 21, 3)
        prediction = model.predict(input_data, verbose=0)[0]
        class_index = np.argmax(prediction)
        confidence = float(prediction[class_index])

        prediction_label = encoder.inverse_transform([class_index])[0]
        
        return {
            "prediction": prediction_label,
            "confidence": confidence
        }

    except Exception as e:
        return {"error": f"Error durante la predicción: {str(e)}"}

if __name__ == "__main__":
    print("Iniciando servidor FastAPI en http://127.0.0.1:8000")
    uvicorn.run(
        "apy:app",  
        host="127.0.0.1",
        port=8000,
        reload=True  
    )