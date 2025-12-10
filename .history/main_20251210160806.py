from fastapi import FastAPI
import numpy as np
import joblib
import tensorflow as tf
import json

app = FastAPI()

# โหลด model + scaler + config
model = tf.keras.models.load_model("pneuma_lstm_multi.h5")
scaler = joblib.load("pneuma_scaler.pkl")
config = json.load(open("pneuma_config.json"))

WINDOW = config["window"]
FEATURES = config["features"]
HORIZONS = config["horizons"]

@app.post("/predict")
def predict(payload: dict):
    seq = np.array(payload["sequence"], dtype=np.float32)

    # reshape → (1, window, features)
    seq = scaler.transform(seq)
    seq = np.expand_dims(seq, axis=0)

    # คำนวณผล
    preds = model.predict(seq)[0]

    # map horizon → prediction
    result = {h: float(preds[i]) for i, h in enumerate(HORIZONS)}

    # Policy engine (ตัวอย่าง)
    if preds[2] > 0.6:    # 15m
        result["risk_level"] = "HIGH"
    else:
        result["risk_level"] = "LOW"

    return result
