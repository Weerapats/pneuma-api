from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import joblib
import tensorflow as tf
import json

app = FastAPI(title="PNEUMA Hypoglycemia Prediction API")

# โหลด model + scaler + config
model = tf.keras.models.load_model("pneuma_lstm_multi.h5")
scaler = joblib.load("pneuma_scaler.pkl")
config = json.load(open("pneuma_config.json"))

WINDOW = config["window"]
FEATURES = config["features"]
HORIZONS = config["horizons"]

n_features = len(FEATURES)

# แบบฟอร์ม payload ที่คาดหวัง
class SequencePayload(BaseModel):
    sequence: list[list[float]]  # 12 x n_features

@app.get("/")
def root():
    return {"status": "ok", "message": "PNEUMA API running"}

@app.post("/predict")
def predict(payload: SequencePayload):
    # แปลงเป็น numpy
    seq = np.array(payload.sequence, dtype=np.float32)

    # 1) เช็ก shape ให้ถูกต้องก่อน
    if seq.shape != (WINDOW, n_features):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid input shape. Expected ({WINDOW}, {n_features}), got {seq.shape}"
        )

    # 2) scale: scaler ถูกเทรนบน 2D (N, features)
    seq_scaled = scaler.transform(seq)          # (window, features)
    seq_3d = np.expand_dims(seq_scaled, axis=0) # (1, window, features)

    # 3) predict
    preds = model.predict(seq_3d)[0]  # (len(HORIZONS),)

    # 4) map horizon → prediction
    result = {h: float(preds[i]) for i, h in enumerate(HORIZONS)}

    # 5) Policy engine (ตัวอย่างคร่าว ๆ)
    # ใช้ 15 นาที กับ 30 นาทีเป็นหลัก
    idx_15 = HORIZONS.index("15m") if "15m" in HORIZONS else 2
    idx_30 = HORIZONS.index("30m") if "30m" in HORIZONS else 3

    risk_15 = preds[idx_15]
    risk_30 = preds[idx_30]

    if risk_15 > 0.8 or risk_30 > 0.7:
        result["risk_level"] = "HIGH"
    elif risk_15 > 0.4 or risk_30 > 0.4:
        result["risk_level"] = "MEDIUM"
    else:
        result["risk_level"] = "LOW"

    return result
