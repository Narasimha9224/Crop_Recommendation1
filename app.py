import json
import joblib
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify
from flask_cors import CORS

MODEL_PATH = Path("model/crop_model.pkl")
CLASSES_PATH = Path("model/label_classes.json")

app = Flask(__name__)
CORS(app)

model = None
classes = None

def load_artifacts():
    global model, classes
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Train first: python train_model.py")
    model = joblib.load(MODEL_PATH)
    classes = json.loads(CLASSES_PATH.read_text()) if CLASSES_PATH.exists() else None

load_artifacts()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict():
    data = request.get_json(force=True)

    # Validate inputs
    required = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        X = np.array([[
            float(data["N"]),
            float(data["P"]),
            float(data["K"]),
            float(data["temperature"]),
            float(data["humidity"]),
            float(data["ph"]),
            float(data["rainfall"])
        ]])

        pred = model.predict(X)[0]

        # Confidence (probability)
        proba = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            best_idx = int(np.argmax(probs))
            proba = float(probs[best_idx])

        return jsonify({
            "recommended_crop": pred,
            "confidence": round(proba, 4) if proba is not None else None
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)