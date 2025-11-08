import io, os
from flask import Flask, request, jsonify
from PIL import Image
import torch
from ultralytics import YOLO

# Model and settings
MODEL_PATH = os.environ.get("MODEL_PATH", "best.pt")
CONF = float(os.environ.get("CONF", "0.25"))

app = Flask(__name__)

# Load model one time
model = YOLO(MODEL_PATH)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

@app.get("/")
def home():
    return jsonify({
        "status": "ok",
        "device": device,
        "model": os.path.basename(MODEL_PATH),
        "conf": CONF
    })

@app.post("/predict")
def predict():
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "Please upload an image as 'file'"}), 400
    
    img = Image.open(io.BytesIO(file.read())).convert("RGB")
    results = model.predict(img, conf=CONF)
    detections = []
    for box in results[0].boxes:
        xyxy = box.xyxy[0].tolist()
        conf = float(box.conf)
        cls_id = int(box.cls)
        name = results[0].names[cls_id]
        detections.append({
            "bbox": xyxy,
            "confidence": conf,
            "class_id": cls_id,
            "class_name": name
        })
    return jsonify({"detections": detections})

