import os
import cv2
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Model load karo
MODEL_PATH = "best_mask_model.h5"
model = load_model(MODEL_PATH)

def predict_image(img_bytes):
    # Bytes se image ko OpenCV format mein convert karo
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Bilkul wahi preprocessing jo tumne predict.py mein ki thi
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = float(model.predict(img, verbose=0)[0][0])

    if prediction < 0.5:
        label = "With Mask ✅"
        confidence = (1 - prediction) * 100
        status = "success"
    else:
        label = "Without Mask ❌"
        confidence = prediction * 100
        status = "danger"

    return label, f"{confidence:.2f}%", status

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    status = None
    filename = None

    if request.method == "POST":
        file = request.files.get("file")
        if file and file.filename != "":
            filename = file.filename
            img_bytes = file.read()
            prediction, confidence, status = predict_image(img_bytes)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        status=status,
        filename=filename
    )

if __name__ == "__main__":
    app.run(debug=True)