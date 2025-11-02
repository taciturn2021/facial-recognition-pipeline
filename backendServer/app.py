from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from flask import Flask, jsonify, request

import recognition


app = Flask(__name__)

# Global state (lazy-loaded)
MODEL: Optional[object] = None
EMBEDDINGS_DB: Optional[dict] = None
DETECTOR: Optional[object] = None


def model_dir() -> Path:
    return Path(__file__).resolve().parent / "model"


def ensure_loaded() -> dict:
    global MODEL, EMBEDDINGS_DB, DETECTOR

    status = {
        "model_loaded": MODEL is not None,
        "embeddings_loaded": EMBEDDINGS_DB is not None,
        "detector_loaded": DETECTOR is not None,
    }

    # Load detector
    if DETECTOR is None:
        try:
            DETECTOR = recognition.load_face_detector()
            status["detector_loaded"] = True
        except Exception as e:
            status["detector_error"] = str(e)

    # Load model
    if MODEL is None:
        try:
            model_path = model_dir() / "feature_extractor.h5"
            MODEL = recognition.load_feature_extractor(model_path)
            status["model_loaded"] = True
        except Exception as e:
            status["model_error"] = str(e)

    # Load embeddings
    if EMBEDDINGS_DB is None:
        try:
            embeddings_path = model_dir() / "face_embeddings.json"
            EMBEDDINGS_DB = recognition.load_embeddings_db(embeddings_path)
            status["embeddings_loaded"] = True
            status["people_count"] = len(EMBEDDINGS_DB)
        except Exception as e:
            status["embeddings_error"] = str(e)

    return status


@app.get("/healthz")
def healthz():
    status = ensure_loaded()
    return jsonify({"status": "ok", **status})


@app.post("/recognize")
def recognize_endpoint():
    status = ensure_loaded()
    if not (status.get("model_loaded") and status.get("embeddings_loaded") and status.get("detector_loaded")):
        return jsonify({"status": "error", "error": "Model/embeddings/detector not loaded", "details": status}), 503

    if "image" not in request.files:
        return jsonify({"status": "error", "error": "Missing 'image' file field (multipart/form-data)"}), 400

    file_storage = request.files["image"]
    data = file_storage.read()
    if not data:
        return jsonify({"status": "error", "error": "Empty image payload"}), 400

    # Decode to OpenCV image
    np_bytes = np.frombuffer(data, dtype=np.uint8)
    image_bgr = cv2.imdecode(np_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        return jsonify({"status": "error", "error": "Failed to decode image"}), 400

    # Parameters
    try:
        conf = float(request.args.get("confidence", request.form.get("confidence", 0.5)))
        thr = float(request.args.get("threshold", request.form.get("threshold", 0.6)))
    except ValueError:
        return jsonify({"status": "error", "error": "Invalid 'confidence' or 'threshold'"}), 400

    result = recognition.recognize(
        image_bgr=image_bgr,
        detector=DETECTOR,  # type: ignore[arg-type]
        feature_extractor=MODEL,  # type: ignore[arg-type]
        db=EMBEDDINGS_DB,  # type: ignore[arg-type]
        conf_threshold=conf,
        accept_threshold=thr,
    )

    return jsonify(result)


if __name__ == "__main__":
    # Bind to all interfaces for device testing; adjust port as needed
    app.run(host="0.0.0.0", port=8000, debug=False)


