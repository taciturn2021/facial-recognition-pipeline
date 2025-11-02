from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import os
# Force CPU-only execution (no GPU required/present)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # reduce TF logging noise

try:
    import tensorflow as tf
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
except Exception as import_error:
    raise RuntimeError(
        f"Failed to import TensorFlow/Keras: {import_error}. Install dependencies from server/requirements.txt"
    )

# Best-effort GPU disable at TF level (safe if no GPUs)
try:
    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass


# Paths
THIS_DIR = Path(__file__).resolve().parent
SERVER_ROOT = THIS_DIR
DEFAULT_MODEL_DIR = SERVER_ROOT / "model"
DEFAULT_DETECTOR_DIR = SERVER_ROOT / "detector"


def verify_detector_files(detector_dir: Path) -> Tuple[Path, Path]:
    prototxt = detector_dir / "deploy.prototxt"
    caffemodel = detector_dir / "res10_300x300_ssd_iter_140000.caffemodel"
    missing: List[str] = []
    if not prototxt.exists():
        missing.append(str(prototxt))
    if not caffemodel.exists():
        missing.append(str(caffemodel))
    if missing:
        raise FileNotFoundError(
            "OpenCV DNN face detector files not found in 'server/detector':\n  - "
            + "\n  - ".join(missing)
        )
    return prototxt, caffemodel


def resolve_detector_dir() -> Path:
    # Only allow detector inside server/detector
    return DEFAULT_DETECTOR_DIR


def load_face_detector() -> cv2.dnn_Net:
    detector_dir = resolve_detector_dir()
    prototxt, caffemodel = verify_detector_files(detector_dir)
    net = cv2.dnn.readNetFromCaffe(str(prototxt), str(caffemodel))
    return net


def detect_primary_face_bbox(
    image_bgr: np.ndarray,
    net: cv2.dnn_Net,
    confidence_threshold: float,
) -> Optional[Tuple[int, int, int, int]]:
    (h, w) = image_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(image_bgr, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    best_conf = -1.0
    best_bbox: Optional[Tuple[int, int, int, int]] = None

    for i in range(0, detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence < confidence_threshold:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (x1, y1, x2, y2) = box.astype("int")
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        if confidence > best_conf:
            best_conf = confidence
            best_bbox = (x1, y1, x2, y2)

    return best_bbox


def preprocess_face_for_mobilenet(face_bgr: np.ndarray) -> np.ndarray:
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_rgb = cv2.resize(face_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    face_rgb = face_rgb.astype("float32")
    face_pre = preprocess_input(face_rgb)
    return np.expand_dims(face_pre, axis=0)


def load_feature_extractor(model_path: Path) -> tf.keras.Model:
    return tf.keras.models.load_model(str(model_path))


def l2_normalize(vectors: np.ndarray, axis: int = 1, eps: float = 1e-10) -> np.ndarray:
    norms = np.linalg.norm(vectors, ord=2, axis=axis, keepdims=True)
    return vectors / np.maximum(norms, eps)


def load_embeddings_db(embeddings_path: Path) -> Dict[str, np.ndarray]:
    with embeddings_path.open("r", encoding="utf-8") as f:
        raw: Dict[str, List[List[float]]] = json.load(f)
    db: Dict[str, np.ndarray] = {}
    for person, vectors in raw.items():
        if not vectors:
            db[person] = np.zeros((0, 1280), dtype=np.float32)
            continue
        arr = np.asarray(vectors, dtype=np.float32)
        db[person] = l2_normalize(arr, axis=1)
    return db


def compute_best_match(
    query_embedding: np.ndarray,
    db: Dict[str, np.ndarray],
) -> Tuple[Optional[str], float]:
    if not db:
        return None, 0.0
    q = l2_normalize(query_embedding.reshape(1, -1), axis=1)[0]
    best_person: Optional[str] = None
    best_sim: float = -1.0
    for person, vectors in db.items():
        if vectors.size == 0:
            continue
        sims = vectors @ q
        person_best = float(np.max(sims))
        if person_best > best_sim:
            best_sim = person_best
            best_person = person
    return best_person, float(best_sim)


def embed_face(face_bgr: np.ndarray, feature_extractor: tf.keras.Model) -> np.ndarray:
    tensor = preprocess_face_for_mobilenet(face_bgr)
    features = feature_extractor.predict(tensor, verbose=0)
    return features[0].astype(np.float32)


def recognize(
    image_bgr: np.ndarray,
    detector: cv2.dnn_Net,
    feature_extractor: tf.keras.Model,
    db: Dict[str, np.ndarray],
    conf_threshold: float,
    accept_threshold: float,
) -> Dict[str, object]:
    bbox = detect_primary_face_bbox(image_bgr, detector, conf_threshold)
    if bbox is None:
        return {"status": "no_face", "result": None}

    (x1, y1, x2, y2) = bbox
    face_roi = image_bgr[y1:y2, x1:x2]
    if face_roi.size == 0:
        return {"status": "no_face", "result": None}

    query = embed_face(face_roi, feature_extractor)
    best_person, best_sim = compute_best_match(query, db)

    if best_person is None or best_sim < accept_threshold:
        return {
            "status": "no_match",
            "result": {"name": "Unknown", "confidence": float(best_sim), "bbox": [int(x1), int(y1), int(x2), int(y2)]},
        }

    return {
        "status": "ok",
        "result": {"name": best_person, "confidence": float(best_sim), "bbox": [int(x1), int(y1), int(x2), int(y2)]},
    }


