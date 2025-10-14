"""
Test facial recognition using saved embeddings and feature extractor.

Features:
- Single image test: detect face, embed, and find nearest person.
- Optional webcam demo: live detection and recognition overlay.

Dependencies: OpenCV, TensorFlow/Keras, NumPy

Usage examples:
  python scripts/test_recognition.py --image ./dataset/Abdullah/Abdullah - 1.jpeg \
    --embeddings ./artifacts/face_embeddings.json \
    --model ./artifacts/feature_extractor.h5 \
    --detector_dir ./scripts/detector --threshold 0.6

  python scripts/test_recognition.py --webcam \
    --embeddings ./artifacts/face_embeddings.json \
    --model ./artifacts/feature_extractor.h5 \
    --detector_dir ./scripts/detector --threshold 0.6
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Force macOS to show camera authorization prompt
os.environ['OPENCV_AVFOUNDATION_SKIP_AUTH'] = '0'

try:
    import tensorflow as tf
except Exception as import_error:  # pragma: no cover
    sys.stderr.write(
        f"[ERROR] Failed to import TensorFlow/Keras: {import_error}\n"
        "Install dependencies: pip install -r requirements.txt\n"
    )
    raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test recognition with saved embeddings")
    parser.add_argument("--image", type=str, default=None, help="Path to an image to test")
    parser.add_argument("--webcam", action="store_true", help="Run webcam demo")
    parser.add_argument(
        "--embeddings",
        type=str,
        default=str(Path.cwd() / "artifacts" / "face_embeddings.json"),
        help="Path to embeddings JSON produced by generate_embeddings.py",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(Path.cwd() / "artifacts" / "feature_extractor.h5"),
        help="Path to Keras feature extractor model",
    )
    parser.add_argument(
        "--detector_dir",
        type=str,
        default=str((Path(__file__).resolve().parent / "detector")),
        help="Directory containing deploy.prototxt and res10_300x300_ssd_iter_140000.caffemodel",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Minimum confidence threshold for face detection (0-1)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Cosine similarity threshold to accept a match (0-1)",
    )
    return parser.parse_args()


# Access helpers from generate_embeddings to ensure consistent preprocessing and detection
THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from generate_embeddings import (  # type: ignore  # noqa: E402
    verify_detector_files,
    load_face_detector,
    preprocess_face_for_mobilenet,
    detect_primary_face_bbox,
)


def load_feature_extractor(model_path: Path) -> tf.keras.Model:
    print(f"[INFO] Loading feature extractor model: {model_path}")
    return tf.keras.models.load_model(str(model_path))


def l2_normalize(vectors: np.ndarray, axis: int = 1, eps: float = 1e-10) -> np.ndarray:
    norms = np.linalg.norm(vectors, ord=2, axis=axis, keepdims=True)
    return vectors / np.maximum(norms, eps)


def load_embeddings_db(embeddings_path: Path) -> Dict[str, np.ndarray]:
    if not embeddings_path.exists():
        raise FileNotFoundError(
            f"Embeddings file not found: {embeddings_path}. Run scripts/generate_embeddings.py first."
        )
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
    """Return (best_person, best_similarity). If no embeddings in DB, returns (None, 0.0)."""
    if not db:
        return None, 0.0
    # Normalize query for cosine similarity
    q = l2_normalize(query_embedding.reshape(1, -1), axis=1)[0]

    best_person: Optional[str] = None
    best_sim: float = -1.0

    for person, vectors in db.items():
        if vectors.size == 0:
            continue
        # Cosine similarity with all stored embeddings for this person
        sims = vectors @ q  # dot product of normalized vectors
        person_best = float(np.max(sims))
        if person_best > best_sim:
            best_sim = person_best
            best_person = person

    return best_person, float(best_sim)


def embed_face(
    face_bgr: np.ndarray,
    feature_extractor: tf.keras.Model,
) -> np.ndarray:
    tensor = preprocess_face_for_mobilenet(face_bgr)
    features = feature_extractor.predict(tensor, verbose=0)
    return features[0].astype(np.float32)


def recognize_in_image(
    image_path: Path,
    detector: cv2.dnn_Net,
    feature_extractor: tf.keras.Model,
    db: Dict[str, np.ndarray],
    conf_threshold: float,
    accept_threshold: float,
) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[ERROR] Failed to read image: {image_path}")
        return

    bbox = detect_primary_face_bbox(image, detector, conf_threshold)
    if bbox is None:
        print(f"[WARN] No face detected (>{conf_threshold:.0%}) in: {image_path}")
        return

    (x1, y1, x2, y2) = bbox
    face_roi = image[y1:y2, x1:x2]
    if face_roi.size == 0:
        print(f"[WARN] Empty face crop in: {image_path}")
        return

    query = embed_face(face_roi, feature_extractor)
    best_person, best_sim = compute_best_match(query, db)

    # Draw results
    label = "Unknown"
    color = (0, 0, 255)
    if best_person is not None and best_sim >= accept_threshold:
        label = f"{best_person} ({best_sim:.2f})"
        color = (0, 255, 0)
    else:
        if best_person is not None:
            label = f"{best_person}? ({best_sim:.2f})"

    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        image,
        label,
        (x1, max(0, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )

    print(f"[RESULT] Best match: {label} | Threshold: {accept_threshold:.2f}")
    cv2.imshow("Recognition Result", image)
    print("[INFO] Press any key to close the image window...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def recognize_with_webcam(
    detector: cv2.dnn_Net,
    feature_extractor: tf.keras.Model,
    db: Dict[str, np.ndarray],
    conf_threshold: float,
    accept_threshold: float,
) -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return
    print("[INFO] Webcam opened. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to read frame from webcam.")
                break

            bbox = detect_primary_face_bbox(frame, detector, conf_threshold)
            label = "No face"
            color = (0, 255, 255)

            if bbox is not None:
                (x1, y1, x2, y2) = bbox
                face_roi = frame[y1:y2, x1:x2]
                if face_roi.size != 0:
                    query = embed_face(face_roi, feature_extractor)
                    best_person, best_sim = compute_best_match(query, db)
                    color = (0, 0, 255)
                    label = "Unknown"
                    if best_person is not None and best_sim >= accept_threshold:
                        label = f"{best_person} ({best_sim:.2f})"
                        color = (0, 255, 0)
                    elif best_person is not None:
                        label = f"{best_person}? ({best_sim:.2f})"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(0, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

            cv2.imshow("Webcam Recognition", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()

    if not args.image and not args.webcam:
        print("[ERROR] Please provide --image or --webcam.")
        sys.exit(1)

    embeddings_path = Path(args.embeddings).resolve()
    model_path = Path(args.model).resolve()
    detector_dir = Path(args.detector_dir).resolve()
    conf_threshold = float(args.confidence)
    accept_threshold = float(args.threshold)

    prototxt, caffemodel = verify_detector_files(detector_dir)
    detector = load_face_detector(prototxt, caffemodel)
    feature_extractor = load_feature_extractor(model_path)
    db = load_embeddings_db(embeddings_path)

    if args.image:
        recognize_in_image(
            image_path=Path(args.image).resolve(),
            detector=detector,
            feature_extractor=feature_extractor,
            db=db,
            conf_threshold=conf_threshold,
            accept_threshold=accept_threshold,
        )

    if args.webcam:
        recognize_with_webcam(
            detector=detector,
            feature_extractor=feature_extractor,
            db=db,
            conf_threshold=conf_threshold,
            accept_threshold=accept_threshold,
        )


if __name__ == "__main__":
    main()


